"""本地工作台：银行四数据槽 + 体检 + 双通道名单 + 时间切分回测。

只依赖标准库 + pandas/sklearn（与实验环境一致），用 ``python -m fkgb.workbench`` 启动。

数据槽
------
``customers`` / ``relations`` / ``affiliations`` / ``holdings`` 四个槽各放一张 CSV。
上传后按常见别名归一列名（客户号→customer_id 等），再交给 ``fkgb.mining.bank``。

接口
----
GET  /                         单页工作台
POST /api/session              新建会话
POST /api/upload?slot=&name=   上传一个槽（请求体为原始 CSV）
POST /api/demo                 载入演示数据（四表 + truth）
POST /api/clear?slot=          清空一个槽
POST /api/inspect              体检（覆盖率 / 公司规模 / 关系类型 / 产品）
POST /api/run                  双通道打分 + 解释（含"已覆盖 · 可加保"清单）
POST /api/evidence             按需补算单个客户的路径 / 群体证据
POST /api/backtest             时间切分 + 两个零对照 + 通道体检
GET  /api/export?session=&kind= 导出名单（kind=ranking，默认）或已覆盖清单（kind=covered）

关于"跳"：1 跳 = 跨过 1 张业务单据（监护人 / 联名账户 / 共同借款 / 保单 / 同住地址），
不是社交距离；2 跳 = 例如"配偶的母亲"（联名账户 + 监护人两张单据）。
"""

from __future__ import annotations

import argparse
import io
import json
import os
import tempfile
import threading
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd

from ..config import PRODUCT_NAMES, BankConfig
from ..mining import bank as engine

PKG_DIR = Path(__file__).resolve().parent
REPO_ROOT = PKG_DIR.parents[2]
HTML_PATH = PKG_DIR / "workbench.html"
DEFAULT_DEMO_DIR = REPO_ROOT / "experiments" / "potential_customer" / "data" / "demo" / "bank4k"
MAX_UPLOAD_BYTES = 80 * 1024 * 1024

SLOTS = ("customers", "relations", "affiliations", "holdings")
SLOT_LABELS = {
    "customers": "客户表",
    "relations": "关系表",
    "affiliations": "归属表",
    "holdings": "持有表",
}
SLOT_ALIASES = {
    "customers": {
        "customer_id": ("customer_id", "cust_id", "客户号", "客户编号", "客户id", "id"),
        "birth_year": ("birth_year", "birth", "出生年", "出生年份", "yob"),
        "gender": ("gender", "sex", "性别"),
        "city": ("city", "城市", "所在城市"),
        "occupation": ("occupation", "job", "职业", "职业类别"),
        "income_band": ("income_band", "income", "收入档", "收入等级"),
        "aum_band": ("aum_band", "aum", "资产档", "资产等级"),
        "open_date": ("open_date", "开户日期", "开户年月", "开户时间"),
    },
    "relations": {
        "src": ("src", "source", "from", "客户a", "主体", "甲方"),
        "dst": ("dst", "target", "to", "客户b", "对象", "乙方"),
        "rel_type": ("rel_type", "relation", "rel", "关系类型", "关系"),
        "basis": ("basis", "单据", "单据类型", "依据"),
        "ts": ("ts", "date", "time", "日期", "时间", "发生日期"),
    },
    "affiliations": {
        "customer_id": ("customer_id", "cust_id", "客户号", "客户编号", "客户id", "id"),
        "org_type": ("org_type", "type", "组织类型", "归属类型"),
        "org_id": ("org_id", "org", "组织", "组织编号", "公司", "行业"),
        "start_date": ("start_date", "start", "开始日期", "起始日期"),
        "end_date": ("end_date", "end", "结束日期", "终止日期"),
    },
    "holdings": {
        "customer_id": ("customer_id", "cust_id", "客户号", "客户编号", "客户id", "id"),
        "product_id": ("product_id", "product", "产品", "产品编号"),
        "role": ("role", "角色", "持有角色"),
        "amount": ("amount", "金额", "保费", "持仓金额"),
        "start_date": ("start_date", "start", "开始日期", "购买日期", "投保日期"),
        "policy_id": ("policy_id", "policy", "保单号", "保单编号"),
    },
}

_SESSIONS = {}
_LOCK = threading.Lock()
_ROOT = None


def _root():
    global _ROOT
    if _ROOT is None:
        _ROOT = Path(tempfile.mkdtemp(prefix="fkgb_sessions_"))
    return _ROOT


class Session:
    def __init__(self, demo=False):
        self.id = uuid.uuid4().hex[:12]
        self.dir = _root() / self.id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.frames = {}
        self.names = {}
        self.demo = demo
        self.cache = {}

    def save(self, slot, name, raw):
        text = raw.decode("utf-8-sig", errors="replace")
        try:
            df = pd.read_csv(io.StringIO(text), dtype=str)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"CSV 解析失败：{exc}") from exc
        df = normalize_slot(slot, df)
        self.frames[slot] = df
        self.names[slot] = name
        (self.dir / f"{slot}.csv").write_text(text, encoding="utf-8")
        self.cache.clear()
        return df

    def missing(self):
        return [s for s in SLOTS if s not in self.frames]

    def summary(self):
        out = {}
        for slot in SLOTS:
            df = self.frames.get(slot)
            out[slot] = {
                "loaded": df is not None,
                "name": self.names.get(slot, ""),
                "rows": int(len(df)) if df is not None else 0,
                "columns": list(df.columns) if df is not None else [],
            }
        return {"session": self.id, "demo": self.demo, "slots": out,
                "missing": self.missing()}


def normalize_slot(slot, df):
    aliases = SLOT_ALIASES[slot]
    lower = {str(c).strip().lower(): c for c in df.columns}
    rename = {}
    for canonical, options in aliases.items():
        for opt in options:
            hit = lower.get(str(opt).lower())
            if hit is not None:
                rename[hit] = canonical
                break
    df = df.rename(columns=rename)
    required = list(aliases.keys())
    missing = [c for c in required if c not in df.columns and
               not (slot == "holdings" and c == "policy_id")]
    if missing:
        raise ValueError(f"{SLOT_LABELS[slot]}缺少列：{', '.join(missing)}；"
                         f"现有列：{', '.join(map(str, df.columns))}")
    if slot == "holdings" and "policy_id" not in df.columns:
        df["policy_id"] = ""
    # 常见中文取值归一，避免"公司/行业""投保人/被保人"被静默丢掉
    if slot == "affiliations":
        df["org_type"] = df["org_type"].replace(
            {"公司": "company", "企业": "company", "行业": "industry"})
    elif slot == "holdings":
        df["role"] = df["role"].replace(
            {"持有人": "holder", "持有": "holder", "投保人": "policyholder",
             "被保人": "insured"})
    elif slot == "relations":
        df["rel_type"] = df["rel_type"].replace({
            "监护人": "guardian", "联名账户": "joint_account", "共同借款": "co_borrower",
            "投保人-被保人": "policyholder_insured", "同住": "shared_address",
            "同住地址": "shared_address",
        })
    return df


def _cfg(session, target_product, max_hops=2, as_of=None):
    return BankConfig(
        customers="", relations="", affiliations="", holdings="",
        target_product=target_product, as_of=as_of, max_hops=max_hops,
    )


def _available_products(session):
    hold = session.frames.get("holdings")
    if hold is None:
        return []
    out = {}
    for prod, role in zip(hold["product_id"], hold["role"]):
        prod, role = str(prod), str(role)
        out.setdefault(prod, {}).setdefault(role, 0)
        out[prod][role] += 1
    return [{"product_id": p, "name": PRODUCT_NAMES.get(p, p),
             "roles": roles, "rows": sum(roles.values())}
            for p, roles in sorted(out.items())]


def _default_target(session):
    products = _available_products(session)
    if not products:
        return ""
    for p in products:
        if p["product_id"] == "INS_CI":
            return p["product_id"]
    return products[0]["product_id"]


def inspect_session(session, target_product=None, max_hops=2):
    missing = session.missing()
    products = _available_products(session)
    target = target_product or _default_target(session)
    checks = []
    for slot in missing:
        checks.append({"level": "error", "message": f"{SLOT_LABELS[slot]}未上传"})
    if missing:
        return {"ok": False, "checks": checks, "products": products,
                "target_product": target, "diagnostics": None}
    cfg = _cfg(session, target, max_hops)
    try:
        inputs = engine.load_bank_inputs(cfg, session.frames)
        diag = engine.diagnostics(inputs, cfg)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "checks": checks + [{"level": "error", "message": str(exc)}],
                "products": products, "target_product": target, "diagnostics": None}

    cov = diag["coverage"]
    if cov["relations"] < 0.3:
        checks.append({"level": "warn",
                       "message": f"关系覆盖率仅 {cov['relations']:.0%}，路径证据会很少"})
    if cov["affiliations"] < 0.3:
        checks.append({"level": "warn",
                       "message": f"归属覆盖率仅 {cov['affiliations']:.0%}，群体证据会很少"})
    issues = diag["join_issues"]
    for key, label in (("relations", "关系"), ("affiliations", "归属"), ("holdings", "持有")):
        if issues[key]:
            checks.append({"level": "warn",
                           "message": f"{label}表有 {issues[key]} 行客户号不在客户表，已跳过"})
    if diag["n_target_holders"] == 0:
        checks.append({"level": "error",
                       "message": f"目标产品 {target} 在 as_of 前没有持有人，无法训练"})
    cs = diag["company_size"]
    if cs["n_groups"] == 0:
        checks.append({"level": "warn", "message": "没有公司归属（org_type=company），群体通道只剩行业/画像"})
    elif cs["n_le_5"] > 0:
        checks.append({"level": "info",
                       "message": f"{cs['n_le_5']} 家公司员工数 ≤5，持有率会向全局均值收缩"})
    if not checks:
        checks.append({"level": "ok", "message": "四表齐备，可以做双通道体检与打分"})
    return {"ok": True, "checks": checks, "products": products,
            "target_product": target, "diagnostics": diag,
            "slot_summary": session.summary()["slots"]}


def run_session(session, target_product, max_hops=2, limit=200):
    cfg = _cfg(session, target_product, max_hops)
    inputs = engine.load_bank_inputs(cfg, session.frames)
    model = engine.fit_model(inputs, cfg)
    ranked = engine.score_candidates(inputs, model, cfg)
    covered = engine.covered_candidates(inputs, cfg)
    explanations = engine.build_explanations(inputs, cfg, model, ranked, limit=min(limit, 50))
    diag = engine.diagnostics(inputs, cfg, model)

    ranking_path = session.dir / "ranking.csv"
    pd.DataFrame(ranked).to_csv(ranking_path, index=False, encoding="utf-8-sig")
    session.cache["ranking_path"] = str(ranking_path)
    covered_path = session.dir / "covered.csv"
    pd.DataFrame(covered).to_csv(covered_path, index=False, encoding="utf-8-sig")
    session.cache["covered_path"] = str(covered_path)

    by_id = {e["customer_id"]: e for e in explanations}
    rows = []
    for row in ranked[:limit]:
        item = dict(row)
        exp = by_id.get(row["customer_id"])
        item["evidence"] = exp["evidence"] if exp else []
        rows.append(item)
    # 保留本次打分的快照，供 /api/evidence 按需补算任意一行的证据
    session.cache["run"] = {
        "target_product": target_product,
        "max_hops": int(max_hops),
        "cfg": cfg,
        "inputs": inputs,
        "model": model,
        "rank_by_id": {r["customer_id"]: r for r in ranked},
    }
    return {
        "summary": {
            "n_candidates": len(ranked),
            "n_holders": int(inputs.holders.sum()),
            "n_covered": len(covered),
            "base_rate": diag["base_holder_rate"],
            "weights": model["weights"],
            "weights_raw": model.get("weights_raw", model["weights"]),
            "channel_status": model.get("channel_status", {}),
            "as_of": diag["as_of"],
            "target_product": target_product,
            "target_name": PRODUCT_NAMES.get(target_product, target_product),
            "hop_definition": "1 跳 = 跨过 1 张业务单据（监护人 / 联名账户 / 共同借款 / 保单 / 同住地址）",
            "max_hops": max_hops,
        },
        "diagnostics": diag,
        "covered": covered[:limit],
        "n_covered_total": len(covered),
        "rows": rows,
    }


def evidence_session(session, customer_id, target_product=None, max_hops=2):
    """按需计算单个客户的路径 / 群体证据。

    ``run_session`` 只为名单前 50 名预生成解释；这里复用同一次打分的
    inputs / model，对任意一行即时补算，并区分"确实没有证据"与"未计算"。
    """
    run = session.cache.get("run")
    target = target_product or (run["target_product"] if run else None) or _default_target(session)
    hops = int(max_hops)
    if run is None or run["target_product"] != target or run["max_hops"] != hops:
        # 没有可复用的快照：按当前目标产品重算一次（慢，仅兜底）
        run_session(session, target, hops, limit=200)
        run = session.cache["run"]
    inputs, model, cfg = run["inputs"], run["model"], run["cfg"]
    cid = str(customer_id)
    if cid not in inputs.index:
        return {"customer_id": cid, "found": False, "candidate": False,
                "evidence": [], "n_path": 0, "n_group": 0,
                "target_product": target, "max_hops": hops}
    i = inputs.index[cid]
    candidate = bool(engine.candidate_mask(inputs)[i])
    ranked_row = run["rank_by_id"].get(cid)
    if ranked_row is None:
        ranked_row = {"customer_id": cid, "rank": None,
                      "score": float(model["score"][i])}
    exp = engine.build_explanations(inputs, cfg, model, [ranked_row], limit=1)[0]
    evidence = exp["evidence"] if candidate else []
    return {
        "customer_id": cid,
        "found": True,
        "candidate": candidate,
        "covered": bool(inputs.covered_insured[i]),
        "rank": ranked_row.get("rank"),
        "score": ranked_row.get("score"),
        "target_product": target,
        "max_hops": hops,
        "n_path": sum(1 for e in evidence if e["evidence_type"] == "路径证据"),
        "n_group": sum(1 for e in evidence if e["evidence_type"] == "群体证据"),
        "evidence": evidence,
    }


def backtest_session(session, target_product, max_hops=2, null_controls=True):
    cfg = _cfg(session, target_product, max_hops)
    cache_key = ("backtest", target_product, max_hops, bool(null_controls))
    if cache_key in session.cache:
        return session.cache[cache_key]
    result = engine.evaluate(cfg, seed=42, null_controls=null_controls,
                             frames=session.frames)
    result["products"] = _available_products(session)
    session.cache[cache_key] = result
    return result


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    server_version = "fkgb-workbench/2.0"

    def log_message(self, fmt, *args):  # noqa: A003
        pass

    def _json(self, obj, status=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _html(self):
        if not HTML_PATH.exists():
            self._json({"error": "workbench.html 缺失"}, 500)
            return
        body = HTML_PATH.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_UPLOAD_BYTES:
            raise ValueError("上传文件过大（>80MB）")
        return self.rfile.read(length) if length else b""

    def _payload(self):
        raw = self._body()
        return json.loads(raw.decode("utf-8")) if raw else {}

    def _session(self, sid=None):
        sid = sid or self.headers.get("X-Session")
        with _LOCK:
            sess = _SESSIONS.get(sid)
        if sess is None:
            raise ValueError("会话不存在或已过期，请刷新页面")
        return sess

    def do_GET(self):  # noqa: N802
        from urllib.parse import parse_qs, urlparse
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            self._html()
            return
        if parsed.path == "/api/export":
            try:
                qs = parse_qs(parsed.query)
                sess = self._session((qs.get("session") or [None])[0])
                kind = (qs.get("kind") or ["ranking"])[0]
                if kind == "covered":
                    path = sess.cache.get("covered_path")
                    filename = "covered.csv"
                else:
                    path = sess.cache.get("ranking_path")
                    filename = "ranking.csv"
                if not path or not Path(path).exists():
                    self._json({"error": "还没有名单，请先运行一次"}, 404)
                    return
                body = Path(path).read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition",
                                 f"attachment; filename={filename}")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as exc:  # noqa: BLE001
                self._json({"error": str(exc)}, 400)
            return
        self._json({"error": "not found"}, 404)

    def do_POST(self):  # noqa: N802
        from urllib.parse import parse_qs, urlparse
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            if path == "/api/session":
                # 带上已有 X-Session 时返回该会话，否则新建；前端刷新槽位状态会反复调用
                sid = self.headers.get("X-Session")
                with _LOCK:
                    sess = _SESSIONS.get(sid)
                if sess is None:
                    sess = Session()
                    with _LOCK:
                        _SESSIONS[sess.id] = sess
                self._json(sess.summary())
                return
            if path == "/api/demo":
                demo_dir = Path(os.environ.get("FKGB_DEMO_DIR", DEFAULT_DEMO_DIR))
                sess = Session(demo=True)
                missing = [f for f in ("customers.csv", "relations.csv",
                                       "affiliations.csv", "holdings.csv")
                           if not (demo_dir / f).exists()]
                if missing:
                    self._json({"error": f"演示数据缺失：{demo_dir}（缺 {', '.join(missing)}）。"
                                         f"请先运行 experiments/potential_customer/synthetic.py"}, 404)
                    return
                for slot in SLOTS:
                    raw = (demo_dir / f"{slot}.csv").read_bytes()
                    sess.save(slot, f"{slot}.csv（演示）", raw)
                with _LOCK:
                    _SESSIONS[sess.id] = sess
                self._json({"session": sess.id, "demo": True,
                            "slots": sess.summary()["slots"],
                            "meta": _read_demo_meta(demo_dir)})
                return

            sess = self._session()
            if path == "/api/upload":
                qs = parse_qs(parsed.query)
                slot = (qs.get("slot") or [""])[0]
                name = (qs.get("name") or [f"{slot}.csv"])[0]
                if slot not in SLOTS:
                    raise ValueError("未知数据槽")
                df = sess.save(slot, name, self._body())
                self._json({"slot": slot, "rows": int(len(df)),
                            "columns": list(df.columns), "session": sess.id})
                return
            if path == "/api/clear":
                qs = parse_qs(parsed.query)
                slot = (qs.get("slot") or [""])[0]
                if slot in SLOTS:
                    sess.frames.pop(slot, None)
                    sess.names.pop(slot, None)
                    sess.cache.clear()
                self._json(sess.summary())
                return
            payload = self._payload()
            if path == "/api/inspect":
                self._json(inspect_session(sess, payload.get("target_product"),
                                           int(payload.get("max_hops") or 2)))
                return
            if path == "/api/run":
                target = payload.get("target_product") or _default_target(sess)
                if not target:
                    raise ValueError("没有可用产品")
                self._json(run_session(sess, target, int(payload.get("max_hops") or 2),
                                       int(payload.get("limit") or 200)))
                return
            if path == "/api/evidence":
                target = payload.get("target_product") or _default_target(sess)
                if not target:
                    raise ValueError("没有可用产品")
                cid = str(payload.get("customer_id") or "").strip()
                if not cid:
                    raise ValueError("缺少 customer_id")
                self._json(evidence_session(sess, cid, target,
                                            int(payload.get("max_hops") or 2)))
                return
            if path == "/api/backtest":
                target = payload.get("target_product") or _default_target(sess)
                if not target:
                    raise ValueError("没有可用产品")
                self._json(backtest_session(sess, target,
                                            int(payload.get("max_hops") or 2),
                                            bool(payload.get("null_controls", True))))
                return
            self._json({"error": "not found"}, 404)
        except Exception as exc:  # noqa: BLE001
            self._json({"error": str(exc)}, 400)


def _read_demo_meta(demo_dir):
    path = Path(demo_dir) / "meta.json"
    if not path.exists():
        return {}
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
        return {"generator": meta.get("generator"), "n": meta.get("n"),
                "target_product": meta.get("target_product"),
                "cutoff_date": meta.get("cutoff_date"),
                "mechanism": meta.get("mechanism"),
                "stats": meta.get("stats")}
    except Exception:  # noqa: BLE001
        return {}


def serve(host="127.0.0.1", port=7861, open_browser=True):
    server = ThreadingHTTPServer((host, port), Handler)
    url = f"http://{host}:{port}/"
    print(f"工作台已启动：{url}（Ctrl+C 退出）")
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:  # noqa: BLE001
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


def main(argv=None):
    ap = argparse.ArgumentParser(description="潜在客户挖掘工作台（银行四表）")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7861)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args(argv)
    serve(host=args.host, port=args.port, open_browser=not args.no_browser)


if __name__ == "__main__":
    main()
