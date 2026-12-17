"""本地工作台：银行四数据槽 + 体检 + 四条通道名单 + 时间切分回测。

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
POST /api/demo?n=30000|4000    载入演示数据（默认 30,000 人；首次生成在后台跑）
GET  /api/demo/progress?token= 本次载入任务的进度（token 由 /api/demo 返回）
POST /api/clear?slot=          清空一个槽
POST /api/inspect              体检（覆盖率 / 公司规模 / 关系类型 / 产品）
POST /api/run                  四条通道打分 + 解释 + 反事实列 + cohort 切面
POST /api/run/job              同上，但异步执行，返回 job（长任务走这个）
POST /api/evidence             按需补算单个客户的路径 / 群体证据
POST /api/backtest             时间切分 + 三个零对照 + 通道体检 + 证据校准
POST /api/backtest/job         同上，但异步执行，返回 job
GET  /api/job?id=              查询 job 状态 / 进度 / 结果
GET  /api/export?session=&kind=ranking|covered&cohort=  导出名单（按当前切面）或已覆盖清单

关于"跳"：1 跳 = 跨过 1 张业务单据（监护人 / 联名账户 / 共同借款 / 保单 / 同住地址），
不是社交距离；2 跳 = 例如"配偶的母亲"（联名账户 + 监护人两张单据）。
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import tempfile
import threading
import time
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import PRODUCT_NAMES, BankConfig
from ..mining import bank as engine
from ..synth import bank as synth

PKG_DIR = Path(__file__).resolve().parent
REPO_ROOT = PKG_DIR.parents[2]
HTML_PATH = PKG_DIR / "workbench.html"
DEMO_SEED = 101
# 演示数据档位：默认 30,000 人；4,000 人保留给 smoke test
DEMO_SETS = {30000: "bank30k", 4000: "bank4k"}
DEFAULT_DEMO_N = 30000
DEMO_EXPECTED_SECONDS = {30000: 95, 4000: 8}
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

# 会话清理：内存里的 _SESSIONS 只增不减会把公网实例拖爆。
# 按最后访问时间做 TTL，另外给一个软上限；有排队/运行中任务的会话不清理，
# 避免把正在看进度、正在跑回测的页面删掉。
SESSION_TTL_SECONDS = int(os.environ.get("FKGB_SESSION_TTL", 2 * 60 * 60))
MAX_SESSIONS = int(os.environ.get("FKGB_MAX_SESSIONS", 12))
SESSION_SWEEP_SECONDS = int(os.environ.get("FKGB_SESSION_SWEEP", 60))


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
        # 打分拟合只做一次：回测结束时预热会先占住这把锁，随后点打分直接命中缓存
        self.run_lock = threading.Lock()
        self.last_seen = time.time()
        # 长任务（打分 / 回测）：同一会话里按参数去重，结果留在 job 里给前端轮询
        self.jobs = {}
        # 客户端幂等键 -> job id：POST 重试时即使任务已完成也返回原 job
        self.request_jobs = {}
        self.jobs_lock = threading.Lock()
        # 未知 rel_type / role / org_type 的处理：默认严格（报错）；
        # 界面上勾"宽松模式"后对应开关置 True
        self.allow_unknown_rel_types = False
        self.allow_unknown_holding_roles = False
        self.allow_unknown_org_types = False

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


def _session_active(sess):
    """会话里还有排队 / 运行中的任务时不清理，避免删掉正在看进度的页面。"""
    with sess.jobs_lock:
        return any(j["state"] in ("queued", "running") for j in sess.jobs.values())


def purge_sessions(now=None, ttl=None, max_sessions=None):
    """清掉空闲过久的会话，并把总数压到上限以内；只清没有在跑任务的会话。

    返回被清理的 session id 列表，方便测试和日志。
    """
    now = time.time() if now is None else float(now)
    ttl = SESSION_TTL_SECONDS if ttl is None else int(ttl)
    cap = MAX_SESSIONS if max_sessions is None else int(max_sessions)
    removed = []
    to_delete = []
    with _LOCK:
        for sid, sess in list(_SESSIONS.items()):
            if _session_active(sess):
                continue
            if now - sess.last_seen > ttl:
                _SESSIONS.pop(sid, None)
                removed.append(sid)
                to_delete.append(sess)
        if len(_SESSIONS) > cap:
            idle = sorted(((sid, s) for sid, s in _SESSIONS.items()
                           if not _session_active(s)),
                          key=lambda kv: kv[1].last_seen)
            for sid, sess in idle[:len(_SESSIONS) - cap]:
                _SESSIONS.pop(sid, None)
                removed.append(sid)
                to_delete.append(sess)
    # 目录删除放在锁外：大目录 rmtree 不该阻塞会话表
    for sess in to_delete:
        shutil.rmtree(sess.dir, ignore_errors=True)
    return removed


def _session_janitor():
    while True:
        time.sleep(SESSION_SWEEP_SECONDS)
        try:
            purge_sessions()
        except Exception:  # noqa: BLE001
            pass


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
        strict_rel_types=not getattr(session, "allow_unknown_rel_types", False),
        strict_holdings_roles=not getattr(session, "allow_unknown_holding_roles", False),
        strict_org_types=not getattr(session, "allow_unknown_org_types", False),
    )


VALIDATION_FLAGS = ("allow_unknown_rel_types", "allow_unknown_holding_roles",
                    "allow_unknown_org_types")


def _apply_validation_mode(session, payload):
    """界面上的严格 / 宽松开关；切换后缓存里的结果口径不再成立，直接清掉。"""
    changed = False
    for flag in VALIDATION_FLAGS:
        if flag not in payload:
            continue
        allow = bool(payload.get(flag))
        if allow != getattr(session, flag, False):
            setattr(session, flag, allow)
            changed = True
    if changed:
        session.cache.clear()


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
    rel_check = diag.get("rel_type_check") or {}
    if rel_check.get("n_unknown_rows"):
        detail = "、".join(f"{v['rel_type']}（{v['rows']} 行，{v['share']:.1%}）"
                          for v in rel_check.get("unknown", []))
        checks.append({"level": "warn",
                       "message": f"宽松模式：关系表有 {rel_check['n_unknown_rows']} 行"
                                  f"（{rel_check['share']:.2%}）的 rel_type 未登记，"
                                  f"已按兜底权重 0.3 进路径通道：{detail}。"
                                  "改数据里的类型拼写，或在 role_weights 里显式设权重"})
    for key, column, fallback in (
        ("holdings_role_check", "持有表 role",
         "已按原有非目标角色语义继续（空值仍按 holder）"),
        ("org_type_check", "归属表 org_type",
         "这些行已跳过，不进公司/行业成员关系"),
    ):
        check = diag.get(key) or {}
        if not check.get("n_unknown_rows"):
            continue
        detail = "、".join(f"{v['value']}（{v['rows']} 行，{v['share']:.1%}）"
                          for v in check.get("unknown", []))
        checks.append({"level": "warn",
                       "message": f"宽松模式：{column} 有 {check['n_unknown_rows']} 行"
                                  f"（{check['share']:.2%}）未登记，{fallback}：{detail}。"
                                  "改数据里的拼写，或关掉宽松模式查看严格报错"})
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
        checks.append({"level": "ok", "message": "四表齐备，可以做四条通道体检与打分"})
    return {"ok": True, "checks": checks, "products": products,
            "target_product": target, "diagnostics": diag,
            "slot_summary": session.summary()["slots"]}


RUN_CACHE_PREFIX = "run"


def _run_key(target_product, max_hops):
    return (RUN_CACHE_PREFIX, str(target_product), int(max_hops))


def _cohort_view(run, cohort, limit, org=None):
    """按切面（可选：再按某个公司/行业）过滤并重新排名；返回 (全部行, 展示行)。

    名次、Δrank 都在切面内重算，这样"前 200 名里有多少是加了关系通道才进来的"
    与当前看到的名单是同一批人。``org`` 是组织下钻：只留主归属等于该公司的候选人
    （或该行业），回答"我分管的这家公司里谁该先打"。
    """
    rows = run["ranked"]
    if cohort and cohort != "all":
        rows = [r for r in rows if cohort in r.get("cohorts", [])]
    if org:
        rows = [r for r in rows
                if org in (r.get("primary_company"), r.get("primary_industry"))]
    ordered = sorted(rows, key=lambda r: (-r["score"], r["customer_id"]))
    self_order = sorted(rows, key=lambda r: (-r["self_only_score"], r["customer_id"]))
    self_rank = {r["customer_id"]: i for i, r in enumerate(self_order, start=1)}
    view = []
    for i, row in enumerate(ordered, start=1):
        item = dict(row)
        item["rank"] = i
        item["self_only_rank"] = self_rank[row["customer_id"]]
        item["delta_rank"] = int(item["self_only_rank"] - i)
        item["in_top_self_only"] = bool(item["self_only_rank"] <= min(limit, len(ordered)))
        view.append(item)
    return view, view[:limit]


def _org_catalog(run):
    """公司 / 行业下钻用的组织清单：候选数、组内已购、近 12 个月新单、收缩后新单率。

    只做汇总，不改分数：行的 ``primary_company`` / ``primary_industry`` 与
    ``company_rank`` / ``industry_rank`` 来自 ``engine.score_candidates``。
    """
    cached = run.get("org_catalog")
    if cached is not None:
        return cached
    inputs, model = run["inputs"], run["model"]
    cat = {}
    for row in run["ranked"]:
        for kind in ("company", "industry"):
            gid = row.get(f"primary_{kind}") or ""
            if not gid:
                continue
            rec = cat.setdefault((kind, gid), {"kind": kind, "org_id": gid,
                                               "n_candidates": 0})
            rec["n_candidates"] += 1
    for kind in ("company", "industry"):
        for best in model[f"best_peer_{kind}"]:
            if not best:
                continue
            b = best[0]
            rec = cat.get((kind, b["key"]))
            if rec is None:
                continue
            rec.update({
                "n_members": int(b["n"]), "n_holders": int(b["h_stock"]),
                "n_recent": int(b["h_recent"]),
                "rate_shrunk": round(float(b["rate"]), 6),
                "rate_raw": round(float(b["rate_raw"]), 6),
                "stock_rate": round(float(b["stock_rate"]), 6),
                "reliability": round(float(b["reliability"]), 4),
                "base_rate": round(float(model[f"base_{kind}"]), 6),
            })
    catalog = sorted(cat.values(), key=lambda r: (-r["n_candidates"], r["org_id"]))
    # 公司给一个可读的辅助名（行业档案），下钻下拉框里不只有编号
    for rec in catalog:
        if rec["kind"] == "company":
            rec["industry"] = inputs.company_industry.get(rec["org_id"], "")
    run["org_catalog"] = catalog
    return catalog


def _org_record(run, org):
    """当前下钻组织的汇总：候选数、组内名次范围、同群证据（样本量 / 新单 / 收缩后）。"""
    rec = next((c for c in _org_catalog(run)
                if c["org_id"] == org), None)
    if rec is None:
        return None
    rows = [r for r in run["ranked"]
            if org in (r.get("primary_company"), r.get("primary_industry"))]
    key = "company_rank" if rec["kind"] == "company" else "industry_rank"
    ranks = [r[key] for r in rows if r.get(key) is not None]
    out = dict(rec)
    out["n_ranked"] = len(rows)
    out["rank_min"] = min(ranks) if ranks else None
    out["rank_max"] = max(ranks) if ranks else None
    out["n_path_evidence"] = sum(1 for r in rows if r["path_signal"] > 0)
    out["n_lookalike_evidence"] = sum(1 for r in rows if r["lookalike_llr"] > 0)
    return out


def _org_member_mask(inputs, org, cache=None):
    """该组织（公司或行业）的全部成员掩码，按归属表判断，不受候选池限制。

    ``cache`` 是 ``run`` 上的 ``org_masks``，同一次打分里多个切面共用一份掩码，
    避免 6 个切面各扫一遍 3 万人的归属表。
    """
    if cache is not None and org in cache:
        return cache[org]
    mask = np.zeros(inputs.n, dtype=bool)
    for i in range(inputs.n):
        for _t, o in inputs.aff_active[i]:
            if o == org:
                mask[i] = True
                break
    if cache is not None:
        cache[org] = mask
    return mask


def _cohort_record(run, cohort, limit, masks=None, org=None):
    """当前切面（可选：再按某个组织）的汇总：候选数、基线、证据覆盖、反事实计数。"""
    inputs = run["inputs"]
    view, top = _cohort_view(run, cohort, limit, org=org)
    mask = masks or run.get("cohort_masks") or engine.cohort_masks(inputs)
    subset = mask.get(cohort, mask["all"]) if cohort != "all" else mask["all"]
    if org:
        cache = run.setdefault("org_masks", {})
        subset = subset & _org_member_mask(inputs, org, cache)
    elig = inputs.eligible & subset
    holders = int(inputs.holders[elig].sum()) if elig.any() else 0
    base = (holders / int(elig.sum())) if elig.any() else 0.0
    labels = {k: (lab, desc) for k, lab, desc in engine.COHORT_OPTIONS}
    label, desc = labels.get(cohort, labels["all"])
    n_top = len(top)
    kept = sum(1 for r in top if r["in_top_self_only"])
    return {
        "key": cohort,
        "label": label,
        "description": desc,
        "n_candidates": len(view),
        "n_eligible": int(elig.sum()),
        "n_holders": holders,
        "base_rate": round(base, 6),
        "top_n": n_top,
        "kept_in_top": int(kept),
        "came_in_via_relations": int(n_top - kept),
        "came_out_via_relations": int(n_top - kept),
        "n_path_evidence": sum(1 for r in view if r["path_signal"] > 0),
        "n_peer_company_evidence": sum(1 for r in view if r["peer_company_llr"] > 0),
        "n_peer_industry_evidence": sum(1 for r in view if r["peer_industry_llr"] > 0),
        "n_lookalike_evidence": sum(1 for r in view if r["lookalike_llr"] > 0),
        "n_no_kinship": sum(1 for r in view if r["no_kinship"]),
        "n_minor_child": sum(1 for r in view if r["has_minor_child"] > 0),
        "n_company": sum(1 for r in view if "company" in r["cohorts"]),
        "n_industry": sum(1 for r in view if "industry" in r["cohorts"]),
    }


def _calibration_from_cache(session, target_product, max_hops, cohort):
    """取已在本次会话跑过的回测校准；没跑过就明确说"未回测，无校准"。"""
    for key, value in list(session.cache.items()):
        if (isinstance(key, tuple) and len(key) >= 3 and key[0] == "backtest"
                and str(key[1]) == str(target_product) and int(key[2]) == int(max_hops)):
            rec = None
            for c in value.get("cohorts", []):
                if c["key"] == cohort:
                    rec = c
                    break
            return {
                "available": True,
                "cutoff": value.get("cutoff"),
                "train_cutoff": value.get("train_cutoff"),
                "horizon_months": value.get("horizon_months"),
                "channels": value.get("evidence_calibration", {}).get("channels", []),
                "base_rate": value.get("evidence_calibration", {}).get("base_rate"),
                "n": value.get("evidence_calibration", {}).get("n"),
                "n_pos": value.get("evidence_calibration", {}).get("n_pos"),
                "cohort": rec,
                "uplift_curve": value.get("uplift_curve"),
            }
    return {
        "available": False,
        "note": "未回测，无校准",
        "hint": "先在本页「回测」卡片运行一次时间切分回测，命中率与样本量会显示在这里",
    }


def _prepare_run(session, target_product, max_hops):
    """拟合打分快照（输入 / 权重 / 排名 / 已覆盖），只做一次并写进 cache。

    回测结束时也会调用它做预热；``run_lock`` 保证预热与用户点「打分」不会各拟合一遍。
    """
    key = _run_key(target_product, max_hops)
    with session.run_lock:
        run = session.cache.get(key)
        if run is not None:
            return run
        cfg = _cfg(session, target_product, max_hops)
        inputs = engine.load_bank_inputs(cfg, session.frames)
        model = engine.fit_model(inputs, cfg)
        ranked = engine.score_candidates(inputs, model, cfg)
        covered = engine.covered_candidates(inputs, cfg)
        diag = engine.diagnostics(inputs, cfg, model)
        run = {"target_product": target_product, "max_hops": int(max_hops),
               "cfg": cfg, "inputs": inputs, "model": model, "ranked": ranked,
               "covered": covered, "diag": diag,
               "cohort_masks": engine.cohort_masks(inputs)}
        session.cache[key] = run
        return run


def run_session(session, target_product, max_hops=2, limit=200, cohort="all", org=None):
    """打分并生成名单；同一目标产品 / 跳数复用已拟合的快照，切面只做过滤与重排。

    ``org`` 是组织下钻：给它一个公司号或行业名，名单只留该组织的人并重新排名
    （``cohort`` 仍然生效，两者取交集）。
    """
    run = _prepare_run(session, target_product, max_hops)

    view, top = _cohort_view(run, cohort, limit, org=org)
    explanations = engine.build_explanations(
        run["inputs"], run["cfg"], run["model"], top, limit=min(len(top), 50))
    by_id = {e["customer_id"]: e for e in explanations}
    rows = []
    for row in top:
        item = dict(row)
        exp = by_id.get(row["customer_id"])
        item["evidence"] = exp["evidence"] if exp else []
        rows.append(item)

    # 每个切面（可选：每个下钻组织）各写一份 CSV，导出跟随当前视图
    paths = session.cache.setdefault("ranking_paths", {})
    path_key = cohort if not org else f"{cohort}|{org}"
    export_rows, _ = _cohort_view(run, cohort, limit, org=org)
    flat = []
    for item in export_rows:
        rec = {k: v for k, v in item.items() if k != "evidence"}
        rec["cohorts"] = "|".join(item.get("cohorts", []))
        flat.append(rec)
    safe_org = "".join(ch for ch in str(org) if ch.isalnum() or ch in "-_") if org else ""
    fname = f"ranking_{cohort}" + (f"_{safe_org}" if safe_org else "") + ".csv"
    path = session.dir / fname
    pd.DataFrame(flat).to_csv(path, index=False, encoding="utf-8-sig")
    paths[path_key] = str(path)
    session.cache["ranking_path"] = str(path)
    covered_path = session.dir / "covered.csv"
    if not covered_path.exists():
        pd.DataFrame(run["covered"]).to_csv(covered_path, index=False, encoding="utf-8-sig")
    session.cache["covered_path"] = str(covered_path)

    model = run["model"]
    diag = run["diag"]
    record = _cohort_record(run, cohort, limit, org=org)
    # 切面标签上的候选数跟随组织下钻，避免"下钻后标签还是全局 16,349"
    cohorts = [_cohort_record(run, k, limit, org=org) for k, _, _ in engine.COHORT_OPTIONS]
    return {
        "summary": {
            "n_candidates": record["n_candidates"],
            "n_all_candidates": len(run["ranked"]),
            "n_holders": record["n_holders"],
            "n_covered": len(run["covered"]),
            "base_rate": record["base_rate"],
            "weights": model["weights"],
            "weights_raw": model.get("weights_raw", model["weights"]),
            "channel_status": model.get("channel_status", {}),
            "as_of": diag["as_of"],
            "target_product": target_product,
            "target_name": PRODUCT_NAMES.get(target_product, target_product),
            "hop_definition": "1 跳 = 跨过 1 张业务单据（监护人 / 联名账户 / 共同借款 / 保单 / 同住地址）",
            "max_hops": max_hops,
            "cohort": cohort,
            "cohort_label": record["label"],
            "cohort_description": record["description"],
            "org": org or "",
            "top_n": record["top_n"],
            "top_limit": int(limit),
            "came_in_via_relations": record["came_in_via_relations"],
            "came_out_via_relations": record["came_out_via_relations"],
            "kept_in_top": record["kept_in_top"],
        },
        "diagnostics": diag,
        "cohort": record,
        "cohorts": cohorts,
        "org": _org_record(run, org) if org else None,
        "orgs": _org_catalog(run),
        "calibration": _calibration_from_cache(session, target_product, max_hops, cohort),
        "covered": run["covered"][:limit],
        "n_covered_total": len(run["covered"]),
        "rows": rows,
    }


def evidence_session(session, customer_id, target_product=None, max_hops=2):
    """按需计算单个客户的路径 / 群体证据。

    ``run_session`` 只为名单前 50 名预生成解释；这里复用同一次打分的
    inputs / model，对任意一行即时补算，并区分"确实没有证据"与"未计算"。
    """
    run = None
    target = target_product
    hops = int(max_hops)
    if target:
        run = session.cache.get(_run_key(target, hops))
    if run is None:
        for key, value in list(session.cache.items()):
            if isinstance(key, tuple) and key and key[0] == RUN_CACHE_PREFIX:
                run, target, hops = value, key[1], int(key[2])
                break
    if run is None:
        target = target or _default_target(session)
        if not target:
            raise ValueError("没有可用产品")
        run_session(session, target, hops, limit=200)
        run = session.cache[_run_key(target, hops)]
        target, hops = run["target_product"], int(run["max_hops"])
    inputs, model, cfg = run["inputs"], run["model"], run["cfg"]
    base_rate = model["base_rate"]
    cid = str(customer_id)
    if cid not in inputs.index:
        return {"customer_id": cid, "found": False, "candidate": False,
                "evidence": [], "n_path": 0, "n_group": 0,
                "target_product": target, "max_hops": hops,
                "calibration": _calibration_from_cache(session, target, hops, "all")}
    i = inputs.index[cid]
    candidate = bool(engine.candidate_mask(inputs)[i])
    ranked_row = None
    for row in run["ranked"]:
        if row["customer_id"] == cid:
            ranked_row = row
            break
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
        "self_only_score": ranked_row.get("self_only_score"),
        "relations_only_score": ranked_row.get("relations_only_score"),
        "delta_rank": ranked_row.get("delta_rank"),
        "base_rate": base_rate,
        "target_product": target,
        "max_hops": hops,
        "n_path": sum(1 for e in evidence if e["evidence_type"] == "路径证据"),
        "n_group": sum(1 for e in evidence if e["evidence_type"] == "群体证据"),
        "evidence": evidence,
        "calibration": _calibration_from_cache(session, target, hops, "all"),
    }


def backtest_session(session, target_product, max_hops=2, null_controls=True):
    cfg = _cfg(session, target_product, max_hops)
    cache_key = ("backtest", target_product, max_hops, bool(null_controls))
    if cache_key in session.cache:
        return session.cache[cache_key]
    result = engine.evaluate(cfg, seed=42, null_controls=null_controls,
                             frames=session.frames)
    result["products"] = _available_products(session)
    result["max_hops"] = int(max_hops)
    session.cache[cache_key] = result
    # 顺手把打分用的拟合也跑掉：随后点「打分并生成名单」直接命中 _prepare_run 的缓存。
    # 预热失败不影响回测结果，只记录原因，首次打分仍会自己拟合。
    t0 = time.perf_counter()
    try:
        _prepare_run(session, target_product, max_hops)
        result["prewarm_seconds"] = round(time.perf_counter() - t0, 1)
        result["prewarm_ok"] = True
    except Exception as exc:  # noqa: BLE001
        result["prewarm_seconds"] = round(time.perf_counter() - t0, 1)
        result["prewarm_ok"] = False
        result["prewarm_error"] = str(exc)
    return result


# ---------------------------------------------------------------------------
# 长任务（打分 / 回测）：提交 -> 轮询。放在网关 30 秒超时之外，前端能看到进度
# ---------------------------------------------------------------------------
JOB_RETENTION = 8
REQUEST_RETENTION = 64
_BACKTEST_GUARD = threading.Lock()


def _customer_rows(session):
    df = session.frames.get("customers")
    return int(len(df)) if df is not None else 0


def _expected_seconds(session, kind):
    """按客户表规模给量级估计（30k：打分约 70 秒、回测约 8 分钟含预热）。"""
    rows = max(_customer_rows(session), 1)
    if kind == "run":
        return max(10, int(round(70 * rows / 30000)))
    return max(70, int(round(490 * rows / 30000)))


def _job_view(job):
    now = time.time()
    end = job["finished"] or now
    view = {"id": job["id"], "kind": job["kind"], "state": job["state"],
            "elapsed": round(max(0.0, end - job["started"]), 1),
            "expected_seconds": job["expected_seconds"],
            "message": job["message"]}
    if job["state"] == "done":
        view["result"] = job["result"]
    elif job["state"] == "error":
        view["error"] = job["error"]
    return view


def _job_start(session, kind, key, fn, expected_seconds, request_id=None):
    """同一会话、同一参数只跑一份：重复提交（含连点、两个标签页）复用同一个 job。

    ``request_id`` 是客户端为一次逻辑提交生成的幂等键，POST 重试时原样带回。
    同一 request_id 即使任务已经完成，也返回原 job，绝不会再执行一次。
    """
    with session.jobs_lock:
        if request_id:
            old_id = session.request_jobs.get(request_id)
            old = session.jobs.get(old_id) if old_id else None
            if old is not None:
                return _job_view(old)
        for job in session.jobs.values():
            if (job["kind"] == kind and job["key"] == key
                    and job["state"] in ("queued", "running")):
                return _job_view(job)
        job_id = uuid.uuid4().hex[:10]
        job = {"id": job_id, "kind": kind, "key": key, "state": "running",
               "started": time.time(), "finished": None, "error": None,
               "expected_seconds": int(expected_seconds), "message": "",
               "result": None}
        session.jobs[job_id] = job
        if request_id:
            session.request_jobs[request_id] = job_id
            while len(session.request_jobs) > REQUEST_RETENTION:
                session.request_jobs.pop(next(iter(session.request_jobs)), None)
        if len(session.jobs) > JOB_RETENTION:
            done = sorted((j for j in session.jobs.values()
                           if j["state"] in ("done", "error")),
                          key=lambda j: j["started"])
            for old in done[:len(session.jobs) - JOB_RETENTION]:
                session.jobs.pop(old["id"], None)
                for rid, jid in list(session.request_jobs.items()):
                    if jid == old["id"]:
                        session.request_jobs.pop(rid, None)
        view = _job_view(job)
    threading.Thread(target=_job_worker, args=(session, job_id, fn),
                     daemon=True).start()
    return view


def _job_worker(session, job_id, fn):
    job = session.jobs[job_id]
    acquired = False
    try:
        # 回测同时只跑一个：其余的排队，避免两个回测把整站拖慢
        if job["kind"] == "backtest":
            if not _BACKTEST_GUARD.acquire(blocking=False):
                with session.jobs_lock:
                    job["state"] = "queued"
                    job["message"] = "已有回测在跑，排队等待"
                _BACKTEST_GUARD.acquire()
                with session.jobs_lock:
                    job["state"] = "running"
                    job["message"] = ""
            acquired = True
        result = fn()
        with session.jobs_lock:
            job.update(state="done", result=result, finished=time.time(),
                       message="")
    except Exception as exc:  # noqa: BLE001
        with session.jobs_lock:
            job.update(state="error", error=str(exc), finished=time.time())
    finally:
        if acquired:
            _BACKTEST_GUARD.release()


def job_status(session, job_id):
    with session.jobs_lock:
        job = session.jobs.get(job_id)
        if job is None:
            raise ValueError("任务不存在或已过期，请重新点一次")
        return _job_view(job)


# ---------------------------------------------------------------------------
# 演示数据：每个页面一个 job（token），生成环节串行；首次生成后台跑，前端轮询
# ---------------------------------------------------------------------------
def demo_dir(n):
    env = os.environ.get("FKGB_DEMO_DIR")
    if env and int(n) == DEFAULT_DEMO_N:
        return Path(env)
    return REPO_ROOT / "experiments" / "potential_customer" / "data" / "demo" / DEMO_SETS[int(n)]


_DEMO_LOCK = threading.Lock()
_DEMO_GEN_LOCK = threading.Lock()
_DEMO_GEN = {"state": "idle", "n": None, "started": None, "finished": None,
             "error": None}
_DEMO_JOBS = {}
_DEMO_LAST_TOKEN = ""


def _set_demo_gen(**kw):
    with _DEMO_LOCK:
        _DEMO_GEN.update(kw)


def _set_demo_job(token, **kw):
    with _DEMO_LOCK:
        job = _DEMO_JOBS.get(token)
        if job is not None:
            job.update(kw)


def demo_progress(token=None):
    with _DEMO_LOCK:
        job = dict(_DEMO_JOBS.get(token or _DEMO_LAST_TOKEN) or {
            "token": "", "state": "idle", "n": None, "message": "",
            "error": None, "started": None, "finished": None,
            "session": None, "slots": None, "meta": {}, "demo_set": ""})
    if job["state"] in ("queued", "generating", "loading") and job["started"]:
        elapsed = time.time() - job["started"]
    else:
        elapsed = ((job["finished"] or job["started"]) - job["started"]
                   if job["started"] else 0.0)
    expected = DEMO_EXPECTED_SECONDS.get(job["n"], 60)
    if job["state"] == "generating":
        pct = min(0.95, elapsed / expected)
    elif job["state"] == "loading":
        pct = 0.97
    elif job["state"] == "ready":
        pct = 1.0
    else:
        pct = 0.0
    job["elapsed"] = round(max(elapsed, 0.0), 1)
    job["expected_seconds"] = expected
    job["progress"] = round(pct, 4)
    return job


def _demo_worker(n, folder, token):
    try:
        with _DEMO_LOCK:
            busy = _DEMO_GEN["state"] == "generating"
        if busy:
            _set_demo_job(token, message="另一次演示数据生成在跑，排队等待…")
        # 生成只有一份：后来者在这里排队，拿到的是同一批盘上文件
        with _DEMO_GEN_LOCK:
            missing = [s for s in SLOTS if not (folder / f"{s}.csv").exists()]
            if missing:
                folder.mkdir(parents=True, exist_ok=True)
                _set_demo_gen(state="generating", n=n, started=time.time())
                _set_demo_job(token, state="generating",
                              message=f"首次生成 {n:,} 人演示数据（约 "
                                      f"{DEMO_EXPECTED_SECONDS.get(n, 60)} 秒）…")
                synth.generate(seed=DEMO_SEED, n=int(n), out_dir=str(folder),
                               write_nulls=True)
            _set_demo_job(token, state="loading", message="四张表已就绪，正在载入会话…")
            sess = Session(demo=True)
            for slot in SLOTS:
                raw = (folder / f"{slot}.csv").read_bytes()
                sess.save(slot, f"{slot}.csv（演示）", raw)
            with _LOCK:
                _SESSIONS[sess.id] = sess
            _set_demo_gen(state="ready", finished=time.time())
            _set_demo_job(token, state="ready", finished=time.time(),
                          session=sess.id, slots=sess.summary()["slots"],
                          meta=_read_demo_meta(folder),
                          message=f"演示数据已载入：{n:,} 人")
    except Exception as exc:  # noqa: BLE001
        _set_demo_gen(state="error", finished=time.time(), error=str(exc))
        _set_demo_job(token, state="error", finished=time.time(), error=str(exc),
                      message="演示数据生成失败")


def start_demo(n):
    global _DEMO_LAST_TOKEN
    n = int(n)
    if n not in DEMO_SETS:
        raise ValueError(f"演示数据只有 {sorted(DEMO_SETS)} 两档")
    folder = demo_dir(n)
    token = uuid.uuid4().hex[:12]
    with _DEMO_LOCK:
        _DEMO_JOBS[token] = {
            "token": token, "state": "queued", "n": n,
            "message": "准备演示数据…", "error": None,
            "started": time.time(), "finished": None, "session": None,
            "slots": None, "meta": {}, "demo_set": DEMO_SETS[n]}
        _DEMO_LAST_TOKEN = token
        finished = sorted((j for j in _DEMO_JOBS.values()
                           if j["state"] in ("ready", "error")),
                          key=lambda j: j["started"])
        while len(_DEMO_JOBS) > 12 and finished:
            _DEMO_JOBS.pop(finished.pop(0)["token"], None)
    threading.Thread(target=_demo_worker, args=(n, folder, token),
                     daemon=True).start()
    return demo_progress(token)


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
            if sess is not None:
                sess.last_seen = time.time()
        if sess is None:
            raise ValueError("会话不存在或已过期，请刷新页面")
        return sess

    def do_GET(self):  # noqa: N802
        from urllib.parse import parse_qs, urlparse
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            self._html()
            return
        if parsed.path == "/api/demo/progress":
            qs = parse_qs(parsed.query)
            self._json(demo_progress((qs.get("token") or [None])[0]))
            return
        if parsed.path == "/api/job":
            try:
                qs = parse_qs(parsed.query)
                sess = self._session((qs.get("session") or [None])[0])
                self._json(job_status(sess, (qs.get("id") or [""])[0]))
            except Exception as exc:  # noqa: BLE001
                self._json({"error": str(exc)}, 404)
            return
        if parsed.path == "/api/export":
            try:
                qs = parse_qs(parsed.query)
                sess = self._session((qs.get("session") or [None])[0])
                kind = (qs.get("kind") or ["ranking"])[0]
                cohort = (qs.get("cohort") or ["all"])[0]
                org = (qs.get("org") or [""])[0]
                if kind == "covered":
                    path = sess.cache.get("covered_path")
                    filename = "covered.csv"
                else:
                    paths = sess.cache.get("ranking_paths", {})
                    path_key = cohort if not org else f"{cohort}|{org}"
                    path = paths.get(path_key) or sess.cache.get("ranking_path")
                    safe_org = "".join(ch for ch in org if ch.isalnum() or ch in "-_")
                    filename = f"ranking_{cohort}" + (f"_{safe_org}" if safe_org else "") + ".csv"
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
                    if sess is not None:
                        sess.last_seen = time.time()
                if sess is None:
                    sess = Session()
                    with _LOCK:
                        _SESSIONS[sess.id] = sess
                    purge_sessions()
                self._json(sess.summary())
                return
            if path == "/api/demo":
                qs = parse_qs(parsed.query)
                n = (qs.get("n") or [str(DEFAULT_DEMO_N)])[0]
                self._json(start_demo(n))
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
            _apply_validation_mode(sess, payload)
            if path == "/api/inspect":
                self._json(inspect_session(sess, payload.get("target_product"),
                                           int(payload.get("max_hops") or 2)))
                return
            if path in ("/api/run", "/api/run/job"):
                target = payload.get("target_product") or _default_target(sess)
                if not target:
                    raise ValueError("没有可用产品")
                cohort = str(payload.get("cohort") or "all")
                if cohort not in engine.COHORT_KEYS:
                    raise ValueError(f"未知人群切面：{cohort}")
                org = str(payload.get("org") or "").strip() or None
                hops = int(payload.get("max_hops") or 2)
                limit = int(payload.get("limit") or 200)
                if path == "/api/run/job":
                    # 回测已预热过：这次打分只做过滤/解释/导出，几秒级
                    expected = (10 if _run_key(target, hops) in sess.cache
                                else _expected_seconds(sess, "run"))
                    request_id = str(payload.get("request_id") or "").strip()[:64] or None
                    view = _job_start(
                        sess, "run", ("run", target, hops, limit, cohort, org),
                        lambda: run_session(sess, target, hops, limit, cohort, org=org),
                        expected, request_id=request_id)
                    self._json(view)
                    return
                self._json(run_session(sess, target, hops, limit, cohort, org=org))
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
            if path in ("/api/backtest", "/api/backtest/job"):
                target = payload.get("target_product") or _default_target(sess)
                if not target:
                    raise ValueError("没有可用产品")
                hops = int(payload.get("max_hops") or 2)
                null_controls = bool(payload.get("null_controls", True))
                if path == "/api/backtest/job":
                    request_id = str(payload.get("request_id") or "").strip()[:64] or None
                    view = _job_start(
                        sess, "backtest",
                        ("backtest", target, hops, null_controls),
                        lambda: backtest_session(sess, target, hops, null_controls),
                        _expected_seconds(sess, "backtest"), request_id=request_id)
                    self._json(view)
                    return
                self._json(backtest_session(sess, target, hops, null_controls))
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
    threading.Thread(target=_session_janitor, daemon=True,
                     name="fkgb-session-janitor").start()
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
