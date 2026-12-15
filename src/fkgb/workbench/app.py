#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""潜在客户挖掘工作台（本地单页服务）

只依赖 Python 标准库 + engine.py 已经需要的 pandas / numpy / scikit-learn。
数据只在 127.0.0.1 的本进程与系统临时目录里处理，不访问任何外部网络。

启动
----
py workbench.py
# 浏览器打开终端打印的地址，例如 http://127.0.0.1:8765

接口
----
GET  /                     单页界面
POST /api/session          新建会话
POST /api/demo             按档位（weak/medium/strong）把 data/demo 的三张表载入会话
POST /api/demo_compare     用同一套回测分别跑三档样例，返回对比数字与结论
POST /api/upload           上传单个 CSV（原始 body，X-Slot / X-Filename 头）
POST /api/inspect          数据体检与字段识别
POST /api/run              调用 engine.py 打分并出名单
POST /api/backtest         按持有表日期做时间切分回测
GET  /api/graph            单个候选的解释图（复用 render_graph.py）
GET  /api/export           导出完整 ranking.csv
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import os
import re
import shutil
import tempfile
import threading
import time
import traceback
import urllib.parse
import uuid
import webbrowser
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd

PKG_DIR = Path(__file__).resolve().parent

# 静态资源（workbench.html）与 demo 数据（data/demo）不在包内，按以下顺序查找
_ASSET_CANDIDATES = (
    Path.cwd() / "experiments" / "potential_customer",
    Path.cwd(),
    PKG_DIR,
)


def _find_asset_root() -> Path:
    for cand in _ASSET_CANDIDATES:
        if (cand / "workbench.html").exists():
            return cand
    return PKG_DIR


ASSET_ROOT = _find_asset_root()

from ..graph import render as render_graph  # noqa: E402
from ..mining import customer as engine  # noqa: E402

DEMO_ROOT = Path(os.environ.get("FKGB_DEMO_ROOT") or (ASSET_ROOT / "data" / "demo"))
DEMO_TIERS = ("weak", "medium", "strong")
DEMO_TIER_LABELS = {"weak": "弱关系", "medium": "中关系", "strong": "强关系"}
DEMO_DEFAULT_TIER = "medium"
HOP_CHOICES = (0, 1, 2, 3)          # 默认快速扫描范围
HOP_CHOICES_DEEP = (0, 1, 2, 3, 4, 5)  # 深度扫描（显式开启）
HOP_LIMIT = 5
SCAN_PATH_SAMPLE = 30               # 扫描时抽样统计路径条数的候选数
HTML_PATH = ASSET_ROOT / "workbench.html"

MAX_UPLOAD_BYTES = 200 * 1024 * 1024
MAX_EXPLAIN = 5000
DEFAULT_PORT = 8765
SESSION_ROOT = Path(tempfile.gettempdir()) / "potential_customer_workbench"

SLOTS = ("customers", "relations", "holdings")
SLOT_LABELS = {"customers": "客户表", "relations": "关系表", "holdings": "持有表"}

REQUIRED_FIELDS = {
    "customers": [("customer_id", "客户主键")],
    "relations": [("src", "起点列"), ("dst", "终点列"), ("rel_type", "关系类型列")],
    "holdings": [("customer_id", "客户主键"), ("product", "产品列")],
}
OPTIONAL_FIELDS = {
    "customers": [],
    "relations": [("ts", "时间列（可选，回测时用于截断关系）")],
    "holdings": [("date", "日期列（可选，时间切分回测必需）")],
}

# 常见列名别名；匹配时会忽略大小写、空格、下划线和连字符
ALIASES = {
    "customer_id": [
        "customer_id", "customerid", "cust_id", "custid", "客户号", "客户编号",
        "客户id", "客户ID", "客户", "用户id", "用户号", "id",
    ],
    "src": [
        "src", "source", "from", "from_id", "源", "起点", "客户a", "客户1",
        "user_id", "userid", "node1", "node_1",
    ],
    "dst": [
        "dst", "dest", "target", "to", "to_id", "目标", "终点", "客户b", "客户2",
        "friend_id", "node2", "node_2",
    ],
    "rel_type": [
        "rel_type", "relation", "relationship", "type", "edge_type", "关系",
        "关系类型", "关联类型", "边的类型",
    ],
    "ts": [
        "ts", "time", "timestamp", "date", "日期", "时间", "快照", "月份", "期数",
    ],
    "product": [
        "product", "product_id", "prod", "product_code", "产品", "产品代码",
        "产品名称", "产品id",
    ],
    "date": [
        "date", "time", "ts", "购买日期", "持有日期", "交易日期", "日期", "时间",
    ],
}

SESSIONS: dict[str, "Session"] = {}
SESSIONS_LOCK = threading.Lock()
DEMO_COMPARE_CACHE: dict[str, dict] = {}
DEMO_COMPARE_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
def _norm_col(name: str) -> str:
    return re.sub(r"[\s_\-]+", "", str(name).strip().lower())


def _find_col(columns, aliases):
    norm = {}
    for c in columns:
        norm.setdefault(_norm_col(c), c)
    for a in aliases:
        if _norm_col(a) in norm:
            return norm[_norm_col(a)]
    return None


def _s(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value).strip()


def _fmt_int(value) -> str:
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return str(value)


def _fmt_pct(value, digits=2) -> str:
    if value is None:
        return "-"
    return f"{float(value) * 100:.{digits}f}%"


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def read_csv_auto(path: Path):
    """尽量兼容 UTF-8 / GBK / GB18030，并自动识别分隔符。"""
    raw = path.read_bytes()[:65536]
    encoding = None
    text = ""
    for enc in ("utf-8-sig", "utf-8", "gb18030", "gbk", "big5", "latin1"):
        try:
            text = raw.decode(enc)
            encoding = enc
            break
        except UnicodeDecodeError:
            continue
    if encoding is None:
        encoding = "utf-8"
        text = raw.decode(encoding, errors="replace")

    sep = ","
    try:
        sep = csv.Sniffer().sniff(text, delimiters=",;\t|").delimiter
    except csv.Error:
        pass

    last_err = None
    for kwargs in (
        {"sep": sep, "encoding": encoding, "dtype": str, "keep_default_na": False},
        {"sep": None, "engine": "python", "encoding": encoding, "dtype": str,
         "keep_default_na": False},
    ):
        try:
            df = pd.read_csv(path, **kwargs)
            return df, encoding, kwargs.get("sep", "")
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise ValueError(f"无法读取 CSV：{last_err}")


def numeric_series(series: pd.Series):
    """把数字或日期字符串转成可比较的数值；失败返回 None。"""
    s = series.astype(str).str.strip()
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().mean() >= 0.95:
        return num.astype(float), "number"
    dt = pd.to_datetime(s, errors="coerce")
    if dt.notna().mean() >= 0.95:
        # 用“天”作为单位，既可比较也方便展示
        return (dt.astype("int64") // (24 * 3600 * 10**9)).astype(float), "datetime"
    return None, None


def time_label(original_series: pd.Series, num_series: pd.Series, cutoff: float, kind: str):
    if kind == "datetime":
        try:
            return str((pd.Timestamp("1970-01-01") + pd.Timedelta(days=float(cutoff))).date())
        except Exception:  # noqa: BLE001
            return str(cutoff)
    # 数值日期：返回 <= cutoff 的最大原始值
    if num_series is None or len(num_series) == 0:
        return str(cutoff)
    mask = num_series <= cutoff
    if mask.any():
        idx = num_series[mask].idxmax()
        return str(original_series.loc[idx])
    return str(cutoff)


# ---------------------------------------------------------------------------
# 会话
# ---------------------------------------------------------------------------
class Session:
    def __init__(self):
        self.id = uuid.uuid4().hex
        self.dir = SESSION_ROOT / self.id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.files: dict[str, Path] = {}
        self.original_names: dict[str, str] = {}
        self.frames: dict[str, pd.DataFrame] = {}
        self.frame_keys: dict[str, tuple] = {}
        self.mapping: dict | None = None
        self.inspection: dict | None = None
        self.run_state: dict | None = None
        self.backtest_cache: dict | None = None
        self.graph_cache: dict[str, str] = {}
        self.normalized: dict[str, Path] | None = None
        self.normalized_key = None
        self.lock = threading.Lock()

    def reset_analysis(self):
        self.frames.clear()
        self.frame_keys.clear()
        self.mapping = None
        self.inspection = None
        self.run_state = None
        self.backtest_cache = None
        self.graph_cache.clear()
        self.normalized = None
        self.normalized_key = None

    def slot_path(self, slot: str) -> Path:
        return self.dir / f"{slot}.csv"

    def get_frame(self, slot: str):
        path = self.files.get(slot)
        if path is None:
            return None
        key = (path.stat().st_mtime_ns, path.stat().st_size)
        if self.frame_keys.get(slot) == key:
            return self.frames[slot]
        df, _enc, _sep = read_csv_auto(path)
        self.frames[slot] = df
        self.frame_keys[slot] = key
        return df


def _new_session() -> Session:
    sess = Session()
    with SESSIONS_LOCK:
        SESSIONS[sess.id] = sess
    return sess


def _get_session(session_id) -> Session:
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("缺少或非法的 session_id，请刷新页面重新开始")
    session_id = session_id.strip()
    with SESSIONS_LOCK:
        sess = SESSIONS.get(session_id)
    if sess is None:
        raise ValueError("会话不存在或已过期，请刷新页面重新开始")
    return sess


def _int_or(value, default: int) -> int:
    """把请求体里的数值字段转成 int；None / 空串 / 非法值一律退回 default。"""
    if value is None or value == "":
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _resolve_demo_tier(tier) -> str:
    tier = str(tier or DEMO_DEFAULT_TIER).strip().lower()
    if tier not in DEMO_TIERS:
        raise ValueError(f"未知样例档位「{tier}」；可选 {' / '.join(DEMO_TIERS)}")
    return tier


def _demo_meta(tier: str) -> dict:
    path = DEMO_ROOT / tier / "meta.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


# ---------------------------------------------------------------------------
# 字段识别与数据体检
# ---------------------------------------------------------------------------
def detect_mapping(frames: dict[str, pd.DataFrame], override=None) -> dict:
    mapping = {}
    for slot, df in frames.items():
        cols = list(df.columns)
        spec = {}
        for field, _label in REQUIRED_FIELDS[slot] + OPTIONAL_FIELDS[slot]:
            spec[field] = _find_col(cols, ALIASES[field])
        mapping[slot] = spec

    if override:
        for slot, fields in override.items():
            if slot not in mapping:
                continue
            for field, value in (fields or {}).items():
                if field not in mapping[slot]:
                    continue
                if value in (None, "", "__none__"):
                    mapping[slot][field] = None
                elif value in frames[slot].columns:
                    mapping[slot][field] = value
                else:
                    raise ValueError(f"{SLOT_LABELS.get(slot, slot)}里没有列 {value}")
    return mapping


def _mapping_key(mapping) -> str:
    return json.dumps(mapping, ensure_ascii=False, sort_keys=True)


def _usable_feature_count(cust: pd.DataFrame, id_col: str) -> tuple[int, int]:
    cols = [c for c in cust.columns if c != id_col]
    usable = 0
    for col in cols:
        s = cust[col].map(_s)
        nonempty = s[s != ""]
        if nonempty.empty:
            continue
        # 与 engine._build_feature_matrix 的判定保持一致：
        # 数值列直接用；非数值列只有低基数（≤12）才会 one-hot。
        if pd.to_numeric(nonempty, errors="coerce").notna().all():
            usable += 1
        elif s.nunique(dropna=False) <= 12:
            usable += 1
    return len(cols), usable


def inspect_session(sess: Session, target_product=None, mapping_override=None) -> dict:
    missing_files = [slot for slot in SLOTS if slot not in sess.files]
    checks = []
    missing_fields = []
    file_info = {}

    if missing_files:
        for slot in missing_files:
            checks.append({
                "level": "error",
                "title": f"缺少{SLOT_LABELS[slot]}",
                "detail": f"请先拖入或选择{SLOT_LABELS[slot]} CSV。",
            })
        return {
            "ok": True, "ready": False, "session_id": sess.id,
            "files": file_info, "mapping": {}, "missing_files": missing_files,
            "missing_fields": missing_fields, "checks": checks,
            "products": [], "stats": {}, "target_product": target_product,
            "backtest": {"feasible": False, "reason": "三张表齐全后才能判断。"},
        }

    try:
        frames = {slot: sess.get_frame(slot) for slot in SLOTS}
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False, "ready": False, "session_id": sess.id,
            "error": f"CSV 读取失败：{exc}", "checks": [
                {"level": "error", "title": "CSV 读取失败", "detail": str(exc)}
            ],
            "files": {}, "mapping": {}, "missing_fields": [], "products": [],
            "stats": {}, "target_product": target_product,
            "backtest": {"feasible": False, "reason": "CSV 读取失败。"},
        }

    for slot in SLOTS:
        df = frames[slot]
        path = sess.files[slot]
        file_info[slot] = {
            "name": sess.original_names.get(slot, path.name),
            "rows": int(len(df)),
            "columns": [str(c) for c in df.columns],
            "size": int(path.stat().st_size),
        }

    try:
        mapping = detect_mapping(frames, mapping_override)
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False, "ready": False, "session_id": sess.id,
            "error": str(exc), "files": file_info, "mapping": {},
            "missing_fields": [], "products": [],
            "checks": [{"level": "error", "title": "字段映射无效", "detail": str(exc)}],
            "stats": {}, "target_product": target_product,
            "backtest": {"feasible": False, "reason": "字段映射无效。"},
        }

    # 映射变化时，旧结果作废
    if sess.mapping is not None and _mapping_key(sess.mapping) != _mapping_key(mapping):
        sess.run_state = None
        sess.backtest_cache = None
        sess.graph_cache.clear()
        sess.normalized = None
        sess.normalized_key = None
    sess.mapping = mapping

    # 目标产品变化时，旧名单 / 旧图 / 旧回测都不能再用
    prev_target = (sess.inspection or {}).get("target_product")
    if str(prev_target or "") != str(target_product or ""):
        sess.run_state = None
        sess.backtest_cache = None
        sess.graph_cache.clear()

    for slot in SLOTS:
        for field, label in REQUIRED_FIELDS[slot]:
            if not mapping[slot].get(field):
                missing_fields.append({
                    "slot": slot, "slot_label": SLOT_LABELS[slot],
                    "field": field, "label": label,
                    "columns": file_info[slot]["columns"],
                })

    if missing_fields:
        for item in missing_fields:
            checks.append({
                "level": "error",
                "title": f"{item['slot_label']}缺少{item['label']}",
                "detail": f"没有自动识别出 {item['field']}。请在下方字段映射里手动选择。",
            })
        return {
            "ok": True, "ready": False, "session_id": sess.id,
            "files": file_info, "mapping": mapping, "missing_files": [],
            "missing_fields": missing_fields, "checks": checks,
            "products": [], "stats": {}, "target_product": target_product,
            "backtest": {"feasible": False, "reason": "字段映射未完成。"},
        }

    stats = {}
    products = []
    try:
        cust = frames["customers"]
        rel = frames["relations"]
        hold = frames["holdings"]
        cm = mapping["customers"]
        rm = mapping["relations"]
        hm = mapping["holdings"]

        cid = cm["customer_id"]
        cust_ids_raw = cust[cid].map(_s)
        blank_ids = int((cust_ids_raw == "").sum())
        cust_ids = set(x for x in cust_ids_raw if x)
        n_customers = len(cust_ids)
        dup_ids = int(cust_ids_raw[cust_ids_raw != ""].duplicated().sum())
        n_feature_cols, n_usable_features = _usable_feature_count(cust, cid)

        if n_customers == 0:
            checks.append({"level": "error", "title": "客户表没有有效主键",
                           "detail": "customer_id 全为空，无法建图。"})
        if dup_ids:
            checks.append({"level": "error", "title": "客户主键有重复",
                           "detail": f"客户表有 {dup_ids} 个重复 customer_id，engine.py 会拒绝运行。"})
        if blank_ids:
            checks.append({"level": "warn", "title": "客户表有空主键",
                           "detail": f"有 {blank_ids} 行 customer_id 为空，已忽略。"})
        if n_usable_features == 0:
            checks.append({"level": "error", "title": "客户表没有可用特征",
                           "detail": "除 id 外需要至少一个数值列或低基数文本列（≤12 个取值）。"})
        else:
            checks.append({"level": "ok", "title": "客户表可用",
                           "detail": f"{_fmt_int(n_customers)} 个客户，{n_usable_features} 个可用特征列。"})

        # 关系
        src = rel[rm["src"]].map(_s)
        dst = rel[rm["dst"]].map(_s)
        rtype = rel[rm["rel_type"]].map(_s)
        valid = (src != "") & (dst != "") & (rtype != "") & (src != dst)
        n_rel_rows = int(valid.sum())
        n_self_loops = int(((src != "") & (dst != "") & (src == dst)).sum())
        deg = Counter()
        for s, d in zip(src[valid], dst[valid]):
            deg[s] += 1
            deg[d] += 1
        n_nodes = len(set(src[valid]) | set(dst[valid]) | cust_ids)
        avg_degree = (sum(deg.get(x, 0) for x in cust_ids) / n_customers) if n_customers else 0.0
        isolated = sum(1 for x in cust_ids if deg.get(x, 0) == 0)
        rel_types = rtype[valid].value_counts()
        dangling = 0
        for s, d in zip(src[valid], dst[valid]):
            if s not in cust_ids and d not in cust_ids:
                dangling += 1

        if n_rel_rows == 0:
            checks.append({"level": "warn", "title": "关系表没有有效边",
                           "detail": "名单仍可生成，但等价于只用客户自身特征，解释图为空。"})
        else:
            checks.append({"level": "ok", "title": "关系表可用",
                           "detail": f"{_fmt_int(n_rel_rows)} 条边，{len(rel_types)} 种关系类型，"
                                     f"客户平均度 {avg_degree:.2f}。"})
        if n_self_loops:
            checks.append({"level": "warn", "title": "关系表含自环",
                           "detail": f"{_fmt_int(n_self_loops)} 条自环会被 engine.py 跳过。"})
        if dangling:
            checks.append({"level": "warn", "title": "关系表含非客户节点",
                           "detail": f"{_fmt_int(dangling)} 条边两端都不在客户表里；"
                                     "它们会作为外部实体参与路径，但不参与评分。"})
        if n_customers and isolated / n_customers > 0.8:
            checks.append({"level": "warn", "title": "孤立客户偏多",
                           "detail": f"{isolated / n_customers:.1%} 的客户没有任何关系，"
                                     "多跳解释覆盖会很差。"})
        if avg_degree > 50:
            checks.append({"level": "warn", "title": "平均度过高",
                           "detail": "解释路径可能爆炸；引擎会用 max_expand_degree 截断高度数中间节点。"})
        if n_customers > 100000 or n_rel_rows > 2000000:
            checks.append({"level": "warn", "title": "规模较大，交互运行可能很慢",
                           "detail": f"{_fmt_int(n_customers)} 个客户、{_fmt_int(n_rel_rows)} 条边；"
                                     "引擎的多跳特征和解释 DFS 都会随规模变慢，建议先抽样验证。"})

        # 持有
        hold_cid = hold[hm["customer_id"]].map(_s)
        hold_prod = hold[hm["product"]].map(_s)
        valid_hold = (hold_cid != "") & (hold_prod != "")
        prod_counts = hold.loc[valid_hold, hm["product"]].map(_s).value_counts()
        products = [
            {"name": str(name), "count": int(count), "rate": round(count / n_customers, 6) if n_customers else 0.0}
            for name, count in prod_counts.items()
        ]
        unmatched_holders = len(set(hold_cid[valid_hold]) - cust_ids)
        if unmatched_holders:
            checks.append({"level": "warn", "title": "持有表有未匹配客户",
                           "detail": f"{_fmt_int(unmatched_holders)} 个持有记录的 customer_id "
                                     "不在客户表里，已被忽略。"})
        if not products:
            checks.append({"level": "error", "title": "持有表没有有效记录",
                           "detail": "product 或 customer_id 列全为空。"})
        else:
            checks.append({"level": "ok", "title": "持有表可用",
                           "detail": f"{_fmt_int(len(hold))} 行，{len(products)} 个产品。"})

        stats.update({
            "n_customers": n_customers,
            "n_relations": n_rel_rows,
            "n_nodes": n_nodes,
            "avg_degree": round(avg_degree, 3),
            "isolated": isolated,
            "isolated_ratio": round(isolated / n_customers, 4) if n_customers else 0.0,
            "n_rel_types": int(len(rel_types)),
            "rel_types": [{"name": str(k), "count": int(v)} for k, v in rel_types.head(12).items()],
            "n_holdings": int(len(hold)),
            "n_products": int(len(products)),
            "n_feature_cols": n_feature_cols,
            "n_usable_features": n_usable_features,
        })

        # 目标产品
        target_ok = False
        if target_product:
            target_product = str(target_product)
            target_ids = set(hold_cid[valid_hold & (hold_prod == target_product)]) & cust_ids
            n_pos = len(target_ids)
            candidate_pool = n_customers - n_pos
            pos_rate = n_pos / n_customers if n_customers else 0.0
            stats.update({
                "target_product": target_product,
                "n_holders": n_pos,
                "positive_rate": round(pos_rate, 6),
                "candidate_pool": candidate_pool,
            })
            if n_pos == 0:
                checks.append({"level": "error", "title": "目标产品没有正例",
                               "detail": f"持有表里没有任何客户持有 {target_product}，无法训练。"})
            elif n_pos < 20:
                checks.append({"level": "error", "title": "目标产品正例过少",
                               "detail": f"只有 {n_pos} 个正例，模型结果不可信；至少需要 20 个。"})
            elif n_pos < 50:
                checks.append({"level": "warn", "title": "目标产品正例偏少",
                               "detail": f"只有 {n_pos} 个正例，分数波动会比较大。"})
            else:
                checks.append({"level": "ok", "title": "目标产品正例充足",
                               "detail": f"{n_pos} 个已持有客户，正例率 {pos_rate:.2%}。"})
            if candidate_pool < 100:
                checks.append({"level": "error", "title": "候选池过小",
                               "detail": f"只有 {candidate_pool} 个未持有客户，名单没有意义。"})
            target_ok = n_pos >= 20 and candidate_pool >= 100

        # 回测可行性（不阻塞主名单）
        backtest = _backtest_plan(frames, mapping, target_product, cust_ids, n_customers)
        if target_product:
            if backtest.get("feasible"):
                checks.append({
                    "level": "ok", "title": "可以做时间切分回测",
                    "detail": f"截止点 {backtest.get('cutoff_display')}：训练正例 "
                              f"{backtest.get('pre_holders')} 个，未来新增 "
                              f"{backtest.get('post_holders')} 个，候选 "
                              f"{backtest.get('eval_candidates')} 个。",
                })
            else:
                checks.append({
                    "level": "warn", "title": "暂不能做回测",
                    "detail": backtest.get("reason", "数据不足。"),
                })

        errors = [c for c in checks if c["level"] == "error"]
        ready = bool(target_product) and target_ok and not errors
        return {
            "ok": True,
            "ready": ready,
            "session_id": sess.id,
            "files": file_info,
            "mapping": mapping,
            "missing_files": [],
            "missing_fields": [],
            "checks": checks,
            "products": products,
            "stats": stats,
            "target_product": target_product,
            "backtest": backtest,
        }
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        return {
            "ok": False, "ready": False, "session_id": sess.id,
            "error": f"体检失败：{exc}", "files": file_info,
            "mapping": mapping, "missing_fields": [], "products": products,
            "checks": [{"level": "error", "title": "体检失败", "detail": str(exc)}],
            "stats": stats, "target_product": target_product,
            "backtest": {"feasible": False, "reason": "体检失败。"},
        }


def _backtest_plan(frames, mapping, target_product, cust_ids, n_customers) -> dict:
    if not target_product:
        return {"feasible": False, "reason": "先选择目标产品。"}
    hm = mapping["holdings"]
    date_col = hm.get("date")
    if not date_col:
        return {"feasible": False, "reason": "持有表没有可识别的日期列（date/日期/购买日期…），无法做时间切分。"}
    hold = frames["holdings"]
    cid = hm["customer_id"]
    prod = hm["product"]
    hold_cid = hold[cid].map(_s)
    hold_prod = hold[prod].map(_s)
    valid = (hold_cid != "") & (hold_prod != "") & (hold_prod == str(target_product))
    if not valid.any():
        return {"feasible": False, "reason": f"持有表里没有 {target_product} 的持有记录。"}

    original = hold.loc[valid, date_col].astype(str).str.strip()
    num, kind = numeric_series(original)
    if num is None:
        return {"feasible": False, "reason": "日期列无法解析成数字或日期。"}
    tmp = pd.DataFrame({"cid": hold_cid[valid], "date": num})
    tmp = tmp.dropna(subset=["date"])
    tmp = tmp[tmp["cid"].isin(cust_ids)]
    if tmp.empty:
        return {"feasible": False, "reason": "目标产品没有能匹配到客户表的持有记录。"}
    acq = tmp.groupby("cid")["date"].min()
    if acq.nunique() < 2:
        return {"feasible": False, "reason": "目标产品持有记录只有一个时间点，无法做时间切分。"}

    has_rel_ts = bool(mapping["relations"].get("ts"))
    best = None
    for q in (0.5, 0.4, 0.6, 0.3, 0.7):
        cutoff = float(acq.quantile(q))
        pre = set(acq[acq <= cutoff].index)
        post = set(acq[acq > cutoff].index)
        eval_candidates = n_customers - len(pre)
        base = len(post) / eval_candidates if eval_candidates else 0.0
        rec = {
            "feasible": len(pre) >= 20 and len(post) >= 10 and eval_candidates >= 100,
            "date_column": date_col,
            "cutoff": round(cutoff, 6),
            "cutoff_display": time_label(original, num, cutoff, kind),
            "cutoff_quantile": q,
            "pre_holders": len(pre),
            "post_holders": len(post),
            "eval_candidates": eval_candidates,
            "base_rate": round(base, 6),
            "has_relation_ts": has_rel_ts,
            "date_kind": kind,
        }
        if rec["feasible"]:
            rec["reason"] = ""
            return rec
        if best is None:
            best = rec
    if best is None:
        return {"feasible": False, "reason": "无法生成时间切分。"}
    best["reason"] = (
        f"按中位时间切分后，训练正例 {best['pre_holders']} 个、未来新增 "
        f"{best['post_holders']} 个、候选 {best['eval_candidates']} 个；"
        "至少需要训练正例 20、未来新增 10、候选 100。"
    )
    return best


# ---------------------------------------------------------------------------
# 规范化 CSV（把识别出的列名与日期统一成 engine.py 期望的格式）
# ---------------------------------------------------------------------------
def normalize_files(sess: Session) -> dict[str, Path]:
    if sess.mapping is None:
        raise ValueError("请先做数据体检，完成字段识别")
    key = _mapping_key(sess.mapping)
    if sess.normalized is not None and sess.normalized_key == key:
        return sess.normalized

    frames = {slot: sess.get_frame(slot) for slot in SLOTS}
    out_dir = sess.dir / "normalized"
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {}

    # 客户表
    cm = sess.mapping["customers"]
    cust = frames["customers"].copy()
    cid = cm["customer_id"]
    if cid != "customer_id":
        if "customer_id" in cust.columns:
            cust = cust.drop(columns=["customer_id"])
        cust = cust.rename(columns={cid: "customer_id"})
    cust["customer_id"] = cust["customer_id"].map(_s)
    cust = cust[cust["customer_id"] != ""]
    p = out_dir / "customers.csv"
    cust.to_csv(p, index=False, encoding="utf-8")
    result["customers"] = p

    # 关系表
    rm = sess.mapping["relations"]
    rel = frames["relations"].copy()
    rename = {rm["src"]: "src", rm["dst"]: "dst", rm["rel_type"]: "rel_type"}
    if rm.get("ts") and rm["ts"] not in (rm["src"], rm["dst"], rm["rel_type"]):
        rename[rm["ts"]] = "ts"
    for canonical, source in (("src", rm["src"]), ("dst", rm["dst"]),
                              ("rel_type", rm["rel_type"]), ("ts", rm.get("ts"))):
        if canonical in rel.columns and source != canonical:
            rel = rel.drop(columns=[canonical])
    rel = rel.rename(columns=rename)
    keep = ["src", "dst", "rel_type"]
    if "ts" in rel.columns:
        keep.append("ts")
    rel = rel[[c for c in keep if c in rel.columns]]
    for c in ("src", "dst", "rel_type"):
        rel[c] = rel[c].map(_s)
    rel = rel[(rel["src"] != "") & (rel["dst"] != "") & (rel["rel_type"] != "")]
    if "ts" in rel.columns:
        num, _kind = numeric_series(rel["ts"])
        if num is not None:
            rel["ts"] = num
        else:
            rel = rel.drop(columns=["ts"])
    p = out_dir / "relations.csv"
    rel.to_csv(p, index=False, encoding="utf-8")
    result["relations"] = p

    # 持有表
    hm = sess.mapping["holdings"]
    hold = frames["holdings"].copy()
    rename = {hm["customer_id"]: "customer_id", hm["product"]: "product"}
    if hm.get("date") and hm["date"] not in (hm["customer_id"], hm["product"]):
        rename[hm["date"]] = "date"
    for canonical, source in (("customer_id", hm["customer_id"]), ("product", hm["product"]),
                              ("date", hm.get("date"))):
        if canonical in hold.columns and source != canonical:
            hold = hold.drop(columns=[canonical])
    hold = hold.rename(columns=rename)
    keep = ["customer_id", "product"]
    if "date" in hold.columns:
        keep.append("date")
    hold = hold[[c for c in keep if c in hold.columns]]
    for c in ("customer_id", "product"):
        hold[c] = hold[c].map(_s)
    hold = hold[(hold["customer_id"] != "") & (hold["product"] != "")]
    if "date" in hold.columns:
        num, _kind = numeric_series(hold["date"])
        if num is not None:
            hold["date"] = num
        else:
            hold = hold.drop(columns=["date"])
    p = out_dir / "holdings.csv"
    hold.to_csv(p, index=False, encoding="utf-8")
    result["holdings"] = p

    sess.normalized = result
    sess.normalized_key = key
    return result


def _make_cfg(sess: Session, target_product: str, max_hops: int, out_dir: Path,
              holdings_path: Path | None = None, as_of: float | None = None):
    paths = normalize_files(sess)
    return engine.EngineConfig(
        customers=str(paths["customers"]),
        relations=str(paths["relations"]),
        holdings=str(holdings_path or paths["holdings"]),
        target_product=str(target_product),
        out_dir=str(out_dir),
        max_hops=int(max_hops),
        hop_decay=0.5,
        seed=42,
        as_of=as_of,
    )


# ---------------------------------------------------------------------------
# 运行引擎 / 回测
# ---------------------------------------------------------------------------
def run_engine(sess: Session, target_product: str, max_hops: int) -> dict:
    if sess.mapping is None:
        raise ValueError("请先做数据体检，完成字段识别")
    if not target_product:
        raise ValueError("请选择目标产品")
    target_product = str(target_product)
    if not sess.inspection or not sess.inspection.get("ready"):
        raise ValueError("数据体检未通过，请先补齐缺失字段或数据")
    if str(sess.inspection.get("target_product") or "") != target_product:
        raise ValueError("目标产品已变化，请先重新体检")
    max_hops = max(0, min(int(max_hops), HOP_LIMIT))
    out_dir = sess.dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    cfg = _make_cfg(sess, target_product, max_hops, out_dir)
    if max_hops >= 4:
        # 深跳链路太长，人不会信；只保留权重最高的一条路径做解释
        cfg.top_paths = 1
    inputs = engine.load_inputs(cfg)
    fit = engine.fit_and_score(inputs, cfg)
    ranked = engine.rank_candidates(fit["cand_ids"], fit["scores"])
    if not ranked:
        raise ValueError("没有可打分的候选客户（所有客户都持有目标产品？）")

    cfg.explain_top = len(ranked) if len(ranked) <= MAX_EXPLAIN else MAX_EXPLAIN
    explanations = engine.build_explanations(inputs, cfg, ranked)
    diag = engine.diagnostics(inputs, cfg)

    ranking_path = out_dir / "ranking.csv"
    export_rows = [
        {"rank": row["rank"], "customer_id": row["customer_id"],
         "score": row["score"], "hop_used": max_hops}
        for row in ranked
    ]
    pd.DataFrame(export_rows).to_csv(ranking_path, index=False, encoding="utf-8-sig")
    (out_dir / "diagnostics.json").write_text(
        json.dumps(_json_safe(diag), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    payload = engine._graph_payload(inputs, cfg, explanations)
    payload["meta"] = {
        "n_train": fit["n_train"], "n_pos": fit["n_pos"],
        "n_candidates": fit["n_cand"], "design_names": fit["design_names"],
    }
    (out_dir / "explanations.json").write_text(
        json.dumps(_json_safe(payload), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    rank_by_id = {row["customer_id"]: row for row in ranked}
    explanations_by_id = {rec["customer_id"]: rec for rec in explanations}
    top10 = ranked[:10]
    scores = [row["score"] for row in ranked]
    summary = {
        "target_product": target_product,
        "max_hops": max_hops,
        "hop_used": max_hops,
        "hop_label": _hop_label(max_hops),
        "n_candidates": len(ranked),
        "n_train": fit["n_train"],
        "n_pos": fit["n_pos"],
        "n_edges": diag.get("n_edges"),
        "avg_degree": diag.get("degree", {}).get("mean"),
        "base_holder_rate": diag.get("base_holder_rate"),
        "top10_min": min(r["score"] for r in top10),
        "top10_max": max(r["score"] for r in top10),
        "score_min": min(scores),
        "score_max": max(scores),
        "n_explained": len(explanations),
        "n_without_path": sum(1 for r in explanations if not r["paths"]),
        "top_paths": cfg.top_paths,
        "path_policy": ("k≥4：只保留最强的一条路径" if max_hops >= 4 else f"最多 {cfg.top_paths} 条路径"),
        "elapsed_sec": round(time.time() - t0, 2),
        "concordance": _pooled_concordance(diag),
    }

    rows_returned = []
    for row in ranked[:2000]:
        item = dict(row)
        rec = explanations_by_id.get(row["customer_id"])
        item["hop_used"] = max_hops
        item["path_count"] = len(rec["paths"]) if rec is not None else None
        item["path_hops"] = (rec["paths"][0]["hops"] if rec is not None and rec["paths"] else None)
        item["path_preview"] = (rec["paths"][0]["sentence"] if rec is not None and rec["paths"] else "")
        rows_returned.append(item)
    sess.run_state = {
        "inputs": inputs,
        "cfg": cfg,
        "ranked": ranked,
        "rank_by_id": rank_by_id,
        "explanations_by_id": explanations_by_id,
        "graph_payload": payload,
        "summary": summary,
        "ranking_path": ranking_path,
        "out_dir": out_dir,
    }
    sess.graph_cache.clear()

    return {
        "ok": True,
        "summary": summary,
        "rows": rows_returned,
        "rows_total": len(ranked),
        "rows_returned": len(rows_returned),
        "diagnostics": _json_safe(diag),
        "products": [p for p in _products_of(sess)],
    }


def _products_of(sess: Session):
    frames = sess.frames
    if "holdings" not in frames or sess.mapping is None:
        return []
    hold = frames["holdings"]
    hm = sess.mapping["holdings"]
    s = hold[hm["product"]].map(_s)
    vc = s[s != ""].value_counts()
    return [{"name": str(k), "count": int(v)} for k, v in vc.items()]


def _pooled_concordance(diag: dict) -> dict:
    per = diag.get("per_rel_type", {}) or {}
    both = sum(int(d.get("both_holder", 0)) for d in per.values())
    edges = sum(int(d.get("edges", 0)) for d in per.values())
    base = float(diag.get("base_holder_rate", 0) or 0)
    rate = both / edges if edges else 0.0
    lift = (rate / (base * base)) if base > 0 and edges else None
    return {
        "edges": edges,
        "both_holder_rate": round(rate, 4),
        "base_rate": base,
        "concordance_lift": round(lift, 3) if lift is not None else None,
    }


def _hop_label(k) -> str:
    return "0 跳（不看关系）" if int(k) == 0 else f"{int(k)} 跳"


def _features_for_hops(feats3, k):
    if int(k) <= 0:
        return None
    return {
        name: vec for name, vec in feats3.items()
        if int(name.rsplit("_h", 1)[1]) <= int(k)
    }


def _score_for_k(inputs, cfg3, feats3, k):
    k = int(k)
    cfg = dataclasses.replace(cfg3, max_hops=k)
    fit = engine.fit_and_score(inputs, cfg, feats=_features_for_hops(feats3, k))
    return dict(zip(fit["cand_ids"], fit["scores"])), fit, cfg


def _backtest_setup(sess: Session, target_product: str, feat_hops: int = 3):
    if sess.mapping is None:
        raise ValueError("请先做数据体检，完成字段识别")
    if not target_product:
        raise ValueError("请选择目标产品")
    target_product = str(target_product)
    if not sess.inspection or not sess.inspection.get("ready"):
        raise ValueError("数据体检未通过，请先补齐缺失字段或数据")
    if str(sess.inspection.get("target_product") or "") != target_product:
        raise ValueError("目标产品已变化，请先重新体检")
    try:
        feat_hops = max(0, min(int(feat_hops), HOP_LIMIT))
    except (TypeError, ValueError):
        feat_hops = 3

    frames = {slot: sess.get_frame(slot) for slot in SLOTS}
    cm = sess.mapping["customers"]
    cust_ids = set(frames["customers"][cm["customer_id"]].map(_s)) - {""}
    n_customers = len(cust_ids)
    plan = _backtest_plan(frames, sess.mapping, target_product, cust_ids, n_customers)
    if not plan.get("feasible"):
        return None, {"ok": False, "reason": plan.get("reason", "数据不足。"), "plan": plan}

    cutoff = float(plan["cutoff"])
    paths = normalize_files(sess)
    hold_norm = pd.read_csv(paths["holdings"], dtype=str, keep_default_na=False)
    if "date" not in hold_norm.columns:
        return None, {"ok": False, "reason": "规范化后缺少 date 列。", "plan": plan}
    date_num = pd.to_numeric(hold_norm["date"], errors="coerce")
    train = hold_norm[date_num <= cutoff].copy()
    bdir = sess.dir / "backtest"
    bdir.mkdir(parents=True, exist_ok=True)
    train_path = bdir / "holdings_train.csv"
    train.to_csv(train_path, index=False, encoding="utf-8")

    t_feat = time.time()
    cfg3 = _make_cfg(sess, target_product, max(3, feat_hops), bdir,
                     holdings_path=train_path, as_of=cutoff)
    inputs = engine.load_inputs(cfg3)
    feats3 = engine.compute_relation_features(inputs, cfg3)
    feature_sec = round(time.time() - t_feat, 2)

    hm = sess.mapping["holdings"]
    hold = frames["holdings"]
    hold_cid = hold[hm["customer_id"]].map(_s)
    hold_prod = hold[hm["product"]].map(_s)
    valid = (hold_cid != "") & (hold_prod != "") & (hold_prod == target_product)
    original = hold.loc[valid, hm["date"]].astype(str).str.strip()
    num, _kind = numeric_series(original)
    tmp = pd.DataFrame({"cid": hold_cid[valid], "date": num}).dropna()
    tmp = tmp[tmp["cid"].isin(cust_ids)]
    acq = tmp.groupby("cid")["date"].min()
    pre_ids = set(acq[acq <= cutoff].index)
    future_ids = set(acq[acq > cutoff].index)

    eval_ids = [cid for cid in inputs.ids if cid not in pre_ids]
    y = np.asarray([1 if cid in future_ids else 0 for cid in eval_ids], dtype=np.int64)
    if y.sum() == 0:
        return None, {"ok": False, "reason": "截止日后没有新增持有，无法计算 Lift。", "plan": plan}

    return {
        "target_product": target_product,
        "frames": frames,
        "plan": plan,
        "cutoff": cutoff,
        "train": train,
        "train_path": train_path,
        "cfg3": cfg3,
        "inputs": inputs,
        "feats3": feats3,
        "feat_hops": feat_hops,
        "feature_sec": feature_sec,
        "pre_ids": pre_ids,
        "future_ids": future_ids,
        "eval_ids": eval_ids,
        "y": y,
    }, None


def _split_payload(ctx) -> dict:
    plan = ctx["plan"]
    y = ctx["y"]
    return {
        "method": "按持有表日期列做时间切分：截止日前的目标产品持有作为训练正例，"
                  "截止日后的新增持有作为评估标签；评估客户是截止日前未持有、"
                  "且在截止日后仍未出现在训练持有里的客户。",
        "cutoff": ctx["cutoff"],
        "cutoff_display": plan.get("cutoff_display"),
        "cutoff_quantile": plan.get("cutoff_quantile"),
        "date_column": plan.get("date_column"),
        "pre_holders": len(ctx["pre_ids"]),
        "post_holders": len(ctx["future_ids"]),
        "eval_candidates": len(ctx["eval_ids"]),
        "base_rate": float(y.mean()),
        "relations_truncated": bool(plan.get("has_relation_ts")),
        "relations_note": "关系表按 ts ≤ 截止日截断。" if plan.get("has_relation_ts")
                          else "关系表没有 ts 列，未做时间截断；关系可能含截止日后的信息。",
        "holdings_train_rows": int(len(ctx["train"])),
    }


def _arm_metrics(ctx, score_map):
    scores = np.asarray([score_map.get(cid, -1.0) for cid in ctx["eval_ids"]], dtype=np.float64)
    return _lift_metrics(ctx["y"], scores)


def _baseline_score_maps(ctx):
    inputs = ctx["inputs"]
    deg = inputs.graph.degrees(inputs.n_cust)
    degree_scores = dict(zip(inputs.ids, [float(x) for x in deg]))
    rng = np.random.default_rng(42)
    random_scores = {cid: float(rng.random()) for cid in inputs.ids}
    return {"random": random_scores, "degree_only": degree_scores}


def _curve_item(k, metrics) -> dict:
    lifts = metrics["lifts"]
    return {
        "k": int(k),
        "label": _hop_label(k),
        "lift_1": lifts["1"]["lift"],
        "lift_5": lifts["5"]["lift"],
        "lift_10": lifts["10"]["lift"],
        "hits_1": lifts["1"]["hits"],
        "hits_5": lifts["5"]["hits"],
        "hits_10": lifts["10"]["hits"],
        "auroc": metrics.get("auroc"),
        "n": metrics["n"],
        "pos": metrics["pos"],
        "base_rate": metrics["base_rate"],
    }


def _scan_reason(curve, baselines) -> str:
    best = max(curve, key=lambda item: (
        item["lift_5"] if item["lift_5"] is not None else -math.inf,
        -item["k"],
    ))
    l0 = curve[0]["lift_5"] if curve and curve[0]["lift_5"] is not None else 0.0
    lb = best["lift_5"] if best["lift_5"] is not None else 0.0
    rand5 = (baselines.get("random", {}).get("lifts", {}).get("5", {}) or {}).get("lift")
    deg5 = (baselines.get("degree_only", {}).get("lifts", {}).get("5", {}) or {}).get("lift")
    if best["k"] == 0:
        reason = (f"Lift@5% 最高的是 0 跳（{l0:.2f}）：这份数据里，关系特征没有跑赢"
                  "“只看客户自身特征”。")
    else:
        reason = (f"Lift@5% 最高的是 k={best['k']}（{lb:.2f}），比 0 跳（{l0:.2f}）"
                  f"{lb - l0:+.2f}。")
        lower = [item for item in curve if item["k"] > 0
                 and item["lift_5"] is not None and item["lift_5"] < l0]
        if lower:
            reason += (" 其中 " + "、".join(f"k={item['k']}" for item in lower)
                       + " 的 Lift@5% 已经低于 0 跳，说明这份数据不是跳数越多越好。")
    extras = []
    if rand5 is not None:
        extras.append(f"随机 {rand5:.2f}")
    if deg5 is not None:
        extras.append(f"只用度数 {deg5:.2f}")
    if extras:
        reason += " 对照：" + "、".join(extras) + "。"
    return reason


def run_backtest(sess: Session, target_product: str, max_hops: int) -> dict:
    max_hops = max(0, min(int(max_hops), HOP_LIMIT))
    ctx, err = _backtest_setup(sess, target_product, feat_hops=max_hops)
    if err:
        return err
    t0 = time.time()
    model_scores, _fit, _cfg = _score_for_k(
        ctx["inputs"], ctx["cfg3"], ctx["feats3"], max_hops
    )
    self_scores, _fit0, _cfg0 = _score_for_k(
        ctx["inputs"], ctx["cfg3"], ctx["feats3"], 0
    )
    base_maps = _baseline_score_maps(ctx)
    arms = {
        "model": _arm_metrics(ctx, model_scores),
        "random": _arm_metrics(ctx, base_maps["random"]),
        "self_only": _arm_metrics(ctx, self_scores),
        "degree_only": _arm_metrics(ctx, base_maps["degree_only"]),
    }
    result = {
        "ok": True,
        "target_product": ctx["target_product"],
        "max_hops": max_hops,
        "hop_used": max_hops,
        "split": _split_payload(ctx),
        "arms": arms,
        "elapsed_sec": round(time.time() - t0, 2),
        "notes": [
            "回测只用三张表本身：不读取 truth.csv，也不使用任何外部标签。",
            "Lift@k = top-k 名单命中率 ÷ 评估集基线正例率；k = round(候选数 × k%)，至少 1 人。",
            "客户表特征若包含截止日后的信息，仍可能造成泄漏；请用真实数据时自行确认。",
        ],
    }
    sess.backtest_cache = result
    return result


def _path_sample(inputs, cfg3, fit, k, n=SCAN_PATH_SAMPLE) -> dict:
    """抽样前 n 名候选，量一下这个 k 下解释路径的条数与耗时。

    深跳的枚举成本主要在这里；用固定的小样本，保证扫描本身不会被解释拖垮。
    """
    cfg_k = dataclasses.replace(
        cfg3, max_hops=int(k),
        top_paths=1 if int(k) >= 4 else cfg3.top_paths,
        explain_top=0,
    )
    ranked = engine.rank_candidates(fit["cand_ids"], fit["scores"])[:n]
    t0 = time.time()
    recs = engine.build_explanations(inputs, cfg_k, ranked)
    sec = time.time() - t0
    total = sum(len(r["paths"]) for r in recs)
    with_path = sum(1 for r in recs if r["paths"])
    hops = [r["paths"][0]["hops"] for r in recs if r["paths"]]
    return {
        "path_sec": round(sec, 3),
        "path_sample_n": len(recs),
        "paths_total": total,
        "paths_mean": round(total / len(recs), 2) if recs else 0.0,
        "candidates_with_path": with_path,
        "top_path_hops_mean": round(float(np.mean(hops)), 2) if hops else None,
    }


def run_hop_scan(sess: Session, target_product: str, hops=None, scan_max: int = 3) -> dict:
    """在时间切分回测上扫描 k；默认 0..3，显式 scan_max=5 时扫到 5 跳。"""
    try:
        scan_max = int(scan_max)
    except (TypeError, ValueError):
        scan_max = 3
    scan_max = HOP_LIMIT if scan_max >= HOP_LIMIT else 3

    ctx, err = _backtest_setup(sess, target_product, feat_hops=scan_max)
    if err:
        return err

    requested = list(range(scan_max + 1))
    if hops:
        try:
            requested = sorted({
                int(h) for h in hops if 0 <= int(h) <= scan_max
            } | {0})
        except (TypeError, ValueError):
            requested = list(range(scan_max + 1))

    t0 = time.time()
    curve = []
    metrics_by_k = {}
    for k in requested:
        t_k = time.time()
        score_map, fit, _cfg = _score_for_k(
            ctx["inputs"], ctx["cfg3"], ctx["feats3"], k
        )
        metrics = _arm_metrics(ctx, score_map)
        metrics_by_k[k] = metrics
        item = _curve_item(k, metrics)
        item["sec"] = round(time.time() - t_k, 2)
        item.update(_path_sample(ctx["inputs"], ctx["cfg3"], fit, k))
        curve.append(item)

    base_maps = _baseline_score_maps(ctx)
    baselines = {
        "random": _arm_metrics(ctx, base_maps["random"]),
        "self_only": metrics_by_k.get(0, _arm_metrics(ctx, _score_for_k(
            ctx["inputs"], ctx["cfg3"], ctx["feats3"], 0
        )[0])),
        "degree_only": _arm_metrics(ctx, base_maps["degree_only"]),
    }
    best = max(curve, key=lambda item: (
        item["lift_5"] if item["lift_5"] is not None else -math.inf,
        -item["k"],
    ))
    result = {
        "ok": True,
        "target_product": ctx["target_product"],
        "scan_max": scan_max,
        "hops": [item["k"] for item in curve],
        "split": _split_payload(ctx),
        "curve": curve,
        "baselines": baselines,
        "best_k": best["k"],
        "best_lift_5": best["lift_5"],
        "reason": _scan_reason(curve, baselines),
        "feature_sec": ctx.get("feature_sec"),
        "path_sample_n": SCAN_PATH_SAMPLE,
        "elapsed_sec": round(time.time() - t0, 2),
        "notes": [
            "k 由同一份时间切分回测的 Lift@5% 选出；这是在同一评估集上选参数，"
            "真实上线建议用嵌套时间切分复核。",
            "0 跳就是只用客户自身特征；k>0 表示最多使用几跳关系特征。",
            "Lift@k = top-k 名单命中率 ÷ 评估集基线正例率；k = round(候选数 × k%)，至少 1 人。",
            f"每档 sec 是训练+打分耗时；feature_sec 是关系特征一次性算到最大跳的耗时。"
            f"路径条数按前 {SCAN_PATH_SAMPLE} 名候选抽样，不代表全量名单的解释规模。",
            "k≥4 时只保留权重最高的一条路径做解释（链路太长时多条路径人不会信）。",
        ],
    }
    sess.backtest_cache = result
    return result


def _lift_metrics(y: np.ndarray, scores: np.ndarray) -> dict:
    n = int(y.size)
    pos = int(y.sum())
    base = float(y.mean()) if n else 0.0
    order = np.argsort(-scores, kind="stable")
    out = {"n": n, "pos": pos, "base_rate": base, "lifts": {}}
    for pct in (1, 5, 10):
        take = max(1, int(round(n * pct / 100.0)))
        hits = int(y[order[:take]].sum())
        prec = hits / take if take else 0.0
        out["lifts"][str(pct)] = {
            "k": take,
            "hits": hits,
            "precision": prec,
            "lift": (prec / base) if base > 0 else None,
        }
    try:
        from sklearn.metrics import roc_auc_score
        out["auroc"] = float(roc_auc_score(y, scores)) if 0 < pos < n else None
    except Exception:  # noqa: BLE001
        out["auroc"] = None
    return out


# ---------------------------------------------------------------------------
# 三档样例对比扫描
# ---------------------------------------------------------------------------
def _demo_conclusion(tiers) -> str:
    ok = [t for t in tiers if t.get("ok")]
    if not ok:
        return "三档都没有跑出可用回测，请看各档的失败原因；页面没有可用数字时不会给出收益结论。"
    order = {name: i for i, name in enumerate(DEMO_TIERS)}
    ok_sorted = sorted(ok, key=lambda t: order.get(t.get("tier"), 99))

    parts = ["三档使用同一批客户、同一随机种子，只有关系结构与由此决定的采纳时间不同。"]
    best_map = {}
    for t in ok_sorted:
        best_k = t.get("best_k")
        best_lift = t.get("best_lift_5")
        if best_k is None or best_lift is None:
            continue
        best_map[t.get("tier")] = best_k
        lifts = {item["k"]: item["lift_5"] for item in (t.get("curve") or [])}
        curve_txt = " / ".join(
            f"k={k} {v:.2f}" if v is not None else f"k={k} -"
            for k, v in sorted(lifts.items())
        )
        parts.append(
            f"{t.get('label')}：最优 k={best_k}，Lift@5% {best_lift:.2f}"
            f"（{curve_txt}）。{t.get('reason', '')}"
        )

    if best_map:
        parts.append(
            "结论：跳数不是立场，按每档自己的 Lift@5% 选。"
            f"弱关系最优 k={best_map.get('weak', '-')}、"
            f"中关系 k={best_map.get('medium', '-')}、"
            f"强关系 k={best_map.get('strong', '-')}。"
            "“要不要看关系”和“看几跳”是两件事；0 跳（只看自身特征）必须始终保留在对比里。"
        )
        weak = next((t for t in ok_sorted if t.get("tier") == "weak"), None)
        if weak:
            l0 = next((item["lift_5"] for item in (weak.get("curve") or []) if item["k"] == 0), None)
            dropped = [item["k"] for item in (weak.get("curve") or [])
                       if item["k"] > 0 and item["lift_5"] is not None
                       and l0 is not None and item["lift_5"] < l0]
            if dropped:
                parts.append(
                    "弱关系档里 " + "、".join(f"k={k}" for k in dropped)
                    + " 的 Lift@5% 低于 0 跳，说明关系弱时多跳可能只是噪声，不能默认跳数越多越好。"
                )

    # 深跳增量：k=4/5 相对 k=3 的 Lift@5% 变化，用来看有没有饱和
    deltas = []
    for t in ok_sorted:
        lifts = {item["k"]: item["lift_5"] for item in (t.get("curve") or [])}
        base3 = lifts.get(3)
        if base3 is None:
            continue
        seg = [f"k={k} {lifts[k] - base3:+.2f}" for k in (4, 5) if lifts.get(k) is not None]
        if seg:
            deltas.append(f"{t.get('label')}相对 k=3：" + "、".join(seg))
    if deltas:
        parts.append("深跳增量（Lift@5%）：" + "；".join(deltas) + "。")

    parts.append("这些数字只来自合成样例，不能当成真实业务的收益预期。")
    return "".join(parts)


def run_demo_compare(target_product="TARGET", scan_max: int = HOP_LIMIT) -> dict:
    """三档样例各自扫描 k=0..scan_max；每档用独立临时会话，跑完即清理。"""
    target_product = str(target_product)
    try:
        scan_max = int(scan_max)
    except (TypeError, ValueError):
        scan_max = HOP_LIMIT
    scan_max = HOP_LIMIT if scan_max >= HOP_LIMIT else 3
    cache_key = f"{target_product}|{scan_max}"
    with DEMO_COMPARE_LOCK:
        cached = DEMO_COMPARE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    tiers = []
    for tier in DEMO_TIERS:
        demo_dir = DEMO_ROOT / tier
        meta = _demo_meta(tier)
        rec = {
            "tier": tier,
            "label": DEMO_TIER_LABELS[tier],
            "rho": meta.get("rho"),
            "seed": meta.get("seed"),
            "tier_meta": {
                "n": meta.get("n"),
                "target_rate": meta.get("target_rate"),
                "holdings_mode": meta.get("holdings_mode"),
                "same_group_rate": (meta.get("graph") or {}).get("same_group_rate"),
            },
        }
        if not demo_dir.exists():
            rec.update({"ok": False, "reason": f"样例目录不存在：{demo_dir}"})
            tiers.append(rec)
            continue

        sess = _new_session()
        try:
            for slot in SLOTS:
                dst = sess.slot_path(slot)
                shutil.copyfile(demo_dir / f"{slot}.csv", dst)
                sess.files[slot] = dst
                sess.original_names[slot] = f"data/demo/{tier}/{slot}.csv"
            insp = inspect_session(sess, target_product=target_product)
            sess.inspection = insp
            if not insp.get("ready"):
                errors = [c["detail"] for c in insp.get("checks", []) if c.get("level") == "error"]
                rec.update({"ok": False, "reason": errors[0] if errors else "数据体检未通过"})
            else:
                res = run_hop_scan(sess, target_product, HOP_CHOICES_DEEP,
                                   scan_max=scan_max)
                rec.update(res)
                rec["ok"] = bool(res.get("ok"))
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            rec.update({"ok": False, "reason": f"{type(exc).__name__}: {exc}"})
        finally:
            with SESSIONS_LOCK:
                SESSIONS.pop(sess.id, None)
            shutil.rmtree(sess.dir, ignore_errors=True)
        tiers.append(rec)

    result = {
        "ok": True,
        "target_product": target_product,
        "scan_max": scan_max,
        "tiers": tiers,
        "conclusion": _demo_conclusion(tiers),
    }
    with DEMO_COMPARE_LOCK:
        DEMO_COMPARE_CACHE[cache_key] = result
    return result


# ---------------------------------------------------------------------------
# 图
# ---------------------------------------------------------------------------
NO_PATH_HTML = """<!DOCTYPE html><html lang="zh-CN"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>没有可用解释路径</title>
<style>
:root{--bg:#f5f7fb;--card:#fff;--ink:#1f2937;--muted:#64748b;--line:#e2e8f0}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font-family:"Microsoft YaHei","PingFang SC","Noto Sans SC",sans-serif;line-height:1.7}
.wrap{max-width:760px;margin:0 auto;padding:40px 20px}
.card{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:28px 30px;
box-shadow:0 8px 24px rgba(15,23,42,.05)}
h1{margin:0 0 8px;font-size:22px}p{color:var(--muted);margin:8px 0}
b{color:#b45309}.tag{display:inline-block;padding:4px 12px;border-radius:999px;
background:#fffbeb;border:1px solid #fde68a;color:#92400e;font-size:13px;font-weight:700;margin-top:14px}
</style></head><body><div class="wrap"><div class="card">
<h1>候选 __CANDIDATE__ 没有可用解释路径</h1>
<p>在 <b>__MAX_HOPS__</b> 跳以内没有找到持有「<b>__TARGET__</b>」的关联人。</p>
<p>名单分数仍然有效（来自自身特征与关系聚合特征），但这条候选无法画出可读路径。</p>
<p>可以尝试把最大跳数调大、检查关系表是否覆盖该客户，或确认目标产品渗透率是否过低。</p>
<div class="tag">不是错误 · 只是解释为空</div>
</div></div></body></html>"""


NO_PATH_ZERO_HTML = """<!DOCTYPE html><html lang="zh-CN"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>0 跳没有路径图</title>
<style>
:root{--bg:#f5f7fb;--card:#fff;--ink:#1f2937;--muted:#64748b;--line:#e2e8f0}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font-family:"Microsoft YaHei","PingFang SC","Noto Sans SC",sans-serif;line-height:1.7}
.wrap{max-width:760px;margin:0 auto;padding:40px 20px}
.card{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:28px 30px;
box-shadow:0 8px 24px rgba(15,23,42,.05)}
h1{margin:0 0 8px;font-size:22px}p{color:var(--muted);margin:8px 0}
b{color:#b45309}.tag{display:inline-block;padding:4px 12px;border-radius:999px;
background:#eff6ff;border:1px solid #bfdbfe;color:#1d4ed8;font-size:13px;font-weight:700;margin-top:14px}
</style></head><body><div class="wrap"><div class="card">
<h1>候选 __CANDIDATE__：当前是 0 跳</h1>
<p>这一档<b>完全不使用关系</b>，只按客户自身特征打分，所以没有路径图可画。</p>
<p>名单分数仍然有效；如果你希望看到“谁影响了他”，请把跳数切到 1/2/3 跳后重新出名单。</p>
<div class="tag">k=0 · 不看关系</div>
</div></div></body></html>"""


def graph_for(sess: Session, candidate: str) -> str:
    if sess.run_state is None:
        raise ValueError("还没有生成名单，请先点「开始挖掘」")
    row = sess.run_state["rank_by_id"].get(candidate)
    if row is None:
        raise ValueError(f"候选 {candidate} 不在当前名单里")
    if candidate in sess.graph_cache:
        return sess.graph_cache[candidate]

    inputs = sess.run_state["inputs"]
    cfg = sess.run_state["cfg"]
    rec = sess.run_state["explanations_by_id"].get(candidate)
    if rec is None:
        rec = engine.build_explanations(inputs, cfg, [row])[0]

    if not rec["paths"]:
        if int(cfg.max_hops) == 0:
            page = (NO_PATH_ZERO_HTML
                    .replace("__CANDIDATE__", candidate))
        else:
            page = (NO_PATH_HTML
                    .replace("__CANDIDATE__", candidate)
                    .replace("__MAX_HOPS__", str(cfg.max_hops))
                    .replace("__TARGET__", str(cfg.target_product)))
        sess.graph_cache[candidate] = page
        return page

    payload = engine._graph_payload(inputs, cfg, [rec])
    payload["meta"] = {"n_candidates": len(sess.run_state["ranked"])}
    gdir = sess.dir / "graphs"
    gdir.mkdir(parents=True, exist_ok=True)
    out = gdir / f"{candidate}.html"
    render_graph.render(rec, payload, str(out))
    page = out.read_text(encoding="utf-8")
    sess.graph_cache[candidate] = page
    return page


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    server_version = "PotentialCustomerWorkbench/1.0"

    def log_message(self, fmt, *args):  # noqa: A003
        # 保持终端干净，只保留错误
        if str(args[1] if len(args) > 1 else "").startswith(("4", "5")):
            print(f"[http] {self.address_string()} {fmt % args}")

    def _send(self, body: bytes, status=200, content_type="application/json; charset=utf-8",
              extra_headers=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, obj, status=200):
        self._send(json.dumps(_json_safe(obj), ensure_ascii=False).encode("utf-8"), status)

    def _error(self, message, status=400):
        self._json({"ok": False, "error": str(message)}, status)

    def _read_json(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0:
            return {}
        raw = self.rfile.read(n)
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"请求体不是合法 JSON：{exc}") from exc

    def do_GET(self):  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        query = urllib.parse.parse_qs(parsed.query)
        try:
            if path in ("/", "/index.html", "/workbench.html"):
                if not HTML_PATH.exists():
                    self._error("缺少 workbench.html", 500)
                    return
                self._send(HTML_PATH.read_bytes(), content_type="text/html; charset=utf-8")
                return
            if path == "/api/ping":
                self._json({"ok": True, "time": time.time(), "demo": DEMO_ROOT.exists(),
                            "demo_tiers": [t for t in DEMO_TIERS if (DEMO_ROOT / t).exists()],
                            "demo_default_tier": DEMO_DEFAULT_TIER})
                return
            if path == "/api/graph":
                sess = _get_session((query.get("session_id") or [None])[0])
                candidate = (query.get("candidate") or [None])[0]
                if not candidate:
                    raise ValueError("缺少 candidate")
                with sess.lock:
                    page = graph_for(sess, candidate)
                self._send(page.encode("utf-8"), content_type="text/html; charset=utf-8")
                return
            if path == "/api/export":
                sess = _get_session((query.get("session_id") or [None])[0])
                if sess.run_state is None:
                    self._error("还没有生成名单", 404)
                    return
                p = sess.run_state["ranking_path"]
                data = p.read_bytes()
                target = sess.run_state["summary"]["target_product"]
                fname = f"potential_customers_{target}.csv"
                self._send(data, content_type="text/csv; charset=utf-8",
                           extra_headers={"Content-Disposition": f'attachment; filename="{fname}"'})
                return
            self._error("Not Found", 404)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self._error(exc, 400)

    def do_POST(self):  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        try:
            if path == "/api/session":
                sess = _new_session()
                self._json({"ok": True, "session_id": sess.id})
                return
            if path == "/api/upload":
                self._handle_upload()
                return
            if path == "/api/demo":
                self._handle_demo()
                return
            if path == "/api/inspect":
                body = self._read_json()
                sess = _get_session(body.get("session_id"))
                with sess.lock:
                    result = inspect_session(
                        sess,
                        target_product=body.get("target_product"),
                        mapping_override=body.get("mapping"),
                    )
                    sess.inspection = result
                self._json(result)
                return
            if path == "/api/run":
                body = self._read_json()
                sess = _get_session(body.get("session_id"))
                with sess.lock:
                    result = run_engine(
                        sess, body.get("target_product"), _int_or(body.get("max_hops"), 3)
                    )
                self._json(result)
                return
            if path == "/api/backtest":
                body = self._read_json()
                sess = _get_session(body.get("session_id"))
                with sess.lock:
                    result = run_backtest(
                        sess, body.get("target_product"), _int_or(body.get("max_hops"), 3)
                    )
                self._json(result)
                return
            if path == "/api/hop_scan":
                body = self._read_json()
                sess = _get_session(body.get("session_id"))
                with sess.lock:
                    result = run_hop_scan(
                        sess, body.get("target_product"), body.get("hops"),
                        scan_max=_int_or(body.get("scan_max"), 3),
                    )
                self._json(result)
                return
            if path == "/api/demo_compare":
                body = self._read_json()
                result = run_demo_compare(
                    target_product=body.get("target_product") or "TARGET",
                    scan_max=_int_or(body.get("scan_max"), HOP_LIMIT),
                )
                self._json(result)
                return
            self._error("Not Found", 404)
        except ValueError as exc:
            self._error(exc, 400)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self._error(f"{type(exc).__name__}: {exc}", 500)

    def _handle_upload(self):
        slot = self.headers.get("X-Slot")
        if slot not in SLOTS:
            raise ValueError("X-Slot 必须是 customers / relations / holdings")
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0:
            raise ValueError("空文件")
        if n > MAX_UPLOAD_BYTES:
            raise ValueError(f"文件超过 {MAX_UPLOAD_BYTES // (1024 * 1024)} MB 限制")
        sid = self.headers.get("X-Session")
        sess = _get_session(sid)
        name = urllib.parse.unquote(self.headers.get("X-Filename", "") or "")
        data = self.rfile.read(n)
        with sess.lock:
            path = sess.slot_path(slot)
            path.write_bytes(data)
            sess.files[slot] = path
            sess.original_names[slot] = name or f"{slot}.csv"
            sess.reset_analysis()
        self._json({"ok": True, "slot": slot, "name": name, "size": n})

    def _handle_demo(self):
        body = self._read_json()
        sess = _get_session(body.get("session_id"))
        tier = _resolve_demo_tier(body.get("tier"))
        demo_dir = DEMO_ROOT / tier
        if not demo_dir.exists():
            available = [t for t in DEMO_TIERS if (DEMO_ROOT / t).exists()]
            raise ValueError(
                f"样例档位「{tier}」目录不存在：{demo_dir}；"
                f"现有档位：{' / '.join(available) or '无'}。"
                "请先运行 py synthetic.py --out-dir data/demo --demo-tiers。"
            )
        with sess.lock:
            for slot in SLOTS:
                src = demo_dir / f"{slot}.csv"
                if not src.exists():
                    raise ValueError(f"样例缺少 {src.name}")
                dst = sess.slot_path(slot)
                shutil.copyfile(src, dst)
                sess.files[slot] = dst
                sess.original_names[slot] = f"data/demo/{tier}/{src.name}"
            sess.reset_analysis()
        meta = _demo_meta(tier)
        self._json({
            "ok": True, "session_id": sess.id, "tier": tier,
            "tier_label": DEMO_TIER_LABELS[tier], "source": str(demo_dir),
            "meta": meta,
        })


# ---------------------------------------------------------------------------
# 启动
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="潜在客户挖掘工作台（本地单页服务）")
    ap.add_argument("--host", default="127.0.0.1", help="只建议绑定本机地址")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--open", action="store_true", help="启动后自动打开浏览器")
    args = ap.parse_args()
    serve(host=args.host, port=args.port, open_browser=args.open)


def serve(host="127.0.0.1", port=DEFAULT_PORT, open_browser=False):
    SESSION_ROOT.mkdir(parents=True, exist_ok=True)
    # 清理一天前的旧会话，避免临时目录堆积
    now = time.time()
    for d in SESSION_ROOT.iterdir():
        try:
            if d.is_dir() and now - d.stat().st_mtime > 24 * 3600:
                shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass

    httpd = ThreadingHTTPServer((host, port), Handler)
    url = f"http://{host}:{port}"
    print("=" * 68)
    print("潜在客户挖掘工作台")
    print(f"本地地址: {url}")
    print(f"样例数据: {DEMO_ROOT}（{' / '.join(DEMO_TIERS)} 三档）")
    print("数据只在本机处理；按 Ctrl+C 停止。")
    print("=" * 68)
    if open_browser:
        threading.Thread(target=lambda: webbrowser.open(url), daemon=True).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
