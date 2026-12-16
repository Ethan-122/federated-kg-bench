"""银行四表的双通道潜在客户挖掘。

输入
----
1. 客户表 ``customers``：customer_id / birth_year / gender / city / occupation /
   income_band / aum_band / open_date。
2. 关系表 ``relations``：src / dst / rel_type / basis / ts。关系类型只允许
   ``guardian`` / ``joint_account`` / ``co_borrower`` / ``policyholder_insured`` /
   ``shared_address``；角色（母亲、配偶、成年子女……）由单据方向与双方年龄推出。
3. 归属表 ``affiliations``：customer_id / org_type / org_id / start_date / end_date。
4. 持有表 ``holdings``：customer_id / product_id / role / amount / start_date
   （可选 policy_id）。

两条通道
--------
* **路径通道**：以候选人为起点，沿业务单据做角色感知的多跳搜索，终点是
  "已表现出目标行为的家庭成员"（持有目标产品，或曾为候选人投保过）。
  每条边按关系类型乘一个角色权重，逐跳再乘 ``hop_decay``。
* **群体通道**：同公司 / 同行业 / 同画像分组的持有率。所有比率都做小样本收缩
  ``rate = (h + k*base) / (n + k)``，并排除本人（leave-one-out），
  解释文本里始终带样本量。

两条通道与自身特征一起进入一个三特征逻辑回归：``score = sigmoid(b + w_self*self
+ w_path*path + w_group*group)``；每个候选的贡献可以拆开，因此解释能区分
"路径证据"与"群体证据"。

三条口径约束：

* **候选池**：成年、且**没有**以任何身份（投保人 ``policyholder`` 或被保人
  ``insured``）持有目标产品的人。被保人同样算"已覆盖"，从主名单剔除后单独输出
  "已覆盖 · 可加保"清单。
* **权重非负**：路径通道与群体通道的拟合权重不允许为负，训练期为负就置零，
  该通道本轮不参与打分（自身特征通道不受此约束）。
* **通道体检**：回测时对每条通道单独算单变量 AUC 与 95% 置信区间，区间跨 0.5
  时标注"没有可用信号"。

关于"跳"
--------
这里的 1 跳 = 跨过 1 张业务单据（监护人 / 联名账户 / 共同借款 / 保单 / 同住地址），
不是社交距离。2 跳 = 例如"配偶的母亲"（联名账户 + 监护人两张单据）。
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..config import BANK_REL_PHRASES, BANK_REL_TYPES, BANK_ROLE_WEIGHTS, BankConfig
from ..eval.lift import lift_metrics
from ..eval.nullcontrol import shuffle_membership_table, shuffle_relation_table

_DEFAULT_BIRTH_YEAR = 1985

# 路径 / 群体通道训练期为负时置零，界面上必须显式说明，不能静默
CHANNEL_ZERO_NOTE = "该通道本轮不参与（训练期信号为负，已置零）"
NO_SIGNAL_NOTE = "这个产品在这条通道上没有可用信号，相关证据仅供参考"

# 回测通道体检：每条通道的展示名与取分方式
CHANNEL_LABELS = (
    ("self", "自身特征"),
    ("path", "家庭路径"),
    ("group_company", "群体-公司"),
    ("group_industry", "群体-行业"),
    ("group_profile", "群体-画像"),
)


# ---------------------------------------------------------------------------
# 日期与数学工具
# ---------------------------------------------------------------------------
def parse_month(value):
    """把 ``YYYY-MM`` / ``YYYY-MM-DD`` / 数值月序号转成绝对月（year*12+month-1）。"""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        if isinstance(value, float) and math.isnan(value):
            return None
        return int(value)
    text = str(value).strip()
    if not text or text.lower() in ("nan", "none", "null"):
        return None
    num = pd.to_numeric(text, errors="coerce")
    if not pd.isna(num):
        return int(num)
    ts = pd.to_datetime(text, errors="coerce")
    if pd.isna(ts):
        return None
    return int(ts.year) * 12 + int(ts.month) - 1


def month_label_abs(month):
    y, m = divmod(int(month), 12)
    return f"{y:04d}-{m + 1:02d}"


def _expit(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _logit(p):
    p = float(np.clip(p, 1e-6, 1 - 1e-6))
    return math.log(p / (1.0 - p))


def _s(v):
    if v is None:
        return ""
    if isinstance(v, float) and math.isnan(v):
        return ""
    return str(v).strip()


def _num(row, key, default=0.0):
    v = pd.to_numeric(row.get(key), errors="coerce")
    return float(v) if not pd.isna(v) else float(default)


# ---------------------------------------------------------------------------
# 数据容器
# ---------------------------------------------------------------------------
class BankInputs:
    """四表装载后的只读视图；所有特征的时点由 ``as_of_abs`` 决定。"""

    def __init__(self, ids, people, cust, rel, aff, hold, cfg: BankConfig):
        self.cfg = cfg
        self.ids = list(ids)
        self.index = {cid: i for i, cid in enumerate(self.ids)}
        self.n = len(self.ids)
        self.people = people
        self.cust = cust
        self.rel = rel
        self.aff = aff
        self.hold = hold
        self.target_product = str(cfg.target_product)
        self.join_issues = {"relations": 0, "affiliations": 0, "holdings": 0}

        months = []
        for p in people:
            if p.get("open_month") is not None:
                months.append(p["open_month"])
        for col, df in (("ts", rel), ("start_date", aff), ("start_date", hold)):
            if col in df.columns:
                months.extend([m for m in df[col].map(parse_month).tolist() if m is not None])
        self.as_of_abs = (parse_month(cfg.as_of) if cfg.as_of
                          else (max(months) if months else 2024 * 12))
        self.as_of_label = month_label_abs(self.as_of_abs)
        self.ref_year = self.as_of_abs // 12

        self.eligible = np.zeros(self.n, dtype=bool)
        self.holders = np.zeros(self.n, dtype=bool)
        self.holder_month = np.full(self.n, -1, dtype=np.int64)
        # 以被保人身份持有目标产品：也算"已覆盖"，不进候选池，单独出可加保清单
        self.covered_insured = np.zeros(self.n, dtype=bool)
        self.covered_month = np.full(self.n, -1, dtype=np.int64)
        self.self_X = None
        self.self_names = []
        self.adj = [[] for _ in range(self.n)]
        self.rel_rows = []
        self.insurers = {}
        self.aff_active = [[] for _ in range(self.n)]
        self.memberships = [[] for _ in range(self.n)]
        self.company_industry = {}
        self.profile_label = [""] * self.n
        self.n_wealth = np.zeros(self.n, dtype=np.int64)
        self.wealth_amount = np.zeros(self.n, dtype=np.float64)
        self.n_other_insurance = np.zeros(self.n, dtype=np.int64)

    # -- 供解释/诊断使用 ---------------------------------------------------
    def gender(self, i):
        return self.people[i].get("gender", "")

    def age(self, i):
        return self.people[i].get("age", 0)

    def display(self, i):
        p = self.people[i]
        return f"{self.ids[i]}（{p.get('age', '?')} 岁，{p.get('city', '')}）"

    def target_name(self):
        return self.cfg.product_name(self.target_product)

    def endpoint_evidence(self, start, v):
        """终点 v 对起点 start 的行为证据强度。

        "曾为候选人投保过"是角色传递行为（持久标记，权重 1.0）；
        "本人持有目标产品"是同类需求的旁证（权重 0.5）。
        """
        ev = 0.0
        if v in self.insurers.get(start, {}):
            ev += 1.0
        if self.holders[v]:
            ev += 0.5
        return ev


# ---------------------------------------------------------------------------
# 装载
# ---------------------------------------------------------------------------
def read_tables(cfg: BankConfig):
    frames = {
        "customers": pd.read_csv(cfg.customers, dtype={"customer_id": str}),
        "relations": pd.read_csv(cfg.relations, dtype={"src": str, "dst": str, "rel_type": str}),
        "affiliations": pd.read_csv(cfg.affiliations, dtype={"customer_id": str, "org_id": str}),
        "holdings": pd.read_csv(cfg.holdings, dtype={"customer_id": str, "product_id": str,
                                                     "role": str}),
    }
    return frames


def _month_column(df, col):
    if col not in df.columns:
        return pd.Series([None] * len(df), index=df.index, dtype=object)
    return df[col].map(parse_month)


def _one_hot(values, prefix, categories):
    cats = sorted(set(categories))
    cols = np.zeros((len(values), len(cats)), dtype=np.float32)
    idx = {c: j for j, c in enumerate(cats)}
    for i, v in enumerate(values):
        j = idx.get(v)
        if j is not None:
            cols[i, j] = 1.0
    return cols, [f"{prefix}={c}" for c in cats]


def load_bank_inputs(cfg: BankConfig, frames=None) -> BankInputs:
    """读取（或接受内存中的）四表，按 as_of 截断后构造特征与索引。"""
    if frames is None:
        frames = read_tables(cfg)
    cust = frames["customers"].copy()
    id_col = "customer_id" if "customer_id" in cust.columns else cust.columns[0]
    cust[id_col] = cust[id_col].map(_s)
    cust = cust[cust[id_col] != ""].reset_index(drop=True)
    ids = cust[id_col].tolist()
    if len(set(ids)) != len(ids):
        raise ValueError("客户表 customer_id 有重复")

    rel = frames["relations"].copy()
    rel["_ts"] = _month_column(rel, "ts")
    aff = frames["affiliations"].copy()
    aff["_start"] = _month_column(aff, "start_date")
    aff["_end"] = _month_column(aff, "end_date")
    hold = frames["holdings"].copy()
    hold["_start"] = _month_column(hold, "start_date")

    as_of_abs = None
    if cfg.as_of:
        as_of_abs = parse_month(cfg.as_of)
        if as_of_abs is None:
            raise ValueError(f"as_of 无法解析：{cfg.as_of}")

    people = []
    for _, row in cust.iterrows():
        birth = pd.to_numeric(row.get("birth_year"), errors="coerce")
        birth = int(birth) if not pd.isna(birth) else _DEFAULT_BIRTH_YEAR
        open_m = parse_month(row.get("open_date"))
        people.append({
            "customer_id": _s(row[id_col]),
            "birth_year": birth,
            "gender": _s(row.get("gender")),
            "city": _s(row.get("city")),
            "occupation": _s(row.get("occupation")),
            "income_band": _num(row, "income_band"),
            "aum_band": _num(row, "aum_band"),
            "open_month": open_m,
            "age": 0,
        })
    for p in people:
        year = (as_of_abs // 12) if as_of_abs is not None else 2024
        p["age"] = max(0, int(year - p["birth_year"]))
    inputs = BankInputs(ids, people, cust, rel, aff, hold, cfg)
    if as_of_abs is None:
        as_of_abs = inputs.as_of_abs
        for p in people:
            p["age"] = max(0, int(as_of_abs // 12 - p["birth_year"]))
    idx = inputs.index
    inputs.eligible = np.asarray([p["age"] >= 18 for p in people], dtype=bool)

    # ---- 关系表：过滤 + 建图 + 行号 ----
    if cfg.as_of:
        keep = rel["_ts"].map(lambda m: m is not None and m <= as_of_abs)
        rel = rel[keep]
    rel_rows = []
    for pos, row in rel.iterrows():
        s, d = _s(row.get("src")), _s(row.get("dst"))
        rt = _s(row.get("rel_type"))
        if not s or not d or s == d or not rt:
            continue
        if s not in idx or d not in idx:
            inputs.join_issues["relations"] += 1
            continue
        u, v = idx[s], idx[d]
        month = row.get("_ts")
        rec = {"u": u, "v": v, "rel_type": rt, "basis": _s(row.get("basis")),
               "month": int(month) if month is not None else None,
               "line": int(pos) + 2}
        rel_rows.append(rec)
        inputs.adj[u].append((v, rt, rec["basis"], rec["month"], True, rec["line"]))
        inputs.adj[v].append((u, rt, rec["basis"], rec["month"], False, rec["line"]))
    inputs.rel_rows = rel_rows

    # ---- 持有表：过滤 + 目标持有 + 保单对 ----
    if cfg.as_of:
        hold = hold[hold["_start"].map(lambda m: m is not None and m <= as_of_abs)]
    hold = hold.reset_index(drop=True)
    policy_roles = {}
    target = str(cfg.target_product)
    for _, row in hold.iterrows():
        cid = _s(row.get("customer_id"))
        prod = _s(row.get("product_id") if "product_id" in row else row.get("product"))
        role = _s(row.get("role")) or "holder"
        if cid not in idx or not prod:
            inputs.join_issues["holdings"] += 1
            continue
        i = idx[cid]
        month = row.get("_start")
        month = int(month) if month is not None else None
        pid = _s(row.get("policy_id"))
        if pid:
            policy_roles.setdefault(pid, []).append(
                {"i": i, "product": prod, "role": role, "month": month})
        if prod == target and role == "policyholder":
            inputs.holders[i] = True
            if month is not None:
                inputs.holder_month[i] = (month if inputs.holder_month[i] < 0
                                          else min(inputs.holder_month[i], month))
        if prod == target and role == "insured":
            # 父母给孩子买的那张保单：本人是被保人，已经覆盖，不算候选
            inputs.covered_insured[i] = True
            if month is not None:
                inputs.covered_month[i] = (month if inputs.covered_month[i] < 0
                                           else min(inputs.covered_month[i], month))
        if role == "holder":
            if prod != target:
                inputs.n_wealth[i] += 1
                amount = pd.to_numeric(row.get("amount"), errors="coerce")
                inputs.wealth_amount[i] += float(amount) if not pd.isna(amount) else 0.0
        elif role == "policyholder" and prod != target:
            inputs.n_other_insurance[i] += 1

    for pid, roles in policy_roles.items():
        holders = [r for r in roles if r["role"] == "policyholder"]
        insured = [r for r in roles if r["role"] == "insured"]
        if not holders or not insured:
            continue
        h, s = holders[0], insured[0]
        if h["i"] == s["i"]:
            continue
        cur = inputs.insurers.setdefault(s["i"], {})
        prev = cur.get(h["i"])
        info = {"product": h["product"], "month": h["month"], "policy_id": pid}
        if prev is None or (info["month"] or -1) > (prev["month"] or -1):
            cur[h["i"]] = info

    # ---- 归属表：时点在岗 + 分组 ----
    if cfg.as_of:
        def _active(start, end):
            if start is None or pd.isna(start) or start > as_of_abs:
                return False
            return end is None or pd.isna(end) or end >= as_of_abs

        keep = [_active(s, e) for s, e in zip(aff["_start"], aff["_end"])]
        aff = aff[np.asarray(keep, dtype=bool)]
    aff = aff.reset_index(drop=True)
    aff_rows = []
    for _, row in aff.iterrows():
        cid = _s(row.get("customer_id"))
        org_type = _s(row.get("org_type")).lower()
        org_id = _s(row.get("org_id"))
        if cid not in idx or not org_id:
            inputs.join_issues["affiliations"] += 1
            continue
        if org_type not in ("company", "industry"):
            continue
        i = idx[cid]
        inputs.aff_active[i].append((org_type, org_id))
        aff_rows.append({"i": i, "org_type": org_type, "org_id": org_id})
        if org_type == "company" and not inputs.company_industry.get(org_id):
            inputs.company_industry[org_id] = ""
    for i in range(inputs.n):
        inds = {org for t, org in inputs.aff_active[i] if t == "industry"}
        comps = {org for t, org in inputs.aff_active[i] if t == "company"}
        for c in comps:
            if not inputs.company_industry.get(c) and inds:
                inputs.company_industry[c] = sorted(inds)[0]

    # ---- 自身特征矩阵 ----
    income = np.asarray([p["income_band"] for p in people], dtype=np.float64)
    aum = np.asarray([p["aum_band"] for p in people], dtype=np.float64)
    age = np.asarray([p["age"] for p in people], dtype=np.float64)
    tenure = np.asarray([
        max(0.0, (inputs.as_of_abs - p["open_month"]) / 12.0) if p["open_month"] else 0.0
        for p in people
    ], dtype=np.float64)
    tenure = np.minimum(tenure, 40.0)
    male = np.asarray([1.0 if p["gender"].upper().startswith("M") else 0.0 for p in people])
    city_oh, city_names = _one_hot([p["city"] for p in people], "city",
                                   [p["city"] for p in people])
    occ_oh, occ_names = _one_hot([p["occupation"] for p in people], "occupation",
                                 [p["occupation"] for p in people])
    wealth_log = np.log1p(np.maximum(inputs.wealth_amount, 0.0))
    X = np.column_stack([
        age, np.clip(income, 0, 12), np.clip(aum, 0, 12), tenure, male,
        np.log1p(inputs.n_wealth), wealth_log, np.log1p(inputs.n_other_insurance),
        city_oh, occ_oh,
    ]).astype(np.float32)
    inputs.self_X = X
    inputs.self_names = (["age", "income_band", "aum_band", "tenure_years", "gender_male",
                          "n_wealth", "wealth_amount_log", "n_other_insurance"]
                         + city_names + occ_names)

    # ---- 画像分组与组织分组 ----
    for i, p in enumerate(people):
        tier = "低" if p["income_band"] <= 3 else ("中" if p["income_band"] <= 5 else "高")
        inputs.profile_label[i] = f"收入{tier}档 / {p['city'] or '未知城市'} / {p['occupation'] or '未知职业'}"
    inputs.group_members = {}
    for i in range(inputs.n):
        if not inputs.eligible[i]:
            continue
        comps = {org for t, org in inputs.aff_active[i] if t == "company"}
        inds = {org for t, org in inputs.aff_active[i] if t == "industry"}
        memberships = []
        for c in sorted(comps):
            key = ("company", c)
            inputs.group_members.setdefault(key, []).append(i)
            memberships.append(key)
        for ind in sorted(inds):
            key = ("industry", ind)
            inputs.group_members.setdefault(key, []).append(i)
            memberships.append(key)
        key = ("profile", inputs.profile_label[i])
        inputs.group_members.setdefault(key, []).append(i)
        memberships.append(key)
        inputs.memberships[i] = memberships
    return inputs


# ---------------------------------------------------------------------------
# 路径通道
# ---------------------------------------------------------------------------
def compute_path_channel(inputs: BankInputs, cfg: BankConfig):
    """返回 (path_signal, act_signal, holder_signal, best_paths)。

    * ``act_signal``：家庭成员曾为候选人投保过（角色传递行为，持久标记）。
    * ``holder_signal``：家庭成员本人持有目标产品（同类需求旁证）。
    两者分开存，组合模型可以给它们不同的权重；path_signal 是二者按默认比例之和。
    """
    signal = np.zeros(inputs.n, dtype=np.float64)
    act_signal = np.zeros(inputs.n, dtype=np.float64)
    holder_signal = np.zeros(inputs.n, dtype=np.float64)
    best_paths = [[] for _ in range(inputs.n)]
    max_hops = max(0, int(cfg.max_hops))
    if max_hops == 0:
        return signal, act_signal, holder_signal, best_paths
    limit = max(int(cfg.top_paths), 3)
    for s in range(inputs.n):
        if not inputs.eligible[s]:
            continue
        best = {}
        budget = [int(cfg.max_path_scan)]
        stack = [(s, 1.0, (s,), (s,), ())]
        while stack and budget[0] > 0:
            u, w, visited, nodes, steps = stack.pop()
            if len(steps) >= max_hops:
                continue
            for (v, rt, basis, month, forward, line) in inputs.adj[u]:
                budget[0] -= 1
                if budget[0] <= 0:
                    break
                if v in visited:
                    continue
                ww = w * cfg.role_weight_of(rt) * cfg.hop_decay
                nsteps = steps + ((line, rt, basis, month, forward),)
                is_act = v in inputs.insurers.get(s, {})
                is_holder = bool(inputs.holders[v])
                ev = (1.0 if is_act else 0.0) + (0.5 if is_holder else 0.0)
                if ev > 0:
                    score = ww * ev
                    prev = best.get(v)
                    if prev is None or score > prev["score"]:
                        best[v] = {"endpoint": v, "score": score, "weight": ww,
                                   "evidence": ev, "act": is_act, "hold": is_holder,
                                   "nodes": nodes + (v,), "steps": nsteps}
                if len(steps) + 1 < max_hops:
                    stack.append((v, ww, visited + (v,), nodes + (v,), nsteps))
        act_signal[s] = sum(b["weight"] for b in best.values() if b["act"])
        holder_signal[s] = sum(b["weight"] for b in best.values() if b["hold"])
        signal[s] = act_signal[s] + 0.5 * holder_signal[s]
        best_paths[s] = sorted(best.values(), key=lambda b: -b["score"])[:limit]
    return signal, act_signal, holder_signal, best_paths


# ---------------------------------------------------------------------------
# 群体通道
# ---------------------------------------------------------------------------
def compute_group_channel(inputs: BankInputs, cfg: BankConfig, kinds=None):
    """小样本收缩 + leave-one-out 的同公司/同行业/同画像持有率。

    ``kinds`` 可只取 ``("company", "industry")``，用于把"组织口径"和"画像相似"
    拆开做零对照（打乱归属不会影响画像分组）。
    """
    kinds = set(kinds or ("company", "industry", "profile"))
    base = float(inputs.holders[inputs.eligible].mean()) if inputs.eligible.any() else 0.0
    base_logit = _logit(base) if 0 < base < 1 else 0.0
    k = float(cfg.prior_strength)
    stats = {}
    for key, members in inputs.group_members.items():
        arr = np.asarray(members, dtype=np.int64)
        stats[key] = (int(arr.size), int(inputs.holders[arr].sum()))

    group_llr = np.zeros(inputs.n, dtype=np.float64)
    best_group = [None] * inputs.n
    for i in range(inputs.n):
        if not inputs.eligible[i]:
            continue
        vals = []
        for key in inputs.memberships[i]:
            if key[0] not in kinds:
                continue
            n, h = stats[key]
            n_loo = max(n - 1, 0)
            h_loo = h - (1 if inputs.holders[i] else 0)
            rate = (h_loo + k * base) / (n_loo + k) if n_loo + k > 0 else base
            llr = (_logit(rate) - base_logit) if 0 < rate < 1 else 0.0
            reliability = n_loo / (n_loo + k) if n_loo + k > 0 else 0.0
            vals.append({"kind": key[0], "key": key[1], "n": n, "h": h,
                         "rate": rate, "rate_raw": (h / n if n else 0.0),
                         "llr": llr, "reliability": reliability})
        if vals:
            wsum = sum(v["reliability"] for v in vals)
            group_llr[i] = (sum(v["llr"] * v["reliability"] for v in vals) / wsum
                            if wsum > 0 else 0.0)
            best_group[i] = sorted(vals, key=lambda v: -(v["llr"] * v["reliability"]))
    return group_llr, best_group, base


# ---------------------------------------------------------------------------
# 打分
# ---------------------------------------------------------------------------
def channel_components(inputs: BankInputs, cfg: BankConfig):
    """计算两条通道的原始证据（不涉及拟合）。"""
    path_signal, act_signal, holder_signal, best_paths = compute_path_channel(inputs, cfg)
    group_llr, best_group, base = compute_group_channel(inputs, cfg)
    return {"path_signal": path_signal, "act_signal": act_signal,
            "holder_signal": holder_signal, "best_paths": best_paths,
            "group_llr": group_llr, "best_group": best_group, "base": base}


def _self_log_odds(inputs, self_model, base_logit):
    p = self_model.predict_proba(inputs.self_X)[:, 1]
    llr = np.clip(np.log(np.clip(p, 1e-6, 1 - 1e-6)
                         / np.clip(1 - p, 1e-6, 1)) - base_logit, -8.0, 8.0)
    llr[~inputs.eligible] = 0.0
    return llr


def _new_self_model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))


def fit_model(inputs: BankInputs, cfg: BankConfig, y=None, comp=None):
    """训练"自身 + 路径 + 群体"三特征模型。

    ``y`` 默认是 as_of 时的持有状态（存量）。时间切分评测应传入**前一段窗口内的
    新增持有**（流量），这样权重学的是"未来会不会买"，而不是"现在是不是客户"。

    自身通道的训练特征用 5 折 out-of-fold 预测，避免"自身模型在训练行上过拟合 →
    组合模型把权重全给它"。
    """
    from sklearn.model_selection import StratifiedKFold

    comp = comp or channel_components(inputs, cfg)
    y = (inputs.holders.astype(np.int8) if y is None
         else np.asarray(y, dtype=np.int8))
    y_el = y[inputs.eligible]
    if len(np.unique(y_el)) < 2:
        raise ValueError("目标产品在训练时点的正负例不足，无法训练")
    base = float(y_el.mean())
    base_logit = _logit(base)

    X_el = inputs.self_X[inputs.eligible]
    self_model = _new_self_model()
    self_model.fit(X_el, y_el)

    oof = np.zeros(len(y_el), dtype=np.float64)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=max(int(cfg.seed), 1))
    for tr, va in skf.split(X_el, y_el):
        m = _new_self_model()
        m.fit(X_el[tr], y_el[tr])
        oof[va] = m.predict_proba(X_el[va])[:, 1]
    self_llr_train = np.zeros(inputs.n, dtype=np.float64)
    self_llr_train[inputs.eligible] = np.clip(
        np.log(np.clip(oof, 1e-6, 1 - 1e-6) / np.clip(1 - oof, 1e-6, 1)) - base_logit,
        -8.0, 8.0)

    path_sig = comp["path_signal"]
    F_train = np.column_stack([self_llr_train, np.log1p(path_sig),
                               comp["group_llr"]]).astype(np.float64)
    # 三通道量纲不同：按训练快照标准化后再学权重，避免某一通道的尺度压倒其它通道
    mu = F_train[inputs.eligible].mean(axis=0)
    sd = F_train[inputs.eligible].std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z_train = np.clip((F_train - mu) / sd, -3.0, 3.0)
    combo = LogisticRegression(max_iter=1000, C=0.3)
    combo.fit(Z_train[inputs.eligible], y_el)
    raw_weights = [float(c) for c in combo.coef_[0]]
    intercept = float(combo.intercept_[0])
    # 路径 / 群体通道不允许为负：训练期为负就置零，本轮不参与打分（界面必须写明）。
    # 自身特征通道不受此约束——它与目标方向的负相关是真实信息，不应被抹掉。
    weights = list(raw_weights)
    channel_status = {}
    for j, key, active in ((0, "self", True), (1, "path", False), (2, "group", False)):
        w = weights[j]
        if not active and w < 0:
            weights[j] = 0.0
            channel_status[key] = {"weight": 0.0, "raw_weight": w,
                                   "active": False, "note": CHANNEL_ZERO_NOTE}
        else:
            channel_status[key] = {"weight": w, "raw_weight": w,
                                   "active": True, "note": ""}

    self_llr = _self_log_odds(inputs, self_model, base_logit)
    F = np.column_stack([self_llr, np.log1p(path_sig),
                         comp["group_llr"]]).astype(np.float64)
    Z = np.clip((F - mu) / sd, -3.0, 3.0)
    score = _expit(Z @ np.asarray(weights) + intercept)
    return {
        "self_model": self_model,
        "combo": combo,
        "mu": mu,
        "sd": sd,
        "weights": {"self": float(weights[0]), "path": float(weights[1]),
                    "group": float(weights[2])},
        "weights_raw": {"self": raw_weights[0], "path": raw_weights[1],
                        "group": raw_weights[2]},
        "channel_status": channel_status,
        "intercept": intercept,
        "base_rate": base,
        "base_logit": base_logit,
        "self_llr": self_llr,
        "path_signal": path_sig,
        "act_signal": comp["act_signal"],
        "holder_signal": comp["holder_signal"],
        "group_llr": comp["group_llr"],
        "features": F,
        "z": Z,
        "score": score,
        "best_paths": comp["best_paths"],
        "best_group": comp["best_group"],
    }


def apply_model(inputs: BankInputs, cfg: BankConfig, fitted):
    """把训练好的自身模型与通道权重应用到另一个时点的快照上。"""
    comp = channel_components(inputs, cfg)
    self_llr = _self_log_odds(inputs, fitted["self_model"], fitted["base_logit"])
    w = fitted["weights"]
    F = np.column_stack([self_llr, np.log1p(comp["path_signal"]),
                         comp["group_llr"]]).astype(np.float64)
    # 按"当前打分快照"重新标准化：通道分数的绝对尺度会随时间漂移，
    # 用训练期的 mean/sd 会放大漂移（自身 logit 尤其明显）。
    mu = F[inputs.eligible].mean(axis=0)
    sd = F[inputs.eligible].std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = np.clip((F - mu) / sd, -3.0, 3.0)
    score = _expit(Z @ np.asarray([w["self"], w["path"], w["group"]]) + fitted["intercept"])
    return {
        "weights": w,
        "weights_raw": fitted.get("weights_raw", dict(w)),
        "channel_status": fitted.get("channel_status", {}),
        "intercept": fitted["intercept"],
        "base_rate": fitted["base_rate"],
        "self_llr": self_llr,
        "path_signal": comp["path_signal"],
        "act_signal": comp["act_signal"],
        "holder_signal": comp["holder_signal"],
        "group_llr": comp["group_llr"],
        "features": F,
        "z": Z,
        "score": score,
        "best_paths": comp["best_paths"],
        "best_group": comp["best_group"],
    }


def fit_channels(inputs: BankInputs, cfg: BankConfig):
    """在同一个快照上训练并打分（工作台"当前名单"用）。"""
    return fit_model(inputs, cfg)


def candidate_mask(inputs: BankInputs):
    """候选池：成年、且没有以任何身份（投保人 / 被保人）持有目标产品。

    被保人（父母给他们买的）同样算"已覆盖"，不进入打分名单，由
    :func:`covered_candidates` 单独输出"已覆盖 · 可加保"清单。
    """
    return inputs.eligible & ~inputs.holders & ~inputs.covered_insured


def covered_candidates(inputs: BankInputs, cfg: BankConfig):
    """"已覆盖 · 可加保"清单：以被保人身份已有目标产品的人。

    字段只放业务能核对的四项：客户号、被保的产品、作为被保人的起始时间、
    投保人（照顾人）是谁；投保人从保单号把投保人/被保人两行连起来得到，
    没有保单号时留空，不猜。
    """
    rows = []
    for i in np.nonzero(inputs.covered_insured & inputs.eligible)[0]:
        holders = sorted(
            (h for h, info in inputs.insurers.get(int(i), {}).items()
             if info.get("product") == inputs.target_product),
            key=lambda h: inputs.ids[h],
        )
        month = int(inputs.covered_month[i])
        rows.append({
            "customer_id": inputs.ids[i],
            "product_id": inputs.target_product,
            "product_name": inputs.target_name(),
            "insured_since": month_label_abs(month) if month >= 0 else "",
            "policyholders": "；".join(inputs.ids[h] for h in holders),
            "n_policyholders": len(holders),
        })
    rows.sort(key=lambda r: (r["insured_since"] or "9999-99", r["customer_id"]))
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    return rows


def score_candidates(inputs: BankInputs, model, cfg: BankConfig):
    """对未持有目标产品的成年客户打分并排序。"""
    cand = candidate_mask(inputs)
    idxs = np.nonzero(cand)[0]
    w = model["weights"]
    F = model["features"]
    Z = model["z"]
    contrib = {
        "self": w["self"] * Z[:, 0],
        "path": w["path"] * Z[:, 1],
        "group": w["group"] * Z[:, 2],
    }
    # 权重被置零的通道本轮不参与，不能把它的证据说成本条名单的主证据
    active = {"path": w["path"] > 0, "group": w["group"] > 0}
    score = model["score"]
    rows = []
    for i in idxs:
        p_contrib, g_contrib = contrib["path"][i], contrib["group"][i]
        if not active["path"]:
            p_contrib = 0.0
        if not active["group"]:
            g_contrib = 0.0
        if p_contrib <= 0 and g_contrib <= 0:
            primary = "自身特征"
        elif p_contrib >= g_contrib:
            primary = "路径证据"
        else:
            primary = "群体证据"
        top_path = model["best_paths"][i][0] if model["best_paths"][i] else None
        top_group = model["best_group"][i][0] if model["best_group"][i] else None
        brief = ""
        if primary == "路径证据" and top_path is not None:
            brief = _path_sentence(inputs, cfg, int(i), top_path)
        elif primary == "群体证据" and top_group is not None:
            brief = _group_sentence(inputs, cfg, model["base_rate"], top_group)
        elif active["path"] and top_path is not None:
            brief = _path_sentence(inputs, cfg, int(i), top_path)
        elif active["group"] and top_group is not None:
            brief = _group_sentence(inputs, cfg, model["base_rate"], top_group)
        rows.append({
            "customer_id": inputs.ids[i],
            "score": float(score[i]),
            "self_llr": float(F[i, 0]),
            "path_signal": float(model["path_signal"][i]),
            "group_llr": float(F[i, 2]),
            "self_contrib": float(contrib["self"][i]),
            "path_contrib": float(p_contrib),
            "group_contrib": float(g_contrib),
            "primary_evidence": primary,
            "evidence_brief": brief,
            "top_path_hops": (len(top_path["steps"]) if top_path is not None else None),
            "group_sample": (top_group["n"] if top_group is not None else None),
        })
    rows.sort(key=lambda r: -r["score"])
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    return rows


# ---------------------------------------------------------------------------
# 解释文本：角色由单据方向 + 年龄推出
# ---------------------------------------------------------------------------
def _parent_role(gender):
    return "母亲" if str(gender).upper().startswith("F") else "父亲"


def _child_role(gender):
    return "女儿" if str(gender).upper().startswith("F") else "儿子"


def _same_generation_couple(inputs, u, v):
    gap = inputs.age(v) - inputs.age(u)
    gu, gv = inputs.gender(u), inputs.gender(v)
    return abs(gap) <= 10 and gu and gv and gu != gv


def role_of(inputs: BankInputs, u, v, rel_type, forward):
    """v 相对 u 的角色（只由单据方向与年龄/性别推出，不由社会标签给定）。"""
    gap = inputs.age(v) - inputs.age(u)
    if rel_type == "guardian":
        return _parent_role(inputs.gender(v)) if not forward else _child_role(inputs.gender(v))
    if rel_type == "policyholder_insured":
        if forward:      # u 投保人，v 被保人
            if gap <= -16:
                return _child_role(inputs.gender(v))
            if gap >= 16:
                return _parent_role(inputs.gender(v))
            if abs(gap) <= 8 and _same_generation_couple(inputs, u, v):
                return "配偶"
            return "家属"
        # u 被保人，v 投保人
        if gap >= 16:
            return _parent_role(inputs.gender(v))
        if gap <= -16:
            return _child_role(inputs.gender(v))
        if abs(gap) <= 8 and _same_generation_couple(inputs, u, v):
            return "配偶"
        return "家属"
    if rel_type in ("joint_account", "shared_address"):
        if _same_generation_couple(inputs, u, v):
            return "配偶"
        return "联名账户共有人" if rel_type == "joint_account" else "同住人"
    if rel_type == "co_borrower":
        if gap >= 16:
            return _parent_role(inputs.gender(v))
        if gap <= -16:
            return _child_role(inputs.gender(v))
        if abs(gap) <= 10 and _same_generation_couple(inputs, u, v):
            return "配偶"
        return "共同借款人"
    return str(BANK_REL_PHRASES.get(rel_type, (rel_type,))[0])


def _pronoun(inputs, i):
    return "她" if str(inputs.gender(i)).upper().startswith("F") else "他"


def _path_sentence(inputs, cfg, start, path):
    pron = _pronoun(inputs, start)
    roles = []
    u = start
    nodes = path["nodes"]
    for v, step in zip(nodes[1:], path["steps"]):
        _line, rt, _basis, _month, forward = step
        roles.append(role_of(inputs, u, v, rt, forward))
        u = v
    # "父亲的女儿"在简单路径里只能是姐妹，收敛成更自然的说法
    for k in range(len(roles) - 1):
        if roles[k] in ("父亲", "母亲") and roles[k + 1] in ("女儿", "儿子"):
            roles[k + 1] = "姐妹" if inputs.gender(nodes[k + 2]).upper().startswith("F") else "兄弟"
    end = nodes[-1]
    chain = pron + "的" + "的".join(roles) if roles else pron
    target = inputs.target_name()
    lines = []
    # 两件事分开写：单据上的角色关系（谁给谁投保）与打分依据（谁持有目标产品），
    # 不用"且"拼成一个因果句；某一半不存在时就不写那一行。
    ins = inputs.insurers.get(start, {}).get(end)
    if ins is not None:
        when = (f"{month_label_abs(ins['month'])[:4]} 年"
                if ins["month"] is not None else "此前")
        lines.append(f"关系：{chain}是其「{cfg.product_name(ins['product'])}」保单的投保人（{when}）")
    if inputs.holders[end] and inputs.holder_month[end] >= 0:
        year = month_label_abs(inputs.holder_month[end])[:4]
        lines.append(f"依据：{chain}持有「{target}」（{year} 年）")
    if not lines:
        lines.append(f"关系：{chain}与该客户有关联单据")
    text = "\n".join(lines)
    hops = len(path["steps"])
    if hops > 1:
        text += f"（{hops} 跳：{' → '.join(roles)}）"
    return text


def _group_sentence(inputs, cfg, base, g):
    kind, key, n, h, rate = g["kind"], g["key"], g["n"], g["h"], g["rate"]
    target = inputs.target_name()
    if kind == "company":
        ind = inputs.company_industry.get(key, "")
        prefix = f"同公司「{key}{f'（{ind}）' if ind else ''}」"
    elif kind == "industry":
        prefix = f"同行业「{key}」"
    else:
        prefix = f"同画像分组（{key}）"
    raw_rate = h / n if n else 0.0
    lift_raw = raw_rate / base if base > 0 else 0.0
    lift_shrunk = rate / base if base > 0 else 0.0
    text = (f"{prefix} {n} 人中有 {h} 人持有「{target}」，持有率 {raw_rate:.1%}，"
            f"是全局平均 {base:.1%} 的 {lift_raw:.1f} 倍（收缩后 {lift_shrunk:.1f} 倍）")
    if n < cfg.prior_strength:
        text += f"；样本仅 {n} 人，已向全局均值收缩"
    return text


def build_explanations(inputs: BankInputs, cfg: BankConfig, model, ranked, limit=None):
    limit = cfg.max_explain if limit is None else limit
    limit = len(ranked) if limit <= 0 else min(int(limit), len(ranked))
    out = []
    for row in ranked[:limit]:
        i = inputs.index[row["customer_id"]]
        evidence = []
        for b in model["best_paths"][i][: cfg.top_paths]:
            steps = b["steps"]
            evidence.append({
                "evidence_type": "路径证据",
                "sentence": _path_sentence(inputs, cfg, i, b),
                "hops": len(steps),
                "weight": round(float(b["weight"]), 6),
                "endpoint": inputs.ids[b["endpoint"]],
                "rel_types": ">".join(st[1] for st in steps),
                "edge_rows": "|".join(f"relations.csv:{st[0]}" for st in steps),
                "score": round(float(b["score"]), 6),
            })
        for g in model["best_group"][i][:3]:
            evidence.append({
                "evidence_type": "群体证据",
                "sentence": _group_sentence(inputs, cfg, model["base_rate"], g),
                "group_kind": g["kind"],
                "group_key": g["key"],
                "sample_size": g["n"],
                "holders": g["h"],
                "rate": round(g["rate"], 6),
                "rate_raw": round(g["rate_raw"], 6),
                "lift_shrunk": round(g["rate"] / model["base_rate"], 4)
                if model["base_rate"] > 0 else None,
                "llr": round(g["llr"], 6),
                "reliability": round(g["reliability"], 4),
            })
        evidence.sort(key=lambda e: (
            0 if e["evidence_type"] == "路径证据" else 1,
            -(e.get("score", e.get("llr", 0))),
        ))
        out.append({"customer_id": row["customer_id"], "rank": row["rank"],
                    "score": row["score"], "evidence": evidence})
    return out


# ---------------------------------------------------------------------------
# 体检
# ---------------------------------------------------------------------------
def diagnostics(inputs: BankInputs, cfg: BankConfig, model=None):
    n = inputs.n
    n_eligible = int(inputs.eligible.sum())
    rel_nodes = {r["u"] for r in inputs.rel_rows} | {r["v"] for r in inputs.rel_rows}
    aff_nodes = {i for i in range(n) if inputs.aff_active[i]}
    hold_nodes = set()
    products = {}
    for _, row in inputs.hold.iterrows():
        cid = _s(row.get("customer_id"))
        prod = _s(row.get("product_id") if "product_id" in row else row.get("product"))
        role = _s(row.get("role")) or "holder"
        if cid in inputs.index:
            hold_nodes.add(inputs.index[cid])
            products[(prod, role)] = products.get((prod, role), 0) + 1

    rel_types = {}
    for rt in BANK_REL_TYPES:
        rows = [r for r in inputs.rel_rows if r["rel_type"] == rt]
        nodes = {r["u"] for r in rows} | {r["v"] for r in rows}
        rel_types[rt] = {
            "edges": len(rows),
            "customers": len(nodes),
            "share": round(len(rows) / max(len(inputs.rel_rows), 1), 4),
        }

    company_sizes = sorted(len(v) for k, v in inputs.group_members.items() if k[0] == "company")
    industry_sizes = sorted(len(v) for k, v in inputs.group_members.items() if k[0] == "industry")
    profile_sizes = sorted(len(v) for k, v in inputs.group_members.items() if k[0] == "profile")
    multi_company = sum(1 for i in range(n)
                        if len({o for t, o in inputs.aff_active[i] if t == "company"}) > 1)

    def dist(sizes):
        if not sizes:
            return {"n_groups": 0, "median": 0, "p90": 0, "max": 0,
                    "n_le_5": 0, "n_ge_30": 0}
        arr = np.asarray(sizes)
        return {
            "n_groups": int(arr.size),
            "median": int(np.median(arr)),
            "p90": int(np.percentile(arr, 90)),
            "max": int(arr.max()),
            "n_le_5": int((arr <= 5).sum()),
            "n_ge_30": int((arr >= 30).sum()),
            "employees_in_ge_30": int(arr[arr >= 30].sum()),
        }

    base = float(inputs.holders[inputs.eligible].mean()) if n_eligible else 0.0
    covered = int((inputs.covered_insured & inputs.eligible).sum())
    out = {
        "target_product": cfg.target_product,
        "as_of": inputs.as_of_label,
        "n_customers": n,
        "n_eligible": n_eligible,
        "n_minors": n - n_eligible,
        "base_holder_rate": round(base, 4),
        "n_target_holders": int(inputs.holders.sum()),
        "n_covered_insured": covered,
        "n_candidates": int(candidate_mask(inputs).sum()),
        "coverage": {
            "relations": round(len(rel_nodes) / max(n, 1), 4),
            "affiliations": round(len(aff_nodes) / max(n, 1), 4),
            "holdings": round(len(hold_nodes) / max(n, 1), 4),
            "eligible_with_relation": round(
                sum(1 for i in range(n) if inputs.eligible[i] and inputs.adj[i]) /
                max(n_eligible, 1), 4),
        },
        "join_issues": dict(inputs.join_issues),
        "relation_types": rel_types,
        "company_size": dist(company_sizes),
        "industry_size": dist(industry_sizes),
        "profile_bucket_size": dist(profile_sizes),
        "affiliation": {
            "n_rows": len(inputs.aff),
            "company_rows": sum(1 for i in range(n) for t, _ in inputs.aff_active[i]
                                if t == "company"),
            "industry_rows": sum(1 for i in range(n) for t, _ in inputs.aff_active[i]
                                 if t == "industry"),
            "multi_company_customers": int(multi_company),
            "n_companies": len({o for i in range(n) for t, o in inputs.aff_active[i]
                                if t == "company"}),
            "n_industries": len({o for i in range(n) for t, o in inputs.aff_active[i]
                                 if t == "industry"}),
        },
        "products": [
            {"product_id": k[0], "role": k[1], "rows": int(v)}
            for k, v in sorted(products.items())
        ],
        "config": {
            "max_hops": cfg.max_hops,
            "hop_decay": cfg.hop_decay,
            "prior_strength": cfg.prior_strength,
            "role_weights": cfg.role_weights,
            "hop_definition": "1 跳 = 跨过 1 张业务单据（监护人/联名账户/共同借款/保单/同住地址）",
        },
    }
    if model is not None:
        out["channels"] = {
            "weights": model["weights"],
            "weights_raw": model.get("weights_raw", model["weights"]),
            "status": model.get("channel_status", {}),
            "intercept": round(model["intercept"], 6),
            "base_rate": round(model["base_rate"], 6),
            "path_nonzero_rate": round(float((model["path_signal"] > 0).mean()), 4),
        }
    return out


# ---------------------------------------------------------------------------
# 主管线
# ---------------------------------------------------------------------------
def run(cfg: BankConfig, verbose=True):
    os.makedirs(cfg.out_dir, exist_ok=True)
    inputs = load_bank_inputs(cfg)
    model = fit_channels(inputs, cfg)
    ranked = score_candidates(inputs, model, cfg)
    explanations = build_explanations(inputs, cfg, model, ranked)
    covered = covered_candidates(inputs, cfg)
    diag = diagnostics(inputs, cfg, model)

    pd.DataFrame(ranked).to_csv(os.path.join(cfg.out_dir, "ranking.csv"),
                                index=False, encoding="utf-8-sig")
    pd.DataFrame(covered).to_csv(os.path.join(cfg.out_dir, "covered.csv"),
                                 index=False, encoding="utf-8-sig")
    rows = []
    for rec in explanations:
        if not rec["evidence"]:
            rows.append({"customer_id": rec["customer_id"], "customer_rank": rec["rank"],
                         "evidence_type": "", "evidence_rank": 0, "hops": 0,
                         "group_sample": "", "group_lift": "", "sentence": "没有可用的路径或群体证据",
                         "rel_types": "", "edge_rows": "", "endpoint": ""})
            continue
        for k, ev in enumerate(rec["evidence"], start=1):
            rows.append({
                "customer_id": rec["customer_id"], "customer_rank": rec["rank"],
                "evidence_type": ev["evidence_type"], "evidence_rank": k,
                "hops": ev.get("hops", ""), "group_sample": ev.get("sample_size", ""),
                "group_lift": ev.get("lift_shrunk", ""), "sentence": ev["sentence"],
                "rel_types": ev.get("rel_types", ""), "edge_rows": ev.get("edge_rows", ""),
                "endpoint": ev.get("endpoint", ev.get("group_key", "")),
            })
    pd.DataFrame(rows).to_csv(os.path.join(cfg.out_dir, "explanations.csv"),
                              index=False, encoding="utf-8-sig")
    with open(os.path.join(cfg.out_dir, "explanations.json"), "w", encoding="utf-8") as f:
        json.dump(explanations, f, ensure_ascii=False, indent=2)
    with open(os.path.join(cfg.out_dir, "diagnostics.json"), "w", encoding="utf-8") as f:
        json.dump(diag, f, ensure_ascii=False, indent=2)

    if verbose:
        print(f"候选客户 {len(ranked)}；目标持有者 {diag['n_target_holders']}；"
              f"已覆盖被保人 {diag['n_covered_insured']}；"
              f"基线持有率 {diag['base_holder_rate']:.2%}")
        w = model["weights"]
        print(f"通道权重 self={w['self']:.3f} path={w['path']:.3f} group={w['group']:.3f}")
        for key, st in model["channel_status"].items():
            if not st["active"]:
                print(f"  {key} 通道：{st['note']}")
        for row in ranked[:5]:
            print(f"  #{row['rank']:>4} {row['customer_id']} score={row['score']:.4f} "
                  f"[{row['primary_evidence']}] {row['evidence_brief']}")
    return {"ranking": ranked, "covered": covered, "explanations": explanations,
            "diagnostics": diag, "inputs": inputs, "model": model}


# ---------------------------------------------------------------------------
# 时间切分 + 零对照评测
# ---------------------------------------------------------------------------
def _future_labels(frames, target_product, cutoff_abs, horizon):
    hold = frames["holdings"]
    ids = frames["customers"]["customer_id"].map(_s).tolist()
    idx = {cid: i for i, cid in enumerate(ids)}
    y = np.zeros(len(ids), dtype=np.int8)
    for _, row in hold.iterrows():
        prod = _s(row.get("product_id") if "product_id" in row else row.get("product"))
        role = _s(row.get("role")) or "holder"
        if prod != str(target_product) or role != "policyholder":
            continue
        cid = _s(row.get("customer_id"))
        month = parse_month(row.get("start_date"))
        if cid in idx and month is not None and cutoff_abs < month <= cutoff_abs + horizon:
            y[idx[cid]] = 1
    return y


# ---------------------------------------------------------------------------
# 通道体检：单变量 AUC + 95% 置信区间
# ---------------------------------------------------------------------------
def _bootstrap_auc_ci(y, score, n_boot=1000, seed=42):
    """候选池内 bootstrap 的 AUROC 95% 区间（固定 seed，可复现）。"""
    y = np.asarray(y, dtype=np.int64)
    score = np.asarray(score, dtype=np.float64)
    n = y.size
    auc = _safe_auc(y, score)
    if auc is None or n == 0:
        return {"auc": auc, "ci_low": None, "ci_high": None, "n_boot": 0}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(int(n_boot)):
        pick = rng.integers(0, n, n)
        a = _safe_auc(y[pick], score[pick])
        if a is not None:
            vals.append(a)
    if not vals:
        return {"auc": auc, "ci_low": None, "ci_high": None, "n_boot": 0}
    arr = np.asarray(vals)
    return {"auc": round(auc, 6), "ci_low": round(float(np.percentile(arr, 2.5)), 6),
            "ci_high": round(float(np.percentile(arr, 97.5)), 6), "n_boot": len(vals)}


def _safe_auc(y, score):
    if y.size == 0 or y.min() == y.max():
        return None
    return float(roc_auc_score(y, score))


def channel_health(inputs: BankInputs, cfg: BankConfig, y, cand, model,
                   seed=42, n_boot=1000):
    """回测通道体检：每条通道单独对标签的单变量 AUC 与 95% 置信区间。

    通道取的都是**未加权**的原始分数，所以 AUC 可以直接读出这条通道与标签的
    方向关系：<0.5 表示训练期方向反了，区间跨 0.5 表示这条通道没有可用信号。
    """
    idxs = np.nonzero(cand)[0]
    yy = np.asarray(y)[idxs]
    scores = {
        "self": model["features"][idxs, 0],
        "path": np.log1p(model["path_signal"][idxs]),
    }
    for kind in ("company", "industry", "profile"):
        llr, _, _ = compute_group_channel(inputs, cfg, kinds=(kind,))
        scores[f"group_{kind}"] = llr[idxs]

    out = []
    for key, label in CHANNEL_LABELS:
        ci = _bootstrap_auc_ci(yy, scores[key], n_boot=n_boot, seed=seed)
        auc, low, high = ci["auc"], ci["ci_low"], ci["ci_high"]
        if auc is None or low is None:
            status, note = "undefined", "标签或通道分数没有方差，算不出 AUC"
        elif low <= 0.5 <= high:
            status, note = "no_signal", NO_SIGNAL_NOTE
        elif high < 0.5:
            status, note = "negative", "单变量 AUC 显著低于 0.5：训练期方向为负，不能正向使用"
        else:
            status, note = "positive", ""
        out.append({"channel": key, "label": label, "auc": auc,
                    "ci_low": low, "ci_high": high,
                    "crosses_random": low is not None and low <= 0.5 <= high,
                    "status": status, "note": note,
                    "n": int(yy.size), "n_pos": int(yy.sum())})
    return out


def evaluate(cfg: BankConfig, seed=42, null_controls=True, frames=None):
    """时间切分评测：训练窗口定权重，评估窗口只验一次。

    * 训练快照 = ``cutoff - 2*horizon``；训练标签 = 这个 24 个月窗口内的新增持有
      （流量，而不是存量客户），这样权重学的是"未来会不会买"。
    * 评估快照 = ``cutoff``；标签 = ``(cutoff, cutoff+horizon]`` 内的新增持有。
    * 特征只用快照之前的关系 / 归属 / 持有记录。
    """
    frames = read_tables(cfg) if frames is None else frames
    all_months = []
    for key, col in (("relations", "ts"), ("affiliations", "start_date"),
                     ("holdings", "start_date")):
        if col in frames[key].columns:
            all_months.extend([m for m in frames[key][col].map(parse_month).tolist()
                               if m is not None])
    max_month = max(all_months) if all_months else 2024 * 12
    horizon = int(cfg.horizon_months)
    cutoff_abs = parse_month(cfg.as_of) if cfg.as_of else max_month - horizon
    train_horizon = 2 * horizon          # 训练窗口更长，权重更稳
    train_abs = cutoff_abs - train_horizon
    train_cfg = dataclasses.replace(cfg, as_of=month_label_abs(train_abs))
    eval_cfg = dataclasses.replace(cfg, as_of=month_label_abs(cutoff_abs))

    y_train = _future_labels(frames, cfg.target_product, train_abs, train_horizon)
    y_future = _future_labels(frames, cfg.target_product, cutoff_abs, horizon)

    def fit_and_apply(frames_use):
        inp_tr = load_bank_inputs(train_cfg, frames_use)
        fitted = fit_model(inp_tr, train_cfg, y=y_train)
        inp_ev = load_bank_inputs(eval_cfg, frames_use)
        applied = apply_model(inp_ev, eval_cfg, fitted)
        return inp_ev, applied, fitted

    inputs, model, fitted = fit_and_apply(frames)
    cand = candidate_mask(inputs)
    y = y_future[cand]
    idxs = np.nonzero(cand)[0]

    def metrics(scores):
        return lift_metrics(y, np.asarray(scores, dtype=np.float64), pcts=(1, 5, 10))

    def inactive():
        """权重被置零的通道本轮不参与打分：如实报"不参与"，不输出反序 AUC。"""
        out = {"n_eval": int(y.size), "n_pos": int(y.sum()),
               "base_rate": round(float(y.mean()), 6) if y.size else 0.0,
               "auroc": None, "ap": None, "active": False, "note": CHANNEL_ZERO_NOTE}
        for p in (1, 5, 10):
            out[f"precision_{p}"] = None
            out[f"lift_{p}"] = None
            out[f"hits_{p}"] = None
            out[f"k_{p}"] = max(1, int(round(y.size * p / 100.0))) if y.size else 0
        return out

    def channel_arm(weight, scores):
        if weight <= 0:
            return inactive()
        out = metrics(scores)
        out["active"] = True
        out["note"] = ""
        return out

    w = model["weights"]
    contrib_self = w["self"] * model["z"][idxs, 0]
    contrib_path = w["path"] * model["z"][idxs, 1]
    contrib_group = w["group"] * model["z"][idxs, 2]
    rng = np.random.default_rng(seed)
    degree = np.asarray([len(inputs.adj[i]) for i in idxs], dtype=np.float64)

    arms = {
        "random": metrics(rng.random(idxs.size)),
        "degree_only": metrics(degree),
        "self_only": metrics(contrib_self),
        "path_only": channel_arm(w["path"], contrib_path),
        "group_only": channel_arm(w["group"], contrib_group),
        "full": metrics(model["score"][idxs]),
    }

    # 只保留组织口径（公司 + 行业）的群体分数，用于干净的归属零对照：
    # 打乱 affiliation 不会影响画像分组，所以必须把画像从这条臂里拿掉。
    org_llr, _, _ = compute_group_channel(inputs, eval_cfg, kinds=("company", "industry"))
    arms["org_only"] = metrics(org_llr[idxs])

    if null_controls:
        # 关系打乱：路径通道应塌到随机，群体通道应基本不受影响
        sh_rel = dict(frames)
        sh_rel["relations"] = shuffle_relation_table(frames["relations"], seed=seed + 1)
        inp_r, mod_r, _ = fit_and_apply(sh_rel)
        arms["full_relations_shuffled"] = metrics(mod_r["score"][idxs])
        arms["path_only_relations_shuffled"] = channel_arm(
            mod_r["weights"]["path"], mod_r["weights"]["path"] * mod_r["z"][idxs, 1])
        arms["group_only_relations_shuffled"] = channel_arm(
            mod_r["weights"]["group"], mod_r["weights"]["group"] * mod_r["z"][idxs, 2])
        org_r, _, _ = compute_group_channel(inp_r, eval_cfg, kinds=("company", "industry"))
        arms["org_only_relations_shuffled"] = metrics(org_r[idxs])

        # 组织归属打乱：组织口径应塌到随机，路径通道应基本不受影响
        sh_aff = dict(frames)
        sh_aff["affiliations"] = shuffle_membership_table(frames["affiliations"], seed=seed + 2)
        inp_a, mod_a, _ = fit_and_apply(sh_aff)
        arms["full_affiliations_shuffled"] = metrics(mod_a["score"][idxs])
        arms["group_only_affiliations_shuffled"] = channel_arm(
            mod_a["weights"]["group"], mod_a["weights"]["group"] * mod_a["z"][idxs, 2])
        arms["path_only_affiliations_shuffled"] = channel_arm(
            mod_a["weights"]["path"], mod_a["weights"]["path"] * mod_a["z"][idxs, 1])
        org_a, _, _ = compute_group_channel(inp_a, eval_cfg, kinds=("company", "industry"))
        arms["org_only_affiliations_shuffled"] = metrics(org_a[idxs])

    # 只有被置零的通道臂会带 active=False；其余臂统一补上字段，前端不必判空
    for m in arms.values():
        m.setdefault("active", True)
        m.setdefault("note", "")

    return {
        "cutoff": month_label_abs(cutoff_abs),
        "train_cutoff": month_label_abs(train_abs),
        "horizon_months": horizon,
        "target_product": cfg.target_product,
        "n_eval": int(idxs.size),
        "n_pos": int(y.sum()),
        "n_covered_excluded": int((inputs.covered_insured & inputs.eligible
                                   & ~inputs.holders).sum()),
        "base_rate": round(float(y.mean()), 6) if idxs.size else 0.0,
        "arms": arms,
        "channel_health": channel_health(inputs, eval_cfg, y_future, cand, model,
                                         seed=seed),
        "channels": {"weights": w,
                     "weights_raw": model.get("weights_raw", dict(w)),
                     "status": model.get("channel_status", {}),
                     "intercept": round(model["intercept"], 6),
                     "base_rate": round(model["base_rate"], 6)},
        "diagnostics": diagnostics(inputs, eval_cfg, model),
        "null_controls": {
            "relations_shuffled": "同一 rel_type 内随机重连 dst，保度数/类型/时间",
            "affiliations_shuffled": "同一 org_type 内随机置换 customer_id，保组织规模",
        },
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_weights(text):
    out = {}
    if not text:
        return out
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"关系权重格式应为 type=value，收到 {part}")
        k, v = part.split("=", 1)
        out[k.strip()] = float(v)
    return out


def add_mine_arguments(p):
    p.add_argument("--customers", required=True)
    p.add_argument("--relations", required=True)
    p.add_argument("--affiliations", required=True)
    p.add_argument("--holdings", required=True)
    p.add_argument("--target-product", default="INS_CI")
    p.add_argument("--out-dir", default="out")
    p.add_argument("--as-of", default=None, help="最晚可用日期，如 2023-12")
    p.add_argument("--max-hops", type=int, default=2)
    p.add_argument("--hop-decay", type=float, default=0.5)
    p.add_argument("--prior-strength", type=float, default=20.0)
    p.add_argument("--role-weights", default=None, help="type=value，逗号分隔")
    p.add_argument("--max-explain", type=int, default=500)
    p.add_argument("--top-paths", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--evaluate", action="store_true", help="跑时间切分 + 零对照评测")
    return p


def cfg_from_args(args) -> BankConfig:
    return BankConfig(
        customers=args.customers,
        relations=args.relations,
        affiliations=args.affiliations,
        holdings=args.holdings,
        target_product=args.target_product,
        out_dir=args.out_dir,
        as_of=args.as_of,
        max_hops=args.max_hops,
        hop_decay=args.hop_decay,
        prior_strength=args.prior_strength,
        role_weights={**BANK_ROLE_WEIGHTS, **parse_weights(args.role_weights)},
        max_explain=args.max_explain,
        top_paths=args.top_paths,
        seed=args.seed,
    )


def main(argv=None):
    args = add_mine_arguments(argparse.ArgumentParser(description="银行四表双通道挖掘")).parse_args(argv)
    cfg = cfg_from_args(args)
    if args.evaluate:
        res = evaluate(cfg, seed=args.seed)
        os.makedirs(cfg.out_dir, exist_ok=True)
        with open(os.path.join(cfg.out_dir, "evaluation.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        for arm, m in res["arms"].items():
            print(f"{arm:>26}  AUROC={m['auroc']:.4f}  Lift@5%={m['lift_5']:.2f}")
        return res
    return run(cfg)


if __name__ == "__main__":
    main()
