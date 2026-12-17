"""客户挖掘线的同群联邦最小实验：两家机构只交换 ``(n, h)`` 两个整数。

这不是 ``fkgb.kge`` 那条线。KGE 的联邦是"实体表共享、关系按机构切分、交换实体嵌入"；
这里处理的是**同群采纳通道**：每家机构本地有自己客户的公司/行业归属与近 12 个月新单，
只把"每个组的候选人数 n、其中近 12 个月新单人数 h"上报给服务器，合并后各自算收缩新单率。

三个场景（评测口径完全一致，都是同一批候选、同一批未来标签）：

* ``A_own_only``：只用自己机构的数据算 ``(n, h)``；
* ``B_counts_only``：两家各上报 ``(n, h)``，合并后算；**不传任何客户明细**；
* ``C_merged_detail``：两家明细直接合并成一张表（现实中不允许，只作上界参照）。

统计口径与 ``fkgb.mining.bank.compute_peer_channel`` 逐行一致：``rate = (h_loo + k*base)
/ (n_loo + k)``、``llr = logit(rate) - logit(base)``、``reliability = n_loo / (n_loo + k)``，
按可靠性加权平均；``base`` 是"成年客户池近 12 个月新单率"。因为该通道只依赖
``(n, h)`` 这两个**充分统计量**，B 与 C 在数学上应当逐位相等——本模块把这件事
当作**待检验的结论**而不是前提：C 的计数从合并后的明细表独立重算，再与 B 比对。

切分规则（两家虚拟机构）
------------------------
1. 取 ``as_of`` 时在岗公司（``org_type=company``、起止覆盖 as_of、取最晚 start）。
2. 雇主按在岗员工数降序累加，累计覆盖前 ``share_large``（默认 50%）员工的雇主归
   **机构 A（对公代发条线）**，其余归 **机构 B（零售长尾条线）**。
3. 每个客户按**自己的在岗公司**归户；没有在岗公司的客户（未成年、退休、无雇主关系）
   沿家庭单据跟随户内员工数最多的在岗成员所在机构，连不到任何在岗成员的归 B。
   于是**公司组在两家内部各自完整**（每家持有自己雇主的全员），**行业组跨两家**；
   家庭边则因为夫妻/亲子在不同机构被切开一部分——这是"把一张图切两半"的具体形态。

隐私边界
--------
交换载荷只有 ``(kind, group_id) -> (n, h)`` 与两个总数，没有客户号、没有明细。
模块内做四项可复核的检查：值全是整数且不含任何客户号；组内"谁买了"随机重排后载荷
逐字节不变；载荷字节数远小于明细表；小样本组（n 很小组）单独列出，说明未加噪。
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ..config import BankConfig
from ..eval.lift import lift_metrics
from .bank import (_future_labels, _s, candidate_mask, compute_peer_channel,
                   load_bank_inputs, month_label_abs, parse_month, read_tables)

KINDS = ("company", "industry")
KIND_LABELS = {"company": "同群·公司", "industry": "同群·行业"}
SCENARIOS = (("A_own_only", "A 只用自己明细"),
             ("B_counts_only", "B 只交换计数"),
             ("C_merged_detail", "C 合并明细（现实不允许，上界参照）"))
# 家庭连通块只看真正的亲属/共同账户单据；shared_address 是弱关系，不并户
HOUSEHOLD_EDGES = ("guardian", "joint_account", "co_borrower", "policyholder_insured")


# ---------------------------------------------------------------------------
# 切分：两家虚拟机构
# ---------------------------------------------------------------------------
def _active_company_at(frames, as_of_abs):
    """``as_of`` 时在岗公司：返回 {customer_id: (org_id, start_abs)}，同一人多条取最晚 start。"""
    aff = frames["affiliations"]
    start = aff["start_date"].map(parse_month)
    end = aff["end_date"].map(parse_month) if "end_date" in aff.columns else pd.Series(
        [None] * len(aff), index=aff.index, dtype=object)
    is_company = aff["org_type"].map(lambda v: _s(v).lower() == "company")
    keep = is_company & start.notna() & (start <= as_of_abs) & (end.isna() | (end >= as_of_abs))
    out = {}
    for (cid, org), s, ok in zip(aff[["customer_id", "org_id"]].itertuples(index=False),
                                 start, keep):
        if not ok:
            continue
        cid, org = _s(cid), _s(org)
        if not cid or not org:
            continue
        prev = out.get(cid)
        if prev is None or int(s) > prev[1]:
            out[cid] = (org, int(s))
    return out


def _households(frames, ids):
    """按亲属/共同账户单据把客户并成家庭；返回 {root: [customer_id, ...]}。"""
    parent = {cid: cid for cid in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    rel = frames["relations"]
    for src, dst, rt in zip(rel["src"], rel["dst"], rel["rel_type"]):
        if _s(rt) not in HOUSEHOLD_EDGES:
            continue
        s, d = _s(src), _s(dst)
        if s in parent and d in parent and s != d:
            union(s, d)
    comps = {}
    for cid in ids:
        comps.setdefault(find(cid), []).append(cid)
    return comps


def _age_at(frames, as_of_abs):
    cust = frames["customers"]
    birth = pd.to_numeric(cust["birth_year"], errors="coerce").fillna(1985).astype(int)
    return {_s(c): int(as_of_abs // 12 - b) for c, b in zip(cust["customer_id"], birth)}


def split_institutions(frames, as_of, share_large=0.5):
    """把客户拆成两家虚拟机构；返回分配结果与切分诊断（确定性、无随机 seed）。

    机构 A = 承载"员工数累计前 ``share_large``"的少量大雇主条线，机构 B = 其余雇主 +
    无在岗公司的客户。客户按自己的在岗公司归户，家属沿家庭单据跟随员工；因此两家在
    组织分布与家庭结构上不同（夫妻在不同机构开户会把一部分家庭切开）。
    """
    as_of_abs = parse_month(as_of)
    ids = [_s(c) for c in frames["customers"]["customer_id"]]
    ids = [c for c in ids if c]
    company_at = _active_company_at(frames, as_of_abs)

    staff = {}
    for cid, (org, _) in company_at.items():
        staff[org] = staff.get(org, 0) + 1
    total_staff = sum(staff.values())
    ranked = sorted(staff.items(), key=lambda kv: (-kv[1], kv[0]))
    large, cum = set(), 0
    for org, n in ranked:
        if cum < share_large * total_staff:
            large.add(org)
            cum += n

    income = {}
    for cid, band in zip(frames["customers"]["customer_id"],
                         pd.to_numeric(frames["customers"]["income_band"], errors="coerce")):
        income[_s(cid)] = float(band) if not pd.isna(band) else -1.0

    comps = _households(frames, ids)
    assign = {cid: ("A" if org in large else "B") for cid, (org, _) in company_at.items()}
    anchor_of = {}
    for members in comps.values():
        unassigned = [c for c in members if c not in assign]
        if not unassigned:
            continue
        employed = [c for c in members if c in assign]
        if employed:
            anchor = min(employed, key=lambda c: (-staff.get(company_at[c][0], 0),
                                                  -income.get(c, -1.0), c))
            inst = assign[anchor]
            anchor_of[anchor] = inst
        else:
            # 户内没有任何在岗员工（退休户、无雇主关系客户）：归零售条线的机构 B
            inst = "B"
        for c in unassigned:
            assign[c] = inst

    return {
        "as_of": as_of,
        "rule": (
            "as_of 在岗公司按员工数降序累计覆盖前 "
            f"{share_large:.0%} 员工的雇主 → 机构 A（对公代发条线）；其余雇主 → 机构 B（零售长尾）。"
            "客户按**自己的在岗公司**归户：大雇主员工 → A，其余 → B；没有在岗公司的客户（未成年、"
            "退休、无雇主关系）沿家庭单据（guardian/joint_account/co_borrower/policyholder_insured）"
            "跟随户内员工数最多的在岗成员所在机构，连不到任何在岗成员的归 B。"
            "因此公司组在两家内部各自完整，行业组跨两家。"
        ),
        "assign": assign,
        "large_companies": sorted(large),
        "n_companies": len(staff),
        "n_large_companies": len(large),
        "staff_covered_by_large": cum,
        "total_staff": total_staff,
        "company_at": company_at,
        "households": comps,
        "anchor_of": anchor_of,
    }


def _restrict_frames(frames, keep):
    keep = set(keep)
    cust = frames["customers"]
    rel = frames["relations"]
    rel_keep = [(_s(a) in keep) and (_s(b) in keep) for a, b in zip(rel["src"], rel["dst"])]
    return {
        "customers": cust[cust["customer_id"].map(_s).isin(keep)].reset_index(drop=True),
        "relations": rel[np.asarray(rel_keep, dtype=bool)].reset_index(drop=True),
        "affiliations": frames["affiliations"][
            frames["affiliations"]["customer_id"].map(_s).isin(keep)].reset_index(drop=True),
        "holdings": frames["holdings"][
            frames["holdings"]["customer_id"].map(_s).isin(keep)].reset_index(drop=True),
    }


def institution_diagnostics(frames, split, inst, as_of_abs):
    """一家机构看得到的客户画像：规模、组织分布、家庭结构、关系被切断的比例。"""
    assign = split["assign"]
    keep = {c for c, v in assign.items() if v == inst}
    age = _age_at(frames, as_of_abs)
    cust = frames["customers"]
    cust = cust[cust["customer_id"].map(_s).isin(keep)]
    if "has_minor_child" in cust.columns:
        minor = pd.to_numeric(cust["has_minor_child"], errors="coerce").fillna(0)
    else:
        minor = pd.Series([0] * len(cust))
    company_at = split["company_at"]
    comps_of_inst = {c: company_at[c][0] for c in keep if c in company_at}
    org_sizes = pd.Series(list(comps_of_inst.values())).value_counts()
    ind = frames["affiliations"]
    ind = ind[(ind["org_type"].map(lambda v: _s(v).lower()) == "industry")
              & (ind["customer_id"].map(_s).isin(keep))]
    ind_counts = ind["org_id"].map(_s).value_counts()
    rel = frames["relations"]
    total_edges = len(rel)
    within = sum(1 for a, b in zip(rel["src"], rel["dst"])
                 if _s(a) in keep and _s(b) in keep)
    return {
        "label": "机构 A（对公/大雇主条线）" if inst == "A" else "机构 B（小微与长尾条线）",
        "n_customers": int(len(keep)),
        "n_households": int(len({r for r, mem in split["households"].items()
                                 if assign[mem[0]] == inst})),
        "mean_age": round(float(np.mean([age[c] for c in keep])), 2) if keep else None,
        "share_age_60_plus": round(float(np.mean([age[c] >= 60 for c in keep])), 4) if keep else None,
        "share_has_minor_child": round(float(minor.mean()), 4) if len(minor) else None,
        "n_active_companies": int(org_sizes.size),
        "employees_per_company_median": (int(org_sizes.median()) if org_sizes.size else 0),
        "largest_company_share": (round(float(org_sizes.iloc[0] / max(len(comps_of_inst), 1)), 4)
                                  if org_sizes.size else None),
        "top_industries": [[str(k), int(v)] for k, v in ind_counts.head(3).items()],
        "n_industries": int(ind_counts.size),
        "relations_total": int(total_edges),
        "relations_within_institution": int(within),
        "relations_cut": int(total_edges - within),
        "relations_visible_share": round(float(within / max(total_edges, 1)), 4),
    }


# ---------------------------------------------------------------------------
# 计数上报与合并
# ---------------------------------------------------------------------------
def local_group_counts(inputs, kind):
    """本地 ``(n, h)``：n = 该组候选人（成年）人数，h = 其中近 12 个月新单人数。"""
    groups = {}
    for key, members in inputs.group_members.items():
        if key[0] != kind:
            continue
        arr = np.asarray(members, dtype=np.int64)
        groups[key[1]] = (int(arr.size), int(inputs.recent_holders[arr].sum()))
    n_eligible = int(inputs.eligible.sum())
    n_recent = int(inputs.recent_holders[inputs.eligible].sum())
    return {"groups": groups, "n_eligible": n_eligible, "n_recent": n_recent}


def merge_counts(payloads, kind):
    """服务器端合并：逐组求和 n、h；同时合并全局新单率的分子分母。"""
    groups, n_eligible, n_recent = {}, 0, 0
    for payload in payloads:
        n_eligible += int(payload["n_eligible"])
        n_recent += int(payload["n_recent"])
        for key, (n, h) in payload["groups"][kind].items():
            prev = groups.get(key, (0, 0))
            groups[key] = (prev[0] + int(n), prev[1] + int(h))
    return {"groups": groups, "n_eligible": n_eligible, "n_recent": n_recent}


def base_rate(counts):
    return float(counts["n_recent"]) / float(counts["n_eligible"]) if counts["n_eligible"] else 0.0


def peer_scores(inputs, cfg, stats, base):
    """公司、行业、合并（两条 LLR 直接相加）三个分数。"""
    out = {}
    for kind in KINDS:
        score, _, _ = compute_peer_channel(inputs, cfg, kind=kind,
                                          stats=stats[kind], base=base)
        out[kind] = score
    out["combined"] = out["company"] + out["industry"]
    return out


def mean_reliability(inputs, kind, stats):
    """候选人层面平均可靠性 ``n_loo/(n_loo+k)``：样本被切开多少的可解释刻度。"""
    k = float(inputs.cfg.prior_strength)
    vals = []
    for i in np.nonzero(inputs.eligible)[0]:
        rels = []
        for key in inputs.memberships[i]:
            if key[0] != kind:
                continue
            rec = stats[kind].get(key[1])
            if rec is None:
                continue
            n = int(rec[0])
            rels.append(max(n - 1, 0) / (max(n - 1, 0) + k))
        if rels:
            vals.append(sum(rels) / len(rels))
    return round(float(np.mean(vals)), 4) if vals else None


# ---------------------------------------------------------------------------
# 隐私与重叠检查
# ---------------------------------------------------------------------------
def build_payload(inst, counts_by_kind):
    """一份上报载荷：只有组计数，没有客户号、没有明细。"""
    return {
        "client": inst,
        "n_eligible": int(counts_by_kind["company"]["n_eligible"]),
        "n_recent": int(counts_by_kind["company"]["n_recent"]),
        "groups": {kind: {str(g): [int(n), int(h)]
                          for g, (n, h) in counts_by_kind[kind]["groups"].items()}
                   for kind in KINDS},
    }


def audit_payload(payloads, customer_ids, org_ids):
    """可复核的隐私边界检查（返回原始计数，不做结论修饰）。"""
    text = json.dumps(payloads, ensure_ascii=False)
    leaked = [cid for cid in customer_ids if cid in text]
    keys, numeric_ok = set(), True
    for payload in payloads:
        if not (isinstance(payload["n_eligible"], int) and isinstance(payload["n_recent"], int)):
            numeric_ok = False
        for kind in KINDS:
            keys |= set(payload["groups"][kind])
            for pair in payload["groups"][kind].values():
                if (not isinstance(pair, list) or len(pair) != 2
                        or not all(isinstance(v, int) and not isinstance(v, bool) for v in pair)):
                    numeric_ok = False
    return {
        "all_numeric_fields_are_ints": numeric_ok,
        "n_leaves": sum(2 + 2 * len(p["groups"][kind]) for p in payloads for kind in KINDS),
        "customer_ids_leaked": len(leaked),
        "leaked_examples": leaked[:5],
        "keys_are_org_ids_only": keys <= set(org_ids),
        "n_group_keys": len(keys),
        "bytes": len(text.encode("utf-8")),
        "text": text,
    }


def _log10_consistent_tables(counts):
    """在"只保留组内 n、h"的前提下，客户级明细有多少种等价可能（组内置换计数）。"""
    total = 0.0
    for groups in counts.values():
        for n, h in groups["groups"].values():
            if 0 <= h <= n:
                total += (math.lgamma(n + 1) - math.lgamma(h + 1)
                          - math.lgamma(n - h + 1)) / math.log(10.0)
    return total


def within_group_shuffle_stable(inputs, kind, seed=0):
    """把"谁买了"在组内随机重排，重算计数是否逐字节不变。"""
    rng = np.random.default_rng(seed)
    before = local_group_counts(inputs, kind)
    # 只重排"组内"谁买了；不属于任何组的客户保持不变，因此组计数与总数都应逐字节一致
    shuffled = inputs.recent_holders.copy()
    for key, members in inputs.group_members.items():
        if key[0] != kind:
            continue
        arr = np.asarray(members, dtype=np.int64)
        flags = inputs.recent_holders[arr]
        shuffled[arr] = flags[rng.permutation(flags.size)]
    original = inputs.recent_holders
    inputs.recent_holders = shuffled
    try:
        after = local_group_counts(inputs, kind)
    finally:
        inputs.recent_holders = original
    return before == after


# ---------------------------------------------------------------------------
# 指标
# ---------------------------------------------------------------------------
def _auc(y, score):
    y = np.asarray(y, dtype=np.int64)
    if y.size == 0 or y.min() == y.max():
        return None
    return float(roc_auc_score(y, score))


def _bootstrap_auc(y, score, n_boot=1000, seed=42):
    idx = np.arange(len(y))
    point = _auc(y, score)
    if point is None:
        return {"auc": None, "ci_low": None, "ci_high": None, "n_boot": 0}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(int(n_boot)):
        pick = rng.integers(0, idx.size, idx.size)
        a = _auc(y[pick], np.asarray(score)[pick])
        if a is not None:
            vals.append(a)
    if not vals:
        return {"auc": round(point, 6), "ci_low": None, "ci_high": None, "n_boot": 0}
    arr = np.asarray(vals)
    return {"auc": round(point, 6), "ci_low": round(float(np.percentile(arr, 2.5)), 6),
            "ci_high": round(float(np.percentile(arr, 97.5)), 6), "n_boot": len(vals)}


def _paired_bootstrap_diff(y, score_a, score_b, n_boot=1000, seed=42):
    """同一批候选上做配对 bootstrap：score_b − score_a 的 AUROC 差的 95% 区间。"""
    y = np.asarray(y, dtype=np.int64)
    point = _auc(y, score_b) - _auc(y, score_a)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(int(n_boot)):
        pick = rng.integers(0, y.size, y.size)
        yy = y[pick]
        if yy.size == 0 or yy.min() == yy.max():
            continue
        vals.append(_auc(yy, np.asarray(score_b)[pick]) - _auc(yy, np.asarray(score_a)[pick]))
    if not vals:
        return {"diff": round(point, 6), "ci_low": None, "ci_high": None, "n_boot": 0}
    arr = np.asarray(vals)
    return {"diff": round(point, 6), "ci_low": round(float(np.percentile(arr, 2.5)), 6),
            "ci_high": round(float(np.percentile(arr, 97.5)), 6), "n_boot": len(vals)}


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def run(data_dir, as_of=None, target_product="INS_CI", horizon=12, prior_strength=20.0,
        share_large=0.5, seed=42, n_boot=1000, out=None, verbose=True):
    """跑 A / B / C 三个场景，返回结果 dict（可选写入 ``out``）。"""
    data_dir = Path(data_dir)
    frames = read_tables(BankConfig(
        customers=str(data_dir / "customers.csv"),
        relations=str(data_dir / "relations.csv"),
        affiliations=str(data_dir / "affiliations.csv"),
        holdings=str(data_dir / "holdings.csv"),
        target_product=target_product,
        seed=seed,
    ))
    if as_of is None:
        months = []
        for key, col in (("relations", "ts"), ("affiliations", "start_date"),
                         ("holdings", "start_date")):
            if col in frames[key].columns:
                months.extend([m for m in frames[key][col].map(parse_month).tolist()
                               if m is not None])
        as_of = month_label_abs(max(months) - horizon)
    as_of_abs = parse_month(as_of)
    cutoff_abs = as_of_abs

    split = split_institutions(frames, as_of, share_large=share_large)
    assign = split["assign"]
    ids = [_s(c) for c in frames["customers"]["customer_id"]]
    if not all(ids) or len(set(ids)) != len(ids):
        raise ValueError("客户表 customer_id 必须非空且唯一")
    gindex = {cid: i for i, cid in enumerate(ids)}
    n_global = len(ids)

    cfg = BankConfig(customers="", relations="", affiliations="", holdings="",
                     target_product=target_product, as_of=as_of,
                     prior_strength=prior_strength, seed=seed)
    y_future = _future_labels(frames, target_product, cutoff_abs, horizon)

    inst_inputs, counts, cand_masks = {}, {}, {}
    for inst in ("A", "B"):
        keep = [c for c in ids if assign.get(c) == inst]
        fr = _restrict_frames(frames, keep)
        inp = load_bank_inputs(cfg, fr)
        inst_inputs[inst] = inp
        counts[inst] = {kind: local_group_counts(inp, kind) for kind in KINDS}
        mask = np.zeros(n_global, dtype=bool)
        pos = np.asarray([gindex[c] for c in inp.ids], dtype=np.int64)
        mask[pos] = candidate_mask(inp)
        cand_masks[inst] = mask

    # C：合并明细后的独立重算（不是把 B 的计数抄过来）
    pooled = load_bank_inputs(cfg, frames)
    pooled_counts = {kind: local_group_counts(pooled, kind) for kind in KINDS}
    pooled_cand = candidate_mask(pooled)

    merged = {kind: merge_counts([{"n_eligible": counts[i][kind]["n_eligible"],
                                   "n_recent": counts[i][kind]["n_recent"],
                                   "groups": {kind: counts[i][kind]["groups"]}}
                                  for i in ("A", "B")], kind)
              for kind in KINDS}
    merged_base = float(sum(counts[i]["company"]["n_recent"] for i in ("A", "B"))) / max(
        sum(counts[i]["company"]["n_eligible"] for i in ("A", "B")), 1)
    pooled_base = float(pooled.recent_holders[pooled.eligible].mean()) if pooled.eligible.any() else 0.0

    # 各场景分数（统一散射回全局客户顺序）
    scenario_scores = {key: {kind: np.full(n_global, np.nan) for kind in ("company", "industry", "combined")}
                       for key, _ in SCENARIOS}
    for inst in ("A", "B"):
        inp = inst_inputs[inst]
        pos = np.asarray([gindex[c] for c in inp.ids], dtype=np.int64)
        own = peer_scores(inp, cfg, {kind: counts[inst][kind]["groups"] for kind in KINDS},
                          base_rate(counts[inst]["company"]))
        shared = peer_scores(inp, cfg, {kind: merged[kind]["groups"] for kind in KINDS},
                             merged_base)
        for kind in ("company", "industry", "combined"):
            scenario_scores["A_own_only"][kind][pos] = own[kind]
            scenario_scores["B_counts_only"][kind][pos] = shared[kind]
    pos_all = np.asarray([gindex[c] for c in pooled.ids], dtype=np.int64)
    c_scores = peer_scores(pooled, cfg, {kind: pooled_counts[kind]["groups"] for kind in KINDS},
                           pooled_base)
    for kind in ("company", "industry", "combined"):
        scenario_scores["C_merged_detail"][kind][pos_all] = c_scores[kind]

    cand_all = np.zeros(n_global, dtype=bool)
    cand_all[pos_all] = pooled_cand
    # 两个机构的候选并集必须与合并明细的候选池逐位一致
    union_check = bool(np.array_equal(cand_all, cand_masks["A"] | cand_masks["B"]))
    y_all = np.asarray(y_future, dtype=np.int64)
    cand_idx = np.nonzero(cand_all)[0]

    # 每个场景 × 每个机构 × 每条通道：AUROC / CI / 名单质量
    per_scenario = {}
    for key, label in SCENARIOS:
        per_inst = {}
        for inst in ("A", "B"):
            idx = np.nonzero(cand_all & cand_masks[inst])[0]
            yy = y_all[idx]
            rec = {"n_eval": int(idx.size), "n_pos": int(yy.sum()),
                   "base_rate": round(float(yy.mean()), 6) if idx.size else 0.0, "channels": {}}
            for kind in ("company", "industry", "combined"):
                score = scenario_scores[key][kind][idx]
                ci = _bootstrap_auc(yy, score, n_boot=n_boot, seed=seed)
                lm = lift_metrics(yy, score, pcts=(1, 5, 10))
                rec["channels"][kind] = {
                    "auc": ci["auc"], "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                    "precision_1": lm.get("precision_1"), "lift_1": lm.get("lift_1"),
                    "precision_5": lm.get("precision_5"), "lift_5": lm.get("lift_5"),
                    "hits_5": lm.get("hits_5"), "k_5": lm.get("k_5"),
                }
            per_inst[inst] = rec
        per_scenario[key] = {"label": label, "per_institution": per_inst}

    # 配对差值（同一机构内、同一批候选）
    comparisons = {}
    for a_key, b_key, name in (("A_own_only", "B_counts_only", "B−A"),
                               ("B_counts_only", "C_merged_detail", "C−B"),
                               ("A_own_only", "C_merged_detail", "C−A")):
        comparisons[name] = {}
        for inst in ("A", "B"):
            idx = np.nonzero(cand_all & cand_masks[inst])[0]
            yy = y_all[idx]
            comparisons[name][inst] = {
                kind: _paired_bootstrap_diff(yy, scenario_scores[a_key][kind][idx],
                                             scenario_scores[b_key][kind][idx],
                                             n_boot=n_boot, seed=seed)
                for kind in ("company", "industry", "combined")
            }

    # B 与 C 的等价性（待检验的结论）
    eq_diff = {kind: float(np.max(np.abs(
        scenario_scores["B_counts_only"][kind][cand_idx]
        - scenario_scores["C_merged_detail"][kind][cand_idx]))) for kind in
        ("company", "industry", "combined")}
    stats_equal = all(merged[kind]["groups"] == pooled_counts[kind]["groups"] for kind in KINDS)
    base_equal = abs(merged_base - pooled_base) < 1e-12

    # 组被切开的程度：每家能看到多少个合并后的组、看到这些组多少成员
    fragmentation = {}
    for kind in KINDS:
        pooled_groups = pooled_counts[kind]["groups"]
        total_members = sum(n for n, _ in pooled_groups.values())
        per_inst = {}
        for inst in ("A", "B"):
            own_groups = counts[inst][kind]["groups"]
            visible = set(own_groups) & set(pooled_groups)
            per_inst[inst] = {
                "groups_pooled": len(pooled_groups),
                "groups_visible": len(visible),
                "groups_with_all_members": int(sum(
                    1 for g in visible if own_groups[g][0] == pooled_groups[g][0])),
                "member_share_of_visible_groups": round(
                    sum(own_groups[g][0] for g in visible) / max(total_members, 1), 4),
            }
        fragmentation[kind] = per_inst

    # 组织/家庭结构差异与切边
    diag = {inst: institution_diagnostics(frames, split, inst, as_of_abs) for inst in ("A", "B")}
    set_a = {c for c, v in assign.items() if v == "A"}
    set_b = {c for c, v in assign.items() if v == "B"}
    households = split["households"]
    mixed_households = sum(1 for members in households.values()
                           if len({assign[c] for c in members}) > 1)

    # 载荷与隐私
    payloads = [build_payload(inst, counts[inst]) for inst in ("A", "B")]
    org_ids = set(frames["affiliations"]["org_id"].map(_s))
    audit = audit_payload(payloads, ids, org_ids)
    customer_ids_leak = audit.pop("customer_ids_leaked")
    payload_text = audit.pop("text")
    shuffle_stable = {}
    for kind in KINDS:
        shuffle_stable[kind] = all(
            within_group_shuffle_stable(inst_inputs[inst], kind, seed=seed)
            for inst in ("A", "B"))
    small_groups = {}
    for kind in KINDS:
        groups = merged[kind]["groups"]
        small_groups[kind] = {
            "groups_n_lt_5": int(sum(1 for g in groups.values() if g[0] < 5)),
            "groups_n_eq_1": int(sum(1 for g in groups.values() if g[0] == 1)),
            "groups_n_eq_1_and_h_gt_0": int(sum(1 for g in groups.values()
                                              if g[0] == 1 and g[1] > 0)),
            "n_groups": len(groups),
        }
    audit.update({
        "customer_ids_leaked": customer_ids_leak,
        "identical_under_within_group_shuffle": shuffle_stable,
        "log10_consistent_customer_tables": round(
            sum(_log10_consistent_tables(counts[inst]) for inst in ("A", "B")), 1),
        "small_groups": small_groups,
        "no_noise_added": True,
    })
    sizes = {}
    for name in ("customers", "relations", "affiliations", "holdings"):
        p = data_dir / f"{name}.csv"
        sizes[name] = p.stat().st_size if p.exists() else None

    result = {
        "config": {
            "data_dir": str(data_dir), "as_of": as_of, "horizon_months": horizon,
            "target_product": target_product, "prior_strength": prior_strength,
            "share_large": share_large, "seed": seed, "n_boot": n_boot,
            "peer_score": "company LLR + industry LLR（不学组合权重；三场景同一口径）",
            "evaluation": "评估快照 = as_of；标签 = (as_of, as_of+horizon] 新增投保人身份",
        },
        "split": {
            "rule": split["rule"],
            "n_customers": n_global,
            "n_companies": split["n_companies"],
            "n_large_companies": split["n_large_companies"],
            "staff_total": split["total_staff"],
            "staff_covered_by_large": split["staff_covered_by_large"],
            "overlap": {
                "n_a": len(set_a), "n_b": len(set_b),
                "intersection": len(set_a & set_b),
                "union": len(set_a | set_b),
                "n_missing": n_global - len(set_a | set_b),
                "households_total": len(households),
                "households_mixed": mixed_households,
                "households_mixed_share": round(mixed_households / max(len(households), 1), 4),
            },
            "institutions": diag,
        },
        "exchange": {
            "protocol": "每家机构上报 (kind, group_id) -> [n, h] 与 n_eligible / n_recent 两个总数；"
                        "n = 该组成年候选人数，h = 其中近 12 个月目标产品新单人数。不上传客户号、"
                        "不上传关系/持有明细，也不上传自己客户名单。",
            "payload": json.loads(payload_text),
            "n_groups_by_kind": {kind: {inst: len(counts[inst][kind]["groups"]) for inst in ("A", "B")}
                                 for kind in KINDS},
            "audit": audit,
            "detail_table_bytes": sizes,
            "payload_bytes": len(payload_text.encode("utf-8")),
            "detail_bytes": sizes,
        },
        "scenarios": per_scenario,
        "comparisons": comparisons,
        "equivalence": {
            "max_abs_score_diff_B_vs_C": eq_diff,
            "merged_counts_equal_pooled_counts": bool(stats_equal),
            "merged_base_equal_pooled_base": bool(base_equal),
            "merged_base": round(merged_base, 8), "pooled_base": round(pooled_base, 8),
            "own_base": {inst: round(base_rate(counts[inst]["company"]), 8) for inst in ("A", "B")},
            "candidate_union_equals_pooled": union_check,
        },
        "fragmentation": fragmentation,
        "reliability": {
            "definition": "候选人层面平均 n_loo/(n_loo+20)：组被切开多少的可解释刻度",
            "by_scenario": {
                "A_own_only": {inst: {kind: mean_reliability(inst_inputs[inst], kind,
                                                             {kind: counts[inst][kind]["groups"]})
                                      for kind in KINDS} for inst in ("A", "B")},
                "B_counts_only": {inst: {kind: mean_reliability(inst_inputs[inst], kind,
                                                                {kind: merged[kind]["groups"]})
                                         for kind in KINDS} for inst in ("A", "B")},
                "C_merged_detail": {inst: {kind: mean_reliability(inst_inputs[inst], kind,
                                                                  {kind: pooled_counts[kind]["groups"]})
                                            for kind in KINDS} for inst in ("A", "B")},
            },
        },
        "data": {
            "n_candidates": int(cand_idx.size),
            "n_pos": int(y_all[cand_idx].sum()),
            "base_rate": round(float(y_all[cand_idx].mean()), 6) if cand_idx.size else 0.0,
        },
    }

    if verbose:
        print(f"split: A={len(set_a)} B={len(set_b)} overlap={result['split']['overlap']['intersection']}")
        for inst in ("A", "B"):
            d = diag[inst]
            print(f"  {inst}: companies={d['n_active_companies']} median_size="
                  f"{d['employees_per_company_median']} minor_child={d['share_has_minor_child']} "
                  f"age60+={d['share_age_60_plus']} cut_edges={d['relations_cut']}")
        for key, label in SCENARIOS:
            row = per_scenario[key]["per_institution"]
            print(f"  {label}: " + " | ".join(
                f"{inst} auc={row[inst]['channels']['combined']['auc']} "
                f"lift5={row[inst]['channels']['combined']['lift_5']}" for inst in ("A", "B")))
        print(f"  B vs C max|Δscore| = {eq_diff}, stats_equal={stats_equal}, base_equal={base_equal}")
        print(f"  payload {result['exchange']['payload_bytes']} bytes, "
              f"customer ids leaked={customer_ids_leak}, groups={audit['n_group_keys']}")

    if out is not None:
        out_path = Path(out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        if verbose:
            print(f"saved: {out_path}")
    return result


def render_report(result):
    """把结果 dict 渲染成实验报告（Markdown）。"""
    sp = result["split"]
    insts = sp["institutions"]
    lines = ["# 同群联邦最小实验（客户挖掘线）", ""]
    lines += [
        "两家虚拟机构、同一份 30,000 人合成四表，只比较**同群采纳通道**："
        "A 只用自己明细、B 只交换每组的 `(n, h)` 两个整数、C 把明细直接合并（现实不允许，只作上界）。",
        "",
        f"- 切分规则：{sp['rule']}",
        f"- 客户数 {sp['n_customers']}，A {sp['overlap']['n_a']} / B {sp['overlap']['n_b']}，"
        f"交集 {sp['overlap']['intersection']}，并集 {sp['overlap']['union']}；"
        f"跨两家的家庭 {sp['overlap']['households_mixed']} / {sp['overlap']['households_total']}"
        f"（{sp['overlap']['households_mixed_share']:.1%}，夫妻在不同机构开户的真实形态）",
        f"- 评估快照 {result['config']['as_of']}，候选 {result['data']['n_candidates']}、"
        f"正例 {result['data']['n_pos']}、基率 {result['data']['base_rate']:.2%}",
        "",
        "## 1. 两家的结构差异",
        "",
        "| 项 | 机构 A | 机构 B |",
        "|---|---:|---:|",
    ]
    for key, label in (("n_customers", "客户数"), ("n_households", "家庭数"),
                       ("mean_age", "平均年龄"), ("share_age_60_plus", "60 岁以上占比"),
                       ("share_has_minor_child", "有未成年子女占比"),
                       ("n_active_companies", "在岗公司数"),
                       ("employees_per_company_median", "公司员工数中位数"),
                       ("largest_company_share", "最大雇主员工占比"),
                       ("n_industries", "覆盖行业数"),
                       ("relations_within_institution", "可见关系边"),
                       ("relations_cut", "不可见（被切断）关系边"),
                       ("relations_visible_share", "可见关系边占比")):
        lines.append(f"| {label} | {insts['A'][key]} | {insts['B'][key]} |")
    lines += ["", "## 2. 三个场景（同群通道 AUROC / 名单质量）", "",
              "AUROC 的 95% 区间是候选池内 bootstrap；名单质量取该机构候选前 5%。", "",
              "| 场景 | 机构 | 候选/正例 | 公司 AUROC | 行业 AUROC | 合并 AUROC | 合并 Lift@5% | 合并 P@1% |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for key, label in SCENARIOS:
        row = result["scenarios"][key]["per_institution"]
        for inst in ("A", "B"):
            ch = row[inst]["channels"]
            lines.append(
                f"| {label} | {inst} | {row[inst]['n_eval']}/{row[inst]['n_pos']} | "
                f"{ch['company']['auc']} [{ch['company']['ci_low']}, {ch['company']['ci_high']}] | "
                f"{ch['industry']['auc']} [{ch['industry']['ci_low']}, {ch['industry']['ci_high']}] | "
                f"{ch['combined']['auc']} [{ch['combined']['ci_low']}, {ch['combined']['ci_high']}] | "
                f"{ch['combined']['lift_5']} | {ch['combined']['precision_1']} |")
    lines += ["", "## 3. 配对差值（同一机构、同一批候选，配对 bootstrap 95% 区间）", "",
              "| 对比 | 机构 | 公司 | 行业 | 合并 |", "|---|---|---:|---:|---:|"]
    for name, payload in result["comparisons"].items():
        for inst in ("A", "B"):
            cells = []
            for kind in ("company", "industry", "combined"):
                d = payload[inst][kind]
                cells.append(f"{d['diff']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]")
            lines.append(f"| {name} | {inst} | " + " | ".join(cells) + " |")
    eq = result["equivalence"]
    lines += ["", "## 4. B 与 C 的等价性（结论，不是前提）", "",
              f"- `max|B−C|` 分数差：公司 {eq['max_abs_score_diff_B_vs_C']['company']}、"
              f"行业 {eq['max_abs_score_diff_B_vs_C']['industry']}、"
              f"合并 {eq['max_abs_score_diff_B_vs_C']['combined']}",
              f"- 合并计数 == 合并明细计数：{eq['merged_counts_equal_pooled_counts']}；"
              f"合并基率 == 合并明细基率：{eq['merged_base_equal_pooled_base']} "
              f"（{eq['merged_base']} vs {eq['pooled_base']}）",
              f"- 两家各自基率：A {eq['own_base']['A']} / B {eq['own_base']['B']}；"
              f"合并后 {eq['merged_base']}",
              f"- 两家候选并集 == 合并明细候选池：{eq['candidate_union_equals_pooled']}",
              "", "## 4.1 组被切开多少", "",
              "| 通道 | 机构 | 合并后组数 | 可见组数 | 组成员完整（n 不变）的组数 | 可见组的成员份额 |",
              "|---|---|---:|---:|---:|---:|"]
    for kind in KINDS:
        for inst in ("A", "B"):
            f = result["fragmentation"][kind][inst]
            lines.append(f"| {KIND_LABELS[kind]} | {inst} | {f['groups_pooled']} | "
                         f"{f['groups_visible']} | {f['groups_with_all_members']} | "
                         f"{f['member_share_of_visible_groups']} |")
    lines += [
        "", "## 5. 交换内容与隐私边界", "",
        f"- 载荷 {result['exchange']['payload_bytes']} 字节，"
        f"{result['exchange']['audit']['n_group_keys']} 个组键；"
        f"数值字段全为整数：{result['exchange']['audit']['all_numeric_fields_are_ints']}；"
        f"含客户号：{result['exchange']['audit']['customer_ids_leaked']} 个；"
        f"键全部是组织 id：{result['exchange']['audit']['keys_are_org_ids_only']}",
        f"- 组内'谁买了'重排后载荷不变："
        f"{result['exchange']['audit']['identical_under_within_group_shuffle']}；"
        f"与这份载荷一致的客户级明细约 "
        f"10^{result['exchange']['audit']['log10_consistent_customer_tables']} 种",
        f"- 小样本组（未加噪）：{result['exchange']['audit']['small_groups']}",
        "", "## 6. 可靠性（n_loo/(n_loo+20)，候选人平均）", "",
        "| 场景 | 机构 | 公司 | 行业 |", "|---|---|---:|---:|",
    ]
    for key in ("A_own_only", "B_counts_only", "C_merged_detail"):
        for inst in ("A", "B"):
            r = result["reliability"]["by_scenario"][key][inst]
            lines.append(f"| {key} | {inst} | {r['company']} | {r['industry']} |")
    lines.append("")
    return "\n".join(lines)
