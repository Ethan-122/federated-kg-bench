"""合成客户画像 / 关系表 / 持有表生成器（关系信号强度可调）。

防止循环论证的关键设计
----------------------
1. 每个客户有一个隐藏财富 z，以及一个所属群体（家庭 / 公司 / 俱乐部），群体有隐藏效应 g。
2. 目标产品的持有由一条潜在指数决定：
   latent = 1.10*z + 1.60*g + 0.80*eps，**从不读取任何邻居的持有状态**。
   邻居之所以有用，是因为双方共享同一个 g（共同原因），而不是因为持有被复制。
3. 客户自身特征 x 只由 z 生成（不含 g），所以自身特征天然看不到群体效应，
   关系侧的信息与自身特征互补——这正是多跳关系架构要检验的场景。
4. 关系边由「同群体的存根优先配对」生成，rho 控制同群体配对强度：rho=0 随机连边，
   rho=1 几乎全部边落在同群体内。每个 rho 使用**完全相同的度数序列**。
5. 度数独立于 z 与 g 生成，因此「只用度数」这条基线在本数据上没有可利用信号，
   增益若有，只能来自关系的语义结构。

分期采纳（workbench demo 数据用）
--------------------------------
持有日期是一个离散时间采纳过程：自身特征（z）与群体隐效应（g）决定潜在指数，
关系暴露（邻居 latent 的加权均值）进入采纳指数，逐月抽伯努利决定首次购买月份；
关系表 ts 取 [1, min(两端购买月份)]，因此不会出现"先有购买、后有连接"的时序泄漏。
弱 / 中 / 强三档只改 rho（0.20 / 0.60 / 0.95），其余随机流与种子完全相同。

复用
----
``fkgb.synth.assortative``：expit、build_simple_graph（固定度数 + 同配建图）、make_portfolio。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .assortative import build_simple_graph, expit, make_portfolio

GROUP_KINDS = ("family", "company", "club")
KIND_TO_REL = {"family": "family", "company": "colleague", "club": "friend"}
CROSS_REL = "acquaintance"
N_OTHER_PRODUCTS = 8
OTHER_PRODUCTS = [f"P{i + 1}" for i in range(N_OTHER_PRODUCTS)]
TARGET_PRODUCT = "TARGET"
FEATURE_COLS = ["income_idx", "aum_idx", "activity_idx", "tenure_idx", "digital_idx"]

# 分期采纳与三档演示参数
HORIZON_MONTHS = 24          # 采纳窗口：1..24 月
TIER_RHOS = {"weak": 0.20, "medium": 0.60, "strong": 0.95}
TIER_LABELS = {"weak": "弱关系", "medium": "中关系", "strong": "强关系"}
ADOPTION_PEER_LAMBDA = 0.8   # 关系暴露在采纳指数里的权重
ADOPTION_KAPPA = 0.5         # 采纳指数对月度风险的斜率
ADOPTION_TIME_TREND = 0.09   # 月度风险的全局时间趋势（越往后越容易买）
PEER_WEIGHTS = {"acquaintance": 0.4}   # 跨群体熟人只算弱暴露；其余关系默认 1.0




def make_population(seed, n=20000, n_groups=1000, target_rate=0.05, train_frac=0.5):
    """生成一个合成总体（不含边）。所有随机流按 seed 分离。"""
    rng = np.random.default_rng(seed * 1000 + 101)

    logz = rng.normal(0.0, 1.0, n)

    # 群体：近似等规模；群体种类决定成员之间默认的关系类型
    group = rng.integers(0, n_groups, n)
    group_kind = rng.choice(np.array(GROUP_KINDS), size=n_groups)
    group_eff = rng.normal(0.0, 1.5, n_groups)

    # 自身特征：只由 z 生成，故意不含群体效应 g
    loadings = np.array([0.90, 0.75, 0.60, 0.45, 0.35])
    noise_sd = np.array([0.80, 0.90, 1.00, 1.15, 1.25])
    X = (logz[:, None] * loadings[None, :]
         + rng.normal(0.0, 1.0, (n, len(loadings))) * noise_sd[None, :])

    # 标签：自己的 z + 群体的 g + 独立噪声；b0 二分校准到目标正例率
    eps = rng.normal(0.0, 1.0, n)
    latent = 1.10 * logz + 1.60 * group_eff[group] + 0.80 * eps
    lo, hi = -20.0, 5.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if expit(mid + latent).mean() < target_rate:
            lo = mid
        else:
            hi = mid
    b0 = 0.5 * (lo + hi)
    p = expit(b0 + latent)
    y = rng.binomial(1, p).astype(np.int8)

    # 度数：独立于 z 与群体；每个 rho 共用同一序列
    deg = 1 + rng.poisson(1.2, n)
    deg = np.minimum(deg, 12).astype(np.int64)
    if int(deg.sum()) % 2 == 1:
        deg[int(rng.integers(n))] += 1

    # 群体内的排序键（用于存根配对）：群体编号 + 少量抖动
    sort_score = (group + rng.random(n) * 0.999) / max(n_groups, 1)

    # 其他产品的持有（复用既有 make_portfolio）
    holdings_other = make_portfolio(logz, np.random.default_rng(seed * 1000 + 103))

    # 训练/评估切分：评估侧的目标产品持有一律不出现在持有表里（模拟"未来购买"）
    split_rng = np.random.default_rng(seed * 1000 + 107)
    is_train = split_rng.random(n) < train_frac

    segment = np.where(logz + rng.normal(0, 0.4, n) > 1.0, "private",
                       np.where(logz + rng.normal(0, 0.4, n) > -0.2, "affluent", "mass"))
    region = np.array([f"R{i + 1}" for i in rng.integers(0, 10, n)])

    return {
        "n": n, "logz": logz, "X": X.astype(np.float32), "y": y, "deg": deg,
        "group": group, "group_kind": group_kind, "group_eff": group_eff,
        "sort_score": sort_score, "holdings_other": holdings_other,
        "is_train": is_train, "segment": segment, "region": region,
        "latent": latent, "p": p, "target_rate": float(y.mean()),
    }


def _pair_stubs(local, edge_set, n, rng):
    """把一组存根两两配对；跳过自环与重复边，配不上的返回为剩余。"""
    local = list(local)
    rng.shuffle(local)
    edges, pending = [], []
    i = 0
    while i < len(local):
        u = int(local[i])
        i += 1
        found = -1
        key = None
        for j in range(i, len(local)):
            v = int(local[j])
            if v == u:
                continue
            a, b = (u, v) if u < v else (v, u)
            k = a * n + b
            if k in edge_set:
                continue
            found, key = j, k
            break
        if found < 0:
            pending.append(u)
            continue
        edges.append((u, int(local[found])))
        edge_set.add(key)
        local[i], local[found] = local[found], local[i]
        i += 1
    return edges, pending


def build_edges(pop, rho, seed):
    """按固定度数序列建边：每条存根以概率 rho 在本群体内配对，其余跨群体配对。

    rho=0 全部跨群体（随机配对），rho=1 几乎全部落在同群体内。
    每条边的两个端点各消耗一个存根，所以每个节点的度数严格保持不变。
    """
    n = pop["n"]
    group = pop["group"]
    rng = np.random.default_rng(seed * 100000 + int(round(rho * 100)) + 3)

    stubs_by_group = {}
    for node, d in enumerate(pop["deg"]):
        stubs_by_group.setdefault(int(group[node]), []).extend([node] * int(d))

    edges, edge_set, leftover = [], set(), []
    for g, ss in stubs_by_group.items():
        rng.shuffle(ss)
        k = int(round(rho * len(ss) / 2.0)) * 2
        inner, rest = ss[:k], ss[k:]
        e, pend = _pair_stubs(inner, edge_set, n, rng)
        edges.extend(e)
        leftover.extend(rest)
        leftover.extend(pend)

    rng.shuffle(leftover)
    e2, pend2 = _pair_stubs(leftover, edge_set, n, rng)
    edges.extend(e2)
    # 兜底：只剩一个存根时允许一条重边，保证度数不被悄悄改掉
    if len(pend2) == 1:
        u = pend2[0]
        v = int(rng.integers(0, n))
        while v == u:
            v = int(rng.integers(0, n))
        edges.append((u, v))

    eu = np.asarray([e[0] for e in edges], dtype=np.int64)
    ev = np.asarray([e[1] for e in edges], dtype=np.int64)
    same = group[eu] == group[ev]
    kinds = pop["group_kind"][group[eu]]
    rel = np.where(same, np.array([KIND_TO_REL[k] for k in kinds]), CROSS_REL)
    stats = {
        "edges": int(eu.size),
        "same_group_rate": float(np.mean(same)),
        "unpaired_leftover": int(len(pend2)),
        "dup_edges": int(eu.size - len(edge_set)),
    }
    return eu, ev, rel, stats


def build_rewired_edges(pop, rel_types, seed):
    """零对照：保留每个节点度数、保留各关系类型的边数，但把两端随机重连。

    直接复用 relation_sensitivity 的 build_simple_graph（rho=0 即随机配对），
    再对关系类型序列做一次置换，使各类型的边数也与原图一致。
    """
    n = pop["n"]
    eu, ev, dup_fb, self_fb, loops = build_simple_graph(
        pop["deg"], pop["sort_score"], 0.0, np.random.default_rng(seed * 100000 + 90001), n
    )
    rng = np.random.default_rng(seed * 100000 + 90002)
    rel = rng.permutation(np.asarray(rel_types))[: eu.size]
    stats = {
        "edges": int(eu.size), "same_group_rate": float(np.mean(pop["group"][eu] == pop["group"][ev])),
        "dup_fallback": int(dup_fb), "self_fallback": int(self_fb),
        "self_loops_removed": int(loops),
    }
    return eu, ev, rel, stats


def _peer_exposure(eu, ev, rel_types, latent, n):
    """每个客户的关系暴露 = 邻居 latent 的加权均值（按 1 + 权重和 收缩，孤立客户为 0）。"""
    w = np.asarray([PEER_WEIGHTS.get(str(rt), 1.0) for rt in rel_types], dtype=np.float64)
    num = np.zeros(n, dtype=np.float64)
    den = np.zeros(n, dtype=np.float64)
    np.add.at(num, eu, w * latent[ev])
    np.add.at(num, ev, w * latent[eu])
    np.add.at(den, eu, w)
    np.add.at(den, ev, w)
    return num / (1.0 + den), den


def simulate_staged_adoption(pop, eu, ev, rel_types, seed, target_rate=0.05):
    """离散时间分期采纳：自身特征（latent）+ 关系暴露共同决定月度风险。

    返回 (month, stats)：month=0 表示 24 个月内没有购买。
    """
    n = pop["n"]
    latent = pop["latent"]
    exposure, peer_degree = _peer_exposure(eu, ev, rel_types, latent, n)
    eta = latent + ADOPTION_PEER_LAMBDA * exposure

    months = np.arange(1, HORIZON_MONTHS + 1, dtype=np.float64)
    trend = ADOPTION_TIME_TREND * (months - 0.5 * (HORIZON_MONTHS + 1))

    def adoption_prob(a0):
        h = expit(a0 + ADOPTION_KAPPA * eta[:, None] + trend[None, :])
        return 1.0 - np.prod(1.0 - h, axis=1)

    # 校准截距：让"24 个月内购买"的期望比例等于 target_rate
    lo, hi = -40.0, 20.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if adoption_prob(mid).mean() < target_rate:
            lo = mid
        else:
            hi = mid
    a0 = 0.5 * (lo + hi)

    hazard = expit(a0 + ADOPTION_KAPPA * eta[:, None] + trend[None, :])
    rng = np.random.default_rng(seed * 1000 + 211)
    adopted = rng.random((n, HORIZON_MONTHS)) < hazard
    ever = adopted.any(axis=1)
    month = np.where(ever, adopted.argmax(axis=1) + 1, 0).astype(np.int64)

    buyers = month > 0
    stats = {
        "horizon_months": HORIZON_MONTHS,
        "peer_lambda": ADOPTION_PEER_LAMBDA,
        "kappa": ADOPTION_KAPPA,
        "time_trend": ADOPTION_TIME_TREND,
        "intercept": round(float(a0), 4),
        "target_rate": target_rate,
        "adoption_rate": round(float(buyers.mean()), 6),
        "n_buyers": int(buyers.sum()),
        "median_month": float(np.median(month[buyers])) if buyers.any() else None,
        "exposure_sd": round(float(exposure.std()), 4),
        "peer_degree_mean": round(float(peer_degree.mean()), 4),
        "month_histogram": {str(m): int((month == m).sum()) for m in range(1, HORIZON_MONTHS + 1)},
    }
    return month, stats


def relation_ts(eu, ev, month, seed, as_of=HORIZON_MONTHS):
    """关系建立月份：不超过两端各自的首次购买月份，因此不会出现"先买后连"。

    未购买的一方视为在观察期末（as_of）之前都还没有购买，上限取 as_of。
    """
    rng = np.random.default_rng(seed * 1000 + 307)
    cap_u = np.where(month[eu] > 0, month[eu], as_of)
    cap_v = np.where(month[ev] > 0, month[ev], as_of)
    cap = np.maximum(1, np.minimum(cap_u, cap_v)).astype(np.int64)
    ts = np.floor(rng.random(cap.size) * cap) + 1
    return np.minimum(ts, as_of).astype(np.int64)


def write_csvs(pop, eu, ev, rel_types, out_dir, as_of=12, target_rows="train_only",
               months=None, rel_ts=None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = pop["n"]
    ids = [f"C{i:05d}" for i in range(n)]

    cust = pd.DataFrame({"customer_id": ids})
    for j, col in enumerate(FEATURE_COLS):
        cust[col] = np.round(pop["X"][:, j], 4)
    cust["segment"] = pop["segment"]
    cust["region"] = pop["region"]
    cust.to_csv(out / "customers.csv", index=False, encoding="utf-8-sig")

    write_relations(eu, ev, rel_types, ids, out / "relations.csv", as_of, ts=rel_ts)

    rows_id, rows_prod, rows_date = [], [], []
    hold = pop["holdings_other"]
    # 分期采纳时，其他产品的购买月份不晚于目标产品的购买月份（先买别的，再买 TARGET）
    buy_cap = None if months is None else np.maximum(months, 1)
    for j, prod in enumerate(OTHER_PRODUCTS):
        sel = np.where(hold[:, j] == 1)[0]
        rows_id.extend(ids[i] for i in sel)
        rows_prod.extend([prod] * sel.size)
        if buy_cap is None:
            rows_date.extend(np.random.default_rng(100 + j).integers(1, 25, sel.size).tolist())
        else:
            u = np.random.default_rng(100 + j).random(sel.size)
            rows_date.extend((np.floor(u * buy_cap[sel]) + 1).astype(int).tolist())
    # 目标产品持有：demo 写完整购买流水（含"未来"月份，回测自己按截止日截断）；
    # 默认只写训练侧客户，把评估客户的持有当作隐藏的未来事实（run_eval 用）。
    if target_rows == "all" and months is not None:
        sel = np.where(months > 0)[0]
        dates = months[sel]
    else:
        sel = np.where((pop["y"] == 1) & pop["is_train"])[0]
        dates = np.random.default_rng(999).integers(1, 25, sel.size)
    rows_id.extend(ids[i] for i in sel)
    rows_prod.extend([TARGET_PRODUCT] * sel.size)
    rows_date.extend(int(d) for d in dates)
    pd.DataFrame({"customer_id": rows_id, "product": rows_prod, "date": rows_date}).to_csv(
        out / "holdings.csv", index=False, encoding="utf-8-sig"
    )

    pd.DataFrame({
        "customer_id": ids,
        "y": pop["y"],
        "split": np.where(pop["is_train"], "train", "eval"),
    }).to_csv(out / "truth.csv", index=False, encoding="utf-8-sig")


def write_relations(eu, ev, rel_types, ids, path, as_of=12, ts=None):
    if ts is None:
        ts = np.random.default_rng(7).integers(1, as_of + 1, eu.size)
    pd.DataFrame({
        "src": [ids[i] for i in eu],
        "dst": [ids[i] for i in ev],
        "rel_type": rel_types,
        "ts": ts,
    }).to_csv(path, index=False, encoding="utf-8-sig")


def generate(seed, rho, out_dir, n=20000, n_groups=1000, target_rate=0.05,
             train_frac=0.5, write_rewired=True, staged_adoption=False, tier=None):
    pop = make_population(seed, n=n, n_groups=n_groups, target_rate=target_rate, train_frac=train_frac)
    eu, ev, rel, gstats = build_edges(pop, rho, seed)

    months = None
    rel_ts = None
    astats = None
    if staged_adoption:
        months, astats = simulate_staged_adoption(pop, eu, ev, rel, seed, target_rate)
        pop["y"] = (months > 0).astype(np.int8)
        pop["adopt_month"] = months
        pop["target_rate"] = float(pop["y"].mean())
        rel_ts = relation_ts(eu, ev, months, seed)

    write_csvs(
        pop, eu, ev, rel, out_dir,
        as_of=HORIZON_MONTHS if staged_adoption else 12,
        target_rows="all" if staged_adoption else "train_only",
        months=months, rel_ts=rel_ts,
    )
    meta = {
        "seed": seed, "rho": rho, "n": n, "n_groups": n_groups,
        "target_rate": pop["target_rate"],
        "n_holders_train": int(((pop["y"] == 1) & pop["is_train"]).sum()),
        "n_holders_eval": int(((pop["y"] == 1) & ~pop["is_train"]).sum()),
        "n_eval": int((~pop["is_train"]).sum()),
        "graph": gstats,
        "deg_mean": float(pop["deg"].mean()),
        "group_size_mean": float(n / n_groups),
        "holdings_mode": "full_ledger" if staged_adoption else "train_only",
    }
    if tier is not None:
        meta["tier"] = tier
        meta["tier_label"] = TIER_LABELS.get(tier, tier)
    if astats is not None:
        meta["adoption"] = astats
    if write_rewired:
        eu2, ev2, rel2, rstats = build_rewired_edges(pop, rel, seed)
        ts2 = relation_ts(eu2, ev2, months, seed) if staged_adoption else None
        write_relations(eu2, ev2, rel2, [f"C{i:05d}" for i in range(n)],
                        Path(out_dir) / "relations_rewired.csv", ts=ts2)
        meta["rewired_graph"] = rstats
    with open(Path(out_dir) / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta



