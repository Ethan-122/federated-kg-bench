#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""02 拼接：Santander 客户 ↔ Pokec 子图节点（地区规模分位 + 年龄段），
测量映射诱导的同配，并按 20% 身份覆盖生成两版关系图。

关键口径
--------
- 地区：不按地名硬对；把 Santander 省的客户规模与 Pokec kraj 的节点规模各自
  按规模分位切成 K 段，同一分位段即同一桶。
- 年龄：按公历年龄段（<18 / 18-24 / ... / 65+）分桶；Pokec 明显更年轻，
  桶容量不足时回退到同地区段最近年龄段，并记录回退量。
- 覆盖：随机 20% 客户为「身份已关联」客户；只有这些客户以 customer_id 身份
  进入关系图，其余客户在图中没有身份（其社交节点只作为匿名 P 节点出现在
  已关联客户的邻居里，不带持有标签）。这模拟银行身份解析覆盖率，而不是把
  真实度数裁掉。
- 版本 A：已关联客户保留 Pokec 原始度数（所有真实边都保留）。
- 版本 B：把边随机稀疏到图节点平均度≈0.5（Berka 量级），并保证每个已关联
  客户至少留 1 条边，使客户覆盖率仍≈20%。

输出
----
data/mapping/seed{n}.csv                客户 ↔ 节点映射及回退标记
data/engine/{version}/seg{1,2}/*.csv    引擎输入（主结果用 seed0）
results/splice_stats.json               同配、覆盖、度数统计
"""
from __future__ import annotations

import json
import os
import time
from collections import defaultdict

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
RESULTS = os.path.join(HERE, "results")
SANTANDER = os.path.abspath(os.path.join(HERE, "..", "..", "santander_cross_sell.csv"))
os.makedirs(os.path.join(DATA, "mapping"), exist_ok=True)
os.makedirs(RESULTS, exist_ok=True)

TARGET = "ind_recibo_ult1"          # 直接借记/票据代扣；见报告的目标选择说明
TARGET_NAME = "RECIBO"
N_CUST = 7434
COVERAGE = 0.20
REGION_STRATA = 5
AGE_BANDS = ["<18", "18-24", "25-34", "35-44", "45-54", "55-64", "65+"]
BAND_ORDER = {b: i for i, b in enumerate(AGE_BANDS)}
SEGMENTS = {"seg1": (8, 12), "seg2": (12, 16)}   # (as_of, window_end)，月序号 1..16
SEEDS = [0, 1, 2]
B_TARGET_DEGREE = 0.5


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def band_of(age):
    if not np.isfinite(age):
        return None
    if age < 18:
        return "<18"
    if age < 25:
        return "18-24"
    if age < 35:
        return "25-34"
    if age < 45:
        return "35-44"
    if age < 55:
        return "45-54"
    if age < 65:
        return "55-64"
    return "65+"


def quantile_strata(sizes: pd.Series, labels: pd.Series, k: int, rng) -> pd.Series:
    """地区规模分位对齐：每个地区占规模轴上一段区间，每个实体在区间内独立均匀落点，
    再按落点分位切 k 段。大省（Madrid）会横跨多个段，避免容量错配。"""
    s = sizes.sort_values(ascending=False).astype(float)
    total = float(s.sum())
    before = (s.cumsum() - s).to_dict()
    pos = {reg: float(before[reg]) / total for reg in s.index}
    width = {reg: float(s[reg]) / total for reg in s.index}

    def bucket(reg):
        q = pos[reg] + rng.random() * width[reg]
        return min(k - 1, int(q * k))

    return labels.map(bucket).astype(int)


def load_santander():
    df = pd.read_csv(SANTANDER, low_memory=False)
    df["fecha_dato"] = pd.to_datetime(df["fecha_dato"])
    months = sorted(df["fecha_dato"].unique())
    df["m"] = df["fecha_dato"].map({m: i + 1 for i, m in enumerate(months)})
    prod_cols = [c for c in df.columns if c.startswith("ind_") and
                 c not in ("ind_empleado", "ind_nuevo", "ind_actividad_cliente")]
    for c in prod_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    return df.sort_values(["ncodpers", "m"]), months, prod_cols


def state_matrix(df, col):
    p = df.pivot_table(index="ncodpers", columns="m", values=col, aggfunc="last")
    p = p.reindex(columns=range(1, 17))
    observed = p.notna()
    state = p.ffill(axis=1)
    return state, observed


def main():
    t0 = time.time()

    # ---------- 1. Santander 基础表 ----------
    log(f"读取 Santander：{SANTANDER}")
    df, months, prod_cols = load_santander()
    log(f"{len(df):,} 行，{df.ncodpers.nunique():,} 客户，{len(months)} 个月"
        f"（{pd.Timestamp(months[0]).date()} ~ {pd.Timestamp(months[-1]).date()}）")

    first = df.groupby("ncodpers").first().reindex(
        columns=["age", "nomprov", "sexo", "segmento"])
    first["age"] = pd.to_numeric(first["age"], errors="coerce")
    first["nomprov"] = first["nomprov"].fillna("UNKNOWN")
    first["age_band"] = first["age"].map(band_of)
    first["map_band"] = first["age_band"].fillna("35-44")   # 47 个缺年龄的客户按中位段映射
    log("客户年龄段分布：" + json.dumps(
        first["age_band"].value_counts().to_dict(), ensure_ascii=False))
    log("省客户数 top10：" + json.dumps(
        first["nomprov"].value_counts().head(10).to_dict(), ensure_ascii=False))

    target_state, target_obs = state_matrix(df, TARGET)
    ever = target_state.max(axis=1) == 1
    log(f"目标 {TARGET}：观察期内持有过 {int(ever.sum()):,} 人（{ever.mean():.3%}）")

    # ---------- 2. 子图 ----------
    nodes = pd.read_csv(os.path.join(DATA, "subgraph_nodes.csv"))
    edges = pd.read_csv(os.path.join(DATA, "subgraph_edges.csv"))
    assert len(nodes) == N_CUST
    node_ids = nodes["node_id"].to_numpy(np.int32)
    n_index = {int(n): i for i, n in enumerate(node_ids)}
    eu = edges["src"].map(n_index).to_numpy()
    ev = edges["dst"].map(n_index).to_numpy()
    assert not (np.isnan(eu).any() or np.isnan(ev).any())
    eu, ev = eu.astype(np.int32), ev.astype(np.int32)
    log(f"子图 {len(nodes):,} 节点 / {len(edges):,} 边")

    deg = np.bincount(np.concatenate([eu, ev]), minlength=N_CUST)
    nodes["degree"] = deg

    # ---------- 3. 分段状态 ----------
    seg_meta = {}
    for seg, (as_of, wend) in SEGMENTS.items():
        present = target_state.iloc[:, :as_of].notna().any(axis=1)
        holder = target_state[as_of].fillna(0).astype(int) == 1
        acquired = (target_state.iloc[:, as_of:wend].eq(1).any(axis=1)) & ~holder
        last_obs = target_obs.apply(lambda r: r[r].index.max() if r.any() else 0, axis=1)
        complete = last_obs >= wend
        seg_meta[seg] = {"as_of": int(as_of), "window_end": int(wend),
                         "present": present, "holder": holder,
                         "acquired": acquired, "complete": complete,
                         "last_obs": last_obs}
        log(f"{seg}: as_of={as_of} 窗口=({as_of},{wend}] 在场 {int(present.sum()):,}，"
            f"持有 {int((present & holder).sum()):,}，"
            f"窗口内新增 {int((present & acquired).sum()):,}，"
            f"随访完整 {int((present & complete).sum()):,}")

    def feature_table(as_of):
        snap = df[df["m"] <= as_of].groupby("ncodpers").last()
        prod_wo_target = [c for c in prod_cols if c != TARGET]
        snap["num_products"] = snap[prod_wo_target].sum(axis=1)
        snap["log_renta"] = np.log1p(pd.to_numeric(snap["renta"], errors="coerce"))
        snap["antiguedad_clip"] = pd.to_numeric(snap["antiguedad"], errors="coerce").clip(lower=0)
        snap["age"] = pd.to_numeric(snap["age"], errors="coerce")
        cols = ["age", "log_renta", "antiguedad_clip", "num_products",
                "ind_actividad_cliente", "indrel", "tipodom", "cod_prov",
                "sexo", "segmento", "indresi"]
        out = snap[cols].reset_index(drop=True)
        out.insert(0, "customer_id", [f"C{int(c)}" for c in snap.index])
        return out

    # ---------- 4. 逐 seed：映射 / 同配 / 覆盖 ----------
    seed_records, graphs = [], {}
    for seed in SEEDS:
        rng_map = np.random.default_rng(1000 + seed)
        rng_region = np.random.default_rng(500 + seed)
        nodes["stratum"] = quantile_strata(
            nodes["kraj"].value_counts(), nodes["kraj"], REGION_STRATA, rng_region)
        first["stratum"] = quantile_strata(
            first["nomprov"].value_counts(), first["nomprov"], REGION_STRATA, rng_region)
        cust_cells, node_cells = defaultdict(list), defaultdict(list)
        for cid, row in first.iterrows():
            cust_cells[(int(row["stratum"]), row["map_band"])].append(int(cid))
        for i, row in nodes.iterrows():
            node_cells[(int(row["stratum"]), row["age_band"])].append(i)

        assign, used_node = {}, np.zeros(N_CUST, dtype=bool)
        fallback = {"exact": 0, "same_stratum_age_rank": 0, "other": 0}
        left_cust = []
        for key in sorted(cust_cells):
            cs, ns = list(cust_cells[key]), list(node_cells.get(key, []))
            rng_map.shuffle(cs)
            rng_map.shuffle(ns)
            m = min(len(cs), len(ns))
            for c, n in zip(cs[:m], ns[:m]):
                assign[c] = n
                used_node[n] = True
                fallback["exact"] += 1
            left_cust.extend(cs[m:])

        leftover_nodes = defaultdict(list)
        for key, ns in node_cells.items():
            for n in ns:
                if not used_node[n]:
                    leftover_nodes[key[0]].append(n)
        leftover_cust = defaultdict(list)
        for c in left_cust:
            leftover_cust[int(first.loc[c, "stratum"])].append(c)

        unmatched = []
        for st in sorted(set(leftover_cust) | set(leftover_nodes)):
            cs = leftover_cust.get(st, [])
            ns = leftover_nodes.get(st, [])
            cs.sort(key=lambda c: np.nan_to_num(first.loc[c, "age"], nan=39.0))
            ns.sort(key=lambda n: float(nodes.loc[n, "age"]))
            m = min(len(cs), len(ns))
            for c, n in zip(cs[:m], ns[:m]):
                assign[c] = n
                used_node[n] = True
                fallback["same_stratum_age_rank"] += 1
            unmatched.extend(cs[m:])
        if unmatched:
            rest = [n for ns in leftover_nodes.values() for n in ns if not used_node[n]]
            rest.sort(key=lambda n: float(nodes.loc[n, "age"]))
            unmatched.sort(key=lambda c: np.nan_to_num(first.loc[c, "age"], nan=39.0))
            assert len(rest) == len(unmatched), "节点池不足，无法完成映射"
            for c, n in zip(unmatched, rest):
                assign[c] = n
                used_node[n] = True
                fallback["other"] += 1
        assert len(assign) == N_CUST and used_node.all()

        mp = pd.DataFrame({
            "customer_id": list(assign.keys()),
            "node_id": [int(node_ids[assign[c]]) for c in assign],
        })
        mp["cust_age"] = mp["customer_id"].map(first["age"])
        mp["cust_age_band"] = mp["customer_id"].map(first["age_band"])
        mp["cust_prov"] = mp["customer_id"].map(first["nomprov"])
        mp["cust_stratum"] = mp["customer_id"].map(first["stratum"])
        mp["node_age"] = mp["node_id"].map(nodes.set_index("node_id")["age"])
        mp["node_age_band"] = mp["node_id"].map(nodes.set_index("node_id")["age_band"])
        mp["node_kraj"] = mp["node_id"].map(nodes.set_index("node_id")["kraj"])
        mp["node_stratum"] = mp["node_id"].map(nodes.set_index("node_id")["stratum"])
        mp["exact_bucket"] = ((mp["cust_stratum"] == mp["node_stratum"]) &
                              (mp["cust_age_band"] == mp["node_age_band"]))
        mp = mp.sort_values("customer_id").reset_index(drop=True)
        mp.to_csv(os.path.join(DATA, "mapping", f"seed{seed}.csv"), index=False,
                  encoding="utf-8-sig")
        log(f"seed{seed} 映射：精确 {fallback['exact']:,}，同地区段年龄秩对齐 "
            f"{fallback['same_stratum_age_rank']:,}，跨地区段回退 {fallback['other']:,}")

        # 节点 -> 客户
        cust_of_node = np.empty(N_CUST, dtype=np.int64)
        for c, n in assign.items():
            cust_of_node[n] = c
        node_band = nodes["age_band"].to_numpy()
        node_st = nodes["stratum"].to_numpy()
        cust_band = np.array([first.loc[c, "age_band"] for c in cust_of_node],
                             dtype=object)
        cust_st = np.array([int(first.loc[c, "stratum"]) for c in cust_of_node])
        exact_by_cust = dict(zip(mp["customer_id"].astype(int), mp["exact_bucket"]))
        exact_node = np.array([bool(exact_by_cust[c]) for c in cust_of_node])
        node_holder = {seg: np.array([bool(seg_meta[seg]["holder"].get(c, False))
                                      for c in cust_of_node]) for seg in SEGMENTS}

        def rates(bb, ss, hh):
            return (float(np.mean(bb[eu] == bb[ev])),
                    float(np.mean(ss[eu] == ss[ev])),
                    float(np.mean(hh[eu] & hh[ev])),
                    float(np.mean(hh[eu] ^ hh[ev])))

        homophily = {}
        for seg in SEGMENTS:
            obs_node = rates(node_band, node_st, node_holder[seg])
            obs_cust = rates(cust_band, cust_st, node_holder[seg])
            edge_ex = exact_node[eu] & exact_node[ev]
            eu_e, ev_e = eu[edge_ex], ev[edge_ex]

            def rates_ex(bb, ss, hh):
                return (float(np.mean(bb[eu_e] == bb[ev_e])),
                        float(np.mean(ss[eu_e] == ss[ev_e])),
                        float(np.mean(hh[eu_e] & hh[ev_e])),
                        float(np.mean(hh[eu_e] ^ hh[ev_e])))
            obs_ex = rates_ex(cust_band, cust_st, node_holder[seg])
            base = float(node_holder[seg].mean())
            rng_p = np.random.default_rng(900 + seed)
            perm_b, perm_s, perm_h = [], [], []
            for _ in range(200):
                perm = rng_p.permutation(N_CUST)
                pb, ps, ph = cust_band[perm], cust_st[perm], node_holder[seg][perm]
                perm_b.append(float(np.mean(pb[eu] == pb[ev])))
                perm_s.append(float(np.mean(ps[eu] == ps[ev])))
                perm_h.append(float(np.mean(ph[eu] & ph[ev])))
            vb = pd.Series(cust_band).value_counts(normalize=True)
            vs = pd.Series(cust_st).value_counts(normalize=True)
            exp_b = float((vb ** 2).sum())
            exp_s = float((vs ** 2).sum())
            exp_h = base * base
            homophily[seg] = {
                "base_holder_rate": round(base, 4),
                "node_attr": {"same_age_band": round(obs_node[0], 4),
                              "same_region_stratum": round(obs_node[1], 4),
                              "both_holder": round(obs_node[2], 4),
                              "one_holder": round(obs_node[3], 4)},
                "cust_attr": {"same_age_band": round(obs_cust[0], 4),
                              "same_region_stratum": round(obs_cust[1], 4),
                              "both_holder": round(obs_cust[2], 4),
                              "one_holder": round(obs_cust[3], 4)},
                "random_permutation": {
                    "same_age_band_mean": round(float(np.mean(perm_b)), 4),
                    "same_age_band_sd": round(float(np.std(perm_b)), 4),
                    "same_region_stratum_mean": round(float(np.mean(perm_s)), 4),
                    "same_region_stratum_sd": round(float(np.std(perm_s)), 4),
                    "both_holder_mean": round(float(np.mean(perm_h)), 5),
                    "both_holder_sd": round(float(np.std(perm_h)), 5),
                },
                "analytic_random": {"same_age_band": round(exp_b, 4),
                                    "same_region_stratum": round(exp_s, 4),
                                    "both_holder": round(exp_h, 5)},
                "assortativity_lift": {
                    "same_age_band": round(obs_cust[0] / exp_b, 3) if exp_b else None,
                    "same_region_stratum": round(obs_cust[1] / exp_s, 3) if exp_s else None,
                    "both_holder": round(obs_cust[2] / exp_h, 3) if exp_h else None,
                },
                "exact_subset": {
                    "n_edges": int(edge_ex.sum()),
                    "same_age_band": round(obs_ex[0], 4),
                    "same_region_stratum": round(obs_ex[1], 4),
                    "both_holder": round(obs_ex[2], 4),
                    "one_holder": round(obs_ex[3], 4),
                },
            }

        # 覆盖抽样（独立 RNG）
        rng_cov = np.random.default_rng(2000 + seed)
        linked = rng_cov.choice(np.arange(N_CUST),
                                size=int(round(COVERAGE * N_CUST)), replace=False)
        lm = np.zeros(N_CUST, dtype=bool)
        lm[linked] = True
        keep = lm[eu] | lm[ev]
        eA_u, eA_v = eu[keep], ev[keep]
        n_target_edges = int(round(B_TARGET_DEGREE * N_CUST / 2))
        incident = defaultdict(list)
        for i, (u, v) in enumerate(zip(eA_u, eA_v)):
            if lm[u]:
                incident[int(u)].append(i)
            if lm[v]:
                incident[int(v)].append(i)
        rng_thin = np.random.default_rng(3000 + seed)
        chosen = set()
        for n in linked:
            if incident.get(int(n)):
                chosen.add(int(rng_thin.choice(incident[int(n)])))
        remaining = np.array([i for i in range(len(eA_u)) if i not in chosen], dtype=np.int64)
        rng_thin.shuffle(remaining)
        chosen.update(int(i) for i in remaining[:max(0, n_target_edges - len(chosen))])
        cidx = np.array(sorted(chosen), dtype=np.int64)
        eB_u, eB_v = eA_u[cidx], eA_v[cidx]

        def edge_stats(eu_, ev_):
            d_all = np.bincount(np.concatenate([eu_, ev_]), minlength=N_CUST)
            d_cust = np.zeros(N_CUST, dtype=np.int64)
            np.add.at(d_cust, eu_[lm[eu_]], 1)
            np.add.at(d_cust, ev_[lm[ev_]], 1)
            return {
                "n_edges": int(len(eu_)),
                "mean_degree_graph_nodes": round(float(d_all.mean()), 3),
                "mean_degree_customers": round(float(d_cust.mean()), 3),
                "mean_degree_linked": round(float(d_cust[linked].mean()), 3),
                "median_degree_linked": float(np.median(d_cust[linked])),
                "p99_degree_linked": float(np.percentile(d_cust[linked], 99)),
                "max_degree_linked": int(d_cust[linked].max()),
                "coverage_customers": round(float((d_cust[linked] > 0).mean() * len(linked)
                                                  / N_CUST), 4),
                "coverage_linked": round(float((d_cust[linked] > 0).mean()), 4),
                "nodes_with_edge": int((d_all > 0).sum()),
                "edge_types": {
                    "C-C": int(np.sum(lm[eu_] & lm[ev_])),
                    "C-P": int(np.sum(lm[eu_] ^ lm[ev_])),
                },
            }

        statsA, statsB = edge_stats(eA_u, eA_v), edge_stats(eB_u, eB_v)
        coverage_seg = {}
        for seg in SEGMENTS:
            present_c = np.array([bool(seg_meta[seg]["present"].get(c, False))
                                  for c in cust_of_node])
            holder_c = node_holder[seg]
            coverage_seg[seg] = {
                "customers_present": int(present_c.sum()),
                "linked_present": int((present_c & lm).sum()),
                "coverage_present": round(float((present_c & lm).sum()
                                                / max(int(present_c.sum()), 1)), 4),
                "visible_holders": int((present_c & lm & holder_c).sum()),
                "all_holders": int((present_c & holder_c).sum()),
                "candidate_pool": int((present_c & ~holder_c).sum()),
                "candidate_pool_linked": int((present_c & ~holder_c & lm).sum()),
            }

        seed_records.append({
            "seed": seed, "fallback": fallback, "homophily": homophily,
            "coverage": coverage_seg,
            "version_A_original_degree": statsA,
            "version_B_berka_sparse": statsB,
        })
        graphs[seed] = {"A": (eA_u, eA_v), "B": (eB_u, eB_v), "linked": linked}
        log(f"seed{seed} A: 边 {statsA['n_edges']:,}，已关联客户平均度 "
            f"{statsA['mean_degree_linked']}，客户覆盖 {statsA['coverage_customers']}; "
            f"B: 边 {statsB['n_edges']:,}，图节点平均度 "
            f"{statsB['mean_degree_graph_nodes']}，客户覆盖 {statsB['coverage_customers']}")

    # ---------- 5. 写标签与引擎输入（3 个 seed 都写，主结果取 seed0） ----------
    labels_dir = os.path.join(DATA, "labels")
    os.makedirs(labels_dir, exist_ok=True)
    for seg in SEGMENTS:
        lab = pd.DataFrame({
            "customer_id": [f"C{int(c)}" for c in target_state.index],
            "present": seg_meta[seg]["present"].to_numpy(),
            "holder_at_as_of": seg_meta[seg]["holder"].to_numpy(),
            "acquired": seg_meta[seg]["acquired"].to_numpy(),
            "complete_followup": seg_meta[seg]["complete"].to_numpy(),
            "last_observed_month": seg_meta[seg]["last_obs"].to_numpy(),
        })
        lab.to_csv(os.path.join(labels_dir, f"{seg}.csv"), index=False, encoding="utf-8-sig")

    for seed in SEEDS:
        mp = pd.read_csv(os.path.join(DATA, "mapping", f"seed{seed}.csv"))
        cust_ids = mp["customer_id"].astype(int).to_numpy()
        # 关系表里的端点是「子图节点下标」，这里建立 下标 -> 客户 的映射
        rev = {n_index[int(n)]: int(c) for c, n in zip(mp["customer_id"], mp["node_id"])}
        linked = graphs[seed]["linked"]
        lm = np.zeros(N_CUST, dtype=bool)
        lm[linked] = True

        def write_engine(version_key, e_u, e_v):
            version = "A_original_degree" if version_key == "A" else "B_berka_sparse"

            def name(n):
                c = rev.get(int(n))
                return f"C{c}" if (c is not None and lm[n]) else f"P{int(node_ids[n])}"

            rel = pd.DataFrame({"src": [name(n) for n in e_u],
                                "dst": [name(n) for n in e_v],
                                "rel_type": "friend"})
            for seg, (as_of, wend) in SEGMENTS.items():
                outdir = os.path.join(DATA, "engine", f"seed{seed}", version, seg)
                os.makedirs(outdir, exist_ok=True)
                feats = feature_table(as_of)
                feats.to_csv(os.path.join(outdir, "customers.csv"), index=False,
                             encoding="utf-8-sig")
                rel.to_csv(os.path.join(outdir, "relations.csv"), index=False,
                           encoding="utf-8-sig")
                # holdings 的 date 只是「截至 as_of 是否持有」的编码：0=持有，99=未持有；
                # 引擎的 --as-of 过滤后，训练正例严格等于 as_of 当月状态，而不是「曾经持有」。
                holder_now = seg_meta[seg]["holder"]
                hold = [{"customer_id": f"C{cid}", "product": TARGET_NAME,
                         "date": 0 if bool(holder_now.get(cid, False)) else 99}
                        for cid in cust_ids]
                pd.DataFrame(hold).to_csv(os.path.join(outdir, "holdings.csv"),
                                          index=False, encoding="utf-8-sig")
                meta = {"version": version, "segment": seg, "as_of": as_of,
                        "window_end": wend, "target": TARGET, "target_name": TARGET_NAME,
                        "mapping_seed": seed, "coverage_seed": 2000 + seed,
                        "n_relations": int(len(rel)), "n_linked": int(len(linked)),
                        "n_customers_features": int(len(feats)),
                        "n_holdings_rows": int(len(hold))}
                with open(os.path.join(outdir, "meta.json"), "w", encoding="utf-8") as f:
                    json.dump(meta, f, ensure_ascii=False, indent=2)
            log(f"seed{seed} 写出 {version}：关系 {len(rel):,} 行")

        write_engine("A", *graphs[seed]["A"])
        write_engine("B", *graphs[seed]["B"])

    # ---------- 6. 汇总 ----------
    summary = {
        "target": TARGET, "target_name": TARGET_NAME,
        "target_prevalence_ever": round(float(ever.mean()), 4),
        "n_customers": N_CUST, "months_observed": len(months),
        "month_labels": [str(pd.Timestamp(m).date()) for m in months],
        "segments": {k: {"as_of": v[0], "window_end": v[1]} for k, v in SEGMENTS.items()},
        "region_strata": {"k": REGION_STRATA,
                          "method": "地区规模分位对齐：每个地区占规模轴一段，实体在区间内均匀落点后按分位切段"},
        "exact_bucket_note": "精确桶=同一地区分位段且同一公历年龄段；其余按同地区段年龄秩对齐",
        "age_band_customers": first["age_band"].value_counts().to_dict(),
        "age_band_nodes": nodes["age_band"].value_counts().to_dict(),
        "per_seed": seed_records,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(RESULTS, "splice_stats.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    log(f"完成，用时 {summary['runtime_seconds']}s")


if __name__ == "__main__":
    main()
