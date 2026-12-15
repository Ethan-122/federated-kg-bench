#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""01 图侧：Pokec 全图核对 + 7,434 节点 BFS 子图 + 拓扑保真核对。

输入
----
data/pokec/soc-pokec-relationships.txt.gz   SNAP soc-pokec，30,622,564 行有向边
data/pokec/soc-pokec-profiles.txt.gz        1,632,803 行画像（无表头）

输出
----
data/subgraph_edges.csv   子图内部全部真实边（无向、去重、无自环）
data/subgraph_nodes.csv   子图节点属性（age / age_band / gender / region）
results/graph_stats.json  全图 vs 子图的度数、聚类、路径长度
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
POKEC = os.path.join(DATA, "pokec")
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)

N_NODES_FULL = 1_632_803
TARGET_N = 7434
BFS_SEED = 20261214
BASE = 2_000_000  # 节点 id < 2,000,000，用于把无向边编码成单整数

AGE_BANDS = [(0, 17, "<18"), (18, 24, "18-24"), (25, 34, "25-34"),
             (35, 44, "35-44"), (45, 54, "45-54"), (55, 64, "55-64"),
             (65, 200, "65+")]
KRAJ_KEEP = ["bratislavsky kraj", "trnavsky kraj", "trenciansky kraj",
             "nitriansky kraj", "zilinsky kraj", "banskobystricky kraj",
             "presovsky kraj", "kosicky kraj", "ceska republika", "zahranicie"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def age_band(age):
    if age is None or not np.isfinite(age):
        return None
    for lo, hi, name in AGE_BANDS:
        if lo <= age <= hi:
            return name
    return None


def main():
    t0 = time.time()

    # ---------- 1. 边 ----------
    log("读取关系文件 ...")
    rel = pd.read_csv(os.path.join(POKEC, "soc-pokec-relationships.txt.gz"),
                      sep="\t", header=None, names=["u", "v"],
                      dtype={"u": np.int32, "v": np.int32})
    log(f"有向行 {len(rel):,}")
    assert rel.u.min() >= 1 and max(rel.u.max(), rel.v.max()) <= N_NODES_FULL
    assert int((rel.u == rel.v).sum()) == 0

    a = np.minimum(rel.u, rel.v).to_numpy(np.int64)
    b = np.maximum(rel.u, rel.v).to_numpy(np.int64)
    key = np.unique(a * BASE + b)
    del a, b
    eu = (key // BASE).astype(np.int32)
    ev = (key % BASE).astype(np.int32)
    del key
    log(f"去重后无向边 {eu.size:,}（互惠重复 {len(rel) - eu.size:,} 行）")

    full_deg = np.bincount(np.concatenate([eu, ev]).astype(np.int64),
                           minlength=N_NODES_FULL + 1)[1:]
    nz = full_deg[full_deg > 0]
    log(f"全图节点 {nz.size:,}，平均度 {full_deg.mean():.3f}，中位 {np.median(nz):.0f}，"
        f"p99 {np.percentile(nz, 99):.0f}，最大 {nz.max():,}")

    # ---------- 2. 画像 ----------
    log("读取画像 ...")
    prof = pd.read_csv(os.path.join(POKEC, "soc-pokec-profiles.txt.gz"),
                       sep="\t", header=None, usecols=[0, 3, 4, 7],
                       names=["node", "gender", "region", "age"],
                       dtype={"node": np.int32, "gender": str, "region": str, "age": str},
                       quoting=3, on_bad_lines="warn")
    prof["age_n"] = pd.to_numeric(prof["age"], errors="coerce")
    prof["kraj"] = (prof["region"].fillna("").str.split(",").str[0]
                    .str.strip().str.lower())
    prof.loc[~prof["kraj"].isin(KRAJ_KEEP), "kraj"] = None
    prof["age_band"] = prof["age_n"].map(age_band)
    prof["age_ok"] = prof["age_n"].between(14, 90)
    eligible = prof["age_ok"] & prof["kraj"].notna()
    log(f"画像 {len(prof):,} 行；年龄 14–90 且地区可识别 {int(eligible.sum()):,}")
    log("地区分布：" + json.dumps(prof["kraj"].value_counts().to_dict(), ensure_ascii=False))

    # ---------- 3. BFS 子图 ----------
    log("构建 CSR ...")
    rows = np.concatenate([eu, ev]).astype(np.int32)
    cols = np.concatenate([ev, eu]).astype(np.int32)
    graph = sp.csr_matrix((np.ones(rows.size, dtype=np.int8), (rows, cols)),
                          shape=(N_NODES_FULL + 1, N_NODES_FULL + 1))
    graph.sort_indices()
    indptr, indices = graph.indptr, graph.indices

    ok = np.zeros(N_NODES_FULL + 1, dtype=bool)
    ok[prof.loc[eligible, "node"].to_numpy()] = True
    rng = np.random.default_rng(BFS_SEED)
    cand = np.nonzero(ok[1:] & (full_deg >= 5))[0] + 1
    seed = int(rng.choice(cand))
    log(f"BFS 起点 {seed}（度 {full_deg[seed - 1]}）")

    visited = np.zeros(N_NODES_FULL + 1, dtype=bool)
    visited[seed] = True
    order = [seed]
    head = 0
    while head < len(order) and len(order) < TARGET_N:
        u = order[head]
        head += 1
        nb = indices[indptr[u]:indptr[u + 1]]
        take = nb[ok[nb] & ~visited[nb]]
        for v in take:
            if len(order) >= TARGET_N:
                break
            visited[v] = True
            order.append(int(v))
    if len(order) < TARGET_N:
        raise RuntimeError(f"BFS 只找到 {len(order)} 个可映射节点")
    sel = np.zeros(N_NODES_FULL + 1, dtype=bool)
    sel[np.asarray(order)] = True
    log(f"子图节点 {len(order):,}，BFS 展开轮次 {head:,}")

    keep = sel[eu] & sel[ev]
    su, sv = eu[keep], ev[keep]
    sub_nodes = np.asarray(order, dtype=np.int32)
    log(f"子图内部真实边 {su.size:,}")

    sub_deg = np.bincount(np.concatenate([su, sv]).astype(np.int64),
                          minlength=N_NODES_FULL + 1)
    sdeg = sub_deg[sub_nodes]
    log(f"子图平均度 {sdeg.mean():.2f}，中位 {np.median(sdeg):.0f}，"
        f"p99 {np.percentile(sdeg, 99):.0f}，最大 {sdeg.max():,}")

    # ---------- 4. 子图度数 / 聚类 / 路径 ----------
    # 先用节点 id 压缩到 0..TARGET_N-1
    idmap = -np.ones(N_NODES_FULL + 1, dtype=np.int32)
    idmap[sub_nodes] = np.arange(sub_nodes.size)
    si = idmap[su]
    sj = idmap[sv]
    sg = sp.csr_matrix((np.ones(si.size, dtype=np.int8), (si, sj)),
                       shape=(sub_nodes.size, sub_nodes.size))
    sg = sg + sg.T
    sg.data[:] = 1
    sg.sort_indices()

    # 局部聚类：对每个节点数邻居之间的边
    edge_set = set((min(u, v), max(u, v)) for u, v in zip(si.tolist(), sj.tolist()))
    ci = sg.indptr
    cj = sg.indices
    clus = []
    tri_pairs = 0
    for u in range(sub_nodes.size):
        nb = cj[ci[u]:ci[u + 1]]
        d = nb.size
        if d < 2:
            continue
        nb_set = set(nb.tolist())
        e_nb = 0
        for i in range(d):
            a_i = int(nb[i])
            for b_j in nb[i + 1:]:
                b_j = int(b_j)
                if (a_i, b_j) in edge_set or (b_j, a_i) in edge_set:
                    e_nb += 1
        clus.append(2.0 * e_nb / (d * (d - 1)))
        tri_pairs += d * (d - 1) // 2
    avg_clus_sub = float(np.mean(clus)) if clus else 0.0
    tris_sub = sum(1 for _ in ())  # 占位，下面用 transitivity 公式
    # 三角形数：每条边的共同邻居求和 / 3
    common_sum = 0
    for u, v in edge_set:
        ku, kv = cj[ci[u]:ci[u + 1]], cj[ci[v]:ci[v + 1]]
        common_sum += int(np.intersect1d(ku, kv, assume_unique=True).size)
    tris_sub = common_sum // 3
    trans_sub = 3 * tris_sub / tri_pairs if tri_pairs else 0.0
    log(f"子图平均局部聚类 {avg_clus_sub:.4f}，全局传递性 {trans_sub:.4f}，三角 {tris_sub:,}")

    # 子图平均最短路（抽样 800 个源点，scipy BFS）
    rng2 = np.random.default_rng(BFS_SEED + 1)
    src = rng2.choice(sub_nodes.size, size=min(800, sub_nodes.size), replace=False)
    dmat = shortest_path(sg, unweighted=True, directed=False, indices=src)
    finite = dmat[np.isfinite(dmat) & (dmat > 0)]
    sub_pl = float(finite.mean())
    log(f"子图平均最短路 {sub_pl:.3f}（800 源点，{finite.size:,} 对）")

    # ---------- 5. 全图聚类 / 路径（抽样） ----------
    full_csr = graph[1:, 1:]
    full_csr.sort_indices()
    fi, fj = full_csr.indptr, full_csr.indices
    # 全局传递性：抽 5000 条边数共同邻居
    sample_e = rng2.choice(eu.size, size=min(5000, eu.size), replace=False)
    common = []
    for k in sample_e:
        u, v = int(eu[k]) - 1, int(ev[k]) - 1
        ku, kv = fj[fi[u]:fi[u + 1]], fj[fi[v]:fi[v + 1]]
        common.append(int(np.intersect1d(ku, kv, assume_unique=True).size))
    mean_common = float(np.mean(common))
    triples_full = float(np.sum(full_deg * (full_deg - 1) / 2.0))
    tris_full = mean_common * eu.size / 3.0
    trans_full = 3.0 * tris_full / triples_full
    log(f"全图抽样全局传递性 {trans_full:.4f}（SNAP 官方 0.1094）")

    # 全图平均最短路：20 个随机源点
    src_full = rng2.choice(N_NODES_FULL, size=20, replace=False)
    d_full = shortest_path(full_csr, unweighted=True, directed=False, indices=src_full)
    fin = d_full[np.isfinite(d_full) & (d_full > 0)]
    full_pl = float(fin.mean())
    log(f"全图平均最短路 {full_pl:.3f}（20 源点，{fin.size:,} 对）")

    # ---------- 6. 落盘 ----------
    nodes = prof.loc[prof["node"].isin(sub_nodes),
                     ["node", "age_n", "age_band", "gender", "kraj"]].copy()
    nodes = nodes.rename(columns={"node": "node_id", "age_n": "age"})
    nodes = nodes.set_index("node_id").loc[sub_nodes].reset_index()
    nodes.to_csv(os.path.join(DATA, "subgraph_nodes.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame({"src": su, "dst": sv}).to_csv(
        os.path.join(DATA, "subgraph_edges.csv"), index=False, encoding="utf-8-sig")

    stats = {
        "source": {
            "relationship_url": "https://snap.stanford.edu/data/soc-pokec-relationships.txt.gz",
            "profile_url": "https://snap.stanford.edu/data/soc-pokec-profiles.txt.gz",
            "relationship_sha256": "1A23E0EC8A4E497752125F6B3F01696FEA7FCDB696FA61D1E822FAF4D0D69B14",
            "profile_sha256": "D4C6B0151CFA3571A7864EA12B06A7C5367E33ECBFE20358CF5420D76E40BAD9",
            "snap_official": {"nodes": 1632803, "directed_edges": 30622564,
                              "avg_clustering": 0.1094, "diameter": 11,
                              "effective_diameter_90pct": 5.2},
        },
        "full_graph": {
            "nodes_with_edges": int(nz.size),
            "directed_rows": int(len(rel)),
            "unique_undirected_edges": int(eu.size),
            "reciprocal_duplicate_rows": int(len(rel) - eu.size),
            "degree_mean": round(float(full_deg.mean()), 4),
            "degree_median": float(np.median(nz)),
            "degree_p99": float(np.percentile(nz, 99)),
            "degree_max": int(nz.max()),
            "global_transitivity_sampled": round(trans_full, 4),
            "avg_path_length_20src": round(full_pl, 4),
        },
        "subgraph": {
            "target_n": TARGET_N,
            "bfs_seed": BFS_SEED,
            "start_node": seed,
            "n_nodes": int(len(order)),
            "n_edges": int(su.size),
            "degree_mean": round(float(sdeg.mean()), 4),
            "degree_median": float(np.median(sdeg)),
            "degree_p99": float(np.percentile(sdeg, 99)),
            "degree_max": int(sdeg.max()),
            "avg_local_clustering": round(avg_clus_sub, 4),
            "global_transitivity": round(trans_sub, 4),
            "triangles": int(tris_sub),
            "avg_path_length_800src": round(sub_pl, 4),
            "age_band_counts": nodes["age_band"].value_counts().to_dict(),
            "region_counts": nodes["kraj"].value_counts().to_dict(),
        },
        "runtime_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(RESULTS, "graph_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    log(f"写出 {RESULTS}/graph_stats.json，用时 {stats['runtime_seconds']}s")


if __name__ == "__main__":
    main()
