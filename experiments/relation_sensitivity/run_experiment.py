#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
关系强度敏感性实验（纯合成，不依赖外部数据）

核心问题
--------
关系两端客户"有多像"，要到什么程度，基于关系的邻域特征才会真正提升名单命中率（Lift@5%）？

设计要点
--------
1. 20,000 个客户，隐藏财富 z ~ N(0,1)（等价于重尾的对数正态财富）。
2. 5 个可观测行为特征 x = loading * z + 噪声；y 由 z 经 logistic + 独立噪声生成，正例率约 3.5%。
3. 关系边按同配性参数 rho 生成：rho=0 随机连边，rho 越大两端 z 越接近。
   每一档 rho 使用完全相同的度数序列（按配置模型/存根配对实现），保证度数分布一致。
4. 关键约束：rho 只作用于隐藏 z，绝不直接作用于 x 或 y。因此 y 与边在给定 z 下条件独立，
   邻域特征只能通过"邻居行为 -> 邻居 z -> 同配性 -> 自身 z"这条链路获得信息。
5. 四个对照臂：
   A: 仅自身行为特征
   B: A + 纯结构标量（度数、log 度数），零邻域聚合
   C: B + 邻域聚合（邻居行为的均值/最大值/最小值/标准差）
   D: 与 C 同构，但边随机重连、完整保留每个节点的度数（零对照）
6. rho 从 0 到 0.9，步长 0.1，每档 3 个 seed。
7. 冷启动：同一合成总体中划出 40% 客户，行为特征只保留 0-1 个，其余置为缺失；
   用同一套 rho 网格重跑，观察曲线是否左移、临界点是否降低。
8. 口径映射：由同一隐藏 z 额外生成产品组合，统计每条边两端的产品重合度/余弦相似度，
   给出 rho 与企业可回答口径的对照表（映射关系，不是等价关系）。

用法
----
    py run_experiment.py --out-dir .

产物
----
    results/results.json          全量结果（逐 seed、聚合、临界点）
    results/per_seed_metrics.csv  逐 seed 逐 rho 的四臂指标
    results/per_seed_deltas.csv   逐 seed 逐 rho 的增量
    results/tables.md             报告用汇总表
    results/curve_dlift5.png      横轴 rho、纵轴 ΔLift@5% 的三线图
    logs/run.log                  运行日志
"""

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import xgboost as xgb
from PIL import Image, ImageDraw, ImageFont
from scipy.sparse import csr_matrix
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

# ---------------------------------------------------------------------------
# 全局配置
# ---------------------------------------------------------------------------
DEFAULT_N = 20000
DEFAULT_SEEDS = [11, 22, 33]
DEFAULT_RHOS = [round(0.1 * i, 1) for i in range(10)]  # 0.0 ... 0.9
N_FEATURES = 5
N_PRODUCTS = 8
TARGET_RATE = 0.035
COLD_FRAC = 0.40

# XGBoost 固定容量，所有臂共用，避免早停带来的额外方差
XGB_PARAMS = dict(
    n_estimators=250,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.9,
    min_child_weight=5,
    reg_lambda=1.0,
    tree_method="hist",
    n_jobs=8,
    verbosity=0,
)

METRIC_NAMES = ["auroc", "pr_auc", "lift_1", "lift_5"]

_LOG_PATH = None


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if _LOG_PATH is not None:
        with open(_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def expit(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


# ---------------------------------------------------------------------------
# 合成数据
# ---------------------------------------------------------------------------
def make_portfolio(logz, rng, k=N_PRODUCTS):
    """由隐藏财富与独立偏好生成产品持有矩阵 (n, k)，仅用于口径映射，不进入模型特征。"""
    alpha = np.array([-1.10, -1.70, -0.70, -2.10, -0.20, -1.40, -0.50, -2.50])
    beta = np.array([1.20, 0.90, 1.30, 0.70, 1.10, 0.95, 1.25, 0.60])
    assert k == alpha.size
    pref = rng.normal(0.0, 0.35, size=(logz.size, k))
    p = expit(alpha[None, :] + beta[None, :] * logz[:, None] + pref)
    return (rng.random(p.shape) < p).astype(np.int8)


def make_population(seed, n, cold_frac=COLD_FRAC):
    """生成一个可复现的合成总体。所有随机流按 seed 分离，便于单独替换组件。"""
    rng = np.random.default_rng(seed * 1000 + 1)

    # 隐藏财富：标准正态的 log 财富；财富本身是对数正态、重尾
    logz = rng.normal(0.0, 1.0, n)

    # 可观测行为：5 个特征，载荷与噪声不同，保证自身特征只是 z 的含噪代理
    loadings = np.array([0.90, 0.75, 0.60, 0.45, 0.35])
    noise_sd = np.array([0.80, 0.90, 1.00, 1.15, 1.25])
    X = logz[:, None] * loadings[None, :] + rng.normal(0.0, 1.0, (n, N_FEATURES)) * noise_sd[None, :]

    # 标签：y 只由 z 与独立噪声决定；数值二分校准截距，使样本正例率约为 3.5%
    eps = rng.normal(0.0, 1.0, n)
    lo, hi = -15.0, 5.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        p_mid = expit(mid + 1.10 * logz + 0.90 * eps)
        if p_mid.mean() < TARGET_RATE:
            lo = mid
        else:
            hi = mid
    b0 = 0.5 * (lo + hi)
    p = expit(b0 + 1.10 * logz + 0.90 * eps)
    y = rng.binomial(1, p).astype(np.int8)

    # 度数：与 z 弱相关（高财富客户关系略多），但每个 seed 固定后不再随 rho 改变
    lam = np.exp(0.20 * logz + 0.70)
    deg = 1 + rng.poisson(lam, n)
    deg = np.minimum(deg, 30).astype(np.int64)
    if int(deg.sum()) % 2 == 1:
        deg[int(rng.integers(n))] += 1

    # z 的归一化秩，用于同配连边
    order = np.argsort(logz, kind="stable")
    z_rank = np.empty(n, dtype=np.float64)
    z_rank[order] = np.arange(n, dtype=np.float64) / max(n - 1, 1)

    # 产品组合（口径映射专用）
    rng_port = np.random.default_rng(seed * 1000 + 3)
    holdings = make_portfolio(logz, rng_port)

    # 冷启动子群：随机选 40%，每人只保留 0 或 1 个行为特征，其余置缺失
    rng_cold = np.random.default_rng(seed * 1000 + 4)
    n_cold = int(round(n * cold_frac))
    cold_idx = rng_cold.choice(n, size=n_cold, replace=False)
    obs = np.ones((n, N_FEATURES), dtype=bool)
    obs[cold_idx, :] = False
    has_one = rng_cold.random(n_cold) < 0.5
    which = rng_cold.integers(0, N_FEATURES, size=n_cold)
    obs[cold_idx[has_one], which[has_one]] = True

    return {
        "logz": logz,
        "X": X.astype(np.float32),
        "y": y,
        "deg": deg,
        "z_rank": z_rank,
        "holdings": holdings,
        "cold_idx": cold_idx,
        "obs": obs,
    }


# ---------------------------------------------------------------------------
# 图构造：固定度数序列 + 同配性参数 rho
# ---------------------------------------------------------------------------
def build_simple_graph(deg, z_rank, rho, rng, n):
    """
    按存根配对构造无向简单图（尽量无自环/重边），并严格保留每个节点的度数。

    每个存根有一个随机键 u；排序键为 (1-rho)*u + rho*z_rank。
    - rho=0：键完全随机 -> 随机配对（配置模型式），边与 z 无关。
    - rho=1：键按 z 秩排序 -> 两端 z 接近，强同配。
    配对时跳过同节点与已存在的边；若极端情况下找不到，则允许重边/自环并计数。
    """
    stubs = np.repeat(np.arange(n, dtype=np.int64), deg)
    m2 = int(stubs.size)
    if m2 % 2 != 0:
        raise ValueError("sum(deg) 必须为偶数")

    u = rng.random(m2)
    key = (1.0 - rho) * u + rho * z_rank[stubs]
    order = np.argsort(key, kind="stable").astype(np.int64)

    # 并查集式的"下一个未配对位置"，只做删除，支持路径压缩
    nxt = list(range(m2 + 1))

    def find(p):
        root = p
        while nxt[root] != root:
            root = nxt[root]
        while nxt[p] != root:
            nxt[p], p = root, nxt[p]
        return root

    def remove(p):
        nxt[p] = find(p + 1)

    edges = np.empty((m2 // 2, 2), dtype=np.int64)
    edge_set = set()
    k = 0
    dup_fallback = 0
    self_fallback = 0

    for pos in range(m2):
        if nxt[pos] != pos:  # 该位置已在前面的配对中被移除
            continue
        i = int(order[pos])
        ni = int(stubs[i])

        # 向后找第一个未配对、不同节点、且不构成重边的存根
        q = find(pos + 1)
        found = -1
        while q < m2:
            j = int(order[q])
            nj = int(stubs[j])
            if nj != ni:
                a, b = (ni, nj) if ni < nj else (nj, ni)
                if a * n + b not in edge_set:
                    found = q
                    break
            q = find(q + 1)

        # 兜底：从头找
        if found < 0:
            q = find(0)
            while q < m2:
                if q != pos:
                    j = int(order[q])
                    nj = int(stubs[j])
                    if nj != ni:
                        a, b = (ni, nj) if ni < nj else (nj, ni)
                        if a * n + b not in edge_set:
                            found = q
                            break
                q = find(q + 1)

        # 再兜底：允许重边（不同节点）
        if found < 0:
            q = find(0)
            while q < m2:
                if q != pos:
                    j = int(order[q])
                    if int(stubs[j]) != ni:
                        found = q
                        dup_fallback += 1
                        break
                q = find(q + 1)

        # 最后兜底：允许自环（理论上不应发生）
        if found < 0:
            q = find(0)
            while q < m2:
                if q != pos:
                    found = q
                    self_fallback += 1
                    break
                q = find(q + 1)

        if found < 0:
            raise RuntimeError("存根配对失败：无法找到可配对位置")

        j = int(order[found])
        nj = int(stubs[j])
        edges[k, 0] = ni
        edges[k, 1] = nj
        k += 1
        a, b = (ni, nj) if ni < nj else (nj, ni)
        edge_set.add(a * n + b)
        remove(pos)
        remove(found)

    if k != m2 // 2:
        raise RuntimeError(f"存根配对未完成：k={k}, expected={m2 // 2}")

    eu = edges[:k, 0].copy()
    ev = edges[:k, 1].copy()

    # 极少数情况下，最后剩下的存根属于同一节点，会形成自环。
    # 用度数保持的二边交换修复：(u,u)+(a,b) -> (u,a)+(u,b)。
    self_loops = int(np.sum(eu == ev))
    if self_loops:
        eset = set()
        for a, b in zip(eu, ev):
            a, b = int(a), int(b)
            if a != b:
                eset.add((min(a, b), max(a, b)))
        loop_idx = np.where(eu == ev)[0]
        for idx in loop_idx:
            if eu[idx] != ev[idx]:
                continue
            u = int(eu[idx])
            repaired = False
            for _ in range(5000):
                j = int(rng.integers(0, k))
                if j == idx:
                    continue
                a, b = int(eu[j]), int(ev[j])
                if a == b or u == a or u == b:
                    continue
                if (min(u, a), max(u, a)) in eset or (min(u, b), max(u, b)) in eset:
                    continue
                eset.discard((min(a, b), max(a, b)))
                eu[idx], ev[idx] = u, a
                eu[j], ev[j] = u, b
                eset.add((min(u, a), max(u, a)))
                eset.add((min(u, b), max(u, b)))
                repaired = True
                break
            if not repaired:
                # 无法修复时保留自环，后续过滤并记录；在 2 万节点下不应发生
                pass
        self_loops = int(np.sum(eu == ev))
        if self_loops:
            keep = eu != ev
            eu, ev = eu[keep], ev[keep]

    return eu, ev, dup_fallback, self_fallback, self_loops


def build_adjacency(eu, ev, n):
    rows = np.concatenate([eu, ev])
    cols = np.concatenate([ev, eu])
    data = np.ones(rows.size, dtype=np.float32)
    A = csr_matrix((data, (rows, cols)), shape=(n, n), dtype=np.float32)
    A.sum_duplicates()
    return A


def graph_stats(logz, z_rank, eu, ev, n, deg, dup_fallback, self_fallback, self_loops):
    z_u = logz[eu]
    z_v = logz[ev]
    if eu.size > 1:
        z_corr = float(np.corrcoef(z_u, z_v)[0, 1])
        rank_corr = float(np.corrcoef(z_rank[eu], z_rank[ev])[0, 1])
    else:
        z_corr = float("nan")
        rank_corr = float("nan")
    dec_u = np.minimum((z_rank[eu] * 10).astype(np.int64), 9)
    dec_v = np.minimum((z_rank[ev] * 10).astype(np.int64), 9)
    same_decile = float(np.mean(dec_u == dec_v)) if eu.size else float("nan")
    return {
        "edges": int(eu.size),
        "z_corr": z_corr,
        "z_rank_corr": rank_corr,
        "same_decile": same_decile,
        "deg_mean": float(deg.mean()),
        "deg_max": int(deg.max()),
        "deg_min": int(deg.min()),
        "dup_fallback": int(dup_fallback),
        "self_fallback": int(self_fallback),
        "self_loops_removed": int(self_loops),
    }


# ---------------------------------------------------------------------------
# 邻域聚合
# ---------------------------------------------------------------------------
def neighbor_stats(A, X, obs, n):
    """
    在给定邻接矩阵上计算邻居行为的均值/最大值。
    obs 为 (n, 5) 的观测掩码；缺失值不参与聚合。
    对没有可用邻居的 (节点, 特征) 返回 NaN，XGBoost 原生处理缺失。
    """
    Xf = np.where(obs, X, 0.0).astype(np.float32)
    O = obs.astype(np.float32)
    num = np.asarray(A @ Xf, dtype=np.float32)
    den = np.asarray(A @ O, dtype=np.float32)
    valid = den > 0

    mean = np.full_like(num, np.nan, dtype=np.float32)
    mean[valid] = num[valid] / den[valid]

    # 用 CSR 的行索引与列索引直接构造有向边
    Acoo = A.tocoo()
    src = Acoo.row.astype(np.int64)
    dst = Acoo.col.astype(np.int64)

    xmax = np.where(obs, X, -np.inf).astype(np.float32)
    mx = np.full((n, X.shape[1]), -np.inf, dtype=np.float32)
    for j in range(X.shape[1]):
        col_max = mx[:, j].copy()
        np.maximum.at(col_max, src, xmax[dst, j])
        mx[:, j] = col_max
    mx[~valid] = np.nan

    return mean, mx


# ---------------------------------------------------------------------------
# 模型与指标
# ---------------------------------------------------------------------------
def fit_predict(X_train, y_train, X_test, seed):
    model = xgb.XGBClassifier(random_state=seed, **XGB_PARAMS)
    model.fit(X_train, y_train)
    return model.predict_proba(X_test)[:, 1]


def oof_fit_predict(X, y, splits, seed):
    """3 折交叉拟合，返回全样本的 out-of-fold 分数。"""
    oof = np.full(X.shape[0], np.nan, dtype=np.float64)
    for tr, te in splits:
        oof[te] = fit_predict(X[tr], y[tr], X[te], seed)
    if np.isnan(oof).any():
        raise RuntimeError("OOF 预测存在缺失值")
    return oof


def lift_at_k(y_true, scores, fraction):
    n = len(y_true)
    k = max(1, int(round(n * fraction)))
    order = np.argsort(-scores, kind="stable")
    top = y_true[order[:k]]
    base = y_true.mean()
    if base <= 0:
        return float("nan")
    return float(top.mean() / base)


def evaluate(y_true, scores):
    return {
        "auroc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "lift_1": lift_at_k(y_true, scores, 0.01),
        "lift_5": lift_at_k(y_true, scores, 0.05),
    }


def delta_metrics(c, base):
    return {m: float(c[m] - base[m]) for m in METRIC_NAMES}


# ---------------------------------------------------------------------------
# 口径映射：rho -> 产品组合重合度
# ---------------------------------------------------------------------------
def pair_overlap_metrics(holdings, eu, ev, rng):
    hu = holdings[eu].astype(np.float32)
    hv = holdings[ev].astype(np.float32)
    inter = np.sum(hu * hv, axis=1)
    union = np.sum(np.maximum(hu, hv), axis=1)
    nu = np.linalg.norm(hu, axis=1)
    nv = np.linalg.norm(hv, axis=1)
    cos = np.where(
        (nu > 0) & (nv > 0),
        np.sum(hu * hv, axis=1) / np.maximum(nu * nv, 1e-9),
        0.0,
    )
    jac = np.where(union > 0, inter / np.maximum(union, 1.0), 0.0)
    return {
        "overlap_count": float(np.mean(inter)),
        "cosine": float(np.mean(cos)),
        "jaccard": float(np.mean(jac)),
        "share_any": float(np.mean(inter > 0)),
    }


def random_pair_baseline(holdings, rng, n_pairs=100000):
    n = holdings.shape[0]
    a = rng.integers(0, n, size=n_pairs)
    b = rng.integers(0, n, size=n_pairs)
    mask = a != b
    a, b = a[mask], b[mask]
    return pair_overlap_metrics(holdings, a, b, rng)


# ---------------------------------------------------------------------------
# 临界点
# ---------------------------------------------------------------------------
def first_crossing(xs, ys):
    """返回 ys 由负转正（>=0）的线性插值横坐标；若始终为负返回 None。"""
    for i, v in enumerate(ys):
        if v >= 0:
            if i == 0:
                return 0.0
            x0, x1 = xs[i - 1], xs[i]
            y0, y1 = ys[i - 1], ys[i]
            if y1 == y0:
                return float(x1)
            return float(x0 + (0.0 - y0) * (x1 - x0) / (y1 - y0))
    return None


# ---------------------------------------------------------------------------
# 聚合与输出
# ---------------------------------------------------------------------------
def mean_std(values):
    arr = np.asarray(values, dtype=np.float64)
    if arr.size <= 1:
        return float(arr.mean()), 0.0
    return float(arr.mean()), float(arr.std(ddof=1))


def build_aggregate(per_seed, seeds, rhos, cohort):
    out = {"arms": {}, "delta": {}}
    for arm in ["A", "B", "C", "D"]:
        out["arms"][arm] = {}
        for m in METRIC_NAMES:
            vals = [[per_seed[str(s)][cohort][f"{r:.1f}"][arm][m] for r in rhos] for s in seeds]
            arr = np.asarray(vals, dtype=np.float64)
            out["arms"][arm][m] = {
                "mean": arr.mean(axis=0).tolist(),
                "std": arr.std(axis=0, ddof=1).tolist() if len(seeds) > 1 else np.zeros(arr.shape[1]).tolist(),
                "values": arr.tolist(),
            }
    for dname in ["dCA", "dCB", "dDB", "dCD"]:
        out["delta"][dname] = {}
        for m in METRIC_NAMES:
            vals = [[per_seed[str(s)][cohort][f"{r:.1f}"]["delta"][dname][m] for r in rhos] for s in seeds]
            arr = np.asarray(vals, dtype=np.float64)
            out["delta"][dname][m] = {
                "mean": arr.mean(axis=0).tolist(),
                "std": arr.std(axis=0, ddof=1).tolist() if len(seeds) > 1 else np.zeros(arr.shape[1]).tolist(),
                "values": arr.tolist(),
            }
    return out


def build_mapping_aggregate(per_seed, seeds, rhos):
    keys = ["overlap_count", "cosine", "jaccard", "share_any"]
    out = {}
    for key in keys:
        vals = [[per_seed[str(s)]["mapping"][f"{r:.1f}"][key] for r in rhos] for s in seeds]
        arr = np.asarray(vals, dtype=np.float64)
        out[key] = {
            "mean": arr.mean(axis=0).tolist(),
            "std": arr.std(axis=0, ddof=1).tolist() if len(seeds) > 1 else np.zeros(arr.shape[1]).tolist(),
            "values": arr.tolist(),
        }
    return out


def build_baseline_aggregate(per_seed, seeds):
    keys = ["overlap_count", "cosine", "jaccard", "share_any"]
    out = {}
    for key in keys:
        vals = [per_seed[str(s)]["mapping_baseline"][key] for s in seeds]
        m, sd = mean_std(vals)
        out[key] = {"mean": m, "std": sd, "values": [float(v) for v in vals]}
    return out


def build_graph_aggregate(per_seed, seeds, rhos):
    keys = ["edges", "z_corr", "z_rank_corr", "same_decile", "deg_mean", "deg_max", "deg_min",
            "dup_fallback", "self_fallback", "self_loops_removed"]
    out = {}
    for key in keys:
        vals = [[per_seed[str(s)]["graph"][f"{r:.1f}"][key] for r in rhos] for s in seeds]
        arr = np.asarray(vals, dtype=np.float64)
        out[key] = {
            "mean": arr.mean(axis=0).tolist(),
            "std": arr.std(axis=0, ddof=1).tolist() if len(seeds) > 1 else np.zeros(arr.shape[1]).tolist(),
            "values": arr.tolist(),
        }
    return out


def write_csvs(per_seed, seeds, rhos, out_dir):
    path1 = out_dir / "per_seed_metrics.csv"
    with open(path1, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["seed", "cohort", "rho", "arm", "auroc", "pr_auc", "lift_1", "lift_5", "n_eval", "n_pos_eval"])
        for s in seeds:
            for cohort in ["main", "cold"]:
                for r in rhos:
                    rec = per_seed[str(s)][cohort][f"{r:.1f}"]
                    for arm in ["A", "B", "C", "D"]:
                        m = rec[arm]
                        w.writerow([s, cohort, f"{r:.1f}", arm,
                                    f"{m['auroc']:.6f}", f"{m['pr_auc']:.6f}",
                                    f"{m['lift_1']:.6f}", f"{m['lift_5']:.6f}",
                                    rec["n_eval"], rec["n_pos_eval"]])

    path2 = out_dir / "per_seed_deltas.csv"
    with open(path2, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        cols = ["seed", "cohort", "rho"]
        for d in ["dCA", "dCB", "dDB", "dCD"]:
            for m in METRIC_NAMES:
                cols.append(f"{d}_{m}")
        w.writerow(cols)
        for s in seeds:
            for cohort in ["main", "cold"]:
                for r in rhos:
                    rec = per_seed[str(s)][cohort][f"{r:.1f}"]["delta"]
                    row = [s, cohort, f"{r:.1f}"]
                    for d in ["dCA", "dCB", "dDB", "dCD"]:
                        for m in METRIC_NAMES:
                            row.append(f"{rec[d][m]:.6f}")
                    w.writerow(row)
    return path1, path2


def write_tables_md(agg_main, agg_cold, agg_map, agg_graph, agg_baseline, critical, rhos, out_dir):
    lines = []
    lines.append("# 关系强度敏感性实验：汇总表\n")
    lines.append("> 表中数值为 3 个 seed 的均值；逐 seed 值与标准差见 `per_seed_*.csv` 与 `results.json`（n=3，仅描述离散度，不构成置信区间）。\n")

    lines.append("\n## 表 1 主队列：四臂 Lift@5%\n")
    lines.append("| rho | A | B | C | D | C-A | C-B | D-B | C-D |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for i, r in enumerate(rhos):
        def f(arm):
            return f"{agg_main['arms'][arm]['lift_5']['mean'][i]:.3f}"
        def d(name):
            return f"{agg_main['delta'][name]['lift_5']['mean'][i]:+.3f}"
        lines.append(f"| {r:.1f} | {f('A')} | {f('B')} | {f('C')} | {f('D')} | {d('dCA')} | {d('dCB')} | {d('dDB')} | {d('dCD')} |")

    lines.append("\n## 表 2 主队列：增量指标（3 seed 均值）\n")
    lines.append("| rho | dCA AUROC | dCB AUROC | dCD AUROC | dCA PR-AUC | dCB PR-AUC | dCA Lift@1% | dCB Lift@1% | dCA Lift@5% | dCB Lift@5% |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for i, r in enumerate(rhos):
        def g(name, metric):
            return f"{agg_main['delta'][name][metric]['mean'][i]:+.4f}"
        lines.append(
            f"| {r:.1f} | {g('dCA','auroc')} | {g('dCB','auroc')} | {g('dCD','auroc')} | "
            f"{g('dCA','pr_auc')} | {g('dCB','pr_auc')} | {g('dCA','lift_1')} | {g('dCB','lift_1')} | "
            f"{g('dCA','lift_5')} | {g('dCB','lift_5')} |"
        )

    lines.append("\n## 表 3 冷启动子群：增量指标（3 seed 均值）\n")
    lines.append("| rho | dCA AUROC | dCB AUROC | dCD AUROC | dCA PR-AUC | dCB PR-AUC | dCA Lift@1% | dCB Lift@1% | dCA Lift@5% | dCB Lift@5% |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for i, r in enumerate(rhos):
        def g(name, metric):
            return f"{agg_cold['delta'][name][metric]['mean'][i]:+.4f}"
        lines.append(
            f"| {r:.1f} | {g('dCA','auroc')} | {g('dCB','auroc')} | {g('dCD','auroc')} | "
            f"{g('dCA','pr_auc')} | {g('dCB','pr_auc')} | {g('dCA','lift_1')} | {g('dCB','lift_1')} | "
            f"{g('dCA','lift_5')} | {g('dCB','lift_5')} |"
        )

    lines.append("\n## 表 4 口径映射：rho vs 产品组合重合度\n")
    lines.append("| rho | 实测 z 相关 | 同 z 十分位边占比 | 平均重合产品数 | 平均余弦 | 平均 Jaccard | 至少 1 个共同产品 |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|")
    for i, r in enumerate(rhos):
        lines.append(
            f"| {r:.1f} | {agg_graph['z_corr']['mean'][i]:+.3f} | {agg_graph['same_decile']['mean'][i]:.3f} | "
            f"{agg_map['overlap_count']['mean'][i]:.3f} | {agg_map['cosine']['mean'][i]:.3f} | "
            f"{agg_map['jaccard']['mean'][i]:.3f} | {agg_map['share_any']['mean'][i]:.3f} |"
        )
    lines.append(
        f"| 随机配对基线 | 0.000（期望） | 0.100（期望） | "
        f"{agg_baseline['overlap_count']['mean']:.3f} | {agg_baseline['cosine']['mean']:.3f} | "
        f"{agg_baseline['jaccard']['mean']:.3f} | {agg_baseline['share_any']['mean']:.3f} |"
    )

    lines.append("\n## 表 5 图诊断\n")
    lines.append("| rho | 边数 | 平均度数 | 最大度数 | z 相关 | z 秩相关 | 同十分位占比 | 重边兜底 | 自环兜底 | 残留自环 |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for i, r in enumerate(rhos):
        lines.append(
            f"| {r:.1f} | {agg_graph['edges']['mean'][i]:.0f} | {agg_graph['deg_mean']['mean'][i]:.2f} | "
            f"{agg_graph['deg_max']['mean'][i]:.1f} | {agg_graph['z_corr']['mean'][i]:+.3f} | "
            f"{agg_graph['z_rank_corr']['mean'][i]:+.3f} | {agg_graph['same_decile']['mean'][i]:.3f} | "
            f"{agg_graph['dup_fallback']['mean'][i]:.1f} | {agg_graph['self_fallback']['mean'][i]:.1f} | "
            f"{agg_graph['self_loops_removed']['mean'][i]:.1f} |"
        )

    lines.append("\n## 表 6 临界点 rho*（ΔLift@5% 由负转正）\n")
    lines.append("| 队列 | C-A | C-B | D-B | C-D |")
    lines.append("|---|---:|---:|---:|---:|")
    for cohort, label in [("main", "主队列"), ("cold", "冷启动")]:
        row = [label]
        for d in ["dCA", "dCB", "dDB", "dCD"]:
            v = critical[cohort].get(f"{d}_lift5")
            row.append("未转正" if v is None else f"{v:.3f}")
        lines.append("| " + " | ".join(row) + " |")

    path = out_dir / "tables.md"
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


# ---------------------------------------------------------------------------
# 绘图（Pillow，避免 matplotlib 的 DLL 限制）
# ---------------------------------------------------------------------------
def _load_font(paths, size, index=0):
    for p in paths:
        try:
            return ImageFont.truetype(str(p), size=size, index=index)
        except Exception:
            continue
    return ImageFont.load_default()


def _nice_ticks(lo, hi, target=6):
    span = hi - lo
    if span <= 0:
        return [lo]
    raw = span / max(target, 1)
    mag = 10 ** math.floor(math.log10(raw))
    step = mag
    for m in [1.0, 2.0, 2.5, 5.0, 10.0]:
        step = m * mag
        if span / step <= target:
            break
    start = math.ceil(lo / step) * step
    ticks = []
    v = start
    while v <= hi + step * 1e-9:
        ticks.append(v)
        v += step
    return ticks


def render_curve_png(agg_main, critical, rhos, path):
    """横轴 rho，纵轴 ΔLift@5%，三条线：C-A、C-B、D-B（零对照）。"""
    SS = 2
    W, H = 1800, 1050
    img = Image.new("RGB", (W * SS, H * SS), "white")
    draw = ImageDraw.Draw(img)

    font_cn = ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"]
    font_cn_b = ["C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"]
    f_title = _load_font(font_cn_b, 42 * SS)
    f_label = _load_font(font_cn, 30 * SS)
    f_tick = _load_font(font_cn, 24 * SS)
    f_legend = _load_font(font_cn, 25 * SS)
    f_note = _load_font(font_cn, 20 * SS)

    L, R = 155 * SS, (W - 70) * SS
    T, B = 125 * SS, (H - 155) * SS

    series = [
        ("C-A", agg_main["delta"]["dCA"]["lift_5"], (31, 119, 180), True),
        ("C-B", agg_main["delta"]["dCB"]["lift_5"], (217, 119, 22), True),
        ("D-B（零对照）", agg_main["delta"]["dDB"]["lift_5"], (110, 130, 115), False),
    ]

    all_lo = []
    all_hi = []
    for _, s, _, show_band in series:
        if not show_band:
            all_lo.extend(np.asarray(s["mean"]))
            all_hi.extend(np.asarray(s["mean"]))
            continue
        all_lo.extend(np.asarray(s["mean"]) - np.asarray(s["std"]))
        all_hi.extend(np.asarray(s["mean"]) + np.asarray(s["std"]))
    all_lo.append(0.0)
    all_hi.append(0.0)
    ymin = min(all_lo)
    ymax = max(all_hi)
    pad = max((ymax - ymin) * 0.12, 0.01)
    ymin -= pad
    ymax += pad
    xmin, xmax = 0.0, max(rhos)

    def X(v):
        return L + (v - xmin) / max(xmax - xmin, 1e-9) * (R - L)

    def Y(v):
        return B - (v - ymin) / max(ymax - ymin, 1e-9) * (B - T)

    # 网格
    yticks = _nice_ticks(ymin, ymax, 7)
    for yv in yticks:
        yy = Y(yv)
        draw.line([(L, yy), (R, yy)], fill=(228, 228, 228), width=2 * SS)
        label = f"{yv:+.2f}" if abs(yv) >= 0.005 else "0.00"
        bbox = draw.textbbox((0, 0), label, font=f_tick)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text((L - 18 * SS - tw, yy - th / 2 - bbox[1]), label, font=f_tick, fill=(70, 70, 70))
        draw.line([(L - 8 * SS, yy), (L, yy)], fill=(90, 90, 90), width=2 * SS)

    for r in rhos:
        xx = X(r)
        draw.line([(xx, T), (xx, B)], fill=(240, 240, 240), width=1 * SS)
        bbox = draw.textbbox((0, 0), f"{r:.1f}", font=f_tick)
        tw = bbox[2] - bbox[0]
        draw.text((xx - tw / 2 - bbox[0], B + 14 * SS), f"{r:.1f}", font=f_tick, fill=(70, 70, 70))
        draw.line([(xx, B), (xx, B + 8 * SS)], fill=(90, 90, 90), width=2 * SS)

    # 零线
    y0 = Y(0.0)
    dash = 14 * SS
    gap = 9 * SS
    x = L
    while x < R:
        draw.line([(x, y0), (min(x + dash, R), y0)], fill=(90, 90, 90), width=2 * SS)
        x += dash + gap

    # 误差带
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    for _, s, color, show_band in series:
        if not show_band:
            continue
        mean = np.asarray(s["mean"], dtype=float)
        std = np.asarray(s["std"], dtype=float)
        upper = [(X(r), Y(m + sd)) for r, m, sd in zip(rhos, mean, std)]
        lower = [(X(r), Y(m - sd)) for r, m, sd in zip(rhos[::-1], mean[::-1], std[::-1])]
        od.polygon(upper + lower, fill=(color[0], color[1], color[2], 38))
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(img)

    # 曲线与点
    for name, s, color, _ in series:
        mean = np.asarray(s["mean"], dtype=float)
        pts = [(X(r), Y(v)) for r, v in zip(rhos, mean)]
        if name.startswith("D-B"):
            draw.line(pts, fill=color, width=3 * SS, joint="curve")
        else:
            draw.line(pts, fill=color, width=4 * SS, joint="curve")
        for (xx, yy) in pts:
            r = 5.5 * SS
            draw.ellipse([xx - r, yy - r, xx + r, yy + r], fill="white", outline=color, width=3 * SS)

    # 临界点：以 C-B 为主
    rho_star = critical.get("dCB_lift5")
    if rho_star is not None and xmin <= rho_star <= xmax:
        xx = X(rho_star)
        yy = T
        step = 10 * SS
        y = T
        while y < B:
            draw.line([(xx, y), (xx, min(y + step, B))], fill=(217, 119, 22), width=2 * SS)
            y += step * 2
        txt = f"ρ* (C-B) = {rho_star:.2f}"
        bbox = draw.textbbox((0, 0), txt, font=f_note)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        tx = min(max(xx + 10 * SS, L + 8 * SS), R - tw - 14 * SS)
        ty = T + 168 * SS
        draw.rectangle([tx - 8 * SS, ty - 5 * SS, tx + tw + 8 * SS, ty + th + 7 * SS],
                       fill=(255, 248, 235), outline=(217, 119, 22), width=2 * SS)
        draw.text((tx - bbox[0], ty - bbox[1]), txt, font=f_note, fill=(160, 80, 10))

    # 坐标轴
    draw.line([(L, T), (L, B)], fill=(40, 40, 40), width=3 * SS)
    draw.line([(L, B), (R, B)], fill=(40, 40, 40), width=3 * SS)

    # 标题
    title = "关系强度敏感性：ΔLift@5% 随同配性 ρ 的变化"
    bbox = draw.textbbox((0, 0), title, font=f_title)
    tw = bbox[2] - bbox[0]
    draw.text(((W * SS - tw) / 2 - bbox[0], 42 * SS - bbox[1]), title, font=f_title, fill=(20, 20, 20))
    subtitle = "合成数据 · 20,000 客户 · 3 seeds · 主队列（完整行为特征）"
    bbox = draw.textbbox((0, 0), subtitle, font=f_note)
    tw = bbox[2] - bbox[0]
    draw.text(((W * SS - tw) / 2 - bbox[0], 94 * SS - bbox[1]), subtitle, font=f_note, fill=(100, 100, 100))

    # 轴标签
    xlabel = "同配性参数 ρ（名义值；0=随机连边，1=按 z 秩强同配）"
    bbox = draw.textbbox((0, 0), xlabel, font=f_label)
    tw = bbox[2] - bbox[0]
    draw.text(((L + R - tw) / 2 - bbox[0], B + 58 * SS - bbox[1]), xlabel, font=f_label, fill=(40, 40, 40))

    ylabel = "ΔLift@5%（相对对照臂）"
    tmp = Image.new("RGBA", (10, 10), (255, 255, 255, 0))
    td = ImageDraw.Draw(tmp)
    bbox = td.textbbox((0, 0), ylabel, font=f_label)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    txt_img = Image.new("RGBA", (tw + 8, th + 8), (255, 255, 255, 0))
    ImageDraw.Draw(txt_img).text((4 - bbox[0], 4 - bbox[1]), ylabel, font=f_label, fill=(40, 40, 40, 255))
    txt_img = txt_img.rotate(90, expand=True)
    img.paste(txt_img, (18 * SS, int((T + B - txt_img.height) / 2)), txt_img)

    # 图例
    legend_items = [
        ("C-A：仅自身特征 -> 结构+邻域", (31, 119, 180)),
        ("C-B：度数之外，邻域内容的净增量", (217, 119, 22)),
        ("D-B：同度数、随机重连（零对照）", (110, 130, 115)),
    ]
    lx, ly = L + 24 * SS, T + 24 * SS
    line_h = 36 * SS
    box_w = 0
    for text, _ in legend_items:
        bbox = draw.textbbox((0, 0), text, font=f_legend)
        box_w = max(box_w, bbox[2] - bbox[0])
    box_w += 80 * SS
    box_h = line_h * len(legend_items) + 18 * SS
    draw.rectangle([lx - 12 * SS, ly - 10 * SS, lx + box_w, ly + box_h],
                   fill=(255, 255, 255), outline=(200, 200, 200), width=2 * SS)
    for idx, (text, color) in enumerate(legend_items):
        yy = ly + idx * line_h + 6 * SS
        draw.line([(lx + 6 * SS, yy + 12 * SS), (lx + 46 * SS, yy + 12 * SS)], fill=color, width=4 * SS)
        draw.ellipse([lx + 21 * SS, yy + 7 * SS, lx + 31 * SS, yy + 17 * SS], fill="white", outline=color, width=3 * SS)
        draw.text((lx + 58 * SS, yy), text, font=f_legend, fill=(40, 40, 40))

    # 脚注
    note1 = "注：C-A/C-B 误差带为 3 个 seed 的 ±1 标准差（描述性，不是置信区间）。"
    note2 = "D-B 每个 seed 仅一张同度数随机图，seed 间波动大，故只画 3 seed 均值、不画误差带；其均值≈0。"
    draw.text((L, H * SS - 58 * SS), note1, font=f_note, fill=(110, 110, 110))
    draw.text((L, H * SS - 28 * SS), note2, font=f_note, fill=(110, 110, 110))

    img = img.resize((W, H), Image.Resampling.LANCZOS)
    img.save(path, format="PNG")
    return path


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="关系强度敏感性实验（纯合成）")
    parser.add_argument("--out-dir", default=".", help="输出目录（默认当前目录）")
    parser.add_argument("--n", type=int, default=DEFAULT_N, help="客户数")
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS, help="随机种子列表")
    parser.add_argument("--rhos", type=float, nargs="+", default=DEFAULT_RHOS, help="同配性参数网格")
    parser.add_argument("--cold-frac", type=float, default=COLD_FRAC, help="冷启动子群占比")
    args = parser.parse_args()

    out = Path(args.out_dir).resolve()
    results_dir = out / "results"
    logs_dir = out / "logs"
    results_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    global _LOG_PATH
    _LOG_PATH = logs_dir / "run.log"
    _LOG_PATH.write_text("", encoding="utf-8")

    n = args.n
    seeds = list(args.seeds)
    rhos = [round(float(r), 1) for r in args.rhos]

    log("=" * 80)
    log("关系强度敏感性实验（纯合成）")
    log(f"python={sys.version.split()[0]} numpy={np.__version__} xgboost={xgb.__version__}")
    log(f"n={n} seeds={seeds} rhos={rhos} cold_frac={args.cold_frac} evaluation=3-fold OOF")
    log(f"xgb_params={XGB_PARAMS}")
    log("=" * 80)

    per_seed = {}
    t_start = time.time()

    for seed in seeds:
        log(f"\n---------- seed={seed} ----------")
        pop = make_population(seed, n, args.cold_frac)
        X, y, deg, z_rank, logz = pop["X"], pop["y"], pop["deg"], pop["z_rank"], pop["logz"]
        holdings, cold_idx, obs = pop["holdings"], pop["cold_idx"], pop["obs"]

        n_pos = int(y.sum())
        log(f"data: n={n} positives={n_pos} rate={n_pos / n:.4f} "
            f"edges_target={int(deg.sum()) // 2} deg_mean={deg.mean():.3f} deg_max={deg.max()} "
            f"n_degree1={int((deg == 1).sum())} cold={len(cold_idx)}")

        # 3 折分层交叉拟合：每个客户恰好被一个折外模型评分一次。
        # 这比单次 60/40 切分使用更多正例（主队列 700 左右，冷启动 280 左右），
        # 显著降低 Lift@k 在 3.5% 正例率下的抽样噪声。
        cold_idx = np.asarray(cold_idx)
        y_cold = y[cold_idx]
        n_splits = 3
        main_splits = list(
            StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed * 10 + 1)
            .split(np.zeros(n), y)
        )
        cold_splits = list(
            StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed * 10 + 2)
            .split(np.zeros(cold_idx.size), y_cold)
        )
        log(f"evaluation: {n_splits}-fold OOF | main n={n} pos={n_pos} | "
            f"cold n={cold_idx.size} pos={int(y_cold.sum())}")

        struct = np.column_stack([deg.astype(np.float64), np.log1p(deg)]).astype(np.float32)
        A_main = X
        B_main = np.hstack([X, struct])
        X_cold = np.where(obs[cold_idx], X[cold_idx], np.nan).astype(np.float32)
        struct_cold = struct[cold_idx]
        A_cold_full = X_cold
        B_cold_full = np.hstack([X_cold, struct_cold])

        t0 = time.time()
        sA = oof_fit_predict(A_main, y, main_splits, seed)
        mA = evaluate(y, sA)
        sB = oof_fit_predict(B_main, y, main_splits, seed)
        mB = evaluate(y, sB)
        log(f"main A/B OOF fitted in {time.time() - t0:.1f}s | "
            f"A lift5={mA['lift_5']:.3f} auroc={mA['auroc']:.4f} | "
            f"B lift5={mB['lift_5']:.3f} auroc={mB['auroc']:.4f}")

        t0 = time.time()
        sAc = oof_fit_predict(A_cold_full, y_cold, cold_splits, seed + 100)
        mAc = evaluate(y_cold, sAc)
        sBc = oof_fit_predict(B_cold_full, y_cold, cold_splits, seed + 100)
        mBc = evaluate(y_cold, sBc)
        log(f"cold A/B OOF fitted in {time.time() - t0:.1f}s | "
            f"A lift5={mAc['lift_5']:.3f} auroc={mAc['auroc']:.4f} | "
            f"B lift5={mBc['lift_5']:.3f} auroc={mBc['auroc']:.4f}")

        per_seed[str(seed)] = {
            "data": {
                "n": int(n),
                "positives": n_pos,
                "rate": float(n_pos / n),
                "edges_target": int(deg.sum()) // 2,
                "deg_mean": float(deg.mean()),
                "deg_max": int(deg.max()),
                "deg_min": int(deg.min()),
                "n_cold": int(cold_idx.size),
                "cold_positives": int(y_cold.sum()),
                "evaluation": f"{n_splits}-fold stratified OOF",
                "n_splits": n_splits,
                "main_eval": int(n),
                "main_eval_pos": int(n_pos),
                "cold_eval": int(cold_idx.size),
                "cold_eval_pos": int(y_cold.sum()),
            },
            "main": {},
            "cold": {},
            "graph": {},
            "mapping": {},
        }

        # 随机配对基线：用于说明 rho=0 的边≈随机配对，以及同配带来的重合度增幅
        rng_base = np.random.default_rng(seed * 1000 + 777)
        per_seed[str(seed)]["mapping_baseline"] = random_pair_baseline(holdings, rng_base)

        # 主队列使用完整观测（冷启动掩码只用于冷启动子群）
        obs_full = np.ones((n, N_FEATURES), dtype=bool)

        # D 臂（零对照）：每个 seed 只生成一次"同度数随机重连"图，与 rho 无关。
        # 这样 D 的波动只来自 seed，不会把随机图实现的差异误读成 rho 效应。
        rng_d = np.random.default_rng(seed * 100000 + 90001)
        euD, evD, dupD, selfD, loopsD = build_simple_graph(deg, z_rank, 0.0, rng_d, n)
        AD = build_adjacency(euD, evD, n)
        degD_check = np.asarray(AD.sum(axis=1)).ravel().astype(np.int64)
        if not np.array_equal(degD_check, deg):
            log(f"  WARN D-arm degree mismatch nodes={int(np.sum(degD_check != deg))}")
        gsD = graph_stats(logz, z_rank, euD, evD, n, deg, dupD, selfD, loopsD)
        meanD, mxD = neighbor_stats(AD, X, obs_full, n)
        meanD_c, mxD_c = neighbor_stats(AD, X, obs, n)
        D_main_full = np.hstack([B_main, meanD, mxD])
        D_cold_full = np.hstack([B_cold_full, meanD_c[cold_idx], mxD_c[cold_idx]])
        t0 = time.time()
        sD = oof_fit_predict(D_main_full, y, main_splits, seed)
        mD = evaluate(y, sD)
        sDc = oof_fit_predict(D_cold_full, y_cold, cold_splits, seed + 100)
        mDc = evaluate(y_cold, sDc)
        tD = time.time() - t0
        per_seed[str(seed)]["graph_D"] = gsD
        log(f"D arm (zero control) fitted in {tD:.1f}s | "
            f"main lift5={mD['lift_5']:.3f} auroc={mD['auroc']:.4f} | "
            f"cold lift5={mDc['lift_5']:.3f} auroc={mDc['auroc']:.4f} | "
            f"z_corr={gsD['z_corr']:+.3f}")
        del AD, meanD, mxD, meanD_c, mxD_c, D_main_full, D_cold_full

        for rho in rhos:
            key = f"{rho:.1f}"
            t_rho = time.time()

            # 同配图
            rng_g = np.random.default_rng(seed * 100000 + int(round(rho * 100)) + 17)
            eu, ev, dup_fb, self_fb, self_loops = build_simple_graph(deg, z_rank, rho, rng_g, n)
            A = build_adjacency(eu, ev, n)
            deg_check = np.asarray(A.sum(axis=1)).ravel().astype(np.int64)
            if not np.array_equal(deg_check, deg):
                bad = int(np.sum(deg_check != deg))
                log(f"  WARN rho={rho:.1f} degree mismatch nodes={bad} "
                    f"max_abs={int(np.max(np.abs(deg_check - deg)))}")
            gs = graph_stats(logz, z_rank, eu, ev, n, deg, dup_fb, self_fb, self_loops)

            # C 臂：邻域聚合（真实同配图）
            mean, mx = neighbor_stats(A, X, obs_full, n)
            C_main_full = np.hstack([B_main, mean, mx])
            # 冷启动视角：同一图，但邻居特征也按冷启动掩码只取可观测部分
            mean_c, mx_c = neighbor_stats(A, X, obs, n)
            t0 = time.time()
            sC = oof_fit_predict(C_main_full, y, main_splits, seed)
            mC = evaluate(y, sC)
            tC = time.time() - t0

            # 冷启动 C：同一图、同一观测掩码，评估冷启动子群
            C_cold_full = np.hstack([B_cold_full, mean_c[cold_idx], mx_c[cold_idx]])
            sCc = oof_fit_predict(C_cold_full, y_cold, cold_splits, seed + 100)
            mCc = evaluate(y_cold, sCc)

            # 口径映射（每条边的产品重合度）
            rng_map = np.random.default_rng(seed * 1000 + int(round(rho * 100)) + 501)
            map_stats = pair_overlap_metrics(holdings, eu, ev, rng_map)

            d_main = {
                "dCA": delta_metrics(mC, mA),
                "dCB": delta_metrics(mC, mB),
                "dDB": delta_metrics(mD, mB),
                "dCD": delta_metrics(mC, mD),
            }
            d_cold = {
                "dCA": delta_metrics(mCc, mAc),
                "dCB": delta_metrics(mCc, mBc),
                "dDB": delta_metrics(mDc, mBc),
                "dCD": delta_metrics(mCc, mDc),
            }

            per_seed[str(seed)]["main"][key] = {
                "A": mA, "B": mB, "C": mC, "D": mD,
                "delta": d_main,
                "n_eval": int(n),
                "n_pos_eval": int(n_pos),
            }
            per_seed[str(seed)]["cold"][key] = {
                "A": mAc, "B": mBc, "C": mCc, "D": mDc,
                "delta": d_cold,
                "n_eval": int(cold_idx.size),
                "n_pos_eval": int(y_cold.sum()),
            }
            per_seed[str(seed)]["graph"][key] = {**gs}
            per_seed[str(seed)]["mapping"][key] = map_stats

            log(f"  rho={rho:.1f} | edges={gs['edges']} z_corr={gs['z_corr']:+.3f} "
                f"same_dec={gs['same_decile']:.3f} | "
                f"main A={mA['lift_5']:.3f} B={mB['lift_5']:.3f} C={mC['lift_5']:.3f} D={mD['lift_5']:.3f} | "
                f"dCA={d_main['dCA']['lift_5']:+.3f} dCB={d_main['dCB']['lift_5']:+.3f} "
                f"dDB={d_main['dDB']['lift_5']:+.3f} dCD={d_main['dCD']['lift_5']:+.3f} | "
                f"cold dCA={d_cold['dCA']['lift_5']:+.3f} dCB={d_cold['dCB']['lift_5']:+.3f} | "
                f"C_fit={tC:.1f}s total={time.time() - t_rho:.1f}s")

            # 释放大矩阵，避免内存累积
            del A, mean, mx, mean_c, mx_c
            del C_main_full, C_cold_full

        log(f"seed={seed} done in {time.time() - t_start:.1f}s cumulative")

    # ------------------------------------------------------------------
    # 聚合
    # ------------------------------------------------------------------
    log("\n聚合结果 ...")
    agg_main = build_aggregate(per_seed, seeds, rhos, "main")
    agg_cold = build_aggregate(per_seed, seeds, rhos, "cold")
    agg_map = build_mapping_aggregate(per_seed, seeds, rhos)
    agg_graph = build_graph_aggregate(per_seed, seeds, rhos)
    agg_baseline = build_baseline_aggregate(per_seed, seeds)

    critical = {}
    for cohort, agg in [("main", agg_main), ("cold", agg_cold)]:
        critical[cohort] = {}
        for dname in ["dCA", "dCB", "dDB", "dCD"]:
            mean_curve = agg["delta"][dname]["lift_5"]["mean"]
            critical[cohort][f"{dname}_lift5"] = first_crossing(rhos, mean_curve)
            per = []
            for s in seeds:
                vals = [per_seed[str(s)][cohort][f"{r:.1f}"]["delta"][dname]["lift_5"] for r in rhos]
                per.append(first_crossing(rhos, vals))
            critical[cohort][f"{dname}_lift5_per_seed"] = per

    results = {
        "config": {
            "n": n,
            "seeds": seeds,
            "rhos": rhos,
            "cold_frac": args.cold_frac,
            "evaluation": "3-fold stratified out-of-fold (OOF)",
            "n_splits": 3,
            "target_rate": TARGET_RATE,
            "n_features": N_FEATURES,
            "n_products": N_PRODUCTS,
            "xgb_params": {k: (v if not isinstance(v, np.integer) else int(v)) for k, v in XGB_PARAMS.items()},
            "feature_arms": {
                "A": "自身 5 维行为特征",
                "B": "A + 度数、log1p(度数)",
                "C": "B + 邻居行为的均值/最大值（5 维 × 2 = 10 维）",
                "D": "B + 同样的邻域聚合，但边随机重连、度数序列完全保留",
            },
            "label_definition": "y = Bernoulli(sigmoid(b0 + 1.10*z + 0.90*eps))，b0 按 3.5% 正例率校准",
            "degree_definition": "deg = 1 + Poisson(exp(0.20*z + 0.70))，截断至 30；每个 seed 固定，所有 rho 共用",
            "assortativity_definition": "存根键 = (1-rho)*U(0,1) + rho*z_rank；按该键排序后相邻配对（跳过同节点/重边）",
        },
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "xgboost": xgb.__version__,
            "platform": sys.platform,
        },
        "per_seed": per_seed,
        "aggregate": {
            "main": agg_main,
            "cold": agg_cold,
            "mapping": agg_map,
            "mapping_baseline": agg_baseline,
            "graph": agg_graph,
        },
        "critical": critical,
        "runtime_seconds": float(time.time() - t_start),
    }

    json_path = results_dir / "results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    csv1, csv2 = write_csvs(per_seed, seeds, rhos, results_dir)
    tables_path = write_tables_md(agg_main, agg_cold, agg_map, agg_graph, agg_baseline, critical, rhos, results_dir)
    png_path = render_curve_png(agg_main, critical["main"], rhos, results_dir / "curve_dlift5.png")

    log(f"\n结果已写入：\n  {json_path}\n  {csv1}\n  {csv2}\n  {tables_path}\n  {png_path}")
    log(f"总耗时 {time.time() - t_start:.1f}s")

    # 关键结论摘要（完整解读见 report.md）
    log("\n关键数字：")
    for cohort, agg in [("main", agg_main), ("cold", agg_cold)]:
        log(f"[{cohort}] rho* C-A={critical[cohort]['dCA_lift5']} "
            f"C-B={critical[cohort]['dCB_lift5']} C-D={critical[cohort]['dCD_lift5']}")
        for r in [0.0, 0.3, 0.6, 0.9]:
            if r not in rhos:
                continue
            i = rhos.index(r)
            log(f"  rho={r:.1f}: dCA_l5={agg['delta']['dCA']['lift_5']['mean'][i]:+.3f} "
                f"dCB_l5={agg['delta']['dCB']['lift_5']['mean'][i]:+.3f} "
                f"dDB_l5={agg['delta']['dDB']['lift_5']['mean'][i]:+.3f} "
                f"dCD_l5={agg['delta']['dCD']['lift_5']['mean'][i]:+.3f}")


if __name__ == "__main__":
    main()
