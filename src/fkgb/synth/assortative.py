"""同配合成图：固定度数序列 + 同配参数 rho 的生成器（纯 numpy）。

用途是把"关系两端的客户要多像，邻域关系特征才开始有用"做成可控实验：
rho=0 时边与隐藏属性 z 无关（随机配对），rho=1 时两端 z 几乎相同。

``build_simple_graph`` 严格保留每个节点的度数，因此可以直接拿来做零对照
（同样度数、同样边数，只破坏同配结构）。
"""

from __future__ import annotations

import numpy as np

# 合成总体规模与目标正例率
N_FEATURES = 5
N_PRODUCTS = 8
TARGET_RATE = 0.035
COLD_FRAC = 0.40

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
    from scipy.sparse import csr_matrix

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

