"""零对照：保留连接规模/度数，只破坏"关系内容"的随机化。

零对照的用途是把"连接规模带来的增益"和"关系本身带来的增益"分开：

* ``shuffle_edges`` 在同类边内随机重连终点，保持每个节点的出度、各类型边数与时间分布；
* ``random_bipartite_matching`` 把邻居随机分配给 owner，保持每边度=1；
* ``rewire_pairs`` 在 (src, dst, rel) 三元组表上做同类内随机重连，供引擎级零对照使用。
"""

from __future__ import annotations

import numpy as np


def shuffle_edges(ei, et, ts, seed, n_types=11):
    """在同类边内随机重连 dst，保持每个节点的出度与各类型的边数、时间分布不变。

    返回 (新 edge_index, 原 dst)。``ts`` 只为接口对齐保留（时间戳与位置绑定，不参与置换）。
    """
    rng = np.random.default_rng(seed)
    src = ei[:, 0].copy()
    dst = ei[:, 1].copy()
    new_dst = dst.copy()
    for k in range(1, n_types + 1):
        idx = np.where(et == k)[0]
        if idx.size > 1:
            perm = rng.permutation(idx.size)
            new_dst[idx] = dst[idx[perm]]
    # 保持 ts 与位置绑定；src 不变 → 各类型出度不变
    return np.stack([src, new_dst], axis=1), dst


def random_bipartite_matching(owners, neighbors, rng):
    """把邻居随机分配给 owner，保持每边度=1。"""
    perm = rng.permutation(np.asarray(neighbors))
    return [(int(o), int(d)) for o, d in zip(owners, perm)]


def rewire_pairs(src, dst, rel, seed):
    """(src, dst, rel) 表上的零对照：按关系类型分组后随机重连 dst。

    保持：每个 (src, rel_type) 的出度、各关系类型的边数；
    破坏：边两端的关系内容（同配性、群体结构）。
    """
    rng = np.random.default_rng(seed)
    src = np.asarray(src)
    dst = np.asarray(dst)
    rel = np.asarray(rel)
    new_dst = dst.copy()
    for r in np.unique(rel):
        idx = np.where(rel == r)[0]
        if idx.size > 1:
            new_dst[idx] = dst[idx[rng.permutation(idx.size)]]
    return src.copy(), new_dst, rel.copy()


def shuffle_relation_table(df, rel_col="rel_type", dst_col="dst", seed=42):
    """在 DataFrame 上做关系零对照：同一关系类型内随机重连终点。

    保持每一行的 src / 单据类型 / 时间，以及每个 (src, rel_type) 的出度；
    破坏"哪两个人由这张单据连起来"。
    """
    rng = np.random.default_rng(seed)
    out = df.copy()
    dst = out[dst_col].to_numpy().copy()
    rel = out[rel_col].to_numpy()
    for rt in np.unique(rel):
        idx = np.nonzero(rel == rt)[0]
        if idx.size > 1:
            dst[idx] = dst[idx[rng.permutation(idx.size)]]
    out[dst_col] = dst
    return out


def shuffle_membership_table(df, org_type_col="org_type", id_col="customer_id", seed=42):
    """组织归属零对照：同一 org_type 内随机置换 customer_id。

    保持组织规模、每个组织的起止日期分布与总行数；
    破坏"谁属于哪个组织"，因此同公司/同行业的持有率不再有真实口径效应。
    """
    rng = np.random.default_rng(seed)
    out = df.copy()
    cid = out[id_col].to_numpy().copy()
    org_type = out[org_type_col].to_numpy()
    for ot in np.unique(org_type):
        idx = np.nonzero(org_type == ot)[0]
        if idx.size > 1:
            cid[idx] = cid[idx[rng.permutation(idx.size)]]
    out[id_col] = cid
    return out
