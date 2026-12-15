"""客户特征矩阵与打分模型。

``Inputs`` 是打分管线共享的数据容器（客户特征、关系图、持有者掩码），
``build_design_matrix`` 把自身特征与多跳关系特征拼成设计矩阵，
``fit_and_score`` 用 HistGradientBoosting 训练并对未持有目标产品的客户打分。
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from ..config import EngineConfig
from ..graph.relgraph import RelGraph


class Inputs:
    def __init__(self, ids, X, feat_names, holder_mask, graph, names, types, n_cust):
        self.ids = ids                  # 客户 id（客户表的行顺序）
        self.X = X                      # 客户特征矩阵
        self.feat_names = feat_names
        self.holder_mask = holder_mask  # 覆盖 graph.node_ids 的 bool 数组
        self.graph = graph
        self.names = names              # node_id -> 展示名
        self.types = types              # node_id -> 节点类型
        self.n_cust = n_cust

    def customer_holders(self):
        return self.holder_mask[: self.n_cust]


def build_feature_matrix(df, id_col):
    """数值列直接用；低基数文本列 one-hot。"""
    mats, names = [], []
    for col in df.columns:
        if col == id_col:
            continue
        s = df[col]
        if pd.api.types.is_numeric_dtype(s):
            mats.append(s.to_numpy(dtype=np.float64))
            names.append(col)
        elif s.nunique(dropna=False) <= 12:
            d = pd.get_dummies(s.astype(str), prefix=col, dummy_na=True)
            mats.append(d.to_numpy(dtype=np.float64))
            names.extend(list(d.columns))
    if not mats:
        raise ValueError("客户表除 id 外没有任何可用特征列")
    X = np.column_stack(mats).astype(np.float32)
    return X, names


# 旧名保留（工作台内部调用）
_build_feature_matrix = build_feature_matrix


def load_inputs(cfg: EngineConfig) -> Inputs:
    """读取客户表 / 关系表 / 持有表，按 as_of 截断后构图。"""
    cust = pd.read_csv(cfg.customers, dtype={cfg.id_col: str})
    ids = cust[cfg.id_col].astype(str).tolist()
    if len(set(ids)) != len(ids):
        raise ValueError("客户表 customer_id 有重复")
    X, feat_names = build_feature_matrix(cust, cfg.id_col)

    hold = pd.read_csv(
        cfg.holdings,
        dtype={cfg.hold_id_col: str, cfg.hold_product_col: str},
    )
    if cfg.hold_date_col in hold.columns and cfg.as_of is not None:
        hold = hold[pd.to_numeric(hold[cfg.hold_date_col], errors="coerce") <= cfg.as_of]
    target = str(cfg.target_product)
    held = hold[hold[cfg.hold_product_col].astype(str) == target]
    holder_ids = set(held[cfg.hold_id_col].astype(str)) & set(ids)
    if not holder_ids:
        raise ValueError(f"持有表里没有任何客户持有目标产品 {target}，无法训练")

    rel = pd.read_csv(
        cfg.relations,
        dtype={cfg.src_col: str, cfg.dst_col: str, cfg.rel_col: str},
    )
    if cfg.ts_col in rel.columns and cfg.as_of is not None:
        rel = rel[pd.to_numeric(rel[cfg.ts_col], errors="coerce") <= cfg.as_of]

    allowed = set(cfg.rel_types) if cfg.rel_types else None
    if allowed is not None:
        rel = rel[rel[cfg.rel_col].astype(str).isin(allowed)]

    names, types = {}, {}
    if cfg.entities and os.path.exists(cfg.entities):
        ent = pd.read_csv(cfg.entities, dtype=str)
        idc = "node_id" if "node_id" in ent.columns else ent.columns[0]
        for row in ent.itertuples(index=False):
            d = row._asdict()
            nid = str(d[idc])
            names[nid] = str(d.get("label", nid))
            types[nid] = str(d.get("type", ""))

    node_ids = list(ids)
    seen = set(ids)
    for s, d in zip(rel[cfg.src_col].astype(str), rel[cfg.dst_col].astype(str)):
        for nid in (s, d):
            if nid not in seen:
                seen.add(nid)
                node_ids.append(nid)

    graph = RelGraph(node_ids)
    for idx, s, d, rt in zip(rel.index, rel[cfg.src_col].astype(str),
                             rel[cfg.dst_col].astype(str), rel[cfg.rel_col].astype(str)):
        if s == d:
            continue
        graph.add_edge(graph.index[s], graph.index[d], rt, int(idx) + 2)  # +2 = CSV 文件行号

    holder_mask = np.zeros(graph.n, dtype=bool)
    for nid in holder_ids:
        holder_mask[graph.index[nid]] = True

    return Inputs(ids, X, feat_names, holder_mask, graph, names, types, len(ids))


def build_design_matrix(inputs: Inputs, cfg: EngineConfig, feats=None):
    """自身特征 + 关系特征（按 key 排序，保证列顺序稳定）。"""
    mats = [inputs.X]
    names = list(inputs.feat_names)
    if cfg.max_hops > 0:
        if feats is None:
            from ..graph.relgraph import compute_relation_features
            feats = compute_relation_features(inputs, cfg)
        for key in sorted(feats):
            mats.append(feats[key][:, None])
            names.append(key)
    return np.hstack(mats).astype(np.float32), names


def fit_and_score(inputs: Inputs, cfg: EngineConfig, feats=None):
    """训练打分模型，返回候选客户及其分数（只对未持有者打分）。"""
    X, names = build_design_matrix(inputs, cfg, feats)
    y = inputs.customer_holders().astype(np.int8)
    Xc = X[: inputs.n_cust]

    try:
        clf = HistGradientBoostingClassifier(
            max_iter=250, learning_rate=0.06, max_leaf_nodes=15,
            min_samples_leaf=20, l2_regularization=1.0,
            class_weight="balanced", random_state=cfg.seed,
        )
    except TypeError:  # 老版本 sklearn 没有 class_weight
        clf = HistGradientBoostingClassifier(
            max_iter=250, learning_rate=0.06, max_leaf_nodes=15,
            min_samples_leaf=20, l2_regularization=1.0, random_state=cfg.seed,
        )
    clf.fit(Xc, y)

    is_cand = ~y.astype(bool)
    scores = clf.predict_proba(Xc[is_cand])[:, 1]
    cand_ids = [cid for cid, c in zip(inputs.ids, is_cand) if c]
    return {
        "cand_ids": cand_ids,
        "scores": scores,
        "design_names": names,
        "n_train": int(Xc.shape[0]),
        "n_pos": int(y.sum()),
        "n_cand": len(cand_ids),
        "model": clf,
    }


def rank_candidates(cand_ids, scores):
    """按分数降序给出 rank。"""
    order = np.argsort(-scores, kind="stable")
    rows = []
    for rank, i in enumerate(order, start=1):
        rows.append({"customer_id": cand_ids[i], "score": float(scores[i]), "rank": rank})
    return rows
