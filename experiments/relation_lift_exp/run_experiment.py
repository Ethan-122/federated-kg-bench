#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
DGraphFin 关系增益对照实验（三臂 + 泄漏对照）

A 臂：仅节点自带 20 维特征
B 臂：A + 关系特征（按时间截断的真实图）
C 臂：A + 关系特征（边在同类内随机重连，度数分布保持）
D-leak：B + 邻域标签均值（使用全部标签，故意泄漏，只作诊断）
D-hist：B + 邻域标签均值（只用评分时点之前"已出现"节点的标签，伪历史）

划分：严格按边时间戳。训练在 t<T0 的图上评分 t_first<T0 的节点；
测试分 3 个互不重叠的期次，第 k 期名单 = 在 [B_{k-1}, B_k) 首次出现的节点，
在 B_k 评分，特征只用 ts < B_k 的边。

用法：
  /opt/sfenv/bin/python run_experiment.py --data /mnt/c/.../dgraph.npz --out-dir ./logs
"""
import argparse
import gc
import json
import os
import time

import numpy as np
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

RNG = 42
N_TYPES = 11
RECENT_WINDOW = 30


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)


def load_npz(path):
    d = np.load(path, allow_pickle=True)
    x = np.asarray(d["x"], dtype=np.float32)
    y = np.asarray(d["y"], dtype=np.int64)
    ei = np.asarray(d["edge_index"], dtype=np.int64)
    et = np.asarray(d["edge_type"], dtype=np.int64)
    ts = np.asarray(d["edge_timestamp"], dtype=np.int64)
    return x, y, ei, et, ts


def node_first_appearance(ei, ts, n):
    t = np.full(n, np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(t, ei[:, 0], ts)
    np.minimum.at(t, ei[:, 1], ts)
    return t


def shuffle_edges(ei, et, ts, seed):
    """在同类边内随机重连 dst，保持每个节点的出度与各类型的边数、时间分布不变。"""
    rng = np.random.default_rng(seed)
    src = ei[:, 0].copy()
    dst = ei[:, 1].copy()
    new_dst = dst.copy()
    for k in range(1, N_TYPES + 1):
        idx = np.where(et == k)[0]
        if idx.size > 1:
            perm = rng.permutation(idx.size)
            new_dst[idx] = dst[idx[perm]]
    # 保持 ts 与位置绑定；src 不变 → 各类型出度不变
    return np.stack([src, new_dst], axis=1), dst


def build_relation_features(x, ei, et, ts, cutoff, label, has_label, t_first, seed=None):
    """只用 ts < cutoff 的边构造关系特征。"""
    n = x.shape[0]
    m = ts < cutoff
    src_all = ei[m, 0]
    dst_all = ei[m, 1]
    et_m = et[m]
    ts_m = ts[m]
    if seed is not None:
        ei2, _ = shuffle_edges(ei[m], et_m, ts_m, seed)
        src_all, dst_all = ei2[:, 0], ei2[:, 1]

    feats = {}
    deg_out = np.bincount(src_all, minlength=n).astype(np.float32)
    deg_in = np.bincount(dst_all, minlength=n).astype(np.float32)
    feats["deg_out"] = deg_out
    feats["deg_in"] = deg_in
    feats["deg_total"] = deg_out + deg_in
    for k in range(1, N_TYPES + 1):
        mm = et_m == k
        feats[f"deg_type{k}"] = (
            np.bincount(src_all[mm], minlength=n) + np.bincount(dst_all[mm], minlength=n)
        ).astype(np.float32)

    # 无向邻接（对称）
    rows = np.concatenate([src_all, dst_all])
    cols = np.concatenate([dst_all, src_all])
    data = np.ones(rows.size, dtype=np.float32)
    A = sparse.csr_matrix((data, (rows, cols)), shape=(n, n))
    A.sum_duplicates()
    deg = np.asarray(A.sum(axis=1)).ravel().astype(np.float32)
    inv = np.where(deg > 0, 1.0 / np.maximum(deg, 1e-9), 0.0).astype(np.float32)

    X = x
    hop1 = np.asarray(A @ X, dtype=np.float32)
    hop1 *= inv[:, None]
    for j in range(X.shape[1]):
        feats[f"nbr_mean_{j}"] = hop1[:, j]

    # 1 跳余弦相似度
    nv = np.linalg.norm(X, axis=1)
    nm = np.linalg.norm(hop1, axis=1)
    dot = np.einsum("ij,ij->i", X, hop1)
    feats["cos_to_nbr"] = np.where((nv > 0) & (nm > 0), dot / np.maximum(nv * nm, 1e-9), 0.0).astype(np.float32)

    # 2 跳邻域均值
    A2 = A @ A
    deg2 = np.asarray(A2.sum(axis=1)).ravel().astype(np.float32)
    inv2 = np.where(deg2 > 0, 1.0 / np.maximum(deg2, 1e-9), 0.0).astype(np.float32)
    hop2 = np.asarray(A2 @ X, dtype=np.float32)
    hop2 *= inv2[:, None]
    for j in range(X.shape[1]):
        feats[f"nbr2_mean_{j}"] = hop2[:, j]
    del A2, hop2
    gc.collect()

    # 时间特征
    cnt = deg
    ts_sum = np.bincount(src_all, weights=ts_m, minlength=n) + np.bincount(dst_all, weights=ts_m, minlength=n)
    ts_max = np.zeros(n, dtype=np.float32)
    np.maximum.at(ts_max, src_all, ts_m.astype(np.float32))
    np.maximum.at(ts_max, dst_all, ts_m.astype(np.float32))
    feats["ts_mean"] = np.where(cnt > 0, ts_sum / np.maximum(cnt, 1e-9), 0.0).astype(np.float32)
    feats["ts_max"] = ts_max
    recent = ts_m > (cutoff - RECENT_WINDOW)
    feats["deg_recent30"] = (
        np.bincount(src_all[recent], minlength=n) + np.bincount(dst_all[recent], minlength=n)
    ).astype(np.float32)

    return feats, A, inv


def add_label_neighbor_feature(feats, A, y, has_label, cutoff_or_none, t_first):
    """邻域标签均值。cutoff_or_none=None 表示使用全部标签（故意泄漏）。"""
    lab = np.where(has_label, y.astype(np.float32), 0.0)
    hl = has_label.astype(np.float32)
    if cutoff_or_none is not None:
        ok = (t_first < cutoff_or_none) & has_label
        lab = np.where(ok, y.astype(np.float32), 0.0)
        hl = ok.astype(np.float32)
    num = np.asarray(A @ lab, dtype=np.float32)
    den = np.asarray(A @ hl, dtype=np.float32)
    feats["nbr_label_mean"] = np.where(den > 0, num / np.maximum(den, 1e-9), 0.0).astype(np.float32)
    feats["nbr_label_cnt"] = den
    return feats


def to_matrix(feats, base, rows):
    cols = [base[rows]]
    for k in sorted(feats.keys()):
        cols.append(feats[k][rows][:, None])
    return np.concatenate(cols, axis=1).astype(np.float32)


def evaluate(y_true, score, periods, period_idx):
    out = {}
    out["n"] = int(y_true.size)
    out["pos"] = int(y_true.sum())
    out["base_rate"] = float(y_true.mean()) if y_true.size else 0.0
    if y_true.size and 0 < y_true.sum() < y_true.size:
        out["auroc"] = float(roc_auc_score(y_true, score))
        out["ap"] = float(average_precision_score(y_true, score))
    else:
        out["auroc"] = None
        out["ap"] = None
    out["periods"] = []
    for p in periods:
        sel = period_idx == p
        yt = y_true[sel]
        sc = score[sel]
        rec = {"period": p, "n": int(yt.size), "pos": int(yt.sum()),
               "base_rate": float(yt.mean()) if yt.size else 0.0, "lifts": {}}
        order = np.argsort(-sc)
        for kp in (1, 5, 10):
            take = max(1, int(round(yt.size * kp / 100.0)))
            hits = float(yt[order[:take]].sum())
            prec = hits / take
            rec["lifts"][f"{kp}%"] = {
                "k": int(take), "precision": float(prec),
                "lift": float(prec / yt.mean()) if yt.size and yt.mean() > 0 else None,
                "hits": hits,
            }
        out["periods"].append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--quantiles", default="0.70,0.80,0.90")
    ap.add_argument("--max-iter", type=int, default=120)
    ap.add_argument("--shuffle-seed", type=int, default=7)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t_start = time.time()

    log("载入数据 ...")
    x, y, ei, et, ts = load_npz(args.data)
    n = x.shape[0]
    log(f"nodes={n} edges={ei.shape[0]} feat_dim={x.shape[1]}")

    has_label = (y == 0) | (y == 1)
    log(f"labeled={int(has_label.sum())} pos={int((y == 1).sum())} background={int(((y == 2) | (y == 3)).sum())} unlabeled={int((y == -100).sum())}")

    t_first = node_first_appearance(ei, ts, n)
    labeled_first = t_first[has_label]
    qs = [float(v) for v in args.quantiles.split(",")]
    B = [int(np.quantile(labeled_first, q)) for q in qs]
    B.append(int(ts.max()) + 1)
    log(f"期次边界 B0..B3 = {B}（按已标注节点首次出现时间的 {qs} 分位）")

    T0 = B[0]
    train_nodes = np.where(has_label & (t_first < T0))[0]
    cohorts = []
    for k in range(3):
        lo, hi = B[k], B[k + 1]
        cohorts.append(np.where(has_label & (t_first >= lo) & (t_first < hi))[0])
    log(f"train={train_nodes.size} cohorts={[int(c.size) for c in cohorts]}")

    result = {
        "meta": {
            "dataset": "DGraphFin (mirror: hf-mirror.com/datasets/cryoushiwo/DGraph, file DGraph/raw/dgraph.npz)",
            "version_note": "镜像版本：20 维特征 / 欺诈 13183；官方 README 为 17 维 / 15509，数值不一致",
            "n_nodes": int(n), "n_edges": int(ei.shape[0]),
            "labeled": int(has_label.sum()), "positives": int((y == 1).sum()),
            "pos_rate_labeled": float((y == 1).sum() / has_label.sum()),
            "boundaries": B, "train_size": int(train_nodes.size),
            "cohort_sizes": [int(c.size) for c in cohorts],
            "model": "HistGradientBoostingClassifier(max_iter=%d, lr=0.1, max_leaf_nodes=31, early_stopping=True, validation_fraction=0.1, random_state=%d)" % (args.max_iter, RNG),
        },
        "arms": {},
    }

    # ---------- 训练集特征（截止 T0） ----------
    log("构建训练特征（真实图，ts<T0）...")
    f_real_train, A_train, _ = build_relation_features(x, ei, et, ts, T0, y, has_label, t_first)
    XA_train = x[train_nodes]
    XB_train = to_matrix(f_real_train, x, train_nodes)

    # 泄漏对照臂的训练特征（同样截止 T0；D-leak 用全部标签，D-hist 用 T0 之前已出现节点的标签）
    train_leak = add_label_neighbor_feature(dict(f_real_train), A_train, y, has_label, None, t_first)
    XDleak_train = to_matrix(train_leak, x, train_nodes)
    train_hist = add_label_neighbor_feature(dict(f_real_train), A_train, y, has_label, T0, t_first)
    XDhist_train = to_matrix(train_hist, x, train_nodes)
    del f_real_train, train_leak, train_hist, A_train
    gc.collect()
    log(f"train matrices: A={XA_train.shape} B={XB_train.shape}")

    # C 臂训练特征：同一 T0 截断，但边在同类内随机重连
    log("构建训练特征（重连图 C 臂）...")
    f_shuf_train, _, _ = build_relation_features(x, ei, et, ts, T0, y, has_label, t_first, seed=args.shuffle_seed)
    XC_train = to_matrix(f_shuf_train, x, train_nodes)
    del f_shuf_train
    gc.collect()
    log(f"train matrix C={XC_train.shape}")

    # ---------- 测试期次特征（每个期次独立截断） ----------
    test_rows = []
    period_idx = []
    XA_test, XB_test, XC_test, XDleak_test, XDhist_test = [], [], [], [], []
    for k, cohort in enumerate(cohorts):
        cutoff = B[k + 1]
        log(f"构建第 {k+1} 期特征（真实图，ts<{cutoff}，cohort={cohort.size}）...")
        f_real, A, _ = build_relation_features(x, ei, et, ts, cutoff, y, has_label, t_first)
        log(f"  构建第 {k+1} 期特征（重连图 C 臂）...")
        f_shuf, _, _ = build_relation_features(x, ei, et, ts, cutoff, y, has_label, t_first, seed=args.shuffle_seed + k)

        XA_test.append(x[cohort])
        XB_test.append(to_matrix(f_real, x, cohort))
        XC_test.append(to_matrix(f_shuf, x, cohort))

        f_leak = add_label_neighbor_feature(dict(f_real), A, y, has_label, None, t_first)
        XDleak_test.append(to_matrix(f_leak, x, cohort))
        f_hist = add_label_neighbor_feature(dict(f_real), A, y, has_label, cutoff, t_first)
        XDhist_test.append(to_matrix(f_hist, x, cohort))

        test_rows.append(cohort)
        period_idx.append(np.full(cohort.size, k + 1))
        del f_real, f_shuf, f_leak, f_hist, A
        gc.collect()

    test_nodes = np.concatenate(test_rows)
    period_arr = np.concatenate(period_idx)
    y_te = y[test_nodes].astype(np.int8)
    log(f"test total={test_nodes.size} pos={int(y_te.sum())}")

    arms = {
        "A_features_only": (XA_train, np.concatenate(XA_test, axis=0)),
        "B_plus_relations": (XB_train, np.concatenate(XB_test, axis=0)),
        "C_shuffled_relations": (XC_train, np.concatenate(XC_test, axis=0)),
        "D_leak_labels": (XDleak_train, np.concatenate(XDleak_test, axis=0)),
        "D_hist_labels": (XDhist_train, np.concatenate(XDhist_test, axis=0)),
    }

    for name, (Xtr, Xte) in arms.items():
        log(f"训练 {name}: train={Xtr.shape} test={Xte.shape}")
        t0 = time.time()
        clf = HistGradientBoostingClassifier(
            max_iter=args.max_iter, learning_rate=0.1, max_leaf_nodes=31,
            early_stopping=True, validation_fraction=0.1, n_iter_no_change=10,
            random_state=RNG, verbose=0,
        )
        clf.fit(Xtr, y[train_nodes])
        score = clf.predict_proba(Xte)[:, 1]
        ev = evaluate(y_te, score, [1, 2, 3], period_arr)
        ev["fit_sec"] = round(time.time() - t0, 1)
        ev["n_iter"] = int(clf.n_iter_)
        result["arms"][name] = ev
        log(f"  {name}: AUROC={ev['auroc']} AP={ev['ap']} lift1%={ev['periods'][0]['lifts']['1%']['lift']} ({ev['fit_sec']}s, iter={ev['n_iter']})")
        del clf
        gc.collect()

    result["meta"]["elapsed_sec"] = round(time.time() - t_start, 1)
    out = os.path.join(args.out_dir, "result.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    log(f"结果已写入 {out}")


if __name__ == "__main__":
    main()
