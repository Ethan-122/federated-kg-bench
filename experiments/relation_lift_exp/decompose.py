#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 B 臂的增益拆成"度数/活跃度"与"邻域组成"两部分（不做重连，直接按列分组）。"""
import argparse
import gc
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_experiment as R
from sklearn.ensemble import HistGradientBoostingClassifier

QS = [0.70, 0.80, 0.90]


def build(x, ei, et, ts, y, has_label, t_first, rows, cutoff, keep):
    feats, _, _ = R.build_relation_features(x, ei, et, ts, cutoff, y, has_label, t_first)
    names = ["base%d" % i for i in range(x.shape[1])] + sorted(feats.keys())
    cols = [x[rows]] + [feats[k][rows][:, None] for k in sorted(feats.keys())]
    M = np.concatenate(cols, axis=1).astype(np.float32)
    keep_idx = [i for i, nme in enumerate(names) if nme.startswith("base") or keep(nme)]
    out = M[:, keep_idx]
    del feats, M
    gc.collect()
    return out


def main():
    ap = argparse.ArgumentParser(description="关系增益拆解：度数/时间 vs 邻域组成")
    ap.add_argument("--data", required=True, help="DGraphFin dgraph.npz 路径")
    ap.add_argument("--out-dir", default=os.path.join(HERE, "logs"), help="输出目录")
    args = ap.parse_args()

    x, y, ei, et, ts = R.load_npz(args.data)
    n = x.shape[0]
    has_label = (y == 0) | (y == 1)
    t_first = R.node_first_appearance(ei, ts, n)
    lf = t_first[has_label]
    B = [int(np.quantile(lf, q)) for q in QS] + [int(ts.max()) + 1]
    train_nodes = np.where(has_label & (t_first < B[0]))[0]
    cohorts = [np.where(has_label & (t_first >= B[k]) & (t_first < B[k + 1]))[0] for k in range(3)]
    test_nodes = np.concatenate(cohorts)
    period = np.concatenate([np.full(c.size, k + 1) for k, c in enumerate(cohorts)])
    y_te = y[test_nodes].astype(np.int8)

    is_deg = lambda s: s.startswith(("deg", "ts_"))
    is_nbr = lambda s: s.startswith(("nbr", "cos"))

    specs = {
        "A_base": lambda s: False,
        "B1_plus_degree": is_deg,
        "B2_plus_neighbour": is_nbr,
        "B_all": lambda s: True,
    }

    mats = {k: {"train": None, "test": []} for k in specs}
    t0 = time.time()
    for k in range(4):
        cutoff = B[0] if k == 0 else B[k]
        rows = train_nodes if k == 0 else cohorts[k - 1]
        R.log(f"构建第 {k} 组特征（cutoff={cutoff}, rows={rows.size}）...")
        for name, keep in specs.items():
            M = build(x, ei, et, ts, y, has_label, t_first, rows, cutoff, keep)
            if k == 0:
                mats[name]["train"] = M
            else:
                mats[name]["test"].append(M)
        if k == 0:
            R.log("  训练集列数：" + ", ".join(f"{k}={v['train'].shape[1]}" for k, v in mats.items()))

    res = {"meta": {"boundaries": B, "train": int(train_nodes.size),
                    "cohorts": [int(c.size) for c in cohorts],
                    "elapsed_feat_sec": round(time.time() - t0, 1)}, "arms": {}}
    for name, m in mats.items():
        Xtr = m["train"]
        Xte = np.concatenate(m["test"], axis=0)
        R.log(f"训练 {name}: {Xtr.shape} -> {Xte.shape}")
        clf = HistGradientBoostingClassifier(
            max_iter=120, learning_rate=0.1, max_leaf_nodes=31, early_stopping=True,
            validation_fraction=0.1, n_iter_no_change=10, random_state=R.RNG)
        clf.fit(Xtr, y[train_nodes])
        sc = clf.predict_proba(Xte)[:, 1]
        ev = R.evaluate(y_te, sc, [1, 2, 3], period)
        ev["n_iter"] = int(clf.n_iter_)
        res["arms"][name] = ev
        R.log(f"  {name}: AUROC={ev['auroc']:.4f} AP={ev['ap']:.4f} "
              f"lift1%={ev['periods'][0]['lifts']['1%']['lift']:.2f}")
        del clf, Xte
        gc.collect()

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "decompose.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    R.log("已写入 decompose.json")


if __name__ == "__main__":
    main()
