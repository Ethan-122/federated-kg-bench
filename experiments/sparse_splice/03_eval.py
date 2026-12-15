#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""03 评测：现有引擎跑 k=0..3；前段选 k，后段只验一次；右删失处理。

分段
----
seg1（选 k）：as_of=第 8 个月（2015-08-28），评估窗口 (8,12] 即 2015-09~2015-12
seg2（验证）：as_of=第 12 个月（2015-12-28），评估窗口 (12,16] 即 2016-01~2016-04

标签
----
y=1：窗口内持有状态由 0 变 1（含停用后重启；报告给出其中首次开户占比）。
负例：窗口结束时仍未持有。主口径剔除「随访不完整」的右删失客户；
敏感性口径把右删失客户当负例。

名单口径
--------
候选 = as_of 时已存在且未持有目标产品的客户；在候选池内按模型分数排序，
Lift@p = top-p% 命中率 / 候选池基线正例率。
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
RESULTS = os.path.join(HERE, "results")
from fkgb.config import EngineConfig  # noqa: E402
from fkgb.eval.lift import lift_metrics  # noqa: E402
from fkgb.features.scoring import fit_and_score, load_inputs  # noqa: E402
from fkgb.graph.relgraph import compute_relation_features  # noqa: E402

TARGET_NAME = "RECIBO"
SEGMENTS = ["seg1", "seg2"]
VERSIONS = ["A_original_degree", "B_berka_sparse"]
SEEDS = [0, 1, 2]
KS = [0, 1, 2, 3]
PCTS = [1, 5, 10]
ARMS = ["random", "degree_only", "linked_only", "rel_only"] + [f"k{k}" for k in KS]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    t0 = time.time()
    labels = {seg: pd.read_csv(os.path.join(DATA, "labels", f"{seg}.csv"))
              for seg in SEGMENTS}
    records = []

    for seed in SEEDS:
        for version in VERSIONS:
            for seg in SEGMENTS:
                meta = json.load(open(os.path.join(
                    DATA, "engine", f"seed{seed}", version, seg, "meta.json"),
                    encoding="utf-8"))
                as_of = meta["as_of"]
                cfg = EngineConfig(
                    customers=os.path.join(DATA, "engine", f"seed{seed}", version, seg,
                                           "customers.csv"),
                    relations=os.path.join(DATA, "engine", f"seed{seed}", version, seg,
                                           "relations.csv"),
                    holdings=os.path.join(DATA, "engine", f"seed{seed}", version, seg,
                                          "holdings.csv"),
                    target_product=TARGET_NAME, out_dir=os.path.join(HERE, "logs", "_tmp"),
                    max_hops=3, hop_decay=0.5, seed=42, as_of=as_of,
                )
                t = time.time()
                inputs = load_inputs(cfg)
                feats_all = compute_relation_features(inputs, cfg)
                # 图里还有匿名 P 节点（非客户），引擎的设计矩阵只取客户行
                feats3 = {key: v[: inputs.n_cust] for key, v in feats_all.items()}
                got = {}
                for k in KS:
                    cfgk = EngineConfig(**{**cfg.__dict__, "max_hops": k})
                    if k == 0:
                        res = fit_and_score(inputs, cfgk)
                    else:
                        feats = {key: v for key, v in feats3.items()
                                 if int(key.rsplit("_h", 1)[1]) <= k}
                        res = fit_and_score(inputs, cfgk, feats=feats)
                    got[f"k{k}"] = dict(zip(res["cand_ids"], res["scores"]))
                rng = np.random.default_rng(4242 + seed)
                got["random"] = {cid: float(rng.random()) for cid in inputs.ids}
                deg = inputs.graph.degrees(inputs.n_cust)
                got["degree_only"] = {cid: float(d) for cid, d in zip(inputs.ids, deg)}
                linked = np.array([cid.startswith("C") and
                                   inputs.graph.index.get(cid, 10 ** 9) < inputs.n_cust and
                                   len(inputs.graph.adj[inputs.graph.index[cid]]) > 0
                                   for cid in inputs.ids])
                # 覆盖指示变量 + 自身特征（隔离「有边」本身带来的增益）
                X = np.column_stack([inputs.X, linked.astype(np.float32)])
                y = inputs.customer_holders().astype(np.int8)
                clf = HistGradientBoostingClassifier(
                    max_iter=250, learning_rate=0.06, max_leaf_nodes=15,
                    min_samples_leaf=20, l2_regularization=1.0,
                    class_weight="balanced", random_state=42)
                clf.fit(X, y)
                is_c = ~y.astype(bool)
                got["linked_only"] = dict(zip(
                    [cid for cid, c in zip(inputs.ids, is_c) if c],
                    clf.predict_proba(X[is_c])[:, 1]))
                # 只用 3 跳关系特征（不看任何自身特征），看关系本身有没有信号
                keys3 = [key for key in sorted(feats3)
                         if int(key.rsplit("_h", 1)[1]) <= 3]
                Xr = np.column_stack([feats3[key] for key in keys3])
                clf_r = HistGradientBoostingClassifier(
                    max_iter=250, learning_rate=0.06, max_leaf_nodes=15,
                    min_samples_leaf=20, l2_regularization=1.0,
                    class_weight="balanced", random_state=42)
                clf_r.fit(Xr, y)
                got["rel_only"] = dict(zip(
                    [cid for cid, c in zip(inputs.ids, is_c) if c],
                    clf_r.predict_proba(Xr[is_c])[:, 1]))

                lab = labels[seg].set_index("customer_id")
                ids = np.array(inputs.ids)
                lab = lab.reindex(ids)
                pool_primary = (lab["present"] & ~lab["holder_at_as_of"] &
                                lab["complete_followup"]).to_numpy()
                pool_all = (lab["present"] & ~lab["holder_at_as_of"]).to_numpy()
                y_primary = lab["acquired"].to_numpy()
                for arm in ARMS:
                    s = np.array([got[arm].get(cid, np.nan) for cid in ids])
                    pools = [("primary", pool_primary), ("censored_as_neg", pool_all),
                             ("linked", pool_primary & linked),
                             ("unlinked", pool_primary & ~linked)]
                    for pool_name, pool in pools:
                        ok = pool & np.isfinite(s)
                        m = lift_metrics(y_primary[ok], s[ok])
                        records.append({"seed": seed, "version": version, "segment": seg,
                                        "pool": pool_name, "arm": arm, **m})
                log(f"seed{seed} {version} {seg}: 候选主口径 {int(pool_primary.sum()):,}，"
                    f"正例 {int(y_primary[pool_primary].sum())}，"
                    f"k0={next(r for r in records if r['seed']==seed and r['version']==version and r['segment']==seg and r['pool']=='primary' and r['arm']=='k0')['lift_5']:.2f} "
                    f"k3={next(r for r in records if r['seed']==seed and r['version']==version and r['segment']==seg and r['pool']=='primary' and r['arm']=='k3')['lift_5']:.2f} "
                    f"({time.time()-t:.1f}s)")

    df = pd.DataFrame(records)
    df.to_csv(os.path.join(RESULTS, "eval_metrics.csv"), index=False, encoding="utf-8-sig")

    # ---------- 汇总表 ----------
    prim = df[df["pool"] == "primary"]
    lines = ["# 评测汇总（主口径=剔除右删失；3 个映射/覆盖 seed）\n"]
    lines.append("\n## 两版 k 曲线（Lift@5%，均值±seed 标准差）\n")
    lines.append("| 版本 | 段 | k=0 | k=1 | k=2 | k=3 | 最优 k |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    curve = {}
    for version in VERSIONS:
        for seg in SEGMENTS:
            vals = {}
            for k in KS:
                a = prim[(prim.version == version) & (prim.segment == seg) &
                         (prim.arm == f"k{k}")]["lift_5"]
                vals[k] = (a.mean(), a.std(ddof=1))
            best = max(KS, key=lambda k: vals[k][0])
            curve[f"{version}|{seg}"] = {"vals": vals, "best_k": best}
            lines.append(f"| {version} | {seg} | " + " | ".join(
                f"{vals[k][0]:.2f}±{vals[k][1]:.2f}" for k in KS) + f" | {best} |")

    lines.append("\n## 前段选 k、后段只验一次（Lift@5%）\n")
    lines.append("| 版本 | seed | 前段最优 k | 前段 k* | 前段 k=0 | 后段 k* | 后段 k=0 | 后段 Δ(k*−k=0) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    sel_rows = []
    for version in VERSIONS:
        for seed in SEEDS:
            d = prim[(prim.version == version) & (prim.seed == seed)]
            v1 = {k: float(d[(d.segment == "seg1") & (d.arm == f"k{k}")]["lift_5"].iloc[0])
                  for k in KS}
            v2 = {k: float(d[(d.segment == "seg2") & (d.arm == f"k{k}")]["lift_5"].iloc[0])
                  for k in KS}
            kstar = max(KS, key=lambda k: v1[k])
            sel_rows.append({"version": version, "seed": seed, "k_star": kstar,
                             "seg1_kstar": v1[kstar], "seg1_k0": v1[0],
                             "seg2_kstar": v2[kstar], "seg2_k0": v2[0],
                             "seg2_delta": v2[kstar] - v2[0]})
            lines.append(f"| {version} | {seed} | {kstar} | {v1[kstar]:.2f} | {v1[0]:.2f} | "
                         f"{v2[kstar]:.2f} | {v2[0]:.2f} | {v2[kstar]-v2[0]:+.2f} |")
    sel_df = pd.DataFrame(sel_rows)
    sel_df.to_csv(os.path.join(RESULTS, "select_verify.csv"), index=False,
                  encoding="utf-8-sig")
    lines.append("\n按版本汇总（seed 均值±SD）：\n")
    lines.append("| 版本 | k* | 前段 k* | 后段 k* | 后段 k=0 | 后段 Δ |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for version in VERSIONS:
        d = sel_df[sel_df.version == version]
        kstar = int(d.k_star.mode().iloc[0])
        lines.append(f"| {version} | {kstar} | {d.seg1_kstar.mean():.2f}±{d.seg1_kstar.std(ddof=1):.2f} | "
                     f"{d.seg2_kstar.mean():.2f}±{d.seg2_kstar.std(ddof=1):.2f} | "
                     f"{d.seg2_k0.mean():.2f}±{d.seg2_k0.std(ddof=1):.2f} | "
                     f"{d.seg2_delta.mean():+.2f}±{d.seg2_delta.std(ddof=1):.2f} |")

    lines.append("\n## 各臂后段（seg2，验证段）表现，均值±SD\n")
    lines.append("| 版本 | random | degree_only | linked_only | rel_only | k=0 | k=1 | k=2 | k=3 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for version in VERSIONS:
        row = []
        for arm in ["random", "degree_only", "linked_only", "rel_only"] + [f"k{k}" for k in KS]:
            a = prim[(prim.version == version) & (prim.segment == "seg2") &
                     (prim.arm == arm)]["lift_5"]
            row.append(f"{a.mean():.2f}±{a.std(ddof=1):.2f}")
        lines.append(f"| {version} | " + " | ".join(row) + " |")

    lines.append("\n## 各臂后段 AUROC（seg2，均值±SD）\n")
    lines.append("| 版本 | random | degree_only | linked_only | rel_only | k=0 | k=1 | k=2 | k=3 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for version in VERSIONS:
        row = []
        for arm in ["random", "degree_only", "linked_only", "rel_only"] + [f"k{k}" for k in KS]:
            a = prim[(prim.version == version) & (prim.segment == "seg2") &
                     (prim.arm == arm)]["auroc"]
            row.append(f"{a.mean():.4f}±{a.std(ddof=1):.4f}")
        lines.append(f"| {version} | " + " | ".join(row) + " |")

    lines.append("\n## 覆盖分层：有边 / 无边客户各自池内排序（seg2，Lift@5%）\n")
    lines.append("| 版本 | 池 | k=0 | k=1 | k=2 | k=3 | 池内正例率 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for version in VERSIONS:
        for pool_name, label in [("linked", "有边"), ("unlinked", "无边")]:
            row = []
            for k in KS:
                a = df[(df.version == version) & (df.segment == "seg2") &
                       (df.pool == pool_name) & (df.arm == f"k{k}")]["lift_5"]
                row.append(f"{a.mean():.2f}")
            base = df[(df.version == version) & (df.segment == "seg2") &
                      (df.pool == pool_name) & (df.arm == "k0")]["base_rate"].mean()
            lines.append(f"| {version} | {label} | " + " | ".join(row)
                         + f" | {base:.4f} |")

    lines.append("\n## 右删失敏感性：把随访不完整客户当负例（seg2，Lift@5%）\n")
    lines.append("| 版本 | k=0 | k=1 | k=2 | k=3 |")
    lines.append("|---|---:|---:|---:|---:|")
    for version in VERSIONS:
        row = []
        for k in KS:
            a = df[(df.version == version) & (df.segment == "seg2") &
                   (df.pool == "censored_as_neg") & (df.arm == f"k{k}")]["lift_5"]
            row.append(f"{a.mean():.2f}")
        lines.append(f"| {version} | " + " | ".join(row) + " |")

    with open(os.path.join(RESULTS, "tables.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    out = {
        "config": {"seeds": SEEDS, "versions": VERSIONS, "segments": SEGMENTS,
                   "ks": KS, "target": TARGET_NAME,
                   "primary_pool": "present & ~holder & complete_followup",
                   "label": "window 内持有状态 0->1（含重启）"},
        "curve": {k: {"vals": {kk: list(vv) for kk, vv in v["vals"].items()},
                      "best_k": v["best_k"]} for k, v in curve.items()},
        "select_verify": sel_rows,
        "n_records": int(len(df)),
        "runtime_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(RESULTS, "eval_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    log(f"完成，用时 {out['runtime_seconds']}s；写出 results/eval_metrics.csv, "
        f"select_verify.csv, tables.md, eval_results.json")


if __name__ == "__main__":
    main()
