#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""合成数据上的评测：多跳关系 vs 一跳 vs 基线 vs 重连零对照

基线
----
random        均匀随机分数
self_only     只用客户自身特征（引擎 --max-hops 0）
degree_only   只用度数（连接规模），不看任何关系内容
hop1          自身特征 + 1 跳关系特征
hop2 / hop3   自身特征 + 1..2 / 1..3 跳关系特征（引擎默认）
hop3_rewired  与 hop3 完全同构，但关系边随机重连（保留每点度数与各类型边数）

指标
----
复用 fkgb.eval.lift.evaluate_periods：按名单算 Precision/Lift@1%/5%/10% 与命中数。
评估只使用 truth.csv 中 split=eval 的客户（这些客户在持有表里没有任何目标产品记录）。

用法
----
python run_eval.py --out-dir . --data-root data --n 6000 --seeds 1 2 3 --rhos 0.0 0.2 0.4 0.6 0.8 1.0
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fkgb.config import EngineConfig
from fkgb.eval.lift import evaluate_periods, first_crossing
from fkgb.features.scoring import fit_and_score, load_inputs
from fkgb.graph.relgraph import compute_relation_features
from fkgb.mining.customer import diagnostics
from fkgb.synth.customer import TARGET_PRODUCT, generate

ARMS = ["random", "self_only", "degree_only", "hop1", "hop2", "hop3", "hop3_rewired"]
METRICS = ["auroc", "ap", "lift_1", "lift_5", "lift_10", "hits_1", "hits_5", "hits_10"]

_LOG = None


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if _LOG is not None:
        with open(_LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def eval_scores(eval_ids, eval_y, score_by_id):
    scores = np.asarray([score_by_id[cid] for cid in eval_ids], dtype=np.float64)
    ev = evaluate_periods(eval_y.astype(np.int64), scores, [1], np.ones(eval_y.size, dtype=np.int64))
    p = ev["periods"][0]["lifts"]
    return {
        "auroc": ev["auroc"], "ap": ev["ap"],
        "lift_1": p["1%"]["lift"], "lift_5": p["5%"]["lift"], "lift_10": p["10%"]["lift"],
        "hits_1": p["1%"]["hits"], "hits_5": p["5%"]["hits"], "hits_10": p["10%"]["hits"],
        "n_eval": int(eval_y.size), "n_pos_eval": int(eval_y.sum()),
        "base_rate": float(eval_y.mean()),
    }


def pooled_concordance(inputs, full_cfg):
    """关系质量：已知持有者之间「两端都持有」的比例 / 随机期望。只用训练期已知持有。"""
    diag = diagnostics(inputs, full_cfg)
    base = diag["base_holder_rate"]
    both = sum(d["both_holder"] for d in diag["per_rel_type"].values())
    edges = sum(d["edges"] for d in diag["per_rel_type"].values())
    rate = both / max(edges, 1)
    return {
        "n_edges_customer": int(edges),
        "both_holder_rate": round(rate, 4),
        "base_rate": base,
        "expected_rate": round(base * base, 4),
        "concordance_lift": round(rate / (base * base), 3) if base > 0 else None,
        "per_type": {k: {"edges": v["edges"], "concordance_lift": v["holder_concordance_lift"]}
                     for k, v in diag["per_rel_type"].items()},
    }


def make_cfg(data_dir, relations_name, max_hops, seed, target=TARGET_PRODUCT):
    return EngineConfig(
        customers=str(Path(data_dir) / "customers.csv"),
        relations=str(Path(data_dir) / relations_name),
        holdings=str(Path(data_dir) / "holdings.csv"),
        target_product=target,
        out_dir=str(Path(data_dir) / "_unused"),
        max_hops=max_hops,
        hop_decay=0.5,
        seed=seed,
    )


def run_one(seed, rho, n, data_root):
    data_dir = Path(data_root) / f"seed{seed}_rho{rho:.1f}"
    meta = generate(seed, rho, data_dir, n=n, n_groups=max(50, n // 20),
                              write_rewired=True)
    truth = pd.read_csv(data_dir / "truth.csv", dtype={"customer_id": str})
    ev_rows = truth[truth["split"] == "eval"]
    eval_ids = ev_rows["customer_id"].tolist()
    eval_y = ev_rows["y"].to_numpy()

    cfg3 = make_cfg(data_dir, "relations.csv", 3, seed)
    inputs = load_inputs(cfg3)
    feats3 = compute_relation_features(inputs, cfg3)

    scores = {}
    rng = np.random.default_rng(seed * 1000 + 77)
    scores["random"] = {cid: float(rng.random()) for cid in inputs.ids}

    deg = inputs.graph.degrees(inputs.n_cust)
    scores["degree_only"] = {cid: float(d) for cid, d in zip(inputs.ids, deg)}

    for arm, hops in [("self_only", 0), ("hop1", 1), ("hop2", 2)]:
        cfg = make_cfg(data_dir, "relations.csv", hops, seed)
        feats = None if hops == 0 else {k: v for k, v in feats3.items()
                                        if int(k.rsplit("_h", 1)[1]) <= hops}
        res = fit_and_score(inputs, cfg, feats=feats)
        scores[arm] = dict(zip(res["cand_ids"], res["scores"]))

    res = fit_and_score(inputs, cfg3, feats=feats3)
    scores["hop3"] = dict(zip(res["cand_ids"], res["scores"]))

    cfg3w = make_cfg(data_dir, "relations_rewired.csv", 3, seed)
    inputs_w = load_inputs(cfg3w)
    feats_w = compute_relation_features(inputs_w, cfg3w)
    resw = fit_and_score(inputs_w, cfg3w, feats=feats_w)
    scores["hop3_rewired"] = dict(zip(resw["cand_ids"], resw["scores"]))

    out = {}
    for arm in ARMS:
        out[arm] = eval_scores(eval_ids, eval_y, scores[arm])
    quality = pooled_concordance(inputs, cfg3)
    return out, quality, meta


def mean_std(vals):
    a = np.asarray(vals, dtype=np.float64)
    return float(a.mean()), (float(a.std(ddof=1)) if a.size > 1 else 0.0)


def main():
    ap = argparse.ArgumentParser(description="多跳关系找潜在客户：合成数据评测")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--rhos", type=float, nargs="+", default=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    args = ap.parse_args()

    out_root = Path(args.out_dir).resolve()
    results_dir = out_root / "results"
    logs_dir = out_root / "logs"
    results_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    global _LOG
    _LOG = logs_dir / "run.log"
    _LOG.write_text("", encoding="utf-8")

    rhos = [round(float(r), 1) for r in args.rhos]
    seeds = list(args.seeds)
    log("=" * 80)
    log("多跳关系找潜在客户 · 合成数据评测")
    log(f"n={args.n} seeds={seeds} rhos={rhos} arms={ARMS}")
    log("=" * 80)

    per_seed = {}
    t0 = time.time()
    for seed in seeds:
        per_seed[str(seed)] = {}
        for rho in rhos:
            t = time.time()
            arm_metrics, quality, meta = run_one(seed, rho, args.n, Path(args.data_root))
            per_seed[str(seed)][f"{rho:.1f}"] = {"arms": arm_metrics, "quality": quality, "meta": meta}
            a = arm_metrics
            log(f"seed={seed} rho={rho:.1f} | 同群体边={meta['graph']['same_group_rate']:.3f} "
                f"持有同配={quality['concordance_lift']} | "
                f"self={a['self_only']['lift_5']:.2f} hop1={a['hop1']['lift_5']:.2f} "
                f"hop3={a['hop3']['lift_5']:.2f} rewired={a['hop3_rewired']['lift_5']:.2f} "
                f"deg={a['degree_only']['lift_5']:.2f} rand={a['random']['lift_5']:.2f} "
                f"({time.time() - t:.1f}s)")

    # ---------- 聚合 ----------
    agg = {"arms": {}, "delta": {}, "quality": {}}
    for arm in ARMS:
        agg["arms"][arm] = {}
        for m in METRICS:
            vals = [[per_seed[str(s)][f"{r:.1f}"]["arms"][arm][m] for r in rhos] for s in seeds]
            arr = np.asarray(vals, dtype=np.float64)
            agg["arms"][arm][m] = {
                "mean": arr.mean(axis=0).round(6).tolist(),
                "std": (arr.std(axis=0, ddof=1) if len(seeds) > 1 else np.zeros(arr.shape[1])).round(6).tolist(),
                "values": arr.tolist(),
            }
    deltas = {
        "hop3_minus_hop1": lambda a: {m: a["hop3"][m] - a["hop1"][m] for m in METRICS},
        "hop3_minus_self": lambda a: {m: a["hop3"][m] - a["self_only"][m] for m in METRICS},
        "hop3_minus_degree": lambda a: {m: a["hop3"][m] - a["degree_only"][m] for m in METRICS},
        "hop3_minus_rewired": lambda a: {m: a["hop3"][m] - a["hop3_rewired"][m] for m in METRICS},
        "hop1_minus_self": lambda a: {m: a["hop1"][m] - a["self_only"][m] for m in METRICS},
    }
    for dname, fn in deltas.items():
        agg["delta"][dname] = {}
        for m in METRICS:
            vals = [[fn(per_seed[str(s)][f"{r:.1f}"]["arms"])[m] for r in rhos] for s in seeds]
            arr = np.asarray(vals, dtype=np.float64)
            agg["delta"][dname][m] = {
                "mean": arr.mean(axis=0).round(6).tolist(),
                "std": (arr.std(axis=0, ddof=1) if len(seeds) > 1 else np.zeros(arr.shape[1])).round(6).tolist(),
            }
    for key in ["concordance_lift", "both_holder_rate", "base_rate"]:
        vals = [[per_seed[str(s)][f"{r:.1f}"]["quality"][key] for r in rhos] for s in seeds]
        arr = np.asarray(vals, dtype=np.float64)
        agg["quality"][key] = {
            "mean": arr.mean(axis=0).round(6).tolist(),
            "std": (arr.std(axis=0, ddof=1) if len(seeds) > 1 else np.zeros(arr.shape[1])).round(6).tolist(),
        }
    for key, getter in [
        ("same_group_rate", lambda rec: rec["meta"]["graph"]["same_group_rate"]),
        ("deg_mean", lambda rec: rec["meta"]["deg_mean"]),
    ]:
        vals = [[getter(per_seed[str(s)][f"{r:.1f}"]) for r in rhos] for s in seeds]
        arr = np.asarray(vals, dtype=np.float64)
        agg["quality"][key] = {
            "mean": arr.mean(axis=0).round(6).tolist(),
            "std": (arr.std(axis=0, ddof=1) if len(seeds) > 1 else np.zeros(arr.shape[1])).round(6).tolist(),
        }

    critical = {}
    for dname in deltas:
        for metric in ("lift_5", "lift_1"):
            critical[f"{dname}__{metric}"] = first_crossing(rhos, agg["delta"][dname][metric]["mean"])

    results = {
        "config": {
            "n": args.n, "seeds": seeds, "rhos": rhos, "arms": ARMS,
            "target_rate": 0.05, "train_frac": 0.5, "hop_decay": 0.5,
            "evaluation": "relation_lift_exp.evaluate，按名单算 Lift@1/5/10% 与命中数",
            "label_definition": "y ~ Bern(sigmoid(b0 + 1.10*z + 1.60*g_group + 0.80*eps))；不含任何邻居 y",
            "edge_generation": "固定度数序列的存根配对，rho 控制同群体配对强度",
            "zero_control": "保留每点度数与各关系类型边数的随机重连",
        },
        "per_seed": per_seed,
        "aggregate": agg,
        "critical": critical,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    with open(results_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    with open(results_dir / "per_seed_metrics.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["seed", "rho", "arm"] + METRICS + ["n_eval", "n_pos_eval", "base_rate"])
        for s in seeds:
            for r in rhos:
                for arm in ARMS:
                    rec = per_seed[str(s)][f"{r:.1f}"]["arms"][arm]
                    w.writerow([s, f"{r:.1f}", arm] + [f"{rec[m]:.6f}" for m in METRICS]
                               + [rec["n_eval"], rec["n_pos_eval"], f"{rec['base_rate']:.6f}"])

    lines = []
    lines.append("# 合成数据评测：多跳关系找潜在客户\n")
    lines.append(f"> {len(seeds)} 个 seed 的均值；括号内为 seed 间标准差。评估客户 {per_seed[str(seeds[0])][f'{rhos[0]:.1f}']['arms']['random']['n_eval']} 个，"
                 f"正例 {per_seed[str(seeds[0])][f'{rhos[0]:.1f}']['arms']['random']['n_pos_eval']} 个（基线 {per_seed[str(seeds[0])][f'{rhos[0]:.1f}']['arms']['random']['base_rate']:.4f}）。\n")

    lines.append("## 表 1 各臂 Lift@5%（括号内 seed 标准差）\n")
    lines.append("| rho | 同群体边占比 | 关系质量(持有同配) | random | self_only | degree_only | hop1 | hop2 | hop3 | hop3_re‑wired |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for i, r in enumerate(rhos):
        def f(arm, metric="lift_5"):
            return f"{agg['arms'][arm][metric]['mean'][i]:.2f} ({agg['arms'][arm][metric]['std'][i]:.2f})"
        lines.append(
            f"| {r:.1f} | {agg['quality']['same_group_rate']['mean'][i]:.3f} | "
            f"{agg['quality']['concordance_lift']['mean'][i]:.2f} | {f('random')} | {f('self_only')} | "
            f"{f('degree_only')} | {f('hop1')} | {f('hop2')} | {f('hop3')} | {f('hop3_rewired')} |"
        )

    lines.append("\n## 表 2 Lift@1% 与命中数（top 名单里的正例数）\n")
    lines.append("| rho | hop1 L@1% | hop3 L@1% | hop3 命中@1% | hop1 命中@1% | hop3 L@10% | hop1 L@10% |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|")
    for i, r in enumerate(rhos):
        lines.append(
            f"| {r:.1f} | {agg['arms']['hop1']['lift_1']['mean'][i]:.2f} | {agg['arms']['hop3']['lift_1']['mean'][i]:.2f} | "
            f"{agg['arms']['hop3']['hits_1']['mean'][i]:.1f} | {agg['arms']['hop1']['hits_1']['mean'][i]:.1f} | "
            f"{agg['arms']['hop3']['lift_10']['mean'][i]:.2f} | {agg['arms']['hop1']['lift_10']['mean'][i]:.2f} |"
        )

    lines.append("\n## 表 3 增量（3 seed 均值）\n")
    lines.append("| rho | ΔLift@5% hop3−hop1 | ΔLift@5% hop3−self | ΔLift@5% hop3−deg | ΔLift@5% hop3−rewired | ΔAUROC hop3−hop1 |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for i, r in enumerate(rhos):
        d = agg["delta"]
        lines.append(
            f"| {r:.1f} | {d['hop3_minus_hop1']['lift_5']['mean'][i]:+.3f} | "
            f"{d['hop3_minus_self']['lift_5']['mean'][i]:+.3f} | "
            f"{d['hop3_minus_degree']['lift_5']['mean'][i]:+.3f} | "
            f"{d['hop3_minus_rewired']['lift_5']['mean'][i]:+.3f} | "
            f"{d['hop3_minus_hop1']['auroc']['mean'][i]:+.4f} |"
        )

    lines.append("\n## 表 4 临界点 rho*（增量由负转正的插值横坐标）\n")
    lines.append("| 增量 | Lift@5% | Lift@1% |")
    lines.append("|---|---:|---:|")
    for dname in deltas:
        v5 = critical.get(f"{dname}__lift_5")
        v1 = critical.get(f"{dname}__lift_1")
        lines.append(f"| {dname} | {'未转正' if v5 is None else f'{v5:.3f}'} | "
                     f"{'未转正' if v1 is None else f'{v1:.3f}'} |")

    (results_dir / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"\n结果已写入 {results_dir}")
    log(f"总耗时 {results['runtime_seconds']}s")


if __name__ == "__main__":
    main()
