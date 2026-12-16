"""时间切分 + 零对照评测（银行四表版）。

每个 seed：
1. 生成四表（``fkgb.synth.bank``）；
2. 用 ``cutoff-horizon`` 快照训练通道权重（训练标签是窗口内**新增持有**）；
3. 在 ``cutoff`` 快照打分，标签是之后 12 个月的新增持有；
4. 每个 arm 计算 AUROC / AP / Lift@1% / 5% / 10%；
5. 分别打乱关系边与组织归属，检查对应通道是否塌回随机。

输出：``results/results.json``、``results/per_seed_metrics.csv``、``results/tables.md``。
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from fkgb.config import BankConfig
from fkgb.mining.bank import evaluate
from fkgb.synth.bank import generate

ARMS = [
    ("random", "随机分数"),
    ("degree_only", "仅关系度数"),
    ("self_only", "仅自身特征"),
    ("path_only", "仅路径通道"),
    ("group_only", "仅群体通道"),
    ("org_only", "仅组织口径（公司 + 行业）"),
    ("full", "自身 + 路径 + 群体"),
    ("full_relations_shuffled", "全模型 · 关系打乱"),
    ("full_affiliations_shuffled", "全模型 · 归属打乱"),
    ("path_only_relations_shuffled", "路径通道 · 关系打乱"),
    ("group_only_relations_shuffled", "群体通道 · 关系打乱"),
    ("group_only_affiliations_shuffled", "群体通道 · 归属打乱"),
    ("path_only_affiliations_shuffled", "路径通道 · 归属打乱"),
    ("org_only_relations_shuffled", "组织口径 · 关系打乱"),
    ("org_only_affiliations_shuffled", "组织口径 · 归属打乱"),
]


def _mean_sd(values):
    arr = np.asarray([v for v in values if v is not None and not pd.isna(v)],
                     dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan")
    if arr.size == 1:
        return float(arr[0]), 0.0
    return float(arr.mean()), float(arr.std(ddof=1))


def main():
    ap = argparse.ArgumentParser(description="潜在客户挖掘：时间切分 + 零对照")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--keep-data", action="store_true")
    ap.add_argument("--target-product", default="INS_CI")
    ap.add_argument("--max-hops", type=int, default=2)
    ap.add_argument("--prior-strength", type=float, default=20.0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir.parent / "logs").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(out_dir.parent / "logs" / "run.log", encoding="utf-8"),
                  logging.StreamHandler()],
    )

    data_root = Path(args.data_root) if args.data_root else Path(tempfile.mkdtemp())
    seeds = [int(s) for s in str(args.seeds).split(",") if s.strip()]
    per_seed = []
    for seed in seeds:
        seed_dir = data_root / f"seed_{seed}"
        meta = generate(seed=seed, n=args.n, out_dir=seed_dir, write_nulls=False)
        cfg = BankConfig(
            customers=str(seed_dir / "customers.csv"),
            relations=str(seed_dir / "relations.csv"),
            affiliations=str(seed_dir / "affiliations.csv"),
            holdings=str(seed_dir / "holdings.csv"),
            target_product=args.target_product,
            out_dir=str(seed_dir / "out"),
            max_hops=args.max_hops,
            prior_strength=args.prior_strength,
            seed=seed,
        )
        logging.info("seed %s: 生成 %s 人，目标持有 %s，关系 %s 条", seed, meta["n"],
                     meta["stats"]["n_holders_at_cutoff"], meta["stats"]["n_relations"])
        ev = evaluate(cfg, seed=seed)
        per_seed.append({"seed": seed, "data": meta, "eval": ev})
        logging.info("seed %s: 评估 %s 人，正例 %s，权重 %s", seed, ev["n_eval"],
                     ev["n_pos"], ev["channels"]["weights"])

    rows = []
    for seed_rec in per_seed:
        seed = seed_rec["seed"]
        ev = seed_rec["eval"]
        for key, label in ARMS:
            m = ev["arms"].get(key)
            if m is None:
                continue
            rows.append({
                "seed": seed, "arm": key, "label": label,
                "n_eval": ev["n_eval"], "n_pos": ev["n_pos"],
                "auroc": m["auroc"], "ap": m["ap"],
                "lift_1": m["lift_1"], "lift_5": m["lift_5"], "lift_10": m["lift_10"],
                "hits_5": m["hits_5"],
                "active": m.get("active", True), "note": m.get("note", ""),
            })
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out_dir / "per_seed_metrics.csv", index=False, encoding="utf-8-sig")

    agg = []
    for key, label in ARMS:
        sub = metrics[metrics["arm"] == key]
        if sub.empty:
            continue
        auroc, auroc_sd = _mean_sd(sub["auroc"])
        ap, ap_sd = _mean_sd(sub["ap"])
        l1 = _mean_sd(sub["lift_1"])
        l5 = _mean_sd(sub["lift_5"])
        l10 = _mean_sd(sub["lift_10"])
        n_active = int(sub["active"].sum()) if "active" in sub else len(sub)
        agg.append({
            "arm": key, "label": label,
            "auroc_mean": auroc, "auroc_sd": auroc_sd,
            "ap_mean": ap, "ap_sd": ap_sd,
            "lift_1_mean": l1[0], "lift_1_sd": l1[1],
            "lift_5_mean": l5[0], "lift_5_sd": l5[1],
            "lift_10_mean": l10[0], "lift_10_sd": l10[1],
            "n_seeds_active": n_active, "n_seeds": int(len(sub)),
            "note": "" if n_active else str(sub["note"].iloc[0]),
        })

    def _f(v, nd):
        return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"

    lines = ["| arm | 说明 | AUROC | AP | Lift@1% | Lift@5% | Lift@10% |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for a in agg:
        if a["n_seeds_active"] == 0:
            lines.append(f"| `{a['arm']}` | {a['label']} | {a['note']} | — | — | — | — |")
            continue
        label = a["label"]
        if a["n_seeds_active"] < a["n_seeds"]:
            # 通道被置零的 seed 不计入均值，必须写清楚参与个数，否则 sd=0 会被误读
            label += (f"（{a['n_seeds']} 个 seed 中 {a['n_seeds_active']} 个通道参与，"
                      f"其余置零）")
        lines.append("| `{arm}` | {label} | {auroc} ± {auroc_sd} | {ap} ± {ap_sd} "
                     "| {l1} ± {s1} | {l5} ± {s5} | {l10} ± {s10} |".format(
                         arm=a["arm"], label=label, auroc=_f(a["auroc_mean"], 3),
                         auroc_sd=_f(a["auroc_sd"], 3), ap=_f(a["ap_mean"], 3),
                         ap_sd=_f(a["ap_sd"], 3), l1=_f(a["lift_1_mean"], 2),
                         s1=_f(a["lift_1_sd"], 2), l5=_f(a["lift_5_mean"], 2),
                         s5=_f(a["lift_5_sd"], 2), l10=_f(a["lift_10_mean"], 2),
                         s10=_f(a["lift_10_sd"], 2)))
    (out_dir / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    result = {
        "experiment": "potential_customer",
        "question": "在银行四表模型里，家庭路径证据与同公司/同行业/同画像的群体证据各自能带来多少增量？",
        "config": {
            "seeds": seeds, "n": args.n, "target_product": args.target_product,
            "max_hops": args.max_hops, "prior_strength": args.prior_strength,
            "time_split": "训练快照 cutoff-24 个月；评估快照 cutoff-12 个月；标签为之后 12 个月新增持有",
            "hop_definition": "1 跳 = 跨过 1 张业务单据（ guardian / joint_account / co_borrower / "
                              "policyholder_insured / shared_address），不是社交距离",
            "null_controls": {
                "relations_shuffled": "同一 rel_type 内随机重连 dst，保留度数/类型/时间",
                "affiliations_shuffled": "同一 org_type 内随机置换 customer_id，保留组织规模",
            },
        },
        "per_seed": [{"seed": r["seed"], "eval": r["eval"]} for r in per_seed],
        "aggregate": agg,
        "dataset": per_seed[0]["data"]["stats"],
        "mechanism": per_seed[0]["data"]["mechanism"],
    }
    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("\n".join(lines))
    print(f"\n结果写入 {out_dir}；数据目录 {data_root}")
    if not args.keep_data:
        shutil.rmtree(data_root, ignore_errors=True)


if __name__ == "__main__":
    main()
