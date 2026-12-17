"""时间切分 + 零对照评测（银行四表版）。

每个 seed：
1. 生成四表（``fkgb.synth.bank``）；
2. 训练快照 = ``cutoff-12``，用该年的新增持有学通道权重；
3. 评估快照 = ``cutoff``，标签是之后 12 个月的新增持有；
4. 四类通道（自身 / 家庭路径 / 同群采纳·公司 / 同群采纳·行业 / 相似人群 kNN）
   分别算 AUROC + bootstrap 95% CI，并做关系打乱、归属打乱、kNN 随机邻居零对照；
5. 两张子群表：无任何亲属关系边的候选人、父母给孩子买（家庭任务）。

输出：``results/results.json``、``results/per_seed_metrics.csv``、
``results/channel_health.csv``、``results/subgroups.csv``、``results/tables.md``。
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
from fkgb.mining.bank import CHANNEL_LABELS, evaluate
from fkgb.synth.bank import generate

ARMS = [
    ("random", "随机分数"),
    ("degree_only", "仅关系度数"),
    ("self_only", "仅自身特征"),
    ("path_only", "仅家庭路径"),
    ("peer_company_only", "仅同群采纳·公司"),
    ("peer_industry_only", "仅同群采纳·行业"),
    ("lookalike_only", "仅相似人群 kNN"),
    ("peer_only", "同群采纳（公司+行业，合并臂）"),
    ("full", "全模型（自身+路径+同群+相似人群）"),
    ("full_relations_shuffled", "全模型 · 关系打乱"),
    ("full_affiliations_shuffled", "全模型 · 归属打乱"),
    ("path_only_relations_shuffled", "家庭路径 · 关系打乱"),
    ("path_only_affiliations_shuffled", "家庭路径 · 归属打乱"),
    ("peer_company_only_relations_shuffled", "同群·公司 · 关系打乱"),
    ("peer_company_only_affiliations_shuffled", "同群·公司 · 归属打乱"),
    ("peer_industry_only_relations_shuffled", "同群·行业 · 关系打乱"),
    ("peer_industry_only_affiliations_shuffled", "同群·行业 · 归属打乱"),
    ("peer_only_relations_shuffled", "同群合并 · 关系打乱"),
    ("peer_only_affiliations_shuffled", "同群合并 · 归属打乱"),
    ("lookalike_only_relations_shuffled", "相似人群 · 关系打乱"),
    ("lookalike_only_affiliations_shuffled", "相似人群 · 归属打乱"),
    ("lookalike_only_random_neighbors", "相似人群 · 随机邻居（保度）"),
    ("full_lookalike_random_neighbors", "全模型 · 相似人群换成随机邻居"),
]


def _mean_sd(values):
    arr = np.asarray([v for v in values if v is not None and not pd.isna(v)],
                     dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan")
    if arr.size == 1:
        return float(arr[0]), 0.0
    return float(arr.mean()), float(arr.std(ddof=1))


def _fmt(v, nd):
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"


def _arm_table(per_seed, out_dir, arm_keys):
    rows = []
    for rec in per_seed:
        seed, ev = rec["seed"], rec["eval"]
        for key, label in ARMS:
            if key not in arm_keys:
                continue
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
    if metrics.empty:
        return metrics, []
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
    return metrics, agg


def _channel_table(per_seed):
    rows = []
    for rec in per_seed:
        ev = rec["eval"]
        for h in ev["channel_health"]:
            row = {"seed": rec["seed"], "channel": h["channel"], "label": h["label"],
                   "n": h["n"], "n_pos": h["n_pos"],
                   "auc": h["auc"], "ci_low": h["ci_low"], "ci_high": h["ci_high"]}
            for name, val in (h.get("null_auc") or {}).items():
                row[f"null_{name}"] = val
            rows.append(row)
    df = pd.DataFrame(rows)
    return df


def _subgroup_rows(per_seed):
    rows = []
    for rec in per_seed:
        seed, ev = rec["seed"], rec["eval"]
        for sg_key, sg_label in (("no_kinship", "无任何亲属关系边"),
                                 ("family_task", "父母给孩子买")):
            sg = ev["subgroups"].get(sg_key) or {}
            if not sg:
                continue
            for ch, m in (sg.get("channels") or {}).items():
                rows.append({"seed": seed, "subgroup": sg_key, "subgroup_label": sg_label,
                             "unit": "family" if sg_key == "family_task" else "customer",
                             "n": sg.get("n"), "n_pos": sg.get("n_pos"),
                             "base_rate": sg.get("base_rate"), "channel": ch,
                             "label": m.get("label"), "auc": m.get("auc"),
                             "ci_low": m.get("ci_low"), "ci_high": m.get("ci_high"),
                             "kind": "channel"})
            full = sg.get("full") or {}
            rows.append({"seed": seed, "subgroup": sg_key, "subgroup_label": sg_label,
                         "unit": "family" if sg_key == "family_task" else "customer",
                         "n": sg.get("n"), "n_pos": sg.get("n_pos"),
                         "base_rate": sg.get("base_rate"), "channel": "full",
                         "label": "全模型", "auc": full.get("auc"),
                         "ci_low": full.get("ci_low"), "ci_high": full.get("ci_high"),
                         "kind": "full"})
    return pd.DataFrame(rows)


def _agg_subgroups(df):
    if df.empty:
        return df
    out = []
    for (sg, ch), sub in df.groupby(["subgroup", "channel"], sort=False):
        auc, sd = _mean_sd(sub["auc"])
        lo, _ = _mean_sd(sub["ci_low"])
        hi, _ = _mean_sd(sub["ci_high"])
        out.append({"subgroup": sub["subgroup_label"].iloc[0], "channel": ch,
                    "label": sub["label"].iloc[0],
                    "unit": sub["unit"].iloc[0],
                    "n_mean": int(sub["n"].mean()), "n_pos_mean": int(sub["n_pos"].mean()),
                    "base_rate": round(float(sub["base_rate"].mean()), 4),
                    "auc_mean": auc, "auc_sd": sd,
                    "ci_low_mean": lo, "ci_high_mean": hi,
                    "n_seeds": int(len(sub))})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description="潜在客户挖掘：时间切分 + 零对照")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--n", type=int, default=30000)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--keep-data", action="store_true")
    ap.add_argument("--target-product", default="INS_CI")
    ap.add_argument("--max-hops", type=int, default=2)
    ap.add_argument("--prior-strength", type=float, default=20.0)
    ap.add_argument("--lookalike-k", type=int, default=50)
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
            lookalike_k=args.lookalike_k,
            seed=seed,
        )
        logging.info(
            "seed %s: 生成 %s 人，行业 %s 个（最小 %s 人），公司 %s 家，"
            "行业采纳率 %s-%s，家庭任务保单 %s（评估窗 %s）",
            seed, meta["n"], meta["stats"]["n_industries"],
            meta["stats"]["industry_size"]["min"], meta["stats"]["n_companies"],
            meta["stats"]["industry_adoption_range"]["min"],
            meta["stats"]["industry_adoption_range"]["max"],
            meta["stats"]["family_stage"]["n_child_target_policies"],
            meta["stats"]["family_stage"]["n_child_target_policies_eval"],
        )
        ev = evaluate(cfg, seed=seed)
        per_seed.append({"seed": seed, "data": meta, "eval": ev})
        logging.info("seed %s: 评估 %s 人，正例 %s，权重 %s，耗时 %s",
                     seed, ev["n_eval"], ev["n_pos"], ev["channels"]["weights"],
                     ev["timing"])

    _, agg = _arm_table(per_seed, out_dir, {k for k, _ in ARMS})
    health = _channel_table(per_seed)
    health.to_csv(out_dir / "channel_health.csv", index=False, encoding="utf-8-sig")
    sub = _subgroup_rows(per_seed)
    sub.to_csv(out_dir / "subgroups.csv", index=False, encoding="utf-8-sig")
    sub_agg = _agg_subgroups(sub)

    def _f(v, nd):
        return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"

    lines = [f"## 主表：时间切分 AUROC（{len(seeds)} 个 seed）", "",
             "| arm | 说明 | AUROC | AP | Lift@1% | Lift@5% | Lift@10% |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for a in agg:
        if a["n_seeds_active"] == 0:
            lines.append(f"| `{a['arm']}` | {a['label']} | {a['note']} | — | — | — | — |")
            continue
        label = a["label"]
        if a["n_seeds_active"] < a["n_seeds"]:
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

    # 通道体检表：每 seed 的 AUC/CI，再给均值
    lines += ["", "## 通道体检：单变量 AUC + bootstrap 95% CI", "",
              "| 通道 | AUROC（均值 ± sd） | 95% CI 均值 | 关系打乱 | 归属打乱 | kNN 随机邻居 |",
              "| --- | --- | --- | --- | --- | --- |"]
    for ch, label in CHANNEL_LABELS:
        sub_ch = health[health["channel"] == ch]
        auc, sd = _mean_sd(sub_ch["auc"])
        lo, _ = _mean_sd(sub_ch["ci_low"])
        hi, _ = _mean_sd(sub_ch["ci_high"])
        nulls = {}
        for name in ("relations_shuffled", "affiliations_shuffled",
                     "lookalike_random_neighbors"):
            col = f"null_{name}"
            nulls[name] = _mean_sd(sub_ch[col])[0] if col in sub_ch else float("nan")
        lines.append(f"| {label} | {_f(auc, 3)} ± {_f(sd, 3)} | "
                     f"[{_f(lo, 3)}, {_f(hi, 3)}] | {_f(nulls['relations_shuffled'], 3)} | "
                     f"{_f(nulls['affiliations_shuffled'], 3)} | "
                     f"{_f(nulls['lookalike_random_neighbors'], 3)} |")

    # 两张子群表
    if not sub_agg.empty:
        for sg_label, title in (("无任何亲属关系边", "子群表 A：没有任何亲属关系边的候选人"),
                                ("父母给孩子买", "子群表 B：父母给孩子买（家庭任务）")):
            part = sub_agg[sub_agg["subgroup"] == sg_label]
            if part.empty:
                continue
            lines += ["", f"## {title}", "",
                      f"样本：{part['n_mean'].iloc[0]}，正例：{part['n_pos_mean'].iloc[0]}，"
                      f"基准率：{part['base_rate'].iloc[0]:.2%}", "",
                      "| 通道 | AUROC（均值 ± sd） | 95% CI 均值 |", "| --- | --- | --- |"]
            for _, r in part.iterrows():
                lines.append(f"| {r['label']} | {_f(r['auc_mean'], 3)} ± "
                             f"{_f(r['auc_sd'], 3)} | [{_f(r['ci_low_mean'], 3)}, "
                             f"{_f(r['ci_high_mean'], 3)}] |")

    # 数据与耗时
    stats = per_seed[0]["data"]["stats"]
    lines += ["", "## 数据规模与耗时", "",
              f"- n = {per_seed[0]['data']['n']}，行业 {stats['n_industries']} 个"
              f"（规模 {stats['industry_size']['min']}–{stats['industry_size']['max']} 人），"
              f"公司 {stats['n_companies']} 家",
              f"- 行业 48 个月累计采纳率（seed 1）：{stats['industry_adoption_range']['min']:.1%}–"
              f"{stats['industry_adoption_range']['max']:.1%}；"
              f"公司 48 个月累计采纳率（≥20 人，seed 1）：{stats['company_adoption_range']['min']:.1%}–"
              f"{stats['company_adoption_range']['max']:.1%}",
              f"- 跨行业雇员：{stats['organization']['cross_industry_employees']} 人"
              f"（{stats['organization']['cross_industry_share_actual']:.1%}）",
              f"- 有未成年子女的成年人：{stats['family_stage']['n_adults_with_minor_child']}；"
              f"家庭任务保单 {stats['family_stage']['n_child_target_policies']} 份"
              f"（评估窗 {stats['family_stage']['n_child_target_policies_eval']} 份）"]
    timing_keys = ("load_train", "fit_train", "load_eval", "apply_eval",
                   "null_controls", "channel_health", "subgroup_no_kinship",
                   "subgroup_family")
    timing = {k: _mean_sd([r["eval"]["timing"].get(k) for r in per_seed])[0]
              for k in timing_keys}
    lines.append("- 单 seed 耗时（秒）：" + "，".join(f"{k} {v:.1f}" for k, v in timing.items()))
    (out_dir / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    result = {
        "experiment": "potential_customer",
        "question": "四条通道（自身 / 家庭路径 / 同群采纳·公司 / 同群采纳·行业 / 相似人群）"
                    "各自能带来多少增量？无亲属关系子群与父母给孩子买任务是否可挖？",
        "config": {
            "seeds": seeds, "n": args.n, "target_product": args.target_product,
            "max_hops": args.max_hops, "prior_strength": args.prior_strength,
            "lookalike_k": args.lookalike_k,
            "time_split": "训练快照 cutoff-12 个月，训练标签为之后 12 个月新增；"
                          "评估快照 cutoff，标签为之后 12 个月新增",
            "hop_definition": "1 跳 = 跨过 1 张业务单据（ guardian / joint_account / co_borrower / "
                              "policyholder_insured / shared_address），不是社交距离",
            "null_controls": {
                "relations_shuffled": "同一 rel_type 内随机重连 dst，保留度数/类型/时间",
                "affiliations_shuffled": "同一 org_type 内随机置换 customer_id，保留组织规模",
                "lookalike_random_neighbors": "邻居数仍为 K，随机选人（保度）",
            },
        },
        "per_seed": [{"seed": r["seed"], "eval": r["eval"]} for r in per_seed],
        "aggregate": agg,
        "channel_health": health.to_dict(orient="records"),
        "subgroups": sub_agg.to_dict(orient="records") if not sub_agg.empty else [],
        "timing": timing,
        "dataset": stats,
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
