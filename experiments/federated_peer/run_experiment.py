"""同群联邦最小实验：3 个数据 seed × A/B/C 三场景。

* seed 101 直接用仓库里的 30,000 人演示四表（`experiments/potential_customer/data/demo/bank30k`）；
* 其它 seed 现场生成到系统临时目录（**不写进仓库**），生成参数与演示档一致；
* 每个 seed 跑一次 A（只用自己明细）/ B（只交换计数）/ C（合并明细，上界参照），
  产物 `results/seed_{seed}.json` 与 `results/tables_seed_{seed}.md`；
* 汇总写 `results/summary.json` 与 `results/tables.md`，给出逐 seed 数字与 3 seed 的均值/极差。

用法：
    python experiments/federated_peer/run_experiment.py --bootstrap 1000
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from fkgb.mining.federated import KINDS, render_report, run
from fkgb.synth.bank import generate

DEMO_DIR = Path("experiments/potential_customer/data/demo/bank30k")
DEFAULT_SEEDS = (101, 1, 2)
CHANNEL_ORDER = ("company", "industry", "combined")


def _row(seed, result):
    """把一次结果压成一行一行的可比数字。"""
    eq = result["equivalence"]
    base = {
        "seed": seed,
        "payload_bytes": result["exchange"]["payload_bytes"],
        "merged_base": eq["merged_base"],
        "max_abs_BC": eq["max_abs_score_diff_B_vs_C"]["combined"],
        "counts_equal": eq["merged_counts_equal_pooled_counts"],
        "customer_ids_leaked": result["exchange"]["audit"]["customer_ids_leaked"],
    }
    out = []
    for inst in ("A", "B"):
        rec = dict(base)
        rec["institution"] = inst
        own = result["scenarios"]["A_own_only"]["per_institution"][inst]
        rec["n_candidates"] = own["n_eval"]
        rec["n_pos"] = own["n_pos"]
        rec["base_rate"] = own["base_rate"]
        for key, tag in (("A_own_only", "A"), ("B_counts_only", "B"), ("C_merged_detail", "C")):
            ch = result["scenarios"][key]["per_institution"][inst]["channels"]["combined"]
            rec[f"auc_{tag}"] = ch["auc"]
            rec[f"lift5_{tag}"] = ch["lift_5"]
            rec[f"p1_{tag}"] = ch["precision_1"]
        for kind in CHANNEL_ORDER:
            rec[f"d_{kind}"] = result["comparisons"]["B−A"][inst][kind]["diff"]
            rec[f"d_{kind}_low"] = result["comparisons"]["B−A"][inst][kind]["ci_low"]
            rec[f"d_{kind}_high"] = result["comparisons"]["B−A"][inst][kind]["ci_high"]
        for kind in KINDS:
            rec[f"rel_A_{kind}"] = result["reliability"]["by_scenario"]["A_own_only"][inst][kind]
            rec[f"rel_B_{kind}"] = result["reliability"]["by_scenario"]["B_counts_only"][inst][kind]
        out.append(rec)
    return out


def _agg(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    if not vals:
        return None, None
    return round(float(np.mean(vals)), 4), round(float(np.max(vals) - np.min(vals)), 4)


def _summary_md(rows, seeds):
    lines = ["# 同群联邦最小实验：3 个数据 seed", "",
             "同一套切分规则、同一套评测口径，逐 seed 跑 A / B / C 三个场景。"
             "`B−A` 是「只交换计数」相对「只用自己」的配对 bootstrap 差值（同一机构、同一批候选）。",
             "", "## 1. 逐 seed：合并通道 AUROC 与名单质量", "",
             "| seed | 机构 | 候选/正例 | A 自用 | B 换计数 | C 合并明细 | B−A（合并，95% 区间） | Lift@5% A→B | P@1% A→B |",
             "|---:|---|---:|---:|---:|---:|---|---:|---:|"]
    for r in rows:
        lines.append(
            f"| {r['seed']} | {r['institution']} | {r['n_candidates']}/{r['n_pos']} | "
            f"{r['auc_A']:.4f} | {r['auc_B']:.4f} | {r['auc_C']:.4f} | "
            f"{r['d_combined']:+.4f} [{r['d_combined_low']:+.4f}, {r['d_combined_high']:+.4f}] | "
            f"{r['lift5_A']:.2f} → {r['lift5_B']:.2f} | {r['p1_A']:.3f} → {r['p1_B']:.3f} |")
    lines += ["", "## 2. 3 seed 汇总（均值 ± 极差/2）", "",
              "| 量 | 机构 | 3 seed 均值 | 极差 |", "|---|---|---:|---:|"]
    for inst in ("A", "B"):
        sub = [r for r in rows if r["institution"] == inst]
        for key, label in (("auc_A", "A 自用 合并 AUROC"), ("auc_B", "B 换计数 合并 AUROC"),
                           ("auc_C", "C 合并明细 合并 AUROC"),
                           ("d_combined", "B−A（合并）"), ("d_company", "B−A（公司）"),
                           ("d_industry", "B−A（行业）"),
                           ("rel_A_company", "公司可靠性 A"), ("rel_B_company", "公司可靠性 B"),
                           ("rel_A_industry", "行业可靠性 A"), ("rel_B_industry", "行业可靠性 B")):
            mean, spread = _agg(sub, key)
            lines.append(f"| {label} | {inst} | {mean} | {spread} |")
    lines += ["", "## 3. 交换与等价性（逐 seed）", "",
              "| seed | 载荷字节 | 含客户号 | 合并基率 | 计数==明细计数 | max|B−C| |",
              "|---:|---:|---:|---:|---|---:|"]
    seen = set()
    for r in rows:
        if r["seed"] in seen:
            continue
        seen.add(r["seed"])
        lines.append(f"| {r['seed']} | {r['payload_bytes']} | {r['customer_ids_leaked']} | "
                     f"{r['merged_base']} | {r['counts_equal']} | {r['max_abs_BC']} |")
    lines.append("")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="同群联邦最小实验（3 个数据 seed）")
    parser.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_SEEDS))
    parser.add_argument("--n", type=int, default=30000)
    parser.add_argument("--as-of", default="2023-12")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--out-dir", default="experiments/federated_peer/results")
    parser.add_argument("--summarize-only", action="store_true",
                        help="不重跑实验，只从已有 seed_*.json 重建 summary.json / tables.md")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    rows = []
    for seed in seeds:
        if args.summarize_only:
            result = json.load(open(out_dir / f"seed_{seed}.json", encoding="utf-8"))
            print(f"[seed {seed}] 读取已有结果 seed_{seed}.json")
            rows.extend(_row(seed, result))
            continue
        if seed == 101 and DEMO_DIR.exists():
            data_dir = DEMO_DIR
            print(f"[seed {seed}] 使用演示数据 {data_dir}")
        else:
            tmp = Path(tempfile.mkdtemp(prefix=f"fkgb_peer_{seed}_"))
            print(f"[seed {seed}] 生成 {args.n} 人到 {tmp}")
            generate(seed=seed, n=args.n, out_dir=str(tmp), write_nulls=False)
            data_dir = tmp
        result = run(data_dir, as_of=args.as_of, seed=42, n_boot=args.bootstrap,
                     out=out_dir / f"seed_{seed}.json")
        (out_dir / f"tables_seed_{seed}.md").write_text(render_report(result), encoding="utf-8")
        rows.extend(_row(seed, result))

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump({"seeds": seeds, "rows": rows}, f, ensure_ascii=False, indent=2)
    (out_dir / "tables.md").write_text(_summary_md(rows, seeds), encoding="utf-8")
    print(f"saved: {out_dir/'summary.json'} 与 {out_dir/'tables.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
