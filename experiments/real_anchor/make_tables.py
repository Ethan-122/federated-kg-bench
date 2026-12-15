"""把 results.json 格式化为报告用的 Markdown 表。"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "results", "results.json"), encoding="utf-8") as f:
    r = json.load(f)


def fmt(x, nd=4):
    return f"{x:.{nd}f}"


print("## main")
print("| 臂 | 特征数 | AUROC 逐次均值±std | AUROC(平均预测) | 95% CI | Lift@5% | 95% CI | Lift@10% | 95% CI | Lift@20% | 95% CI |")
print("|---|---:|---|---:|---|---:|---|---:|---|---:|---|")
for arm in ["A", "B1_degree", "B2_demo", "B3_literal"]:
    m = r["cv"]["per_repeat"][arm]
    a = r["cv"]["avg_pred_metrics"][arm]
    ci = r["bootstrap_ci"][arm]
    print(f"| {arm} | {r['feature_counts'][arm]} | {fmt(m['auroc']['mean'])} ± {fmt(m['auroc']['std'])} | "
          f"{fmt(a['auroc'])} | [{fmt(ci['auroc'][0])}, {fmt(ci['auroc'][1])}] | "
          f"{fmt(a['lift_5%'])} | [{fmt(ci['lift_5%'][0])}, {fmt(ci['lift_5%'][1])}] | "
          f"{fmt(a['lift_10%'])} | [{fmt(ci['lift_10%'][0])}, {fmt(ci['lift_10%'][1])}] | "
          f"{fmt(a['lift_20%'])} | [{fmt(ci['lift_20%'][0])}, {fmt(ci['lift_20%'][1])}] |")

print("\n## per-repeat mean lifts")
for arm in ["A", "B1_degree", "B2_demo", "B3_literal"]:
    m = r["cv"]["per_repeat"][arm]
    print(f"{arm}: " + ", ".join(
        f"{k}={fmt(m[k]['mean'])}±{fmt(m[k]['std'])}" for k in ["lift_5%", "lift_10%", "lift_20%"]))

print("\n## topk counts (avg pred)")
for arm in ["A", "B1_degree", "B2_demo", "B3_literal"]:
    a = r["cv"]["avg_pred_metrics"][arm]
    print(f"{arm}: " + ", ".join(
        f"{k}: n={a['top_' + k]}, pos={a['pos_in_top_' + k]}, lift={fmt(a['lift_' + k])}"
        for k in ["5%", "10%", "20%"]))

print("\n## deltas per repeat")
for k, v in r["cv"]["per_repeat_deltas"].items():
    print(k, {kk: f"{fmt(vv['mean'])}±{fmt(vv['std'])}" for kk, vv in v.items()})

print("\n## delta CI")
for k, v in r["bootstrap_ci"].items():
    if k.startswith("delta_"):
        print(k, {kk: f"[{fmt(vv[0])}, {fmt(vv[1])}]" for kk, vv in v.items()
                  if kk in ["auroc", "lift_5%", "lift_10%", "lift_20%"]})

print("\n## null")
n = r["null_control"]
print("n_perm", n["n_perm"], "cv_seed", n["cv_seed"])
print("A_fixed", n["A_fixed"]["auroc"])
print("B2_real", n["B2_real"]["auroc"], "B3_real", n["B3_real"]["auroc"])
print("real_values", n["real_values"])
print("null_summary", {k: v for k, v in n["null_summary"].items() if k in ["auroc", "lift_5%", "lift_10%", "lift_20%", "delta_auroc"]})
print("p_values", n["p_values"])
print("percentile", n["real_percentile_in_null"])

print("\n## group")
print(r["group_association"])
print("\n## feature groups")
print(r["feature_groups"])
print("\n## diagnostics")
print(r["diagnostics"])
print("\n## dup")
print(r["duplication_check"])
print("\n## data")
print(r["data_check"]["actual_rows"])
