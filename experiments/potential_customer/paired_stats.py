"""逐 seed AUROC 的配对差值区间（可复现，不重跑实验）。

输入 ``results/per_seed_metrics.csv``（``run_eval.py`` 的产物），输出：

* 每对通道的逐 seed 差值、均值、样本标准差；
* 配对 t 区间（df = n-1）；
* 配对 bootstrap 区间（对 seed 做有放回重抽，保留配对结构）。

用法::

    python experiments/potential_customer/paired_stats.py --csv results/per_seed_metrics.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# 与文档表格同序：每对是「前者 − 后者」
COMPARISONS = [
    ("full", "self_only", "全模型 − 自身"),
    ("self_only", "lookalike_only", "自身 − 相似人群"),
    ("self_only", "peer_industry_only", "自身 − 行业"),
    ("self_only", "peer_company_only", "自身 − 公司"),
    ("self_only", "path_only", "自身 − 路径"),
    ("peer_industry_only", "peer_company_only", "行业 − 公司"),
    ("peer_industry_only", "path_only", "行业 − 路径"),
    ("lookalike_only", "peer_industry_only", "相似人群 − 行业"),
    ("path_only", "peer_company_only", "路径 − 公司"),
]

# 双侧 95% 的 t 临界值（df=1..10）；避免为一张表引入 scipy 依赖
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
        6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def t_critical(df: int) -> float:
    if df in T975:
        return T975[df]
    # df>10 时用正态近似，表里最大只用到 df=9
    return 1.96


def paired_interval(diff, n_boot=10000, seed=42):
    """均值、样本 sd、t 区间与配对 bootstrap 区间。"""
    arr = np.asarray(diff, dtype=float)
    n = arr.size
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(n) if n > 1 else 0.0
    t = t_critical(max(n - 1, 1))
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, n, size=(int(n_boot), n))
    boots = arr[picks].mean(axis=1)
    return {
        "n": int(n), "mean": mean, "sd": sd, "se": se,
        "df": int(max(n - 1, 0)), "t": float(t),
        "t_low": mean - t * se, "t_high": mean + t * se,
        "boot_low": float(np.percentile(boots, 2.5)),
        "boot_high": float(np.percentile(boots, 97.5)),
        "values": [float(v) for v in arr],
    }


def main():
    ap = argparse.ArgumentParser(description="逐 seed 配对差值区间")
    ap.add_argument("--csv", default="results/per_seed_metrics.csv")
    ap.add_argument("--seeds", default="", help="只取这些 seed（逗号分隔）；默认全取")
    ap.add_argument("--out-prefix", default="", help="输出文件前缀，默认 results/paired_diffs")
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()

    csv_path = Path(args.csv)
    df = pd.read_csv(csv_path)
    if args.seeds.strip():
        keep = [int(s) for s in args.seeds.split(",") if s.strip()]
        df = df[df["seed"].isin(keep)]
    wide = df.pivot_table(index="seed", columns="arm", values="auroc", aggfunc="mean")
    wide = wide.dropna(axis=1, how="all")

    rows = []
    for left, right, label in COMPARISONS:
        if left not in wide or right not in wide:
            continue
        sub = wide[[left, right]].dropna()
        if sub.empty:
            continue
        diff = (sub[left] - sub[right]).to_numpy(dtype=float)
        rec = paired_interval(diff, n_boot=args.n_boot)
        rec.update({"left": left, "right": right, "label": label,
                    "seeds": [int(s) for s in sub.index.tolist()]})
        rows.append(rec)

    out_prefix = Path(args.out_prefix) if args.out_prefix else csv_path.parent / "paired_diffs"
    payload = {
        "source": str(csv_path).replace("\\", "/"),
        "seeds": sorted(int(s) for s in wide.index.tolist()),
        "method": "配对 t 区间（差值逐 seed 配对，df=n-1）+ 配对 bootstrap 百分位区间",
        "n_boot": args.n_boot,
        "comparisons": rows,
    }
    out_prefix.with_suffix(".json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    n = len(payload["seeds"])
    lines = [f"## 配对差值区间（{n} 个 seed；逐行 df = n−1）", "",
             "| 对比 | n | 差值均值 | sd | 配对 t 95% 区间 | 配对 bootstrap 95% 区间 |",
             "| --- | ---: | ---: | ---: | --- | --- |"]
    for r in rows:
        lines.append(
            f"| {r['label']} | {r['n']} | {r['mean']:+.3f} | {r['sd']:.3f} | "
            f"[{r['t_low']:+.3f}, {r['t_high']:+.3f}]（df={r['df']}, t={r['t']:.3f}） | "
            f"[{r['boot_low']:+.3f}, {r['boot_high']:+.3f}] |")
    lines += ["", "逐 seed 差值（顺序与上面 seed 列表一致）：", ""]
    for r in rows:
        vals = " / ".join(f"{v:+.3f}" for v in r["values"])
        seeds = ",".join(str(s) for s in r["seeds"])
        lines.append(f"- {r['label']}（n={r['n']}，seed {seeds}）：{vals}")
    out_prefix.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
