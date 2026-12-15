"""兼容入口：合成客户/关系/持有三表生成。

实现已收进 ``fkgb.synth.customer``；本文件保留原有 CLI：

    python synthetic.py --out-dir data/demo --demo-tiers
    python synthetic.py --out-dir data/synth --seed 101 --rho 0.8 --n 6000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fkgb.synth.customer import (  # noqa: F401
    HORIZON_MONTHS,
    TARGET_PRODUCT,
    TIER_LABELS,
    TIER_RHOS,
    generate,
    make_population,
    write_csvs,
)


def main():
    ap = argparse.ArgumentParser(description="生成合成客户/关系/持有三表")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--rho", type=float, default=0.8)
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--n-groups", type=int, default=300)
    ap.add_argument("--target-rate", type=float, default=0.05)
    ap.add_argument("--demo-tiers", action="store_true",
                    help="在 --out-dir 下按 weak/medium/strong 三档生成分期采纳演示数据")
    a = ap.parse_args()
    if a.demo_tiers:
        for tier, rho in TIER_RHOS.items():
            m = generate(a.seed, rho, Path(a.out_dir) / tier, n=a.n, n_groups=a.n_groups,
                         target_rate=a.target_rate, staged_adoption=True, tier=tier)
            print(json.dumps(m, ensure_ascii=False, indent=2))
    else:
        m = generate(a.seed, a.rho, a.out_dir, n=a.n, n_groups=a.n_groups,
                     target_rate=a.target_rate)
        print(json.dumps(m, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
