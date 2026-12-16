"""生成银行四表演示数据（客户 / 关系 / 归属 / 持有）。

实现见 ``fkgb.synth.bank``。示例：

    python synthetic.py --out-dir data/demo/bank4k --seed 101 --n 4000
    python synthetic.py --out-dir data/synth --seed 7 --n 5000 --no-nulls
"""

from __future__ import annotations

import argparse
import json

from fkgb.synth.bank import generate


def main():
    ap = argparse.ArgumentParser(description="生成银行四表合成数据")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--target-rate", type=float, default=None,
                    help="观察窗内目标产品的采纳率（默认 0.28）")
    ap.add_argument("--horizon", type=int, default=48)
    ap.add_argument("--cutoff", type=int, default=36)
    ap.add_argument("--no-nulls", action="store_true", help="不写两个零对照文件")
    args = ap.parse_args()
    meta = generate(seed=args.seed, n=args.n, out_dir=args.out_dir,
                    write_nulls=not args.no_nulls, target_rate=args.target_rate,
                    horizon=args.horizon, cutoff=args.cutoff)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
