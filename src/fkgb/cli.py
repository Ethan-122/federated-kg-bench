"""命令行入口：``fkgb <子命令>``。

子命令
------
prepare-data   下载 FB15k-237 并生成 ID 映射（含 sha256/行数校验）
make-splits    生成关系（纵向）或实体（横向对照）联邦切分
train          单机 TransE 训练（集中式，或指定切分的某个客户端）
federated      FedE 式联邦训练（只聚合实体表）
mine           潜在客户挖掘（打分 + 名单 + 解释路径）
synth          生成合成客户/关系/持有三表
workbench      启动本地工作台服务
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _add_data_args(p):
    p.add_argument("--data-dir", default="data/FB15k-237", help="原始数据与 ID 映射目录")


def _add_model_args(p, epochs_attr="epochs"):
    p.add_argument("--dim", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--eval-batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--margin", type=float, default=1.0)
    p.add_argument("--neg-k", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default=None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fkgb", description="纵向联邦知识图谱实验系统")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare-data", help="下载 FB15k-237 并生成 ID 映射")
    _add_data_args(p)
    p.add_argument("--force", action="store_true", help="覆盖已有文件")

    p = sub.add_parser("make-splits", help="生成联邦切分")
    _add_data_args(p)
    p.add_argument("--out-dir", default="data/splits")
    p.add_argument("--mode", choices=["relation", "entity"], default="relation")
    p.add_argument("--num-clients", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--name", default=None)

    p = sub.add_parser("train", help="单机 TransE 训练（集中式/单客户端）")
    _add_data_args(p)
    p.add_argument("--split-file", default=None)
    p.add_argument("--client", type=int, default=None)
    p.add_argument("--train-file", default=None, help="直接指定训练三元组文件（覆盖切分）")
    p.add_argument("--epochs", type=int, default=100)
    _add_model_args(p)

    p = sub.add_parser("federated", help="FedE 式联邦训练")
    _add_data_args(p)
    p.add_argument("--split-file", required=True)
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--local-epochs", type=int, default=10)
    _add_model_args(p)

    from .mining.customer import add_mine_arguments

    add_mine_arguments(sub.add_parser("mine", help="潜在客户挖掘（打分 + 名单 + 解释）"))

    p = sub.add_parser("synth", help="生成合成三表")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--rho", type=float, default=0.8)
    p.add_argument("--n", type=int, default=6000)
    p.add_argument("--n-groups", type=int, default=300)
    p.add_argument("--target-rate", type=float, default=0.05)
    p.add_argument("--tiers", action="store_true", help="按弱/中/强三档生成分期采纳演示数据")

    p = sub.add_parser("workbench", help="启动本地工作台服务")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--open", action="store_true")

    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    if args.cmd == "prepare-data":
        from .data.fb15k237 import prepare

        prepare(Path(args.data_dir), force=args.force)
        return 0

    if args.cmd == "make-splits":
        from .data.splits import make_splits

        make_splits(Path(args.data_dir), Path(args.out_dir), mode=args.mode,
                    num_clients=args.num_clients, seed=args.seed, name=args.name)
        return 0

    if args.cmd == "train":
        from .kge.transe import run_training

        if args.train_file is None and (args.split_file is None or args.client is None):
            print("必须提供 --train-file，或同时提供 --split-file 与 --client", file=sys.stderr)
            return 2
        run_training(args)
        return 0

    if args.cmd == "federated":
        from .kge.federated import run_federated

        run_federated(args)
        return 0

    if args.cmd == "mine":
        from .mining.customer import cfg_from_args, run

        run(cfg_from_args(args))
        return 0

    if args.cmd == "synth":
        from .synth.customer import TIER_RHOS, generate

        out_dir = Path(args.out_dir)
        if args.tiers:
            for tier, rho in TIER_RHOS.items():
                meta = generate(args.seed, rho, out_dir / tier, n=args.n, n_groups=args.n_groups,
                                target_rate=args.target_rate, staged_adoption=True, tier=tier)
                print(json.dumps(meta, ensure_ascii=False, indent=2))
        else:
            meta = generate(args.seed, args.rho, out_dir, n=args.n, n_groups=args.n_groups,
                            target_rate=args.target_rate)
            print(json.dumps(meta, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "workbench":
        from .workbench.app import serve

        serve(host=args.host, port=args.port, open_browser=args.open)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
