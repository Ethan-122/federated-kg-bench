"""命令行入口：``fkgb <子命令>``。

子命令
------
prepare-data   下载 FB15k-237 并生成 ID 映射（含 sha256/行数校验）
make-splits    生成关系（纵向）或实体（横向对照）联邦切分
train          单机 TransE 训练（集中式，或指定切分的某个客户端）
federated      FedE 式联邦训练（只聚合实体表）
mine           潜在客户挖掘（四条通道打分 + 名单 + 解释）
federated-peer 同群采纳通道的两家虚拟机构联邦（只交换每组 (n, h) 计数）
synth          生成合成银行四表（客户/关系/归属/持有）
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

    from .mining.bank import add_mine_arguments

    add_mine_arguments(sub.add_parser(
        "mine",
        help="潜在客户挖掘（四条通道：自身特征 / 家庭路径 / 同群采纳·公司/行业 / 相似人群 kNN）",
    ))

    p = sub.add_parser(
        "federated-peer",
        help="同群采纳通道的两家虚拟机构联邦（只交换每组 (n, h) 计数）",
    )
    p.add_argument("--data-dir", required=True,
                   help="含 customers/relations/affiliations/holdings 四表的目录")
    p.add_argument("--target-product", default="INS_CI")
    p.add_argument("--as-of", default=None, help="评估快照；缺省用最早可用月的倒数第 12 个月")
    p.add_argument("--horizon", type=int, default=12, help="评估窗口（月）")
    p.add_argument("--prior-strength", type=float, default=20.0)
    p.add_argument("--share-large", type=float, default=0.5,
                   help="机构 A 覆盖的员工比例（按雇主员工数累计）")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=None, help="结果 JSON")
    p.add_argument("--report", default=None, help="报告 Markdown")

    p = sub.add_parser("synth", help="生成合成银行四表")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--n", type=int, default=30000,
                   help="客户数，默认 30000（与工作台演示档一致）；4000 仅用于快速自检")
    p.add_argument("--target-rate", type=float, default=None)
    p.add_argument("--horizon", type=int, default=48)
    p.add_argument("--cutoff", type=int, default=36)
    p.add_argument("--no-nulls", action="store_true")

    p = sub.add_parser("workbench", help="启动本地工作台服务")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7861)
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
        from .mining.bank import cfg_from_args, run

        run(cfg_from_args(args))
        return 0

    if args.cmd == "federated-peer":
        from .mining.federated import render_report, run as run_peer

        result = run_peer(
            args.data_dir, as_of=args.as_of, target_product=args.target_product,
            horizon=args.horizon, prior_strength=args.prior_strength,
            share_large=args.share_large, seed=args.seed, n_boot=args.bootstrap,
            out=args.out,
        )
        if args.report:
            Path(args.report).parent.mkdir(parents=True, exist_ok=True)
            Path(args.report).write_text(render_report(result), encoding="utf-8")
            print(f"saved report: {args.report}")
        return 0

    if args.cmd == "synth":
        from .synth.bank import generate

        meta = generate(seed=args.seed, n=args.n, out_dir=args.out_dir,
                        write_nulls=not args.no_nulls, target_rate=args.target_rate,
                        horizon=args.horizon, cutoff=args.cutoff)
        print(json.dumps(meta, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "workbench":
        from .workbench.app import serve

        serve(host=args.host, port=args.port, open_browser=args.open)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
