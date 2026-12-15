#!/usr/bin/env python3
"""汇总实验日志：多种子均值/标准差、N 扫描恢复率、覆盖率与已覆盖精度。

只读取已存在的日志，缺失的组合跳过并明确打印 [skip]，因此可以在只跑过
部分配置（例如 run_all.sh --quick）的情况下正常使用。
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
KEYS = ("mrr", "hits@1", "hits@10")


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def transe_metrics(path):
    if not path.exists():
        return None
    return load(path)["metrics"]


def fede_metrics(path):
    if not path.exists():
        return None
    return load(path)["final"]


def mean_std(values):
    if len(values) == 1:
        return float(values[0]), None
    return float(np.mean(values)), float(np.std(values, ddof=1))


def fmt_pair(mean, std):
    return f"{mean:.5f}" if std is None else f"{mean:.5f} +- {std:.5f}"


def section_task1(log_dir, seeds, num_clients, fede_tag):
    print(f"== Task1: R{num_clients} 多种子汇总 ==")
    groups = {
        "Local(client0)": [],
        "Centralized": [],
        "FedE": [],
    }
    for s in seeds:
        loc = transe_metrics(log_dir / f"transe_local_client0_r{num_clients}_seed{s}.json")
        cen = transe_metrics(log_dir / f"transe_full_reference_seed{s}.json")
        fed = fede_metrics(log_dir / f"fede_rel_r{num_clients}_{fede_tag}_seed{s}.json")
        if loc is not None:
            groups["Local(client0)"].append((s, loc["test_all"]))
        if cen is not None:
            groups["Centralized"].append((s, cen["test_all"]))
        if fed is not None:
            groups["FedE"].append((s, fed["metrics_all"]))

    for name, rows in groups.items():
        if not rows:
            print(f"{name:16s} [skip] 无日志")
            continue
        for k in KEYS:
            m, sd = mean_std([r[k] for _, r in rows])
            raw = [round(r[k], 5) for _, r in rows]
            print(f"{name:16s} {k:8s} {fmt_pair(m, sd)}  raw={raw} seeds={[s for s, _ in rows]}")

    fed_rows = {s: m for s, m in groups["FedE"]}
    cen_rows = {s: m for s, m in groups["Centralized"]}
    diffs = [fed_rows[s]["mrr"] - cen_rows[s]["mrr"] for s in seeds if s in fed_rows and s in cen_rows]
    if diffs:
        print(f"FedE-Centralized MRR diff raw={[round(d, 5) for d in diffs]} "
              f"min={min(diffs):.5f} max={max(diffs):.5f} mean={np.mean(diffs):.5f}")
    else:
        print("FedE-Centralized [skip] 缺少可配对的 FedE/Centralized 日志")


def section_n_sweep(log_dir, split_dir, clients, fede_tag):
    print("\n== Task2: N 扫描（seed=42） ==")
    for n in clients:
        split_path = split_dir / f"rel_r{n}_seed42" / "split.json"
        locals_ = transe_metrics(log_dir / f"transe_local_client0_r{n}_seed42.json")
        fedes = fede_metrics(log_dir / f"fede_rel_r{n}_{fede_tag}_seed42.json")
        cent = transe_metrics(log_dir / "transe_full_reference_seed42.json")
        missing = [
            name for name, obj in (
                ("split", split_path if split_path.exists() else None),
                ("local", locals_),
                ("fede", fedes),
                ("centralized", cent),
            ) if obj is None
        ]
        if missing:
            print(f"N={n}: [skip] 缺少 {missing}")
            continue
        split = load(split_path)
        rels = [c["num_relations"] for c in split["clients"]]
        trs = [c["num_train_triples"] for c in split["clients"]]
        loc, fed, cen = locals_["test_all"], fedes["metrics_all"], cent["test_all"]
        rate = (fed["mrr"] - loc["mrr"]) / (cen["mrr"] - loc["mrr"])
        print(f"N={n}: rel_mean={np.mean(rels):.1f} triples_mean={np.mean(trs):.0f} "
              f"local={loc['mrr']:.5f} fede={fed['mrr']:.5f} cent={cen['mrr']:.5f} recovery={rate:.4f}")
        rounds = [r["metrics_all"]["mrr"] for r in load(log_dir / f"fede_rel_r{n}_{fede_tag}_seed42.json")["rounds"]]
        print(f"   round_mrr={[round(x, 4) for x in rounds]}")


def section_coverage(log_dir, split_dir, clients, fede_tag):
    print("\n== Task3: 覆盖率 / 已覆盖精度 ==")
    for n in clients:
        split_path = split_dir / f"rel_r{n}_seed42" / "split.json"
        locals_ = transe_metrics(log_dir / f"transe_local_client0_r{n}_seed42.json")
        fede_path = log_dir / f"fede_rel_r{n}_{fede_tag}_seed42.json"
        fedes = fede_metrics(fede_path)
        if not split_path.exists() or locals_ is None or fedes is None:
            print(f"N={n}: [skip] 缺少 split/local/fede 日志")
            continue
        if "test_own_subset" not in locals_:
            print(f"N={n}: [skip] Local 日志没有 test_own_subset（是否用 --split-file 运行？）")
            continue
        split = load(split_path)
        own_test = split["clients"][0]["num_test_triples"]
        total_test = split["global"]["num_test_triples"]
        loc_own = locals_["test_own_subset"]["mrr"]
        fed_own = fedes["per_client_own"][0]["metrics"]["mrr"]
        cov = own_test / total_test
        comm = load(fede_path).get("communication", {}).get("cumulative_mb_upload", "n/a")
        print(f"N={n}: coverage={own_test}/{total_test}={cov:.2%} "
              f"local_full={locals_['test_all']['mrr']:.5f} local_own={loc_own:.5f} "
              f"fede_full={fedes['metrics_all']['mrr']:.5f} fede_own={fed_own:.5f} "
              f"comm={comm}MB")
        rest_loc = (locals_["test_all"]["mrr"] - cov * loc_own) / (1 - cov)
        rest_fed = (fedes["metrics_all"]["mrr"] - cov * fed_own) / (1 - cov)
        print(f"   decomposed: local={cov * loc_own:.5f}+{(1 - cov) * rest_loc:.5f}(rest={rest_loc:.5f}) "
              f"fede={cov * fed_own:.5f}+{(1 - cov) * rest_fed:.5f}(rest={rest_fed:.5f})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-dir", type=Path, default=ROOT / "results" / "logs")
    parser.add_argument("--split-dir", type=Path, default=ROOT / "data" / "splits")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--clients", type=int, nargs="+", default=[3, 5, 10])
    parser.add_argument("--fede-tag", default="r10x10", help="FedE 日志中间名，如 r10x10 或 r2x2")
    args = parser.parse_args()

    if not args.log_dir.exists():
        print(f"[error] 日志目录不存在：{args.log_dir}", file=sys.stderr)
        sys.exit(1)

    section_task1(args.log_dir, args.seeds, 3, args.fede_tag)
    section_n_sweep(args.log_dir, args.split_dir, args.clients, args.fede_tag)
    section_coverage(args.log_dir, args.split_dir, args.clients, args.fede_tag)


if __name__ == "__main__":
    main()
