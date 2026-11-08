#!/usr/bin/env python3
"""准备 FB15k-237：下载原始三元组文件，生成 entity2id/relation2id，并统计规模。

数据来源：HuggingFace 镜像 hf-mirror.com 上的 KGraph/FB15k-237 仓库
（与官方 FB15k-237 原始 train/valid/test 一致）。
若目标文件已存在且非空，则跳过下载。
"""

import argparse
import json
import os
import shutil
import time
import urllib.request
from collections import Counter
from pathlib import Path

HF_BASE = "https://hf-mirror.com/datasets/KGraph/FB15k-237/resolve/main/data"
RAW_BASE = "https://raw.githubusercontent.com/DeepGraphLearning/KnowledgeGraphEmbedding/master/data/FB15k-237"
SPLITS = {
    "train.txt": 272115,
    "valid.txt": 17535,
    "test.txt": 20466,
}


def download_file(url: str, dest: Path, timeout: int = 300) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as f:
        shutil.copyfileobj(resp, f)
    os.replace(tmp, dest)


def read_triples(path: Path):
    triples = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 3:
                raise ValueError(f"{path}:{line_no} 不是 3 列（用 tab 分隔）：{line!r}")
            triples.append((parts[0], parts[1], parts[2]))
    return triples


def main() -> None:
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent.parent
    parser.add_argument("--data-dir", type=Path, default=root / "data" / "FB15k-237")
    parser.add_argument("--force", action="store_true", help="覆盖已有文件")
    args = parser.parse_args()

    args.data_dir.mkdir(parents=True, exist_ok=True)
    urls = [HF_BASE, RAW_BASE]

    for name, expected_lines in SPLITS.items():
        dest = args.data_dir / name
        if dest.exists() and dest.stat().st_size > 0 and not args.force:
            print(f"[skip] {dest} 已存在")
            continue
        last_err = None
        for base in urls:
            url = f"{base}/{name}"
            t0 = time.time()
            try:
                print(f"[download] {url}")
                download_file(url, dest)
                print(f"[ok] {name} {dest.stat().st_size} bytes, {time.time() - t0:.1f}s")
                break
            except Exception as e:  # noqa: BLE001
                last_err = e
                print(f"[failed] {url}: {type(e).__name__}: {e}")
        else:
            raise RuntimeError(f"下载 {name} 失败，最后一个错误：{last_err}")

    splits = {name: read_triples(args.data_dir / name) for name in SPLITS}
    counts = {name.replace(".txt", ""): len(t) for name, t in splits.items()}
    for name, expected in SPLITS.items():
        got = len(splits[name])
        if got != expected:
            raise RuntimeError(f"{name} 行数异常：期望 {expected}，实际 {got}")

    # 实体/关系集合由三个划分的并集确定；ID 按名称字典序生成，保证可复现。
    all_triples = [tr for t in splits.values() for tr in t]
    entities = sorted({e for h, _, t in all_triples for e in (h, t)})
    relations = sorted({r for _, r, _ in all_triples})
    entity2id = {e: i for i, e in enumerate(entities)}
    relation2id = {r: i for i, r in enumerate(relations)}

    with open(args.data_dir / "entity2id.txt", "w", encoding="utf-8") as f:
        for e, i in entity2id.items():
            f.write(f"{e}\t{i}\n")
    with open(args.data_dir / "relation2id.txt", "w", encoding="utf-8") as f:
        for r, i in relation2id.items():
            f.write(f"{r}\t{i}\n")

    rel_counts = {name.replace(".txt", ""): Counter(r for _, r, _ in t) for name, t in splits.items()}
    stats = {
        "dataset": "FB15k-237",
        "source": HF_BASE,
        "split_triples": counts,
        "total_triples": len(all_triples),
        "num_entities": len(entities),
        "num_relations": len(relations),
        "avg_train_triples_per_relation": round(counts["train"] / len(relations), 3),
        "train_relation_count_top5": rel_counts["train"].most_common(5),
        "train_relation_count_bottom5": rel_counts["train"].most_common()[-5:],
    }
    with open(args.data_dir / "dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
