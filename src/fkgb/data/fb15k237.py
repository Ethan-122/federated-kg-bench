"""FB15k-237 下载、校验与 ID 映射生成。

数据不入库：仓库只保存本文件的下载地址、期望行数与 sha256。
``python -m fkgb.cli prepare-data`` 会下载原始三元组、生成 entity2id/relation2id，
并在下载后校验 sha256 与行数（不一致直接报错，避免用坏数据跑实验）。
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
import urllib.request
from collections import Counter
from pathlib import Path

HF_BASE = "https://hf-mirror.com/datasets/KGraph/FB15k-237/resolve/main/data"
RAW_BASE = "https://raw.githubusercontent.com/DeepGraphLearning/KnowledgeGraphEmbedding/master/data/FB15k-237"

# 原始三元组：期望行数与 sha256（下载后强校验）
SPLITS = {
    "train.txt": {
        "lines": 272115,
        "sha256": "6e4c2782169af21e9743f3b1d200886f5d595bf6bc504ec1351720949c5cdfae",
    },
    "valid.txt": {
        "lines": 17535,
        "sha256": "749cbe9d923bac7b9354da5614ecfed2e0220256d442c3e04a6b303db1f273d9",
    },
    "test.txt": {
        "lines": 20466,
        "sha256": "e2e35e8e6113de220140b6f44dc71a5207b0fc6872d575e874aefe13259b655b",
    },
}

# 由 prepare 生成的派生文件：期望行数与 sha256（生成后校验，确认 ID 映射稳定）
DERIVED = {
    "entity2id.txt": {
        "lines": 14541,
        "sha256": "965a9d49ed539d9062ed697408d8002d5e08cb588ec895326989cd31c79904b1",
    },
    "relation2id.txt": {
        "lines": 237,
        "sha256": "fbead43b851392ec7df4caf1358cdfd3c4530cc660f3e35d966564a24973f48e",
    },
}


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def count_lines(path: Path) -> int:
    with open(path, "rb") as f:
        return sum(1 for _ in f)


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


def download_file(url: str, dest: Path, timeout: int = 300) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as f:
        shutil.copyfileobj(resp, f)
    os.replace(tmp, dest)


def verify_file(path: Path, spec: dict) -> None:
    """校验行数与 sha256，任一不符抛 RuntimeError。"""
    got_lines = count_lines(path)
    if got_lines != spec["lines"]:
        raise RuntimeError(f"{path.name} 行数异常：期望 {spec['lines']}，实际 {got_lines}")
    got_hash = sha256_of(path)
    if got_hash != spec["sha256"]:
        raise RuntimeError(f"{path.name} sha256 不一致：期望 {spec['sha256']}，实际 {got_hash}")


def prepare(data_dir: Path, force: bool = False, verify_derived: bool = True) -> dict:
    """下载原始数据 → 生成 ID 映射 → 统计规模。已存在且校验通过的文件跳过下载。"""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    urls = [HF_BASE, RAW_BASE]

    for name, spec in SPLITS.items():
        dest = data_dir / name
        if dest.exists() and dest.stat().st_size > 0 and not force:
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

    for name, spec in SPLITS.items():
        verify_file(data_dir / name, spec)

    splits = {name: read_triples(data_dir / name) for name in SPLITS}
    counts = {name.replace(".txt", ""): len(t) for name, t in splits.items()}

    # 实体/关系集合由三个划分的并集确定；ID 按名称字典序生成，保证可复现。
    all_triples = [tr for t in splits.values() for tr in t]
    entities = sorted({e for h, _, t in all_triples for e in (h, t)})
    relations = sorted({r for _, r, _ in all_triples})
    entity2id = {e: i for i, e in enumerate(entities)}
    relation2id = {r: i for i, r in enumerate(relations)}

    # 固定 LF：保证不同操作系统上生成的 ID 映射字节一致（sha256 可核对）
    with open(data_dir / "entity2id.txt", "w", encoding="utf-8", newline="\n") as f:
        for e, i in entity2id.items():
            f.write(f"{e}\t{i}\n")
    with open(data_dir / "relation2id.txt", "w", encoding="utf-8", newline="\n") as f:
        for r, i in relation2id.items():
            f.write(f"{r}\t{i}\n")

    if verify_derived:
        for name, spec in DERIVED.items():
            verify_file(data_dir / name, spec)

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
        "sha256": {
            name: spec["sha256"] for name, spec in {**SPLITS, **DERIVED}.items()
        },
    }
    with open(data_dir / "dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return stats
