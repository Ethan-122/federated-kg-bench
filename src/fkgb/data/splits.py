"""联邦切分构造。

mode=relation（纵向设置，主实验）：
  - 关系集合按 seed 随机排序后，依次贪心分配给"当前累计训练三元组最少"的客户端；
  - 各客户端关系子集互不相交、并集为全部 237 个关系；
  - 实体集合全局共享（所有客户端保留全部 14541 个实体的 id 空间）；
  - 每个客户端的训练集只保留其关系子集的三元组；valid/test 保持全局不切分。

mode=entity（横向/聚类切分，对照）：
  - 实体按 seed 随机排序后贪心分配（按训练三元组出现频次均衡）；
  - 三元组按头实体归属客户端；各客户端共享全部关系。

切分是确定性产物（给定数据 + seed），仓库不保存，随用随生成。
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

from .fb15k237 import read_triples


def relation_split(train, valid, test, num_clients: int, seed: int):
    rel_train_count = Counter(r for _, r, _ in train)
    relations = sorted(rel_train_count)
    rng = random.Random(seed)
    rng.shuffle(relations)

    loads = [0] * num_clients
    assign = {}
    for r in relations:
        c = min(range(num_clients), key=lambda i: (loads[i], i))
        assign[r] = c
        loads[c] += rel_train_count[r]

    clients = []
    for c in range(num_clients):
        rels = {r for r, owner in assign.items() if owner == c}
        clients.append(
            {
                "client_id": c,
                "num_relations": len(rels),
                "num_train_triples": sum(1 for _, r, _ in train if r in rels),
                "num_valid_triples": sum(1 for _, r, _ in valid if r in rels),
                "num_test_triples": sum(1 for _, r, _ in test if r in rels),
                "relations": sorted(rels),
            }
        )
    return clients


def entity_split(train, valid, test, num_clients: int, seed: int):
    ent_freq = Counter()
    for h, _, t in train:
        ent_freq[h] += 1
        ent_freq[t] += 1

    entities = sorted(ent_freq)
    rng = random.Random(seed)
    rng.shuffle(entities)

    loads = [0] * num_clients
    assign = {}
    for e in entities:
        c = min(range(num_clients), key=lambda i: (loads[i], i))
        assign[e] = c
        loads[c] += ent_freq[e]

    clients = []
    for c in range(num_clients):
        ents = {e for e, owner in assign.items() if owner == c}
        clients.append(
            {
                "client_id": c,
                "num_entities": len(ents),
                "num_relations": len({r for _, r, _ in train}),
                "num_train_triples": sum(1 for h, _, _ in train if h in ents),
                "num_valid_triples": sum(1 for h, _, _ in valid if h in ents),
                "num_test_triples": sum(1 for h, _, _ in test if h in ents),
                "entity_ids": sorted(ents),
            }
        )
    return clients


def build_split(train, valid, test, mode="relation", num_clients=3, seed=42) -> dict:
    """构造切分 payload（不含落盘）。"""
    if mode == "relation":
        clients = relation_split(train, valid, test, num_clients, seed)
    elif mode == "entity":
        clients = entity_split(train, valid, test, num_clients, seed)
    else:
        raise ValueError(f"未知切分模式：{mode}")

    entities = {e for h, _, t in train for e in (h, t)}
    entities |= {e for h, _, t in valid for e in (h, t)}
    entities |= {e for h, _, t in test for e in (h, t)}
    relations = {r for _, r, _ in train} | {r for _, r, _ in valid} | {r for _, r, _ in test}

    return {
        "mode": mode,
        "num_clients": num_clients,
        "seed": seed,
        "note": (
            "关系子集互不相交；实体 id 空间全局共享；valid/test 全局不切分"
            if mode == "relation"
            else "实体按头实体归属划分；关系空间共享；第一阶段仅作对照构造"
        ),
        "global": {
            "num_entities": len(entities),
            "num_relations": len(relations),
            "num_train_triples": len(train),
            "num_valid_triples": len(valid),
            "num_test_triples": len(test),
        },
        "clients": clients,
    }


def default_name(mode: str, num_clients: int, seed: int) -> str:
    prefix = "rel" if mode == "relation" else "ent"
    return f"{prefix}_r{num_clients}_seed{seed}"


def write_split(payload: dict, out_dir: Path, name: str | None = None) -> Path:
    name = name or default_name(payload["mode"], payload["num_clients"], payload["seed"])
    out_dir = Path(out_dir) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "split.json"
    # 固定 LF：保证不同操作系统上生成的 split.json 字节一致（sha256 可核对）
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return out_path


def make_splits(data_dir: Path, out_dir: Path, mode="relation", num_clients=3, seed=42, name=None) -> Path:
    """读取数据 → 构造切分 → 写出 ``split.json``。"""
    data_dir = Path(data_dir)
    train = read_triples(data_dir / "train.txt")
    valid = read_triples(data_dir / "valid.txt")
    test = read_triples(data_dir / "test.txt")
    payload = build_split(train, valid, test, mode=mode, num_clients=num_clients, seed=seed)
    out_path = write_split(payload, Path(out_dir), name)

    print(f"saved: {out_path}")
    print(f"global: {payload['global']}")
    for c in payload["clients"]:
        print(
            f"client {c['client_id']}: relations={c['num_relations']} "
            f"train={c['num_train_triples']} valid={c['num_valid_triples']} test={c['num_test_triples']}"
            + (f" entities={c['num_entities']}" if mode == "entity" else "")
        )
    return out_path
