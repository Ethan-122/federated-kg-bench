#!/usr/bin/env python3
"""FedE 式联邦 TransE（纵向关系切分）。

服务器维护全局实体嵌入表；每轮：
  1) 各客户端从全局实体表出发，用自己的关系三元组本地训练 E 个 epoch；
  2) 客户端只上传实体嵌入（关系嵌入/优化器状态留在本地，不上传）；
  3) 服务器按实体在客户端训练集中的出现次数加权平均：
        e_global[v] = sum_c n_c[v] * e_c[v] / sum_c n_c[v]
     从未在任何客户端训练集出现的实体保留上一轮全局值；
  4) 聚合后的全局实体表做 L2 归一化（与 TransE 的实体约束一致）。

评估：用「全局实体表 + 各客户端本地关系嵌入拼成的全局关系表」在全量 test 上做
filtered 评估；另按客户端报告其自有关系子集指标。关系切分下各关系只属于一个客户端，
因此关系表无冲突。

预算：rounds × local_epochs = 100（与 Local-only 的 100 epoch/客户端对齐）。
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from transe import TransE, build_filters, evaluate, read_id_map, read_triples


def to_ids(triples, entity2id, relation2id):
    return [(entity2id[h], relation2id[r], entity2id[t]) for h, r, t in triples]


def entity_occurrence(triples, num_entities):
    counts = torch.zeros(num_entities, dtype=torch.float32)
    for h, _, t in triples:
        counts[h] += 1
        counts[t] += 1
    return counts


def train_local(model, triples, num_entities, local_epochs, batch_size, lr, margin, neg_k, device, rng, log_prefix=""):
    """与 transe.py 完全一致的本地训练循环，返回平均 loss 与耗时。"""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    n = len(triples)
    start_time = time.perf_counter()
    last_loss = 0.0
    for epoch in range(1, local_epochs + 1):
        model.train()
        perm = rng.permutation(n)
        total_loss = 0.0
        for start in range(0, n, batch_size):
            idxs = perm[start : start + batch_size]
            h = torch.tensor([triples[i][0] for i in idxs], dtype=torch.long, device=device)
            r = torch.tensor([triples[i][1] for i in idxs], dtype=torch.long, device=device)
            t = torch.tensor([triples[i][2] for i in idxs], dtype=torch.long, device=device)
            bsz = len(idxs)
            pos = model.train_scores(h, r, t)
            loss = 0.0
            for _ in range(neg_k):
                corrupt_head = torch.rand(bsz, device=device) < 0.5
                rand_ent = torch.randint(0, num_entities, (bsz,), device=device)
                neg_h = torch.where(corrupt_head, rand_ent, h)
                neg_t = torch.where(corrupt_head, t, rand_ent)
                neg = model.train_scores(neg_h, r, neg_t)
                loss = loss + F.relu(margin + pos - neg).mean()
            loss = loss / neg_k
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            model.normalize_entities()
            total_loss += loss.item() * bsz
        last_loss = total_loss / n
        if local_epochs >= 10 and (epoch % 5 == 0 or epoch == local_epochs):
            print(f"  {log_prefix}epoch {epoch}/{local_epochs} loss={last_loss:.4f}")
    return last_loss, time.perf_counter() - start_time


def aggregate(global_entity, uploads, counts, num_entities):
    """按实体出现次数加权平均，返回新全局实体表（已归一化）。"""
    den = torch.zeros(num_entities, dtype=torch.float32)
    num = torch.zeros_like(global_entity)
    for emb, cnt in zip(uploads, counts):
        num += cnt.unsqueeze(1) * emb
        den += cnt
    new_global = global_entity.clone()
    mask = den > 0
    new_global[mask] = num[mask] / den[mask].unsqueeze(1)
    new_global = F.normalize(new_global, p=2, dim=1)
    return new_global, den


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=root / "data" / "FB15k-237")
    parser.add_argument("--split-file", type=Path, default=root / "data" / "splits" / "rel_r3_seed42" / "split.json")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--local-epochs", type=int, default=10)
    parser.add_argument("--dim", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--margin", type=float, default=1.0)
    parser.add_argument("--neg-k", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.rounds * args.local_epochs != 100:
        print(f"[warn] rounds*local_epochs={args.rounds * args.local_epochs}，与 Local-only 的 100 不等，预算不可比")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)
    rng = np.random.RandomState(args.seed)

    entity2id = read_id_map(args.data_dir / "entity2id.txt")
    relation2id = read_id_map(args.data_dir / "relation2id.txt")
    num_entities, num_relations = len(entity2id), len(relation2id)

    split = json.load(open(args.split_file, encoding="utf-8"))
    if split["mode"] != "relation":
        raise ValueError("fede.py 只支持 relation 切分（纵向设置）")

    full_train = to_ids(read_triples(args.data_dir / "train.txt"), entity2id, relation2id)
    valid_ids = to_ids(read_triples(args.data_dir / "valid.txt"), entity2id, relation2id)
    test_ids = to_ids(read_triples(args.data_dir / "test.txt"), entity2id, relation2id)
    filters = build_filters(full_train + valid_ids + test_ids)

    clients = []
    for c in split["clients"]:
        rel_ids = {relation2id[r] for r in c["relations"]}
        triples = [tr for tr in full_train if tr[1] in rel_ids]
        clients.append(
            {
                "id": c["client_id"],
                "rel_ids": sorted(rel_ids),
                "triples": triples,
                "num_train": len(triples),
                "counts": entity_occurrence(triples, num_entities),
            }
        )

    # 全局实体表初始化：与 TransE 相同的均匀初始化
    bound = 6.0 / math.sqrt(args.dim)
    global_entity = torch.empty(num_entities, args.dim).uniform_(-bound, bound)
    client_models = [TransE(num_entities, num_relations, args.dim).to(device) for _ in clients]
    eval_model = TransE(num_entities, num_relations, args.dim).to(device)

    bytes_per_round = num_entities * args.dim * 4 * len(clients)
    comm = {
        "bytes_per_round_upload": bytes_per_round,
        "mb_per_round_upload": round(bytes_per_round / 1e6, 2),
        "cumulative_mb_upload": 0.0,
        "formula": "num_entities * dim * 4 bytes * num_clients（仅统计客户端->服务器上传）",
    }

    print(f"rounds={args.rounds} local_epochs={args.local_epochs} (每客户端总 epoch={args.rounds * args.local_epochs})")
    print(f"clients={len(clients)} entities={num_entities} dim={args.dim} seed={args.seed}")
    print(f"communication per round: {comm['mb_per_round_upload']} MB")

    rounds_log = []
    total_start = time.perf_counter()
    for rnd in range(1, args.rounds + 1):
        round_start = time.perf_counter()
        uploads = []
        train_sec = 0.0
        for c in clients:
            model = client_models[c["id"]]
            model.entity.weight.data.copy_(global_entity.to(device))
            loss, sec = train_local(
                model,
                c["triples"],
                num_entities,
                args.local_epochs,
                args.batch_size,
                args.lr,
                args.margin,
                args.neg_k,
                device,
                rng,
                log_prefix=f"[client {c['id']}] ",
            )
            uploads.append(model.entity.weight.data.detach().clone().cpu())
            train_sec += sec
            print(f"round {rnd} client {c['id']}: triples={c['num_train']} loss={loss:.4f} time={sec:.1f}s")

        agg_start = time.perf_counter()
        global_entity, weight_sum = aggregate(global_entity, uploads, [c["counts"] for c in clients], num_entities)
        agg_sec = time.perf_counter() - agg_start
        zero_weight = int((weight_sum == 0).sum())
        print(f"round {rnd}: aggregated, entities_with_zero_weight={zero_weight}, agg_sec={agg_sec:.2f}")

        # 组装全局关系表：关系切分下每个关系只属于一个客户端
        eval_model.entity.weight.data.copy_(global_entity.to(device))
        rel_table = torch.zeros(num_relations, args.dim)
        for c in clients:
            idx = torch.tensor(c["rel_ids"], dtype=torch.long)
            rel_table[idx] = client_models[c["id"]].relation.weight.data.detach().cpu()[idx]
        eval_model.relation.weight.data.copy_(rel_table.to(device))

        eval_start = time.perf_counter()
        metrics_all = evaluate(
            eval_model, test_ids, num_entities, *filters, batch_size=args.eval_batch_size, device=device
        )
        own_metrics = []
        for c in clients:
            own_test = [tr for tr in test_ids if tr[1] in set(c["rel_ids"])]
            m = evaluate(
                eval_model, own_test, num_entities, *filters, batch_size=args.eval_batch_size, device=device
            )
            m["num_test_triples"] = len(own_test)
            own_metrics.append({"client": c["id"], "metrics": m})
        eval_sec = time.perf_counter() - eval_start

        comm["cumulative_mb_upload"] = round(comm["cumulative_mb_upload"] + comm["mb_per_round_upload"], 2)
        wall = time.perf_counter() - round_start
        rounds_log.append(
            {
                "round": rnd,
                "train_sec": round(train_sec, 2),
                "agg_sec": round(agg_sec, 2),
                "eval_sec": round(eval_sec, 2),
                "wall_sec": round(wall, 2),
                "metrics_all": metrics_all,
                "per_client_own": own_metrics,
                "cumulative_mb_upload": comm["cumulative_mb_upload"],
            }
        )
        print(
            f"round {rnd} result: MRR={metrics_all['mrr']:.4f} H@1={metrics_all['hits@1']:.4f} "
            f"H@3={metrics_all['hits@3']:.4f} H@10={metrics_all['hits@10']:.4f} "
            f"wall={wall:.1f}s"
        )

    total_sec = time.perf_counter() - total_start
    result = {
        "config": json.loads(json.dumps(vars(args), default=str)),
        "budget": {"rounds": args.rounds, "local_epochs": args.local_epochs, "total_epochs_per_client": args.rounds * args.local_epochs},
        "aggregation": {
            "type": "entity_occurrence_weighted",
            "formula": "e_global[v] = sum_c n_c[v]*e_c[v] / sum_c n_c[v]; den==0 时保留上一轮全局值; 聚合后 L2 归一化",
        },
        "communication": comm,
        "data": {"num_entities": num_entities, "num_relations": num_relations, "num_clients": len(clients)},
        "rounds": rounds_log,
        "final": {
            "metrics_all": rounds_log[-1]["metrics_all"],
            "per_client_own": rounds_log[-1]["per_client_own"],
        },
        "time": {"total_sec": round(total_sec, 2)},
    }
    out_path = args.out or (root / "logs" / f"fede_{split['mode']}_r{args.rounds}x{args.local_epochs}_seed{args.seed}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("\n=== final ===")
    m = result["final"]["metrics_all"]
    print(f"full test: MRR={m['mrr']:.4f} H@1={m['hits@1']:.4f} H@3={m['hits@3']:.4f} H@10={m['hits@10']:.4f}")
    for item in result["final"]["per_client_own"]:
        mm = item["metrics"]
        print(
            f"client {item['client']} own subset ({mm['num_test_triples']}): MRR={mm['mrr']:.4f} "
            f"H@1={mm['hits@1']:.4f} H@3={mm['hits@3']:.4f} H@10={mm['hits@10']:.4f}"
        )
    print(f"total wall={total_sec:.1f}s cumulative_upload={comm['cumulative_mb_upload']} MB")
    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
