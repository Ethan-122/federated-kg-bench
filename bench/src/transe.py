#!/usr/bin/env python3
"""TransE 单机训练 + filtered 评估（联邦实验的本地基线）。

训练数据可以是：
  1) --split-file + --client：只用某个客户的切分（关系切分时按关系过滤，实体切分时按头实体过滤）；
  2) --train-file：直接指定训练文件（用于全量数据对照）。
评估默认在全局 test.txt 上做 filtered 评估（MRR / Hits@1,3,10）；
若给了切分，额外报告该客户端"自有关系/自有实体"子集上的指标作为诊断。

filtered 口径：对每个 (h, r, ?) 候选实体打分时，把 train/valid/test 中出现过的其他真尾实体
分数置为 +inf（保留 gold 本身），再按严格大于 gold 分数的候选数量计算 rank（optimistic tie）。
最终对 tail/head 两个方向取平均。负采样：每步每个正样本随机替换头或尾 1 个实体（均匀）。
"""

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def read_triples(path: Path):
    triples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line:
                h, r, t = line.split("\t")
                triples.append((h, r, t))
    return triples


def read_id_map(path: Path):
    mapping = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            name, idx = line.split("\t")
            mapping.setdefault(name, int(idx))
    return mapping


class TransE(nn.Module):
    def __init__(self, num_entities: int, num_relations: int, dim: int):
        super().__init__()
        bound = 6.0 / math.sqrt(dim)
        self.entity = nn.Embedding(num_entities, dim)
        self.relation = nn.Embedding(num_relations, dim)
        nn.init.uniform_(self.entity.weight, -bound, bound)
        nn.init.uniform_(self.relation.weight, -bound, bound)

    def normalize_entities(self) -> None:
        with torch.no_grad():
            self.entity.weight.data = F.normalize(self.entity.weight.data, p=2, dim=1)

    def train_scores(self, h, r, t):
        h = F.normalize(self.entity(h), p=2, dim=1)
        t = F.normalize(self.entity(t), p=2, dim=1)
        r = self.relation(r)
        return torch.norm(h + r - t, p=2, dim=1)

    def candidate_scores(self, query, normalize_entities: bool = True):
        """query 与全部实体的 L2 距离平方，返回 (batch, num_entities)。

        评估时用 ||q-e||^2 展开为矩阵乘，排序与 ||q-e|| 完全一致。
        """
        ent = self.entity.weight
        if normalize_entities:
            ent = F.normalize(ent, p=2, dim=1)
        scores = query.pow(2).sum(dim=1, keepdim=True) + ent.pow(2).sum(dim=1).unsqueeze(0)
        scores = scores - 2.0 * query @ ent.t()
        return scores.clamp(min=0)


@torch.no_grad()
def evaluate(model, triples, num_entities, tail_filter, head_filter, batch_size, device):
    model.eval()
    mrrs, hits1, hits3, hits10 = [], [], [], []
    for start in range(0, len(triples), batch_size):
        batch = triples[start : start + batch_size]
        h = torch.tensor([x[0] for x in batch], dtype=torch.long, device=device)
        r = torch.tensor([x[1] for x in batch], dtype=torch.long, device=device)
        t = torch.tensor([x[2] for x in batch], dtype=torch.long, device=device)
        bsz = len(batch)

        # tail：q = h + r
        q = F.normalize(model.entity(h), p=2, dim=1) + model.relation(r)
        scores = model.candidate_scores(q)
        for i in range(bsz):
            gold = int(t[i])
            filtered = tail_filter.get((int(h[i]), int(r[i])))
            if filtered:
                ids = torch.tensor(list(filtered - {gold}), dtype=torch.long, device=device)
                if len(ids) > 0:
                    scores[i, ids] = float("inf")
        gold_scores = scores.gather(1, t.unsqueeze(1)).squeeze(1)
        ranks_tail = (scores < gold_scores.unsqueeze(1)).sum(dim=1) + 1

        # head：q = t - r
        q = F.normalize(model.entity(t), p=2, dim=1) - model.relation(r)
        scores = model.candidate_scores(q)
        for i in range(bsz):
            gold = int(h[i])
            filtered = head_filter.get((int(r[i]), int(t[i])))
            if filtered:
                ids = torch.tensor(list(filtered - {gold}), dtype=torch.long, device=device)
                if len(ids) > 0:
                    scores[i, ids] = float("inf")
        gold_scores = scores.gather(1, h.unsqueeze(1)).squeeze(1)
        ranks_head = (scores < gold_scores.unsqueeze(1)).sum(dim=1) + 1

        ranks = torch.cat([ranks_tail, ranks_head]).float()
        mrrs.append((1.0 / ranks).sum().item())
        hits1.append((ranks <= 1).sum().item())
        hits3.append((ranks <= 3).sum().item())
        hits10.append((ranks <= 10).sum().item())

    n = 2 * len(triples)
    return {
        "num_queries": n,
        "mrr": sum(mrrs) / n,
        "hits@1": sum(hits1) / n,
        "hits@3": sum(hits3) / n,
        "hits@10": sum(hits10) / n,
    }


def build_filters(all_triples):
    tail_filter = defaultdict(set)
    head_filter = defaultdict(set)
    for h, r, t in all_triples:
        tail_filter[(h, r)].add(t)
        head_filter[(r, t)].add(h)
    return tail_filter, head_filter


def assign_client(train_ids, split, client_id):
    client = split["clients"][client_id]
    if split["mode"] == "relation":
        rel_ids = {split["_relation2id"][r] for r in client["relations"]}
        return [tr for tr in train_ids if tr[1] in rel_ids], rel_ids
    else:
        ent_ids = set(client["entity_ids"])
        return [tr for tr in train_ids if tr[0] in ent_ids], ent_ids


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=root / "data" / "FB15k-237")
    parser.add_argument("--split-file", type=Path, default=None)
    parser.add_argument("--client", type=int, default=None)
    parser.add_argument("--train-file", type=Path, default=None, help="直接指定训练三元组文件（覆盖切分）")
    parser.add_argument("--dim", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--margin", type=float, default=1.0)
    parser.add_argument("--neg-k", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.train_file is None and (args.split_file is None or args.client is None):
        parser.error("必须提供 --train-file，或同时提供 --split-file 与 --client")
    if args.neg_k < 1:
        parser.error("--neg-k 必须 >= 1")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)

    entity2id = read_id_map(args.data_dir / "entity2id.txt")
    relation2id = read_id_map(args.data_dir / "relation2id.txt")
    num_entities, num_relations = len(entity2id), len(relation2id)

    raw_train = read_triples(args.train_file) if args.train_file else read_triples(args.data_dir / "train.txt")
    raw_full_train = read_triples(args.data_dir / "train.txt")
    raw_valid = read_triples(args.data_dir / "valid.txt")
    raw_test = read_triples(args.data_dir / "test.txt")
    to_ids = lambda tr: (entity2id[tr[0]], relation2id[tr[1]], entity2id[tr[2]])  # noqa: E731
    train_ids = [to_ids(x) for x in raw_train]
    full_train_ids = [to_ids(x) for x in raw_full_train]
    valid_ids = [to_ids(x) for x in raw_valid]
    test_ids = [to_ids(x) for x in raw_test]

    split = None
    own_sets = None
    split_name = "full"
    if args.split_file is not None:
        split = json.load(open(args.split_file, encoding="utf-8"))
        split["_relation2id"] = relation2id
        split_name = args.split_file.parent.name
        if args.train_file is None:
            train_ids, own_sets = assign_client(train_ids, split, args.client)

    # filtered 评估的过滤集合来自数据集中全部已知真三元组（全量 train + valid + test）
    tail_filter, head_filter = build_filters(full_train_ids + valid_ids + test_ids)

    model = TransE(num_entities, num_relations, args.dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    print(
        f"config: dim={args.dim} epochs={args.epochs} batch={args.batch_size} lr={args.lr} "
        f"margin={args.margin} neg_k={args.neg_k} seed={args.seed} device={args.device}"
    )
    print(f"split: {split_name}" + (f" client={args.client}" if args.client is not None else ""))
    print(f"train_triples={len(train_ids)} eval_test_triples={len(test_ids)}")
    if split is not None and args.client is not None and split["mode"] == "relation":
        c = split["clients"][args.client]
        print(f"client relations={c['num_relations']} train={c['num_train_triples']}")

    train_start = time.perf_counter()
    n = len(train_ids)
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = np.random.permutation(n)
        total_loss = 0.0
        for start in range(0, n, args.batch_size):
            idxs = perm[start : start + args.batch_size]
            h = torch.tensor([train_ids[i][0] for i in idxs], dtype=torch.long, device=device)
            r = torch.tensor([train_ids[i][1] for i in idxs], dtype=torch.long, device=device)
            t = torch.tensor([train_ids[i][2] for i in idxs], dtype=torch.long, device=device)
            bsz = len(idxs)
            pos = model.train_scores(h, r, t)
            loss = 0.0
            for _ in range(args.neg_k):
                corrupt_head = torch.rand(bsz, device=device) < 0.5
                rand_ent = torch.randint(0, num_entities, (bsz,), device=device)
                neg_h = torch.where(corrupt_head, rand_ent, h)
                neg_t = torch.where(corrupt_head, t, rand_ent)
                neg = model.train_scores(neg_h, r, neg_t)
                loss = loss + F.relu(args.margin + pos - neg).mean()
            loss = loss / args.neg_k
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            model.normalize_entities()
            total_loss += loss.item() * bsz

        if epoch % 10 == 0 or epoch == args.epochs:
            print(f"epoch {epoch}/{args.epochs} loss={total_loss / n:.4f}")
    train_time = time.perf_counter() - train_start

    eval_start = time.perf_counter()
    metrics_all = evaluate(
        model, test_ids, num_entities, tail_filter, head_filter, args.eval_batch_size, device
    )
    metrics_own = None
    if split is not None and args.client is not None and own_sets is not None:
        client = split["clients"][args.client]
        if split["mode"] == "relation":
            own_test = [tr for tr in test_ids if tr[1] in own_sets]
        else:
            own_test = [tr for tr in test_ids if tr[0] in own_sets]
        if own_test:
            metrics_own = evaluate(
                model, own_test, num_entities, tail_filter, head_filter, args.eval_batch_size, device
            )
            metrics_own["num_test_triples"] = len(own_test)
    eval_time = time.perf_counter() - eval_start

    result = {
        "config": json.loads(json.dumps(vars(args), default=str)),
        "split": split_name,
        "client": args.client,
        "data": {
            "num_entities": num_entities,
            "num_relations": num_relations,
            "num_train_triples": len(train_ids),
            "num_test_triples": len(test_ids),
            "num_queries": metrics_all["num_queries"],
        },
        "time": {
            "train_sec": round(train_time, 2),
            "eval_sec": round(eval_time, 2),
            "total_sec": round(train_time + eval_time, 2),
        },
        "metrics": {
            "test_all": metrics_all,
            "test_own_subset": metrics_own,
        },
    }
    out_path = args.out
    if out_path is None:
        suffix = f"client{args.client}" if args.client is not None else "full"
        out_path = root / "logs" / f"transe_{split_name}_{suffix}_seed{args.seed}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("\n=== result ===")
    print(
        f"full test: MRR={metrics_all['mrr']:.4f} Hits@1={metrics_all['hits@1']:.4f} "
        f"Hits@3={metrics_all['hits@3']:.4f} Hits@10={metrics_all['hits@10']:.4f} "
        f"({metrics_all['num_queries']} queries)"
    )
    if metrics_own is not None:
        print(
            f"own subset ({metrics_own['num_test_triples']} triples): MRR={metrics_own['mrr']:.4f} "
            f"Hits@1={metrics_own['hits@1']:.4f} Hits@3={metrics_own['hits@3']:.4f} "
            f"Hits@10={metrics_own['hits@10']:.4f}"
        )
    print(f"train_sec={train_time:.1f} eval_sec={eval_time:.1f}")
    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
