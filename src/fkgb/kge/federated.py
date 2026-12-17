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

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np

try:  # torch 属于可选依赖（pip install -e ".[kge]"）
    import torch
    import torch.nn.functional as F
except ModuleNotFoundError as exc:  # pragma: no cover - 取决于环境
    raise ModuleNotFoundError(
        "fkgb.kge 需要 PyTorch：pip install -e '.[kge]' 或 pip install torch"
    ) from exc

from .transe import TransE, build_filters, evaluate, read_id_map, read_triples, train_local


def to_ids(triples, entity2id, relation2id):
    return [(entity2id[h], relation2id[r], entity2id[t]) for h, r, t in triples]


def entity_occurrence(triples, num_entities):
    """每个实体在客户端训练集中出现的次数（聚合权重）。"""
    counts = torch.zeros(num_entities, dtype=torch.float32)
    for h, _, t in triples:
        counts[h] += 1
        counts[t] += 1
    return counts


def aggregate(global_entity, uploads, counts, num_entities):
    """按实体出现次数加权平均，返回新全局实体表（已 L2 归一化）与权重和。"""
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


def weight_profile(counts, num_entities):
    """各客户端的聚合权重画像（只由切分与训练集出现次数决定，与训练过程无关）。

    ``counts[c][v]`` 是实体 v 在客户端 c 训练集中的出现次数，也就是
    ``E_g[v] = Σ_c n_c(v)·E_c[v] / Σ_c n_c(v)`` 里每个客户端拿到的权重。
    这里把"谁有多少权重、哪些实体只有一个客户端有权重、每个实体上最大客户端占多少"
    全部变成可核对的整数/占比，避免文档里只有一句公式。
    """
    total = torch.zeros(num_entities, dtype=torch.float32)
    for cnt in counts:
        total += cnt
    per_client = []
    for i, cnt in enumerate(counts):
        covered = cnt > 0
        others = total - cnt
        per_client.append({
            "client": i,
            "total_weight": int(cnt.sum().item()),
            "share_of_total_weight": (round(float(cnt.sum().item() / total.sum().item()), 6)
                                      if total.sum().item() > 0 else None),
            "entities_with_weight": int(covered.sum().item()),
            "entities_exclusive": int((covered & (others <= 0)).sum().item()),
            "mean_weight_per_covered_entity": (round(float(cnt[covered].mean().item()), 4)
                                               if covered.any() else None),
            "max_weight_per_entity": int(cnt.max().item()),
        })
    max_share = []
    for i, cnt in enumerate(counts):
        denom = total
        mask = denom > 0
        share = torch.zeros(num_entities, dtype=torch.float32)
        share[mask] = cnt[mask] / denom[mask]
        max_share.append(share)
    if max_share:
        dominant = torch.stack(max_share).max(dim=0).values
        dominant = dominant[total > 0]
    else:
        dominant = total[total > 0]
    return {
        "formula": "n_c(v) = 实体 v 在客户端 c 训练三元组中作为头或尾出现的次数；权重按实体逐点加权",
        "per_client": per_client,
        "zero_weight_entities": int((total <= 0).sum().item()),
        "entities_with_weight": int((total > 0).sum().item()),
        "dominant_client_share": {
            "min": round(float(dominant.min().item()), 4) if dominant.numel() else None,
            "median": round(float(dominant.median().item()), 4) if dominant.numel() else None,
            "mean": round(float(dominant.mean().item()), 4) if dominant.numel() else None,
        },
    }


def aggregation_effect(prev_global, uploads, counts, new_global):
    """聚合前后位移：客户端本地上传表被拉向全局多少、全局表相对上一轮移动多少。

    两个量都是"参数位移"，不是效果量：
      * ``client_vs_aggregated_cosine``：客户端上传表与新全局表的余弦相似度（1.0 = 完全一致，
        越低说明该客户端的本地优化被其它客户端的权重拉得越远）；
      * ``client_vs_aggregated_rel_l2``：‖E_g − E_c‖ / ‖E_c‖；
      * ``global_shift_cosine`` / ``global_shift_rel_l2``：本轮聚合后的全局表 vs 本轮开始时的全局表。
    """
    out = {"per_client": []}
    flat_new = new_global.reshape(-1)
    flat_prev = prev_global.reshape(-1)
    out["global_shift_cosine"] = round(float(F.cosine_similarity(
        flat_prev.unsqueeze(0), flat_new.unsqueeze(0)).item()), 6)
    denom = float(flat_prev.norm().item())
    out["global_shift_rel_l2"] = (round(float((flat_new - flat_prev).norm().item() / denom), 6)
                                  if denom > 0 else None)
    for i, emb in enumerate(uploads):
        flat = emb.reshape(-1)
        out["per_client"].append({
            "client": i,
            "client_vs_aggregated_cosine": round(float(F.cosine_similarity(
                flat.unsqueeze(0), flat_new.unsqueeze(0)).item()), 6),
            "client_vs_aggregated_rel_l2": (round(float((flat_new - flat).norm().item()
                                                      / flat.norm().item()), 6)
                                           if float(flat.norm().item()) > 0 else None),
            "weight_sum": int(counts[i].sum().item()),
        })
    return out


def run_federated(args):
    """跑完整联邦训练并返回结果 dict（同时写入 ``args.out``）。"""
    if args.rounds * args.local_epochs != 100:
        print(f"[warn] rounds*local_epochs={args.rounds * args.local_epochs}，与 Local-only 的 100 不等，预算不可比")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)
    rng = np.random.RandomState(args.seed)

    data_dir = Path(args.data_dir)
    entity2id = read_id_map(data_dir / "entity2id.txt")
    relation2id = read_id_map(data_dir / "relation2id.txt")
    num_entities, num_relations = len(entity2id), len(relation2id)

    split = json.load(open(args.split_file, encoding="utf-8"))
    if split["mode"] != "relation":
        raise ValueError("federated 只支持 relation 切分（纵向设置）")

    full_train = to_ids(read_triples(data_dir / "train.txt"), entity2id, relation2id)
    valid_ids = to_ids(read_triples(data_dir / "valid.txt"), entity2id, relation2id)
    test_ids = to_ids(read_triples(data_dir / "test.txt"), entity2id, relation2id)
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

    weights = weight_profile([c["counts"] for c in clients], num_entities)
    for item in weights["per_client"]:
        print(f"client {item['client']} aggregation weight: total={item['total_weight']} "
              f"share={item['share_of_total_weight']:.4f} "
              f"covered={item['entities_with_weight']} exclusive={item['entities_exclusive']}")
    print(f"zero-weight entities: {weights['zero_weight_entities']}")

    rounds_log = []
    total_start = time.perf_counter()
    for rnd in range(1, args.rounds + 1):
        round_start = time.perf_counter()
        prev_global = global_entity.clone()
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
                log_every=5 if args.local_epochs >= 10 else 0,
            )
            uploads.append(model.entity.weight.data.detach().clone().cpu())
            train_sec += sec
            print(f"round {rnd} client {c['id']}: triples={c['num_train']} loss={loss:.4f} time={sec:.1f}s")

        agg_start = time.perf_counter()
        global_entity, weight_sum = aggregate(global_entity, uploads, [c["counts"] for c in clients], num_entities)
        agg_sec = time.perf_counter() - agg_start
        zero_weight = int((weight_sum == 0).sum())
        effect = aggregation_effect(prev_global, uploads, [c["counts"] for c in clients], global_entity)
        print(f"round {rnd}: aggregated, entities_with_zero_weight={zero_weight}, agg_sec={agg_sec:.2f}, "
              f"global_shift_cosine={effect['global_shift_cosine']:.4f} "
              f"rel_l2={effect['global_shift_rel_l2']:.4f}")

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
                "aggregation_effect": effect,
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
            "weights": weights,
            "what_it_measures": "各客户端在本轮聚合里拿到的逐实体权重（实体出现次数）与由此产生的参数位移",
            "what_it_does_not_measure": "不衡量各关系/通道的重要性，也不衡量联邦相对集中式的收益；权重只反映训练三元组的实体覆盖",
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
    out_path = Path(args.out) if args.out else None
    if out_path is not None:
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
    if out_path is not None:
        print(f"saved: {out_path}")
    return result
