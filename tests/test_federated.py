"""联邦聚合：实体出现次数加权平均、零权重保留、L2 归一化，以及最小端到端训练。"""

from __future__ import annotations

import argparse
import json

import pytest

torch = pytest.importorskip("torch")

import torch.nn.functional as F  # noqa: E402

from fkgb.kge.federated import aggregate, entity_occurrence, run_federated  # noqa: E402
from fkgb.kge.transe import TransE, read_id_map, read_triples  # noqa: E402


def test_entity_occurrence_counts_head_and_tail():
    triples = [(0, 5, 1), (0, 5, 2), (2, 5, 1)]
    counts = entity_occurrence(triples, num_entities=4)
    assert counts.tolist() == [2.0, 2.0, 2.0, 0.0]


def test_aggregate_is_weighted_mean_and_normalized():
    n, d = 3, 2
    prior = torch.zeros(n, d)
    e0 = torch.tensor([[3.0, 4.0], [1.0, 0.0], [0.0, 5.0]])
    e1 = torch.tensor([[0.0, 10.0], [0.0, 7.0], [0.0, 1.0]])
    counts = [torch.tensor([1.0, 1.0, 0.0]), torch.tensor([1.0, 3.0, 0.0])]
    out, den = aggregate(prior, [e0, e1], counts, n)

    # 实体 0：权重 1:1 → (1.5, 7.0)，归一化后为单位向量
    assert out[0].norm().item() == pytest.approx(1.0, abs=1e-6)
    assert (out[0] / out[0][0]).tolist()[1] == pytest.approx(7.0 / 1.5, rel=1e-5)
    # 实体 1：权重 1:3 → (0.25, 5.25)
    expected = torch.tensor([0.25, 5.25])
    expected = F.normalize(expected, p=2, dim=0)
    assert torch.allclose(out[1], expected, atol=1e-6)
    # 实体 2：权重和为 0 → 保留上一轮全局值（这里就是 0，再经过归一化仍为 0）
    assert den[2].item() == 0.0
    assert torch.allclose(out[2], prior[2], atol=1e-6)


def test_aggregate_zero_weight_keeps_previous_values():
    n, d = 2, 2
    prior = torch.tensor([[0.6, 0.8], [0.0, 1.0]])
    e0 = torch.tensor([[1.0, 0.0], [9.0, 9.0]])
    counts = [torch.tensor([1.0, 0.0])]
    out, den = aggregate(prior, [e0], counts, n)
    # 实体 1 没有出现在任何客户端 → 保留 prior 并归一化
    assert den[1].item() == 0.0
    assert torch.allclose(out[1], F.normalize(prior[1], p=2, dim=0), atol=1e-6)


def _write_dataset(root):
    """写一个 8 实体 / 2 关系 / 12 三元组的极小数据集。"""
    root.mkdir(parents=True, exist_ok=True)
    entities = [f"e{i}" for i in range(8)]
    relations = ["r0", "r1"]
    (root / "entity2id.txt").write_text(
        "".join(f"{e}\t{i}\n" for i, e in enumerate(entities)), encoding="utf-8"
    )
    (root / "relation2id.txt").write_text(
        "".join(f"{r}\t{i}\n" for i, r in enumerate(relations)), encoding="utf-8"
    )
    train = [
        ("e0", "r0", "e1"), ("e1", "r0", "e2"), ("e2", "r0", "e3"),
        ("e0", "r0", "e2"), ("e3", "r0", "e4"), ("e4", "r0", "e5"),
        ("e5", "r1", "e6"), ("e6", "r1", "e7"), ("e7", "r1", "e0"),
        ("e1", "r1", "e6"), ("e2", "r1", "e7"), ("e4", "r1", "e5"),
    ]
    for name, rows in (("train", train), ("valid", train[:3]),
                       ("test", [("e3", "r0", "e4"), ("e5", "r1", "e6")])):
        (root / f"{name}.txt").write_text(
            "".join(f"{h}\t{r}\t{t}\n" for h, r, t in rows), encoding="utf-8"
        )
    return sorted({x for h, _, t in train for x in (h, t)})


def test_run_federated_end_to_end(tmp_path):
    data_dir = tmp_path / "data"
    entities = _write_dataset(data_dir)
    split = {
        "mode": "relation",
        "num_clients": 2,
        "seed": 42,
        "clients": [
            {"client_id": 0, "relations": ["r0"], "num_relations": 1, "num_train_triples": 6},
            {"client_id": 1, "relations": ["r1"], "num_relations": 1, "num_train_triples": 6},
        ],
    }
    split_path = tmp_path / "split.json"
    split_path.write_text(json.dumps(split), encoding="utf-8")
    out = tmp_path / "fede.json"

    args = argparse.Namespace(
        data_dir=str(data_dir), split_file=str(split_path),
        rounds=2, local_epochs=1, dim=8, batch_size=4, eval_batch_size=4,
        lr=1e-2, margin=1.0, neg_k=1, seed=42, device="cpu", out=str(out),
    )
    result = run_federated(args)

    assert out.exists()
    assert result["data"]["num_clients"] == 2
    assert result["data"]["num_entities"] == len(entities)
    assert result["budget"]["total_epochs_per_client"] == 2
    assert len(result["rounds"]) == 2
    final = result["final"]["metrics_all"]
    for key in ("mrr", "hits@1", "hits@3", "hits@10"):
        assert 0.0 <= final[key] <= 1.0
    # 通信量公式：num_entities * dim * 4 * num_clients
    assert result["communication"]["bytes_per_round_upload"] == len(entities) * 8 * 4 * 2
    # 关系切分下每个客户端都有自有关系子集指标
    assert len(result["final"]["per_client_own"]) == 2


def test_transe_model_normalizes_entities():
    model = TransE(5, 3, dim=4)
    with torch.no_grad():
        model.entity.weight.copy_(torch.randn(5, 4) * 10)
    model.normalize_entities()
    assert torch.allclose(model.entity.weight.norm(dim=1), torch.ones(5), atol=1e-6)


def test_read_id_map_and_triples(tmp_path):
    (tmp_path / "entity2id.txt").write_text("a\t0\nb\t1\n", encoding="utf-8")
    (tmp_path / "train.txt").write_text("a\tr\tb\n", encoding="utf-8")
    assert read_id_map(tmp_path / "entity2id.txt") == {"a": 0, "b": 1}
    assert read_triples(tmp_path / "train.txt") == [("a", "r", "b")]


def test_kge_package_exports_lazily():
    """torch 是可选依赖：import fkgb.kge 不应在包初始化阶段就拉 torch。"""
    import fkgb.kge as kge

    assert "train_local" in dir(kge)
    assert callable(kge.train_local)
    # 惰性导出会把符号缓存进模块命名空间
    assert "train_local" in vars(kge)