"""联邦知识图谱嵌入：TransE 本地训练与 FedE 式实体表聚合。"""

from .federated import aggregate, entity_occurrence, run_federated
from .transe import (
    TransE,
    build_filters,
    evaluate,
    read_id_map,
    read_triples,
    run_training,
    train_local,
)

__all__ = [
    "TransE",
    "aggregate",
    "build_filters",
    "entity_occurrence",
    "evaluate",
    "read_id_map",
    "read_triples",
    "run_federated",
    "run_training",
    "train_local",
]
