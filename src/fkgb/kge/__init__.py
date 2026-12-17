"""联邦知识图谱嵌入：TransE 本地训练与 FedE 式实体表聚合。

``torch`` 是可选依赖（``pip install -e ".[kge]"``）。为了让 ``import fkgb`` 与
``import fkgb.kge`` 在没有 torch 的环境里也能成立（CI、纯评估环境），这里采用惰性导出：
真正访问符号时才导入 ``.transe`` / ``.federated``，缺 torch 时抛出带安装提示的
``ModuleNotFoundError``。
"""

from __future__ import annotations

from importlib import import_module

__all__ = [
    "TransE",
    "aggregate",
    "aggregation_effect",
    "build_filters",
    "entity_occurrence",
    "evaluate",
    "read_id_map",
    "read_triples",
    "run_federated",
    "run_training",
    "train_local",
    "weight_profile",
]

_LAZY = {
    "TransE": "transe",
    "build_filters": "transe",
    "evaluate": "transe",
    "read_id_map": "transe",
    "read_triples": "transe",
    "run_training": "transe",
    "train_local": "transe",
    "aggregate": "federated",
    "aggregation_effect": "federated",
    "entity_occurrence": "federated",
    "run_federated": "federated",
    "weight_profile": "federated",
}


def __getattr__(name: str):
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(__all__)
