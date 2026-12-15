"""关系图/挖掘管线的统一配置对象。

``EngineConfig`` 同时被图模块（多跳特征、路径枚举）、特征模块（设计矩阵）与
工作台共用，放在最底层以避免循环导入。字段含义见各类注释。
"""

from __future__ import annotations

from dataclasses import dataclass, field

# 关系类型 -> （正向说法, 反向说法）；未登记的类型退化为「（类型）关联」
DEFAULT_PHRASES = {
    "spouse": ("配偶", "配偶"),
    "colleague": ("同事", "同事"),
    "family": ("亲属", "亲属"),
    "sibling": ("兄弟姐妹", "兄弟姐妹"),
    "friend": ("朋友", "朋友"),
    "parent": ("父亲/母亲", "子女"),
    "child": ("子女", "父亲/母亲"),
    "guarantor": ("为其担保的人", "其担保的人"),
    "employer": ("雇主", "员工"),
    "employee": ("员工", "雇主"),
    "referrer": ("推荐人", "被推荐人"),
    "acquaintance": ("熟人", "熟人"),
}


@dataclass
class EngineConfig:
    customers: str
    relations: str
    holdings: str
    target_product: str
    out_dir: str = "."
    entities: str | None = None
    id_col: str = "customer_id"
    src_col: str = "src"
    dst_col: str = "dst"
    rel_col: str = "rel_type"
    ts_col: str = "ts"
    hold_id_col: str = "customer_id"
    hold_product_col: str = "product"
    hold_date_col: str = "date"
    as_of: float | None = None            # 只用 ts <= as_of 的边
    max_hops: int = 3                     # 路径长度上限；0 表示完全不用关系
    hop_decay: float = 0.5                # 每多一跳，路径权重乘一次
    rel_types: tuple[str, ...] | None = None
    rel_weights: dict[str, float] = field(default_factory=dict)
    default_rel_weight: float = 1.0
    path_patterns: tuple[tuple[str, ...], ...] | None = None
    max_expand_degree: int = 500          # 解释时不解码度数超过该值的中间节点（防止爆炸）
    explain_top: int = 0                  # 0 = 对全部候选出解释
    top_paths: int = 3
    max_paths_scan: int = 50000           # 单候选 DFS 展开预算
    seed: int = 42
    rel_phrases: dict[str, tuple[str, str]] = field(default_factory=dict)

    def rel_weight_of(self, rel_type):
        return self.rel_weights.get(rel_type, self.default_rel_weight)

    def phrase_of(self, rel_type, forward):
        table = dict(DEFAULT_PHRASES)
        table.update(self.rel_phrases)
        if rel_type in table:
            fwd, rev = table[rel_type]
            return fwd if forward else rev
        return f"（{rel_type}）"
