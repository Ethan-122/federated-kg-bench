"""合成数据生成：同配关系图与合成客户画像。"""

from .assortative import (
    COLD_FRAC,
    N_FEATURES,
    N_PRODUCTS,
    TARGET_RATE,
    build_adjacency,
    build_simple_graph,
    expit,
    graph_stats,
    make_population,
    make_portfolio,
    neighbor_stats,
)
from .customer import (
    FEATURE_COLS,
    TARGET_PRODUCT,
    TIER_LABELS,
    TIER_RHOS,
    generate,
)

__all__ = [
    "COLD_FRAC",
    "FEATURE_COLS",
    "N_FEATURES",
    "N_PRODUCTS",
    "TARGET_PRODUCT",
    "TARGET_RATE",
    "TIER_LABELS",
    "TIER_RHOS",
    "build_adjacency",
    "build_simple_graph",
    "expit",
    "generate",
    "graph_stats",
    "make_population",
    "make_portfolio",
    "neighbor_stats",
]
