"""合成数据生成：同配关系图与银行四表。"""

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
from .bank import (
    TARGET_PRODUCT,
    generate,
    write_null_controls,
)

__all__ = [
    "COLD_FRAC",
    "N_FEATURES",
    "N_PRODUCTS",
    "TARGET_PRODUCT",
    "TARGET_RATE",
    "build_adjacency",
    "build_simple_graph",
    "expit",
    "generate",
    "graph_stats",
    "make_population",
    "make_portfolio",
    "neighbor_stats",
    "write_null_controls",
]
