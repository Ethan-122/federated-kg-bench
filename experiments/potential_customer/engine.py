"""兼容入口：潜在客户挖掘引擎。

实现已收进包：

* 图与路径搜索 —— ``fkgb.graph.relgraph``
* 特征与打分   —— ``fkgb.features.scoring``
* 名单/解释/诊断 —— ``fkgb.mining.customer``

本文件保留原有名字（``engine.load_inputs`` / ``engine.EngineConfig`` 等），
既可以直接运行 ``python engine.py --customers ...``，也可以继续 ``import engine``。
"""

from __future__ import annotations

from fkgb.config import DEFAULT_PHRASES, EngineConfig
from fkgb.features.scoring import (
    Inputs,
    build_design_matrix,
    fit_and_score,
    load_inputs,
    rank_candidates,
)
from fkgb.features.scoring import build_feature_matrix as _build_feature_matrix
from fkgb.graph.relgraph import (
    RelGraph,
    compute_relation_features,
    enumerate_paths,
    holder_distances,
    pattern_ok,
    pick_diverse,
    render_sentence,
)
from fkgb.graph.relgraph import pattern_ok as _pattern_ok
from fkgb.mining.customer import (
    build_explanations,
    build_parser,
    cfg_from_args,
    diagnostics,
    main,
    parse_patterns,
    parse_weights,
    run,
)
from fkgb.mining.customer import graph_payload as _graph_payload

__all__ = [
    "DEFAULT_PHRASES",
    "EngineConfig",
    "Inputs",
    "RelGraph",
    "build_design_matrix",
    "build_explanations",
    "build_parser",
    "compute_relation_features",
    "diagnostics",
    "enumerate_paths",
    "fit_and_score",
    "holder_distances",
    "load_inputs",
    "main",
    "rank_candidates",
    "run",
]


if __name__ == "__main__":
    main()
