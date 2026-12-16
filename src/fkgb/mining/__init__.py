"""潜在客户挖掘管线：银行四表的路径通道 + 群体通道。"""

from .bank import (
    build_explanations,
    candidate_mask,
    channel_health,
    covered_candidates,
    diagnostics,
    evaluate,
    fit_channels,
    run,
    score_candidates,
)

__all__ = [
    "build_explanations",
    "candidate_mask",
    "channel_health",
    "covered_candidates",
    "diagnostics",
    "evaluate",
    "fit_channels",
    "run",
    "score_candidates",
]
