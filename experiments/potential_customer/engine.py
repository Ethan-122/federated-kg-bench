"""潜在客户挖掘引擎入口（银行四表版）。

实现见 ``fkgb.mining.bank``：

* 路径通道：角色感知的家庭路径（监护人 / 联名账户 / 共同借款 / 保单 / 同住）
* 群体通道：同公司 / 同行业 / 同画像持有率（小样本收缩 + leave-one-out）
* 自身特征：客户表与本人持有产品

直接运行会生成名单、解释与体检 JSON：

    python engine.py --customers ... --relations ... --affiliations ... --holdings ... \
        --target-product INS_CI --out-dir out
"""

from __future__ import annotations

from fkgb.config import BankConfig
from fkgb.mining.bank import (  # noqa: F401
    BankInputs,
    add_mine_arguments,
    apply_model,
    build_explanations,
    candidate_mask,
    cfg_from_args,
    channel_components,
    channel_health,
    compute_group_channel,
    compute_path_channel,
    covered_candidates,
    diagnostics,
    evaluate,
    fit_channels,
    fit_model,
    load_bank_inputs,
    main,
    parse_month,
    read_tables,
    role_of,
    run,
    score_candidates,
)

__all__ = [
    "BankConfig",
    "BankInputs",
    "add_mine_arguments",
    "apply_model",
    "build_explanations",
    "candidate_mask",
    "cfg_from_args",
    "channel_components",
    "channel_health",
    "compute_group_channel",
    "compute_path_channel",
    "covered_candidates",
    "diagnostics",
    "evaluate",
    "fit_channels",
    "fit_model",
    "load_bank_inputs",
    "main",
    "parse_month",
    "read_tables",
    "role_of",
    "run",
    "score_candidates",
]


if __name__ == "__main__":
    main()
