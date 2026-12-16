"""关系图/挖掘管线的统一配置对象。

``EngineConfig`` 供 FB15k-237 / Pokec 等通用图使用；``BankConfig`` 供银行四表
（客户 / 关系 / 归属 / 持有）的四条通道挖掘使用。两者都放在最底层，避免循环导入。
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


# ---------------------------------------------------------------------------
# 银行四表模型
# ---------------------------------------------------------------------------
# 关系类型是业务单据的副产品，不是社会关系标签。方向语义：
#   guardian              src=监护人（开户时），dst=未成年人
#   joint_account         src/dst=联名账户共有人（多为夫妻）
#   co_borrower           src=主借人，dst=共同借款人
#   policyholder_insured  src=投保人，dst=被保人
#   shared_address        src/dst=同一登记地址的居住人（弱关系）
BANK_REL_TYPES = (
    "guardian", "joint_account", "co_borrower",
    "policyholder_insured", "shared_address",
)

# 持有表的角色与归属表的组织类型：取值写死，装载时默认严格校验
HOLDING_ROLES = ("holder", "policyholder", "insured")
ORG_TYPES = ("company", "industry")

BANK_REL_PHRASES = {
    "guardian": ("监护人", "被监护人"),
    "joint_account": ("联名账户共有人", "联名账户共有人"),
    "co_borrower": ("共同借款人", "共同借款人"),
    "policyholder_insured": ("投保人", "被保人"),
    "shared_address": ("同住人", "同住人"),
}

# 默认的产品展示名；可用 BankConfig.product_names 覆盖
PRODUCT_NAMES = {
    "INS_CI": "重疾险",
    "INS_MED": "医疗险",
    "INS_ANN": "年金险",
    "WM_SAFE": "稳健理财90天",
    "WM_FUND": "混合基金",
}

# 各关系类型在路径通道里的默认角色权重（可被 BankConfig.role_weights 覆盖）
BANK_ROLE_WEIGHTS = {
    "joint_account": 1.0,
    "guardian": 0.9,
    "policyholder_insured": 0.75,
    "co_borrower": 0.55,
    "shared_address": 0.2,
}


@dataclass
class BankConfig:
    """银行四表挖掘配置。

    ``as_of`` 是最晚可用日期（``YYYY-MM``）；None 表示用全量数据。
    路径通道的"跳"＝沿业务单据（监护人 / 联名账户 / 共同借款 / 保单 /
    同住地址）跨过的关系边数，不是社交距离。
    """

    customers: str
    relations: str
    affiliations: str
    holdings: str
    target_product: str = "INS_CI"
    out_dir: str = "."
    as_of: str | None = None
    max_hops: int = 2
    hop_decay: float = 0.5
    prior_strength: float = 20.0          # 群体通道的小样本收缩强度
    # 未知 rel_type 的处理：True=直接报错（默认）；False=进图并走兜底权重 0.3，
    # 同时在体检结果里列出未知类型清单与占比
    strict_rel_types: bool = True
    # 持有表 role / 归属表 org_type 的处理：True=直接报错（默认）；
    # False=跳过未知取值（role 空值仍按 holder），并在体检结果里列出清单与占比
    strict_holdings_roles: bool = True
    strict_org_types: bool = True
    role_weights: dict[str, float] = field(
        default_factory=lambda: dict(BANK_ROLE_WEIGHTS)
    )
    max_explain: int = 500                # 为前多少个候选生成解释
    top_paths: int = 3
    max_path_scan: int = 20000            # 单候选路径枚举预算
    lookalike_k: int = 50                 # 相似人群通道的邻居数 K
    horizon_months: int = 12              # 时间切分：评估窗口长度
    seed: int = 42
    product_names: dict[str, str] = field(default_factory=lambda: dict(PRODUCT_NAMES))

    def role_weight_of(self, rel_type):
        return self.role_weights.get(rel_type, 0.3)

    def product_name(self, product_id):
        return self.product_names.get(str(product_id), str(product_id))
