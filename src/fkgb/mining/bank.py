"""银行四表的四条通道潜在客户挖掘。

输入
----
1. 客户表 ``customers``：customer_id / birth_year / gender / city / occupation /
   income_band / aum_band / open_date，以及家庭阶段 ``has_minor_child`` /
   ``n_minor_children`` / ``youngest_child_age``（缺失时由关系表 + 出生年推导）。
2. 关系表 ``relations``：src / dst / rel_type / basis / ts。关系类型只允许
   ``guardian`` / ``joint_account`` / ``co_borrower`` / ``policyholder_insured`` /
   ``shared_address``；角色（母亲、配偶、成年子女……）由单据方向与双方年龄推出。
   装载时校验该列：默认严格模式，出现未登记的类型直接报错并列出未知值、行号与
   该列取值计数；``BankConfig.strict_rel_types=False``（CLI
   ``--allow-unknown-rel-types``）为宽松模式，未知类型按兜底权重 0.3 进图，
   并在体检结果 ``rel_type_check`` 里列出清单与占比。
3. 归属表 ``affiliations``：customer_id / org_type / org_id / start_date / end_date。
   ``org_type`` 只允许 ``company`` / ``industry``；默认严格模式，未知取值直接报错，
   宽松模式（``--allow-unknown-org-types``）跳过这些行并写进 ``org_type_check``。
4. 持有表 ``holdings``：customer_id / product_id / role / amount / start_date
   （可选 policy_id）。``role`` 只允许 ``holder`` / ``policyholder`` / ``insured``；
   默认严格模式，未知取值直接报错，宽松模式（``--allow-unknown-holding-roles``）
   保留原有的"非目标角色语义"并写进 ``holdings_role_check``。

四条通道
--------
* **自身特征**：年龄、收入/资产档、职业/城市、开户年限、家庭阶段、已有保单数。
* **家庭路径**：以候选人为起点，沿业务单据做角色感知的多跳搜索，终点是
  "已表现出目标行为的家庭成员"（持有目标产品，或曾为候选人投保过）。
  每条边按关系类型乘一个角色权重，逐跳再乘 ``hop_decay``。
* **同群采纳**：同公司、同行业**近 12 个月新单率**（流量），不是累计存量。
  两个 membership 分开打分、分开报告；小样本向全局新单率收缩并排除本人。
* **相似人群**：在成年客户池里按年龄、收入档、资产档、职业、城市、家庭阶段、
  行业、任职年限找 K 近邻，输出近邻已购率、邻居数、平均相似度；零对照是
  "保度随机邻居"（邻居数仍为 K，随机选人）。

四条通道展开成五个打分特征，一起进入一个五特征逻辑回归：``score = sigmoid(b + w_self*self
+ w_path*path + w_peer_company*pc + w_peer_industry*pi + w_lookalike*lk)``；
每条通道的贡献可以拆开，解释能区分"路径证据""同群证据""相似人群证据"。

三条口径约束：

* **候选池**：成年、且**没有**以任何身份（投保人 ``policyholder`` 或被保人
  ``insured``）持有目标产品的人。被保人同样算"已覆盖"，从主名单剔除后单独输出
  "已覆盖 · 可加保"清单。
* **权重非负**：路径、同群、相似人群的拟合权重不允许为负，训练期为负就置零，
  该通道本轮不参与打分（自身特征通道不受此约束）。
* **通道体检**：回测时对每条通道单独算单变量 AUC 与 95% 置信区间，并附零对照
  （关系打乱 / 归属打乱 / kNN 随机邻居）。
* **组内评测**：同群通道在同一组织内部是常数（候选池里没人持有目标产品，leave-one-out
  每次减 0），因此它的组内 AUROC 恒为 0.5；``group_auc_table`` 把这一点显式测出来，
  避免把"组间差异"误读成"组内能排序"。同时输出提前量（命中者购买月份分布）与
  按自身分数分层的 kNN 增量。

家庭任务
--------
``family_task`` 把"父母给孩子买"作为独立任务：候选 = 有未成年子女的家庭
（决策人取收入最高的家长）；标签 = 未来 12 个月该家庭新增一份以未成年子女为
被保人的目标产品保单，用 ``policy_id`` 连投保人 - 被保人得到。

关于"跳"
--------
这里的 1 跳 = 跨过 1 张业务单据（监护人 / 联名账户 / 共同借款 / 保单 / 同住地址），
不是社交距离。2 跳 = 例如"配偶的母亲"（联名账户 + 监护人两张单据）。
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..config import (BANK_REL_PHRASES, BANK_REL_TYPES, BANK_ROLE_WEIGHTS,
                      HOLDING_ROLES, ORG_TYPES, BankConfig)
from ..eval.lift import lift_metrics
from ..eval.nullcontrol import shuffle_membership_table, shuffle_relation_table

_DEFAULT_BIRTH_YEAR = 1985

# 路径 / 群体通道训练期为负时置零，界面上必须显式说明，不能静默
CHANNEL_ZERO_NOTE = "该通道本轮不参与（训练期信号为负，已置零）"
NO_SIGNAL_NOTE = "这个产品在这条通道上没有可用信号，相关证据仅供参考"

# 回测通道体检：每条通道的展示名与取分方式
CHANNEL_LABELS = (
    ("self", "自身特征"),
    ("path", "家庭路径"),
    ("peer_company", "同群采纳-公司"),
    ("peer_industry", "同群采纳-行业"),
    ("lookalike", "相似人群(kNN)"),
)
# 同群采纳的近因窗口：用"近 12 个月新单率"而不是累计存量
PEER_WINDOW_MONTHS = 12

# 工作台的人群切面：候选池内的子集，名单 / 汇总 / 导出都按同一套定义过滤
COHORT_OPTIONS = (
    ("all", "全部候选", "成年、且没有以任何身份持有目标产品"),
    ("no_kinship", "无任何亲属关系",
     "没有任何 guardian / joint_account / co_borrower / policyholder_insured 边；"
     "shared_address（同住地址）不算亲属关系"),
    ("no_kinship_org", "无亲属 · 有公司或行业",
     "无亲属关系，但有公司或行业归属：验证“互不认识但同公司/同行业”"),
    ("minor_child", "有未成年子女",
     "客户表家庭阶段快照 has_minor_child=1（缺失时由监护人/保单关系推导）"),
    ("company", "同公司", "有在岗公司归属（org_type=company）"),
    ("industry", "同行业", "有行业归属（org_type=industry，岗位行业档案）"),
)
COHORT_KEYS = tuple(k for k, _, _ in COHORT_OPTIONS)
KINSHIP_REL_TYPES = ("guardian", "joint_account", "co_borrower", "policyholder_insured")


# ---------------------------------------------------------------------------
# 日期与数学工具
# ---------------------------------------------------------------------------
def parse_month(value):
    """把 ``YYYY-MM`` / ``YYYY-MM-DD`` / 数值月序号转成绝对月（year*12+month-1）。"""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        if isinstance(value, float) and math.isnan(value):
            return None
        return int(value)
    text = str(value).strip()
    if not text or text.lower() in ("nan", "none", "null"):
        return None
    # 快速路径：数据里的日期都是 YYYY-MM / YYYY-MM-DD，直接切字符串，
    # 避免 30k 规模下几十万次 pandas 日期推断（占加载时间 80% 以上）。
    if len(text) >= 7 and text[4] in "-/":
        try:
            y, m = int(text[:4]), int(text[5:7])
            if 1 <= m <= 12:
                return y * 12 + m - 1
        except ValueError:
            pass
    num = pd.to_numeric(text, errors="coerce")
    if not pd.isna(num):
        return int(num)
    ts = pd.to_datetime(text, errors="coerce")
    if pd.isna(ts):
        return None
    return int(ts.year) * 12 + int(ts.month) - 1


def month_label_abs(month):
    y, m = divmod(int(month), 12)
    return f"{y:04d}-{m + 1:02d}"


def _expit(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _logit(p):
    p = float(np.clip(p, 1e-6, 1 - 1e-6))
    return math.log(p / (1.0 - p))


def _s(v):
    if v is None:
        return ""
    if isinstance(v, float) and math.isnan(v):
        return ""
    return str(v).strip()


def _num(row, key, default=0.0):
    v = pd.to_numeric(row.get(key), errors="coerce")
    return float(v) if not pd.isna(v) else float(default)


def _opt_int(value):
    """可缺省的家庭阶段整数字段；缺失返回 None，交给关系表推导。"""
    v = pd.to_numeric(value, errors="coerce")
    if pd.isna(v):
        return None
    return int(v)


# ---------------------------------------------------------------------------
# 数据容器
# ---------------------------------------------------------------------------
class BankInputs:
    """四表装载后的只读视图；所有特征的时点由 ``as_of_abs`` 决定。"""

    def __init__(self, ids, people, cust, rel, aff, hold, cfg: BankConfig):
        self.cfg = cfg
        self.ids = list(ids)
        self.index = {cid: i for i, cid in enumerate(self.ids)}
        self.n = len(self.ids)
        self.people = people
        self.cust = cust
        self.rel = rel
        self.aff = aff
        self.hold = hold
        self.target_product = str(cfg.target_product)
        self.join_issues = {"relations": 0, "affiliations": 0, "holdings": 0}
        # 关系类型 / 持有角色 / 组织类型校验结果，由 load_bank_inputs 填入
        self.rel_type_audit = {}
        self.holdings_role_audit = {}
        self.org_type_audit = {}

        months = []
        for p in people:
            if p.get("open_month") is not None:
                months.append(p["open_month"])
        for col, df in (("ts", rel), ("start_date", aff), ("start_date", hold)):
            if col in df.columns:
                months.extend([m for m in df[col].map(parse_month).tolist() if m is not None])
        self.as_of_abs = (parse_month(cfg.as_of) if cfg.as_of
                          else (max(months) if months else 2024 * 12))
        self.as_of_label = month_label_abs(self.as_of_abs)
        self.ref_year = self.as_of_abs // 12

        self.eligible = np.zeros(self.n, dtype=bool)
        self.holders = np.zeros(self.n, dtype=bool)
        self.holder_month = np.full(self.n, -1, dtype=np.int64)
        # 以被保人身份持有目标产品：也算"已覆盖"，不进候选池，单独出可加保清单
        self.covered_insured = np.zeros(self.n, dtype=bool)
        self.covered_month = np.full(self.n, -1, dtype=np.int64)
        self.self_X = None
        self.self_names = []
        self.adj = [[] for _ in range(self.n)]
        self.rel_rows = []
        self.insurers = {}
        self.aff_active = [[] for _ in range(self.n)]
        self.memberships = [[] for _ in range(self.n)]
        self.company_industry = {}
        self.profile_label = [""] * self.n
        self.n_wealth = np.zeros(self.n, dtype=np.int64)
        self.wealth_amount = np.zeros(self.n, dtype=np.float64)
        self.n_other_insurance = np.zeros(self.n, dtype=np.int64)
        # 家庭阶段（客户表快照；缺失时由关系表 + 出生年推导）
        self.has_minor_child = np.zeros(self.n, dtype=np.int64)
        self.n_minor_children = np.zeros(self.n, dtype=np.int64)
        self.youngest_child_age = np.full(self.n, -1, dtype=np.int64)
        self.family_stage_source = "customer_table"
        # 近 12 个月新单（流量）与相似人群特征
        self.recent_holders = np.zeros(self.n, dtype=bool)
        self.lookalike_num = None
        self.lookalike_names = []
        self.lookalike_city = np.full(self.n, -1, dtype=np.int64)
        self.lookalike_occ = np.full(self.n, -1, dtype=np.int64)
        self.lookalike_industry = np.full(self.n, -1, dtype=np.int64)

    # -- 供解释/诊断使用 ---------------------------------------------------
    def gender(self, i):
        return self.people[i].get("gender", "")

    def age(self, i):
        return self.people[i].get("age", 0)

    def display(self, i):
        p = self.people[i]
        return f"{self.ids[i]}（{p.get('age', '?')} 岁，{p.get('city', '')}）"

    def target_name(self):
        return self.cfg.product_name(self.target_product)

    def endpoint_evidence(self, start, v):
        """终点 v 对起点 start 的行为证据强度。

        "曾为候选人投保过"是角色传递行为（持久标记，权重 1.0）；
        "本人持有目标产品"是同类需求的旁证（权重 0.5）。
        """
        ev = 0.0
        if v in self.insurers.get(start, {}):
            ev += 1.0
        if self.holders[v]:
            ev += 0.5
        return ev


# ---------------------------------------------------------------------------
# 装载
# ---------------------------------------------------------------------------
def read_tables(cfg: BankConfig):
    frames = {
        "customers": pd.read_csv(cfg.customers, dtype={"customer_id": str}),
        "relations": pd.read_csv(cfg.relations, dtype={"src": str, "dst": str, "rel_type": str}),
        "affiliations": pd.read_csv(cfg.affiliations, dtype={"customer_id": str, "org_id": str}),
        "holdings": pd.read_csv(cfg.holdings, dtype={"customer_id": str, "product_id": str,
                                                     "role": str}),
    }
    return frames


def _month_column(df, col):
    if col not in df.columns:
        return pd.Series([None] * len(df), index=df.index, dtype=object)
    return df[col].map(parse_month)


def _one_hot(values, prefix, categories):
    cats = sorted(set(categories))
    cols = np.zeros((len(values), len(cats)), dtype=np.float32)
    idx = {c: j for j, c in enumerate(cats)}
    for i, v in enumerate(values):
        j = idx.get(v)
        if j is not None:
            cols[i, j] = 1.0
    return cols, [f"{prefix}={c}" for c in cats]


def allowed_rel_types(cfg: BankConfig):
    """允许出现在关系表里的类型：内置五种 + 配置里显式给了权重的自定义类型。"""
    return set(BANK_REL_TYPES) | set(cfg.role_weights or {})


def _unknown_rel_type_message(audit):
    detail = "；".join(
        f"{v['rel_type']} × {v['rows']} 行（占比 {v['share']:.2%}，CSV 行号 "
        f"{', '.join(map(str, v['sample_lines'])) or '—'}）"
        for v in audit["unknown"])
    counts = "；".join(f"{k}={v}" for k, v in audit["counts"].items())
    return (
        "关系表 rel_type 出现未登记的类型，已停止装载（严格模式）：\n"
        f"  未登记：{detail}\n"
        f"  该列取值计数：{counts}\n"
        f"  允许的类型：{' / '.join(BANK_REL_TYPES)}"
        f"（或在 role_weights 里显式给出自定义类型的权重）\n"
        "处理方式二选一：\n"
        "  1) 改数据：把上面的值改成允许的类型（全小写、下划线分隔、无空格，"
        "直接改这几行的 rel_type 列即可）；\n"
        "  2) 确实要保留这些类型：在 role_weights / --role-weights 里给它们设权重，"
        "或加 --allow-unknown-rel-types（BankConfig(strict_rel_types=False)）走宽松模式——"
        "未知类型按兜底权重 0.3 进路径通道，并在体检结果的 rel_type_check 里列出清单与占比。"
    )


def audit_rel_types(rel, cfg: BankConfig):
    """校验关系表 ``rel_type`` 列，返回取值计数与未登记类型的明细。

    严格模式（``cfg.strict_rel_types=True``，默认）遇到未登记类型直接 ``ValueError``，
    错误信息带上未知值、行号与该列取值计数，便于直接改数据；宽松模式只返回审计结果，
    由 ``diagnostics`` 写进体检结果。
    """
    total = 0
    counts = {}
    samples = {}
    audit = {"column_present": "rel_type" in rel.columns, "strict": bool(cfg.strict_rel_types),
             "n_rows": 0, "n_unknown_rows": 0, "share": 0.0, "unknown": [], "counts": {},
             "allowed": sorted(allowed_rel_types(cfg))}
    if not audit["column_present"]:
        return audit
    allowed = allowed_rel_types(cfg)
    for pos, raw in zip(rel.index, rel["rel_type"].tolist()):
        rt = _s(raw)
        if not rt:
            # 空类型行本来就不进图，不算"未知类型"
            continue
        total += 1
        counts[rt] = counts.get(rt, 0) + 1
        if rt not in allowed:
            lines = samples.setdefault(rt, [])
            if len(lines) < 3:
                lines.append(int(pos) + 2)
    unknown = {rt: n for rt, n in counts.items() if rt not in allowed}
    audit.update({
        "n_rows": total,
        "n_unknown_rows": int(sum(unknown.values())),
        "share": round(sum(unknown.values()) / total, 4) if total else 0.0,
        "unknown": [{"rel_type": rt, "rows": n, "share": round(n / total, 4),
                     "weight": cfg.role_weight_of(rt), "sample_lines": samples.get(rt, [])}
                    for rt, n in sorted(unknown.items(), key=lambda kv: (-kv[1], kv[0]))],
        "counts": dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))),
    })
    if unknown:
        audit["note"] = ("未知类型已按兜底权重进图：这些边只走路径通道（不计入亲属关系，"
                         "界面上的“无亲属关系”切面把它们当非亲属）；"
                         "占比按 rel_type 整列统计，as_of 之后或客户号对不上的行不会进图")
        if cfg.strict_rel_types:
            raise ValueError(_unknown_rel_type_message(audit))
    return audit


def _require_columns(df, columns, label):
    """必需列缺失时直接报错，不要跑出"零关系 / 零归属"的名单。

    空表（0 行）不要求列：测试与"某张表暂时没有记录"的场景会传空 DataFrame。
    """
    if len(df) == 0:
        return
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{label}缺少必需列：{', '.join(missing)}；"
                         f"现有列：{', '.join(map(str, df.columns))}")


def _enum_audit(df, column, allowed, strict, *, label, loose_flag, loose_note,
                normalize=None):
    """校验枚举列，返回取值计数与未登记取值的明细。

    严格模式（默认）遇到未登记取值直接 ``ValueError``，错误信息带未知值、CSV 行号与
    该列取值计数；宽松模式只返回审计结果，由 ``diagnostics`` 写进体检结果。
    空值按 ``<空>`` 统计：与 ``rel_type`` 不同，``role`` / ``org_type`` 的空值会影响
    候选池或证据，不能静默跳过。
    """
    allowed = tuple(allowed)
    audit = {"column_present": column in df.columns, "strict": bool(strict),
             "n_rows": 0, "n_unknown_rows": 0, "share": 0.0, "unknown": [],
             "counts": {}, "allowed": list(allowed)}
    if not audit["column_present"]:
        return audit
    counts = {}
    samples = {}
    for pos, raw in zip(df.index, df[column].tolist()):
        value = _s(raw)
        if normalize is not None:
            value = normalize(value)
        key = value if value else "<空>"
        counts[key] = counts.get(key, 0) + 1
        if key not in allowed:
            lines = samples.setdefault(key, [])
            if len(lines) < 3:
                lines.append(int(pos) + 2)
    total = sum(counts.values())
    unknown = {k: n for k, n in counts.items() if k not in allowed}
    audit.update({
        "n_rows": total,
        "n_unknown_rows": int(sum(unknown.values())),
        "share": round(sum(unknown.values()) / total, 4) if total else 0.0,
        "unknown": [{"value": k, "rows": n, "share": round(n / total, 4),
                     "sample_lines": samples.get(k, [])}
                    for k, n in sorted(unknown.items(), key=lambda kv: (-kv[1], kv[0]))],
        "counts": dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))),
    })
    if unknown:
        audit["note"] = loose_note
        if strict:
            detail = "；".join(
                f"{v['value']} × {v['rows']} 行（占比 {v['share']:.2%}，CSV 行号 "
                f"{', '.join(map(str, v['sample_lines'])) or '—'}）"
                for v in audit["unknown"])
            counts_text = "；".join(f"{k}={v}" for k, v in audit["counts"].items())
            raise ValueError(
                f"{label} {column} 出现未登记取值，已停止装载（严格模式）：\n"
                f"  未登记：{detail}\n"
                f"  该列取值计数：{counts_text}\n"
                f"  允许的取值：{' / '.join(allowed)}\n"
                "处理方式二选一：\n"
                "  1) 改数据：把上面的值改成允许的取值（注意大小写与拼写）；\n"
                f"  2) 确实要保留：加 {loose_flag}（BankConfig(...=False)）走宽松模式——"
                f"{loose_note}。"
            )
    return audit


def audit_holding_roles(hold, cfg: BankConfig):
    """校验持有表 ``role`` 列：默认严格，未知取值直接报错。"""
    return _enum_audit(
        hold, "role", HOLDING_ROLES, cfg.strict_holdings_roles,
        label="持有表", loose_flag="--allow-unknown-holding-roles",
        loose_note=("未知角色行仍计入持有覆盖率，但不算目标产品的投保人/被保人，"
                    "也不计入自有理财与其它保险特征；空 role 在装载时按 holder 处理"),
    )


def audit_org_types(aff, cfg: BankConfig):
    """校验归属表 ``org_type`` 列：默认严格，未知取值直接报错。"""
    return _enum_audit(
        aff, "org_type", ORG_TYPES, cfg.strict_org_types,
        label="归属表", loose_flag="--allow-unknown-org-types",
        loose_note=("未知/空 org_type 行不进入公司/行业成员关系，也不计入人群切面；"
                    "这些行原本就被静默跳过"),
        normalize=str.lower,
    )


def load_bank_inputs(cfg: BankConfig, frames=None) -> BankInputs:
    """读取（或接受内存中的）四表，按 as_of 截断后构造特征与索引。

    关系表的 ``rel_type`` 按 ``cfg.strict_rel_types`` 校验：严格模式（默认）
    遇到未登记的类型直接报错，宽松模式放行并写进体检结果 ``rel_type_check``。
    """
    if frames is None:
        frames = read_tables(cfg)
    cust = frames["customers"].copy()
    id_col = "customer_id" if "customer_id" in cust.columns else cust.columns[0]
    cust[id_col] = cust[id_col].map(_s)
    cust = cust[cust[id_col] != ""].reset_index(drop=True)
    ids = cust[id_col].tolist()
    if len(set(ids)) != len(ids):
        raise ValueError("客户表 customer_id 有重复")

    rel = frames["relations"].copy()
    _require_columns(rel, ("src", "dst", "rel_type"), "关系表")
    rel_type_audit = audit_rel_types(rel, cfg)
    rel["_ts"] = _month_column(rel, "ts")
    aff = frames["affiliations"].copy()
    _require_columns(aff, ("customer_id", "org_type", "org_id"), "归属表")
    org_type_audit = audit_org_types(aff, cfg)
    aff["_start"] = _month_column(aff, "start_date")
    aff["_end"] = _month_column(aff, "end_date")
    hold = frames["holdings"].copy()
    _require_columns(hold, ("customer_id", "product_id", "role"), "持有表")
    holdings_role_audit = audit_holding_roles(hold, cfg)
    hold["_start"] = _month_column(hold, "start_date")

    as_of_abs = None
    if cfg.as_of:
        as_of_abs = parse_month(cfg.as_of)
        if as_of_abs is None:
            raise ValueError(f"as_of 无法解析：{cfg.as_of}")

    people = []
    for _, row in cust.iterrows():
        birth = pd.to_numeric(row.get("birth_year"), errors="coerce")
        birth = int(birth) if not pd.isna(birth) else _DEFAULT_BIRTH_YEAR
        open_m = parse_month(row.get("open_date"))
        people.append({
            "customer_id": _s(row[id_col]),
            "birth_year": birth,
            "gender": _s(row.get("gender")),
            "city": _s(row.get("city")),
            "occupation": _s(row.get("occupation")),
            "income_band": _num(row, "income_band"),
            "aum_band": _num(row, "aum_band"),
            "open_month": open_m,
            "age": 0,
            "has_minor_child": _opt_int(row.get("has_minor_child")),
            "n_minor_children": _opt_int(row.get("n_minor_children")),
            "youngest_child_age": _opt_int(row.get("youngest_child_age")),
        })
    for p in people:
        year = (as_of_abs // 12) if as_of_abs is not None else 2024
        p["age"] = max(0, int(year - p["birth_year"]))
    inputs = BankInputs(ids, people, cust, rel, aff, hold, cfg)
    inputs.rel_type_audit = rel_type_audit
    inputs.holdings_role_audit = holdings_role_audit
    inputs.org_type_audit = org_type_audit
    if as_of_abs is None:
        as_of_abs = inputs.as_of_abs
        for p in people:
            p["age"] = max(0, int(as_of_abs // 12 - p["birth_year"]))
    idx = inputs.index
    inputs.eligible = np.asarray([p["age"] >= 18 for p in people], dtype=bool)

    # ---- 关系表：过滤 + 建图 + 行号 ----
    if cfg.as_of:
        keep = rel["_ts"].map(lambda m: m is not None and m <= as_of_abs)
        rel = rel[keep]
    rel_rows = []
    for pos, row in rel.iterrows():
        s, d = _s(row.get("src")), _s(row.get("dst"))
        rt = _s(row.get("rel_type"))
        if not s or not d or s == d or not rt:
            continue
        if s not in idx or d not in idx:
            inputs.join_issues["relations"] += 1
            continue
        u, v = idx[s], idx[d]
        month = row.get("_ts")
        rec = {"u": u, "v": v, "rel_type": rt, "basis": _s(row.get("basis")),
               "month": int(month) if month is not None else None,
               "line": int(pos) + 2}
        rel_rows.append(rec)
        inputs.adj[u].append((v, rt, rec["basis"], rec["month"], True, rec["line"]))
        inputs.adj[v].append((u, rt, rec["basis"], rec["month"], False, rec["line"]))
    inputs.rel_rows = rel_rows

    # ---- 持有表：过滤 + 目标持有 + 保单对 ----
    if cfg.as_of:
        hold = hold[hold["_start"].map(lambda m: m is not None and m <= as_of_abs)]
    hold = hold.reset_index(drop=True)
    policy_roles = {}
    target = str(cfg.target_product)
    for _, row in hold.iterrows():
        cid = _s(row.get("customer_id"))
        prod = _s(row.get("product_id") if "product_id" in row else row.get("product"))
        role = _s(row.get("role")) or "holder"
        if cid not in idx or not prod:
            inputs.join_issues["holdings"] += 1
            continue
        i = idx[cid]
        month = row.get("_start")
        month = int(month) if month is not None else None
        pid = _s(row.get("policy_id"))
        if pid:
            policy_roles.setdefault(pid, []).append(
                {"i": i, "product": prod, "role": role, "month": month})
        if prod == target and role == "policyholder":
            inputs.holders[i] = True
            if month is not None:
                inputs.holder_month[i] = (month if inputs.holder_month[i] < 0
                                          else min(inputs.holder_month[i], month))
        if prod == target and role == "insured":
            # 父母给孩子买的那张保单：本人是被保人，已经覆盖，不算候选
            inputs.covered_insured[i] = True
            if month is not None:
                inputs.covered_month[i] = (month if inputs.covered_month[i] < 0
                                           else min(inputs.covered_month[i], month))
        if role == "holder":
            if prod != target:
                inputs.n_wealth[i] += 1
                amount = pd.to_numeric(row.get("amount"), errors="coerce")
                inputs.wealth_amount[i] += float(amount) if not pd.isna(amount) else 0.0
        elif role == "policyholder" and prod != target:
            inputs.n_other_insurance[i] += 1

    for pid, roles in policy_roles.items():
        holders = [r for r in roles if r["role"] == "policyholder"]
        insured = [r for r in roles if r["role"] == "insured"]
        if not holders or not insured:
            continue
        h, s = holders[0], insured[0]
        if h["i"] == s["i"]:
            continue
        cur = inputs.insurers.setdefault(s["i"], {})
        prev = cur.get(h["i"])
        info = {"product": h["product"], "month": h["month"], "policy_id": pid}
        if prev is None or (info["month"] or -1) > (prev["month"] or -1):
            cur[h["i"]] = info

    # 近 12 个月新单（流量）：同群采纳通道用 flow 而不是累计存量
    recent_lo = as_of_abs - PEER_WINDOW_MONTHS
    inputs.recent_holders = np.asarray(
        [inputs.holders[i] and 0 <= inputs.holder_month[i] <= as_of_abs
         and inputs.holder_month[i] > recent_lo for i in range(inputs.n)],
        dtype=bool)

    # ---- 归属表：时点在岗 + 分组 ----
    if cfg.as_of:
        def _active(start, end):
            if start is None or pd.isna(start) or start > as_of_abs:
                return False
            return end is None or pd.isna(end) or end >= as_of_abs

        keep = [_active(s, e) for s, e in zip(aff["_start"], aff["_end"])]
        aff = aff[np.asarray(keep, dtype=bool)]
    aff = aff.reset_index(drop=True)
    aff_rows = []
    for _, row in aff.iterrows():
        cid = _s(row.get("customer_id"))
        org_type = _s(row.get("org_type")).lower()
        org_id = _s(row.get("org_id"))
        if cid not in idx or not org_id:
            inputs.join_issues["affiliations"] += 1
            continue
        if org_type not in ("company", "industry"):
            continue
        i = idx[cid]
        inputs.aff_active[i].append((org_type, org_id))
        aff_rows.append({"i": i, "org_type": org_type, "org_id": org_id})
        if org_type == "company" and not inputs.company_industry.get(org_id):
            inputs.company_industry[org_id] = ""
    for i in range(inputs.n):
        inds = {org for t, org in inputs.aff_active[i] if t == "industry"}
        comps = {org for t, org in inputs.aff_active[i] if t == "company"}
        for c in comps:
            if not inputs.company_industry.get(c) and inds:
                inputs.company_industry[c] = sorted(inds)[0]

    # ---- 家庭阶段：优先客户表快照；缺失时用监护人/保单关系 + 出生年推导 ----
    if all(p.get("has_minor_child") is not None for p in people):
        inputs.family_stage_source = "customer_table"
        for i, p in enumerate(people):
            inputs.has_minor_child[i] = max(0, int(p["has_minor_child"] or 0))
            inputs.n_minor_children[i] = max(0, int(p["n_minor_children"] or 0))
            yca = p.get("youngest_child_age")
            if yca is None:
                yca = -1 if not inputs.has_minor_child[i] else 0
            inputs.youngest_child_age[i] = int(yca)
    else:
        inputs.family_stage_source = "relations"
        child_parents = {}
        for rec in inputs.rel_rows:
            if rec["rel_type"] not in ("guardian", "policyholder_insured"):
                continue
            u, v = rec["u"], rec["v"]
            if inputs.eligible[u] and not inputs.eligible[v]:
                parent, child = u, v
            elif inputs.eligible[v] and not inputs.eligible[u]:
                parent, child = v, u
            else:
                continue
            if inputs.age(child) < 18:
                child_parents.setdefault(parent, set()).add(child)
        for parent, kids in child_parents.items():
            inputs.has_minor_child[parent] = 1
            inputs.n_minor_children[parent] = len(kids)
            inputs.youngest_child_age[parent] = min(inputs.age(k) for k in kids)

    # ---- 自身特征矩阵 ----
    income = np.asarray([p["income_band"] for p in people], dtype=np.float64)
    aum = np.asarray([p["aum_band"] for p in people], dtype=np.float64)
    age = np.asarray([p["age"] for p in people], dtype=np.float64)
    tenure = np.asarray([
        max(0.0, (inputs.as_of_abs - p["open_month"]) / 12.0) if p["open_month"] else 0.0
        for p in people
    ], dtype=np.float64)
    tenure = np.minimum(tenure, 40.0)
    male = np.asarray([1.0 if p["gender"].upper().startswith("M") else 0.0 for p in people])
    city_oh, city_names = _one_hot([p["city"] for p in people], "city",
                                   [p["city"] for p in people])
    occ_oh, occ_names = _one_hot([p["occupation"] for p in people], "occupation",
                                 [p["occupation"] for p in people])
    wealth_log = np.log1p(np.maximum(inputs.wealth_amount, 0.0))
    has_minor = inputs.has_minor_child.astype(np.float64)
    youngest = np.where(inputs.youngest_child_age >= 0,
                        inputs.youngest_child_age, 18).astype(np.float64)
    n_minor = inputs.n_minor_children.astype(np.float64)
    X = np.column_stack([
        age, np.clip(income, 0, 12), np.clip(aum, 0, 12), tenure, male,
        np.log1p(inputs.n_wealth), wealth_log, np.log1p(inputs.n_other_insurance),
        has_minor, youngest, n_minor,
        city_oh, occ_oh,
    ]).astype(np.float32)
    inputs.self_X = X
    inputs.self_names = (["age", "income_band", "aum_band", "tenure_years", "gender_male",
                          "n_wealth", "wealth_amount_log", "n_other_insurance",
                          "has_minor_child", "youngest_child_age", "n_minor_children"]
                         + city_names + occ_names)

    # ---- 画像分组与组织分组 ----
    for i, p in enumerate(people):
        tier = "低" if p["income_band"] <= 3 else ("中" if p["income_band"] <= 5 else "高")
        inputs.profile_label[i] = f"收入{tier}档 / {p['city'] or '未知城市'} / {p['occupation'] or '未知职业'}"
    inputs.group_members = {}
    for i in range(inputs.n):
        if not inputs.eligible[i]:
            continue
        comps = {org for t, org in inputs.aff_active[i] if t == "company"}
        inds = {org for t, org in inputs.aff_active[i] if t == "industry"}
        memberships = []
        for c in sorted(comps):
            key = ("company", c)
            inputs.group_members.setdefault(key, []).append(i)
            memberships.append(key)
        for ind in sorted(inds):
            key = ("industry", ind)
            inputs.group_members.setdefault(key, []).append(i)
            memberships.append(key)
        key = ("profile", inputs.profile_label[i])
        inputs.group_members.setdefault(key, []).append(i)
        memberships.append(key)
        inputs.memberships[i] = memberships

    # ---- 相似人群（kNN）特征：年龄、收入档、资产档、职业、城市、家庭阶段、行业、任职年限 ----
    cities = sorted({p["city"] for p in people if p["city"]})
    occs = sorted({p["occupation"] for p in people if p["occupation"]})
    city_code = {v: k for k, v in enumerate(cities)}
    occ_code = {v: k for k, v in enumerate(occs)}
    industries = sorted({org for i in range(inputs.n)
                         for t, org in inputs.aff_active[i] if t == "industry"})
    ind_code = {v: k for k, v in enumerate(industries)}
    inputs.lookalike_num = np.column_stack([
        age, np.clip(income, 0, 12), np.clip(aum, 0, 12), tenure,
        has_minor, youngest, n_minor,
    ]).astype(np.float32)
    inputs.lookalike_names = ["age", "income_band", "aum_band", "tenure_years",
                              "has_minor_child", "youngest_child_age",
                              "n_minor_children", "city", "occupation", "industry"]
    for i, p in enumerate(people):
        inputs.lookalike_city[i] = city_code.get(p["city"], -1)
        inputs.lookalike_occ[i] = occ_code.get(p["occupation"], -1)
        inds = sorted({org for t, org in inputs.aff_active[i] if t == "industry"})
        inputs.lookalike_industry[i] = ind_code.get(inds[0], -1) if inds else -1
    return inputs


# ---------------------------------------------------------------------------
# 路径通道
# ---------------------------------------------------------------------------
def compute_path_channel(inputs: BankInputs, cfg: BankConfig):
    """返回 (path_signal, act_signal, holder_signal, best_paths)。

    * ``act_signal``：家庭成员曾为候选人投保过（角色传递行为，持久标记）。
    * ``holder_signal``：家庭成员本人持有目标产品（同类需求旁证）。
    两者分开存，组合模型可以给它们不同的权重；path_signal 是二者按默认比例之和。
    """
    signal = np.zeros(inputs.n, dtype=np.float64)
    act_signal = np.zeros(inputs.n, dtype=np.float64)
    holder_signal = np.zeros(inputs.n, dtype=np.float64)
    best_paths = [[] for _ in range(inputs.n)]
    max_hops = max(0, int(cfg.max_hops))
    if max_hops == 0:
        return signal, act_signal, holder_signal, best_paths
    limit = max(int(cfg.top_paths), 3)
    for s in range(inputs.n):
        if not inputs.eligible[s]:
            continue
        best = {}
        budget = [int(cfg.max_path_scan)]
        stack = [(s, 1.0, (s,), (s,), ())]
        while stack and budget[0] > 0:
            u, w, visited, nodes, steps = stack.pop()
            if len(steps) >= max_hops:
                continue
            for (v, rt, basis, month, forward, line) in inputs.adj[u]:
                budget[0] -= 1
                if budget[0] <= 0:
                    break
                if v in visited:
                    continue
                ww = w * cfg.role_weight_of(rt) * cfg.hop_decay
                nsteps = steps + ((line, rt, basis, month, forward),)
                is_act = v in inputs.insurers.get(s, {})
                is_holder = bool(inputs.holders[v])
                ev = (1.0 if is_act else 0.0) + (0.5 if is_holder else 0.0)
                if ev > 0:
                    score = ww * ev
                    prev = best.get(v)
                    if prev is None or score > prev["score"]:
                        best[v] = {"endpoint": v, "score": score, "weight": ww,
                                   "evidence": ev, "act": is_act, "hold": is_holder,
                                   "nodes": nodes + (v,), "steps": nsteps}
                if len(steps) + 1 < max_hops:
                    stack.append((v, ww, visited + (v,), nodes + (v,), nsteps))
        act_signal[s] = sum(b["weight"] for b in best.values() if b["act"])
        holder_signal[s] = sum(b["weight"] for b in best.values() if b["hold"])
        signal[s] = act_signal[s] + 0.5 * holder_signal[s]
        best_paths[s] = sorted(best.values(), key=lambda b: -b["score"])[:limit]
    return signal, act_signal, holder_signal, best_paths


# ---------------------------------------------------------------------------
# 群体通道（旧口径：累计存量；仅保留给旧诊断脚本，不参与打分）
# ---------------------------------------------------------------------------
def compute_group_channel(inputs: BankInputs, cfg: BankConfig, kinds=None):
    """小样本收缩 + leave-one-out 的同公司/同行业/同画像**累计持有率**。

    这是旧口径，仅用于和 ``report.md`` 的历史数字对照；新打分链路用
    :func:`compute_peer_channel`（近 12 个月新单率）与
    :func:`compute_lookalike_channel`（kNN）。
    """
    kinds = set(kinds or ("company", "industry", "profile"))
    base = float(inputs.holders[inputs.eligible].mean()) if inputs.eligible.any() else 0.0
    base_logit = _logit(base) if 0 < base < 1 else 0.0
    k = float(cfg.prior_strength)
    stats = {}
    for key, members in inputs.group_members.items():
        arr = np.asarray(members, dtype=np.int64)
        stats[key] = (int(arr.size), int(inputs.holders[arr].sum()))

    group_llr = np.zeros(inputs.n, dtype=np.float64)
    best_group = [None] * inputs.n
    for i in range(inputs.n):
        if not inputs.eligible[i]:
            continue
        vals = []
        for key in inputs.memberships[i]:
            if key[0] not in kinds:
                continue
            n, h = stats[key]
            n_loo = max(n - 1, 0)
            h_loo = h - (1 if inputs.holders[i] else 0)
            rate = (h_loo + k * base) / (n_loo + k) if n_loo + k > 0 else base
            llr = (_logit(rate) - base_logit) if 0 < rate < 1 else 0.0
            reliability = n_loo / (n_loo + k) if n_loo + k > 0 else 0.0
            vals.append({"kind": key[0], "key": key[1], "n": n, "h": h,
                         "rate": rate, "rate_raw": (h / n if n else 0.0),
                         "llr": llr, "reliability": reliability})
        if vals:
            wsum = sum(v["reliability"] for v in vals)
            group_llr[i] = (sum(v["llr"] * v["reliability"] for v in vals) / wsum
                            if wsum > 0 else 0.0)
            best_group[i] = sorted(vals, key=lambda v: -(v["llr"] * v["reliability"]))
    return group_llr, best_group, base


# ---------------------------------------------------------------------------
# 同群采纳通道（company / industry 分开报告）
# ---------------------------------------------------------------------------
def compute_peer_channel(inputs: BankInputs, cfg: BankConfig, kind="company",
                         stats=None, base=None):
    """近 12 个月同公司 / 同行业新单率（流量），leave-one-out + 小样本收缩。

    与旧的累计存量口径不同：某公司三年前团险一次性卖了一批，存量高但近期没有
    新单，这个通道就不会继续给高分。``company`` 与 ``industry`` 分开返回，
    不再把两个 membership 加权平均成一个数。

    ``stats`` / ``base`` 用于联邦口径：传入"合并后的组计数"与"合并后的全局新单率"
    时，本函数就在只交换计数的情况下算出与合并明细相同的分数（见
    :mod:`fkgb.mining.federated`）。``stats`` 按**组 id**索引（如 ``ORG017`` / ``金融``），
    value 为 ``(n, h_recent)`` 或 ``(n, h_recent, h_stock)``；缺省时从 ``inputs`` 本地统计。
    """
    if kind not in ("company", "industry"):
        raise ValueError(f"未知的同群类型：{kind}")
    eligible = inputs.eligible
    if base is None:
        base = float(inputs.recent_holders[eligible].mean()) if eligible.any() else 0.0
    base_logit = _logit(base) if 0 < base < 1 else 0.0
    k = float(cfg.prior_strength)
    if stats is None:
        stats = {}
        for key, members in inputs.group_members.items():
            if key[0] != kind:
                continue
            arr = np.asarray(members, dtype=np.int64)
            stats[key[1]] = (int(arr.size), int(inputs.recent_holders[arr].sum()),
                             int(inputs.holders[arr].sum()))

    score = np.zeros(inputs.n, dtype=np.float64)
    best = [None] * inputs.n
    for i in range(inputs.n):
        if not eligible[i]:
            continue
        vals = []
        for key in inputs.memberships[i]:
            if key[0] != kind:
                continue
            rec = stats.get(key[1])
            if rec is None:
                continue
            n, h_recent = int(rec[0]), int(rec[1])
            h_stock = int(rec[2]) if len(rec) > 2 else 0
            n_loo = max(n - 1, 0)
            h_loo = h_recent - (1 if inputs.recent_holders[i] else 0)
            rate = (h_loo + k * base) / (n_loo + k) if n_loo + k > 0 else base
            llr = (_logit(rate) - base_logit) if 0 < rate < 1 else 0.0
            reliability = n_loo / (n_loo + k) if n_loo + k > 0 else 0.0
            vals.append({
                "kind": kind, "key": key[1], "n": n,
                "h": h_recent, "h_recent": h_recent, "h_stock": h_stock,
                "rate": rate,
                "rate_raw": (h_recent / n if n else 0.0),
                "stock_rate": (h_stock / n if n else 0.0),
                "llr": llr, "reliability": reliability,
            })
        if vals:
            wsum = sum(v["reliability"] for v in vals)
            score[i] = (sum(v["llr"] * v["reliability"] for v in vals) / wsum
                        if wsum > 0 else 0.0)
            best[i] = sorted(vals, key=lambda v: -(v["llr"] * v["reliability"]))
    return score, best, base


# ---------------------------------------------------------------------------
# 相似人群通道（user-based kNN）
# ---------------------------------------------------------------------------
def _lookalike_matrix(inputs, pool):
    num = inputs.lookalike_num[pool].astype(np.float32)
    mu = num.mean(axis=0)
    sd = num.std(axis=0)
    sd[sd < 1e-6] = 1.0
    z = (num - mu) / sd
    cat = np.column_stack([
        inputs.lookalike_city[pool],
        inputs.lookalike_occ[pool],
        inputs.lookalike_industry[pool],
    ]).astype(np.int32)
    return z, cat


def compute_lookalike_channel(inputs: BankInputs, cfg: BankConfig,
                              random_neighbors=False, seed=42):
    """在成年客户池里找 K 近邻，输出近邻已购率 / 邻居数 / 平均相似度。

    特征：年龄、收入档、资产档、职业、城市、家庭阶段（有无未成年子女 / 最小子女
    年龄 / 子女数）、行业、任职年限。数值特征标准化，城市/职业/行业按类别不等
    计 0.5 的距离惩罚。

    ``random_neighbors=True`` 是零对照：邻居数与真实臂相同（K），但随机选人，
    因此近邻已购率与相似度无关，AUC 应塌回 0.5。
    """
    n = inputs.n
    pool = np.nonzero(inputs.eligible)[0]
    base = float(inputs.holders[pool].mean()) if pool.size else 0.0
    base_logit = _logit(base) if 0 < base < 1 else 0.0
    k_prior = float(cfg.prior_strength)
    k = max(5, int(cfg.lookalike_k))
    if pool.size < k + 1:
        return (np.zeros(n, dtype=np.float64), [None] * n, base)

    z, cat = _lookalike_matrix(inputs, pool)
    labels = inputs.holders[pool].astype(np.float64)
    rate = np.full(n, base, dtype=np.float64)
    dist = np.zeros(n, dtype=np.float64)
    ar = np.arange(pool.size)

    if random_neighbors:
        rng = np.random.default_rng(seed)
        chunk = 4096
        for start in range(0, pool.size, chunk):
            q = np.arange(start, min(start + chunk, pool.size))
            idx = rng.integers(0, pool.size, size=(q.size, k))
            # 保度随机选邻居：邻居数仍为 K，只把"自己"换掉
            idx = (idx + (idx >= q[:, None])) % pool.size
            rate[pool[q]] = labels[idx].mean(axis=1)
    else:
        p2 = (z * z).sum(axis=1)
        city, occ, ind = cat[:, 0], cat[:, 1], cat[:, 2]
        chunk = 512
        for start in range(0, pool.size, chunk):
            q = np.arange(start, min(start + chunk, pool.size))
            zq = z[q]
            d2 = (p2[None, :] + (zq * zq).sum(axis=1)[:, None] - 2.0 * (zq @ z.T))
            d2 += 0.5 * (city[q, None] != city[None, :]).astype(np.float32)
            d2 += 0.5 * (occ[q, None] != occ[None, :]).astype(np.float32)
            d2 += 0.5 * (ind[q, None] != ind[None, :]).astype(np.float32)
            d2[np.arange(q.size), q] = np.inf
            part = np.argpartition(d2, k - 1, axis=1)[:, :k]
            rate[pool[q]] = labels[part].mean(axis=1)
            dd = np.take_along_axis(d2, part, axis=1)
            dist[pool[q]] = np.sqrt(np.maximum(dd, 0.0)).mean(axis=1)

    rate = np.clip(rate, 0.0, 1.0)
    shrunk = (rate * k + k_prior * base) / (k + k_prior)
    llr = np.zeros(n, dtype=np.float64)
    ok = (shrunk > 0) & (shrunk < 1)
    llr[ok] = np.log(shrunk[ok] / (1.0 - shrunk[ok])) - base_logit
    llr[~inputs.eligible] = 0.0
    best = [None] * n
    for i in np.nonzero(inputs.eligible)[0]:
        best[i] = [{
            "kind": "lookalike", "key": "kNN", "n": k,
            "h": int(round(rate[i] * k)), "rate": float(shrunk[i]),
            "rate_raw": float(rate[i]), "llr": float(llr[i]),
            "reliability": k / (k + k_prior),
            "similarity": float(np.exp(-dist[i])) if not random_neighbors else None,
            "mean_distance": float(dist[i]),
        }]
    return llr, best, base


# ---------------------------------------------------------------------------
# 打分
# ---------------------------------------------------------------------------
CHANNEL_KEYS = ("self", "path", "peer_company", "peer_industry", "lookalike")


def channel_components(inputs: BankInputs, cfg: BankConfig, lookalike_random=False):
    """计算四条通道的原始证据（不涉及拟合）。

    同群采纳拆成 company / industry 两条；相似人群是一条 kNN 通道。不再把三个
    membership 加权平均成一个"群体通道"数。
    """
    path_signal, act_signal, holder_signal, best_paths = compute_path_channel(inputs, cfg)
    peer_c, best_c, base_c = compute_peer_channel(inputs, cfg, kind="company")
    peer_i, best_i, base_i = compute_peer_channel(inputs, cfg, kind="industry")
    lk, best_lk, base_lk = compute_lookalike_channel(
        inputs, cfg, random_neighbors=lookalike_random, seed=int(cfg.seed))
    best_group = []
    for i in range(inputs.n):
        vals = (best_c[i] or []) + (best_i[i] or [])
        best_group.append(sorted(vals, key=lambda v: -(v["llr"] * v["reliability"]))
                          if vals else None)
    return {
        "path_signal": path_signal, "act_signal": act_signal,
        "holder_signal": holder_signal, "best_paths": best_paths,
        "peer_company_llr": peer_c, "best_peer_company": best_c, "base_company": base_c,
        "peer_industry_llr": peer_i, "best_peer_industry": best_i, "base_industry": base_i,
        "lookalike_llr": lk, "best_lookalike": best_lk, "base_lookalike": base_lk,
        "best_group": best_group,
    }


def _self_log_odds(inputs, self_model, base_logit):
    p = self_model.predict_proba(inputs.self_X)[:, 1]
    llr = np.clip(np.log(np.clip(p, 1e-6, 1 - 1e-6)
                         / np.clip(1 - p, 1e-6, 1)) - base_logit, -8.0, 8.0)
    llr[~inputs.eligible] = 0.0
    return llr


def _new_self_model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))


def _feature_matrix(self_llr, comp):
    return np.column_stack([
        self_llr,
        np.log1p(comp["path_signal"]),
        comp["peer_company_llr"],
        comp["peer_industry_llr"],
        comp["lookalike_llr"],
    ]).astype(np.float64)


def fit_model(inputs: BankInputs, cfg: BankConfig, y=None, comp=None):
    """训练"自身 + 家庭路径 + 同群采纳(公司/行业) + 相似人群"五特征模型。

    ``y`` 默认是 as_of 时的持有状态（存量）。时间切分评测应传入**前一段窗口内的
    新增持有**（流量），这样权重学的是"未来会不会买"，而不是"现在是不是客户"。

    自身通道的训练特征用 5 折 out-of-fold 预测，避免"自身模型在训练行上过拟合 →
    组合模型把权重全给它"。
    """
    from sklearn.model_selection import StratifiedKFold

    comp = comp or channel_components(inputs, cfg)
    y = (inputs.holders.astype(np.int8) if y is None
         else np.asarray(y, dtype=np.int8))
    y_el = y[inputs.eligible]
    if len(np.unique(y_el)) < 2:
        raise ValueError("目标产品在训练时点的正负例不足，无法训练")
    base = float(y_el.mean())
    base_logit = _logit(base)

    X_el = inputs.self_X[inputs.eligible]
    self_model = _new_self_model()
    self_model.fit(X_el, y_el)

    oof = np.zeros(len(y_el), dtype=np.float64)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=max(int(cfg.seed), 1))
    for tr, va in skf.split(X_el, y_el):
        m = _new_self_model()
        m.fit(X_el[tr], y_el[tr])
        oof[va] = m.predict_proba(X_el[va])[:, 1]
    self_llr_train = np.zeros(inputs.n, dtype=np.float64)
    self_llr_train[inputs.eligible] = np.clip(
        np.log(np.clip(oof, 1e-6, 1 - 1e-6) / np.clip(1 - oof, 1e-6, 1)) - base_logit,
        -8.0, 8.0)

    F_train = _feature_matrix(self_llr_train, comp)
    # 五个特征量纲不同：按训练快照标准化后再学权重，避免某一通道的尺度压倒其它通道
    mu = F_train[inputs.eligible].mean(axis=0)
    sd = F_train[inputs.eligible].std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z_train = np.clip((F_train - mu) / sd, -3.0, 3.0)
    combo = LogisticRegression(max_iter=1000, C=0.3)
    combo.fit(Z_train[inputs.eligible], y_el)
    raw_weights = [float(c) for c in combo.coef_[0]]
    intercept = float(combo.intercept_[0])
    # 关系 / 群体通道不允许为负：训练期为负就置零，本轮不参与打分（界面必须写明）。
    # 自身特征通道不受此约束——它与目标方向的负相关是真实信息，不应被抹掉。
    weights = list(raw_weights)
    channel_status = {}
    for j, key in enumerate(CHANNEL_KEYS):
        w = weights[j]
        if key != "self" and w <= 0:
            weights[j] = 0.0
            channel_status[key] = {"weight": 0.0, "raw_weight": w,
                                   "active": False, "note": CHANNEL_ZERO_NOTE}
        else:
            channel_status[key] = {"weight": w, "raw_weight": w,
                                   "active": True, "note": ""}
    group_weight = max(0.0, weights[2]) + max(0.0, weights[3])
    group_raw = max(0.0, raw_weights[2]) + max(0.0, raw_weights[3])
    group_active = group_weight > 0
    channel_status["group"] = {
        "weight": float(group_weight),
        "raw_weight": float(group_raw),
        "active": group_active,
        "note": "" if group_active else CHANNEL_ZERO_NOTE,
    }

    self_llr = _self_log_odds(inputs, self_model, base_logit)
    F = _feature_matrix(self_llr, comp)
    Z = np.clip((F - mu) / sd, -3.0, 3.0)
    score = _expit(Z @ np.asarray(weights) + intercept)
    named = {key: float(weights[j]) for j, key in enumerate(CHANNEL_KEYS)}
    named_raw = {key: float(raw_weights[j]) for j, key in enumerate(CHANNEL_KEYS)}
    named["group"] = float(group_weight)
    named_raw["group"] = float(group_raw)
    return {
        "self_model": self_model,
        "combo": combo,
        "mu": mu,
        "sd": sd,
        "weights": named,
        "weights_raw": named_raw,
        "channel_status": channel_status,
        "intercept": intercept,
        "base_rate": base,
        "base_logit": base_logit,
        "self_llr": self_llr,
        "path_signal": comp["path_signal"],
        "act_signal": comp["act_signal"],
        "holder_signal": comp["holder_signal"],
        "peer_company_llr": comp["peer_company_llr"],
        "peer_industry_llr": comp["peer_industry_llr"],
        "group_llr": comp["peer_company_llr"] + comp["peer_industry_llr"],
        "lookalike_llr": comp["lookalike_llr"],
        "features": F,
        "z": Z,
        "score": score,
        "best_paths": comp["best_paths"],
        "best_group": comp["best_group"],
        "best_peer_company": comp["best_peer_company"],
        "best_peer_industry": comp["best_peer_industry"],
        "best_lookalike": comp["best_lookalike"],
        "base_company": float(comp["base_company"]),
        "base_industry": float(comp["base_industry"]),
        "base_lookalike": float(comp["base_lookalike"]),
    }


def apply_model(inputs: BankInputs, cfg: BankConfig, fitted, lookalike_random=False):
    """把训练好的自身模型与通道权重应用到另一个时点的快照上。"""
    comp = channel_components(inputs, cfg, lookalike_random=lookalike_random)
    self_llr = _self_log_odds(inputs, fitted["self_model"], fitted["base_logit"])
    w = fitted["weights"]
    F = _feature_matrix(self_llr, comp)
    # 按"当前打分快照"重新标准化：通道分数的绝对尺度会随时间漂移，
    # 用训练期的 mean/sd 会放大漂移（自身 logit 尤其明显）。
    mu = F[inputs.eligible].mean(axis=0)
    sd = F[inputs.eligible].std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = np.clip((F - mu) / sd, -3.0, 3.0)
    wv = np.asarray([w["self"], w["path"], w["peer_company"],
                     w["peer_industry"], w["lookalike"]])
    score = _expit(Z @ wv + fitted["intercept"])
    return {
        "weights": w,
        "weights_raw": fitted.get("weights_raw", dict(w)),
        "channel_status": fitted.get("channel_status", {}),
        "intercept": fitted["intercept"],
        "base_rate": fitted["base_rate"],
        "self_llr": self_llr,
        "path_signal": comp["path_signal"],
        "act_signal": comp["act_signal"],
        "holder_signal": comp["holder_signal"],
        "peer_company_llr": comp["peer_company_llr"],
        "peer_industry_llr": comp["peer_industry_llr"],
        "group_llr": comp["peer_company_llr"] + comp["peer_industry_llr"],
        "lookalike_llr": comp["lookalike_llr"],
        "features": F,
        "z": Z,
        "score": score,
        "best_paths": comp["best_paths"],
        "best_group": comp["best_group"],
        "best_peer_company": comp["best_peer_company"],
        "best_peer_industry": comp["best_peer_industry"],
        "best_lookalike": comp["best_lookalike"],
        "base_company": float(comp["base_company"]),
        "base_industry": float(comp["base_industry"]),
        "base_lookalike": float(comp["base_lookalike"]),
    }


def fit_channels(inputs: BankInputs, cfg: BankConfig):
    """在同一个快照上训练并打分（工作台"当前名单"用）。"""
    return fit_model(inputs, cfg)


def candidate_mask(inputs: BankInputs):
    """候选池：成年、且没有以任何身份（投保人 / 被保人）持有目标产品。

    被保人（父母给他们买的）同样算"已覆盖"，不进入打分名单，由
    :func:`covered_candidates` 单独输出"已覆盖 · 可加保"清单。
    """
    return inputs.eligible & ~inputs.holders & ~inputs.covered_insured


def kinship_nodes(inputs: BankInputs):
    """与别人有亲属类单据（监护人 / 联名账户 / 共同借款 / 保单）的节点。"""
    nodes = np.zeros(inputs.n, dtype=bool)
    for rec in inputs.rel_rows:
        if rec["rel_type"] in KINSHIP_REL_TYPES:
            nodes[rec["u"]] = True
            nodes[rec["v"]] = True
    return nodes


def cohort_masks(inputs: BankInputs):
    """候选池的人群切面：返回 ``{key: bool 数组}``，覆盖所有节点。

    切面只做过滤，不改变通道定义或打分；名单、汇总、导出共用这一份定义。
    """
    has_company = np.zeros(inputs.n, dtype=bool)
    has_industry = np.zeros(inputs.n, dtype=bool)
    for i in range(inputs.n):
        for org_type, _ in inputs.aff_active[i]:
            if org_type == "company":
                has_company[i] = True
            elif org_type == "industry":
                has_industry[i] = True
    no_kin = ~kinship_nodes(inputs)
    minor = inputs.has_minor_child > 0
    return {
        "all": np.ones(inputs.n, dtype=bool),
        "no_kinship": no_kin,
        "no_kinship_org": no_kin & (has_company | has_industry),
        "minor_child": minor,
        "company": has_company,
        "industry": has_industry,
    }


def covered_candidates(inputs: BankInputs, cfg: BankConfig):
    """"已覆盖 · 可加保"清单：以被保人身份已有目标产品的人。

    字段只放业务能核对的四项：客户号、被保的产品、作为被保人的起始时间、
    投保人（照顾人）是谁；投保人从保单号把投保人/被保人两行连起来得到，
    没有保单号时留空，不猜。
    """
    rows = []
    for i in np.nonzero(inputs.covered_insured & inputs.eligible)[0]:
        holders = sorted(
            (h for h, info in inputs.insurers.get(int(i), {}).items()
             if info.get("product") == inputs.target_product),
            key=lambda h: inputs.ids[h],
        )
        month = int(inputs.covered_month[i])
        rows.append({
            "customer_id": inputs.ids[i],
            "product_id": inputs.target_product,
            "product_name": inputs.target_name(),
            "insured_since": month_label_abs(month) if month >= 0 else "",
            "policyholders": "；".join(inputs.ids[h] for h in holders),
            "n_policyholders": len(holders),
        })
    rows.sort(key=lambda r: (r["insured_since"] or "9999-99", r["customer_id"]))
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    return rows


def score_candidates(inputs: BankInputs, model, cfg: BankConfig):
    """对未持有目标产品的成年客户打分并排序。

    每条通道的贡献单独输出；``group_contrib`` 只是"同群采纳（公司+行业）"的合计，
    分解在 ``peer_company_contrib`` / ``peer_industry_contrib`` 两列，相似人群单独一列。

    同时给出三列反事实分数，用于回答"不加这条通道，这个人还排第几"：

    * ``self_only_score``：只有自身特征通道（同截距，可横向比较）；
    * ``relations_only_score``：只有家庭路径 + 同群公司 + 同群行业 + 相似人群；
    * ``score``：全部通道（最终名单分数）。

    ``self_only_rank`` 是按 ``self_only_score`` 单独排序的名次，
    ``delta_rank = self_only_rank - rank``（正数表示加了关系通道后名次上升）。
    """
    cand = candidate_mask(inputs)
    idxs = np.nonzero(cand)[0]
    w = model["weights"]
    F = model["features"]
    Z = model["z"]
    contrib = {
        "self": w["self"] * Z[:, 0],
        "path": w["path"] * Z[:, 1],
        "peer_company": w["peer_company"] * Z[:, 2],
        "peer_industry": w["peer_industry"] * Z[:, 3],
        "lookalike": w["lookalike"] * Z[:, 4],
    }
    contrib["group"] = contrib["peer_company"] + contrib["peer_industry"]
    # 权重被置零的通道本轮不参与，不能把它的证据说成本条名单的主证据
    active = {key: w[key] > 0 for key in ("path", "group", "lookalike")}
    score = model["score"]
    intercept = float(model["intercept"])
    self_only_logit = intercept + contrib["self"]
    rel_logit = intercept + (contrib["path"] + contrib["peer_company"]
                             + contrib["peer_industry"] + contrib["lookalike"])
    self_only_score = _expit(self_only_logit)
    relations_only_score = _expit(rel_logit)
    masks = cohort_masks(inputs)
    rows = []
    for i in idxs:
        p_contrib = contrib["path"][i] if active["path"] else 0.0
        g_contrib = contrib["group"][i] if active["group"] else 0.0
        l_contrib = contrib["lookalike"][i] if active["lookalike"] else 0.0
        if p_contrib <= 0 and g_contrib <= 0 and l_contrib <= 0:
            primary = "自身特征"
        elif p_contrib >= g_contrib and p_contrib >= l_contrib:
            primary = "路径证据"
        elif g_contrib >= l_contrib:
            primary = "群体证据"
        else:
            primary = "相似人群证据"
        top_path = model["best_paths"][i][0] if model["best_paths"][i] else None
        top_group = model["best_group"][i][0] if model["best_group"][i] else None
        top_lk = model["best_lookalike"][i][0] if model["best_lookalike"][i] else None
        brief = ""
        if primary == "路径证据" and top_path is not None:
            brief = _path_sentence(inputs, cfg, int(i), top_path)
        elif primary == "群体证据" and top_group is not None:
            brief = _group_sentence(inputs, cfg, _group_base(model, top_group["kind"]), top_group)
        elif primary == "相似人群证据" and top_lk is not None:
            brief = _lookalike_sentence(top_lk)
        elif active["path"] and top_path is not None:
            brief = _path_sentence(inputs, cfg, int(i), top_path)
        elif active["group"] and top_group is not None:
            brief = _group_sentence(inputs, cfg, _group_base(model, top_group["kind"]), top_group)
        elif active["lookalike"] and top_lk is not None:
            brief = _lookalike_sentence(top_lk)
        rows.append({
            "customer_id": inputs.ids[i],
            "score": float(score[i]),
            "self_only_score": float(self_only_score[i]),
            "relations_only_score": float(relations_only_score[i]),
            "self_llr": float(F[i, 0]),
            "path_signal": float(model["path_signal"][i]),
            "peer_company_llr": float(model["peer_company_llr"][i]),
            "peer_industry_llr": float(model["peer_industry_llr"][i]),
            "lookalike_llr": float(model["lookalike_llr"][i]),
            "group_llr": float(F[i, 2] + F[i, 3]),
            "self_contrib": float(contrib["self"][i]),
            "path_contrib": float(p_contrib),
            "peer_company_contrib": float(contrib["peer_company"][i]),
            "peer_industry_contrib": float(contrib["peer_industry"][i]),
            "group_contrib": float(g_contrib),
            "lookalike_contrib": float(l_contrib),
            "primary_evidence": primary,
            "evidence_brief": brief,
            "top_path_hops": (len(top_path["steps"]) if top_path is not None else None),
            "group_sample": (top_group["n"] if top_group is not None else None),
            "lookalike_n": (top_lk["n"] if top_lk is not None else None),
            "lookalike_rate": (top_lk["rate_raw"] if top_lk is not None else None),
            "lookalike_similarity": (top_lk.get("similarity") if top_lk is not None else None),
            "has_minor_child": int(inputs.has_minor_child[i]),
            "no_kinship": bool(masks["no_kinship"][i]),
            "cohorts": [k for k in COHORT_KEYS
                        if k != "all" and bool(masks[k][i])],
        })
    rows.sort(key=lambda r: -r["score"])
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    self_order = sorted(rows, key=lambda r: -r["self_only_score"])
    for rank, row in enumerate(self_order, start=1):
        row["self_only_rank"] = rank
    for row in rows:
        row["delta_rank"] = int(row["self_only_rank"] - row["rank"])
    # 组内名次：同一家公司 / 同一个行业内部的排名。
    # 与"切面内名次"不同，它不随人群切面变化，回答的是"我分管的这家公司里谁该先打"；
    # 同群通道本身在组内是常数，所以这个名次里的差异全部来自自身 / 路径 / 相似人群。
    for kind in ("company", "industry"):
        buckets = {}
        for row in rows:
            i = inputs.index[row["customer_id"]]
            orgs = sorted({org for t, org in inputs.aff_active[i] if t == kind})
            gid = orgs[0] if orgs else ""
            row[f"primary_{kind}"] = gid
            row[f"{kind}_rank"] = None
            row[f"n_{kind}_candidates"] = 0
            if gid:
                buckets.setdefault(gid, []).append(row)
        for gid, members in buckets.items():
            for rank, row in enumerate(members, start=1):
                row[f"{kind}_rank"] = rank
                row[f"n_{kind}_candidates"] = len(members)
    return rows


# ---------------------------------------------------------------------------
# 解释文本：角色由单据方向 + 年龄推出
# ---------------------------------------------------------------------------
def _parent_role(gender):
    return "母亲" if str(gender).upper().startswith("F") else "父亲"


def _child_role(gender):
    return "女儿" if str(gender).upper().startswith("F") else "儿子"


def _same_generation_couple(inputs, u, v):
    gap = inputs.age(v) - inputs.age(u)
    gu, gv = inputs.gender(u), inputs.gender(v)
    return abs(gap) <= 10 and gu and gv and gu != gv


def role_of(inputs: BankInputs, u, v, rel_type, forward):
    """v 相对 u 的角色（只由单据方向与年龄/性别推出，不由社会标签给定）。"""
    gap = inputs.age(v) - inputs.age(u)
    if rel_type == "guardian":
        return _parent_role(inputs.gender(v)) if not forward else _child_role(inputs.gender(v))
    if rel_type == "policyholder_insured":
        if forward:      # u 投保人，v 被保人
            if gap <= -16:
                return _child_role(inputs.gender(v))
            if gap >= 16:
                return _parent_role(inputs.gender(v))
            if abs(gap) <= 8 and _same_generation_couple(inputs, u, v):
                return "配偶"
            return "家属"
        # u 被保人，v 投保人
        if gap >= 16:
            return _parent_role(inputs.gender(v))
        if gap <= -16:
            return _child_role(inputs.gender(v))
        if abs(gap) <= 8 and _same_generation_couple(inputs, u, v):
            return "配偶"
        return "家属"
    if rel_type in ("joint_account", "shared_address"):
        if _same_generation_couple(inputs, u, v):
            return "配偶"
        return "联名账户共有人" if rel_type == "joint_account" else "同住人"
    if rel_type == "co_borrower":
        if gap >= 16:
            return _parent_role(inputs.gender(v))
        if gap <= -16:
            return _child_role(inputs.gender(v))
        if abs(gap) <= 10 and _same_generation_couple(inputs, u, v):
            return "配偶"
        return "共同借款人"
    return str(BANK_REL_PHRASES.get(rel_type, (rel_type,))[0])


def _pronoun(inputs, i):
    return "她" if str(inputs.gender(i)).upper().startswith("F") else "他"


def _path_sentence(inputs, cfg, start, path):
    pron = _pronoun(inputs, start)
    roles = []
    u = start
    nodes = path["nodes"]
    for v, step in zip(nodes[1:], path["steps"]):
        _line, rt, _basis, _month, forward = step
        roles.append(role_of(inputs, u, v, rt, forward))
        u = v
    # "父亲的女儿"在简单路径里只能是姐妹，收敛成更自然的说法。
    # 整段替换成兄弟姐妹：只改后一个角色会拼出"他的母亲的兄弟"（字面是舅舅）。
    raw_roles = list(roles)
    merged = []
    k = 0
    while k < len(roles):
        if (k + 1 < len(roles) and roles[k] in ("父亲", "母亲")
                and roles[k + 1] in ("女儿", "儿子")):
            merged.append("姐妹" if inputs.gender(nodes[k + 2]).upper().startswith("F")
                          else "兄弟")
            k += 2
        else:
            merged.append(roles[k])
            k += 1
    roles = merged
    end = nodes[-1]
    chain = pron + "的" + "的".join(roles) if roles else pron
    target = inputs.target_name()
    lines = []
    # 两件事分开写：单据上的角色关系（谁给谁投保）与打分依据（谁持有目标产品），
    # 不用"且"拼成一个因果句；某一半不存在时就不写那一行。
    ins = inputs.insurers.get(start, {}).get(end)
    if ins is not None:
        when = f"{month_label_abs(ins['month'])[:4]} 年" if ins["month"] is not None else "此前"
        # 成年客户未成年时被父母投保过的历史保单：标注一下，免得被当成
        # "成年人给自己买保险"的证据
        birth = inputs.people[start].get("birth_year")
        if ins["month"] is not None and birth is not None:
            try:
                if int(ins["month"] // 12 - float(birth)) < 18:
                    when += "，童年保单"
            except (TypeError, ValueError):
                pass
        lines.append(f"关系：{chain}是其「{cfg.product_name(ins['product'])}」保单的投保人（{when}）")
    if inputs.holders[end] and inputs.holder_month[end] >= 0:
        year = month_label_abs(inputs.holder_month[end])[:4]
        lines.append(f"依据：{chain}持有「{target}」（{year} 年）")
    if not lines:
        lines.append(f"关系：{chain}与该客户有关联单据")
    text = "\n".join(lines)
    hops = len(path["steps"])
    if hops > 1:
        text += f"（{hops} 跳：{' → '.join(raw_roles)}）"
    return text


def _group_sentence(inputs, cfg, base, g):
    """同群证据文案：与通道口径一致，用**近 12 个月新单率**，同时给出累计持有。"""
    kind, key, n, rate = g["kind"], g["key"], g["n"], g["rate"]
    h_recent = int(g.get("h_recent", g.get("h", 0)))
    h_stock = int(g.get("h_stock", g.get("h", 0)))
    target = inputs.target_name()
    if kind == "company":
        ind = inputs.company_industry.get(key, "")
        prefix = f"同公司「{key}{f'（{ind}）' if ind else ''}」"
    elif kind == "industry":
        prefix = f"同行业「{key}」"
    else:
        prefix = f"同画像分组（{key}）"
    raw_rate = h_recent / n if n else 0.0
    lift_raw = raw_rate / base if base > 0 else 0.0
    lift_shrunk = rate / base if base > 0 else 0.0
    text = (f"{prefix} {n} 人中近 12 个月有 {h_recent} 人新买「{target}」，"
            f"新单率 {raw_rate:.1%}，是全局近 12 个月新单率 {base:.1%} 的 "
            f"{lift_raw:.1f} 倍（收缩后 {lift_shrunk:.1f} 倍）；"
            f"累计持有 {h_stock} 人（{h_stock / n:.1%}）")
    if n < cfg.prior_strength:
        text += f"；样本仅 {n} 人，已向全局均值收缩"
    return text


def _group_base(model, kind):
    """同群通道各自的基线：公司/行业用近 12 个月新单率，不能用存量基线。"""
    return float(model.get(f"base_{kind}", model.get("base_rate", 0.0)))


def _lookalike_sentence(g):
    """相似人群证据：近邻已购率 + 邻居数。

    不写 ``exp(-dist)`` 的平均相似度：0.25 这种数对业务没有可读含义，还会和
    同一句里的"72% 已购"打架。邻居是按年龄/收入/资产/职业/城市/家庭阶段选的。
    """
    rate = g.get("rate_raw", 0.0)
    return (f"相似人群中最近 {g['n']} 位有 {g['h']} 位已购"
            f"（近邻已购率 {rate:.1%}）")


def build_explanations(inputs: BankInputs, cfg: BankConfig, model, ranked, limit=None):
    limit = cfg.max_explain if limit is None else limit
    limit = len(ranked) if limit <= 0 else min(int(limit), len(ranked))
    out = []
    for row in ranked[:limit]:
        i = inputs.index[row["customer_id"]]
        evidence = []
        for b in model["best_paths"][i][: cfg.top_paths]:
            steps = b["steps"]
            evidence.append({
                "evidence_type": "路径证据",
                "sentence": _path_sentence(inputs, cfg, i, b),
                "hops": len(steps),
                "weight": round(float(b["weight"]), 6),
                "endpoint": inputs.ids[b["endpoint"]],
                "rel_types": ">".join(st[1] for st in steps),
                "edge_rows": "|".join(f"relations.csv:{st[0]}" for st in steps),
                "score": round(float(b["score"]), 6),
            })
        for g in (model["best_group"][i] or [])[:3]:
            evidence.append({
                "evidence_type": "群体证据",
                "sentence": _group_sentence(inputs, cfg, _group_base(model, g["kind"]), g),
                "group_kind": g["kind"],
                "group_key": g["key"],
                "sample_size": g["n"],
                "holders": g["h"],
                "h_recent": g.get("h_recent", g["h"]),
                "h_stock": g.get("h_stock", g["h"]),
                "rate": round(g["rate"], 6),
                "rate_raw": round(g["rate_raw"], 6),
                "base_rate": round(_group_base(model, g["kind"]), 6),
                "lift_shrunk": round(g["rate"] / _group_base(model, g["kind"]), 4)
                if _group_base(model, g["kind"]) > 0 else None,
                "llr": round(g["llr"], 6),
                "reliability": round(g["reliability"], 4),
            })
        for g in (model["best_lookalike"][i] or [])[:1]:
            evidence.append({
                "evidence_type": "相似人群证据",
                "sentence": _lookalike_sentence(g),
                "group_kind": "lookalike",
                "group_key": "kNN",
                "sample_size": g["n"],
                "holders": g["h"],
                "rate": round(g["rate"], 6),
                "rate_raw": round(g["rate_raw"], 6),
                "llr": round(g["llr"], 6),
                "reliability": round(g["reliability"], 4),
                "similarity": round(g["similarity"], 4)
                if g.get("similarity") is not None else None,
            })
        evidence.sort(key=lambda e: (
            0 if e["evidence_type"] == "路径证据" else 1,
            -(e.get("score", e.get("llr", 0))),
        ))
        out.append({"customer_id": row["customer_id"], "rank": row["rank"],
                    "score": row["score"], "evidence": evidence})
    return out


# ---------------------------------------------------------------------------
# 体检
# ---------------------------------------------------------------------------
def diagnostics(inputs: BankInputs, cfg: BankConfig, model=None):
    n = inputs.n
    n_eligible = int(inputs.eligible.sum())
    rel_nodes = {r["u"] for r in inputs.rel_rows} | {r["v"] for r in inputs.rel_rows}
    aff_nodes = {i for i in range(n) if inputs.aff_active[i]}
    hold_nodes = set()
    products = {}
    for _, row in inputs.hold.iterrows():
        cid = _s(row.get("customer_id"))
        prod = _s(row.get("product_id") if "product_id" in row else row.get("product"))
        role = _s(row.get("role")) or "holder"
        if cid in inputs.index:
            hold_nodes.add(inputs.index[cid])
            products[(prod, role)] = products.get((prod, role), 0) + 1

    rel_types = {}
    for rt in BANK_REL_TYPES:
        rows = [r for r in inputs.rel_rows if r["rel_type"] == rt]
        nodes = {r["u"] for r in rows} | {r["v"] for r in rows}
        rel_types[rt] = {
            "edges": len(rows),
            "customers": len(nodes),
            "share": round(len(rows) / max(len(inputs.rel_rows), 1), 4),
        }

    company_sizes = sorted(len(v) for k, v in inputs.group_members.items() if k[0] == "company")
    industry_sizes = sorted(len(v) for k, v in inputs.group_members.items() if k[0] == "industry")
    profile_sizes = sorted(len(v) for k, v in inputs.group_members.items() if k[0] == "profile")
    multi_company = sum(1 for i in range(n)
                        if len({o for t, o in inputs.aff_active[i] if t == "company"}) > 1)

    def dist(sizes):
        if not sizes:
            return {"n_groups": 0, "median": 0, "p90": 0, "max": 0,
                    "n_le_5": 0, "n_ge_30": 0}
        arr = np.asarray(sizes)
        return {
            "n_groups": int(arr.size),
            "median": int(np.median(arr)),
            "p90": int(np.percentile(arr, 90)),
            "max": int(arr.max()),
            "n_le_5": int((arr <= 5).sum()),
            "n_ge_30": int((arr >= 30).sum()),
            "employees_in_ge_30": int(arr[arr >= 30].sum()),
        }

    base = float(inputs.holders[inputs.eligible].mean()) if n_eligible else 0.0
    covered = int((inputs.covered_insured & inputs.eligible).sum())
    out = {
        "target_product": cfg.target_product,
        "as_of": inputs.as_of_label,
        "n_customers": n,
        "n_eligible": n_eligible,
        "n_minors": n - n_eligible,
        "base_holder_rate": round(base, 4),
        "n_target_holders": int(inputs.holders.sum()),
        "n_covered_insured": covered,
        "n_candidates": int(candidate_mask(inputs).sum()),
        "coverage": {
            "relations": round(len(rel_nodes) / max(n, 1), 4),
            "affiliations": round(len(aff_nodes) / max(n, 1), 4),
            "holdings": round(len(hold_nodes) / max(n, 1), 4),
            "eligible_with_relation": round(
                sum(1 for i in range(n) if inputs.eligible[i] and inputs.adj[i]) /
                max(n_eligible, 1), 4),
        },
        "join_issues": dict(inputs.join_issues),
        "relation_types": rel_types,
        "rel_type_check": dict(inputs.rel_type_audit or {}),
        "holdings_role_check": dict(inputs.holdings_role_audit or {}),
        "org_type_check": dict(inputs.org_type_audit or {}),
        "company_size": dist(company_sizes),
        "industry_size": dist(industry_sizes),
        "profile_bucket_size": dist(profile_sizes),
        "affiliation": {
            "n_rows": len(inputs.aff),
            "company_rows": sum(1 for i in range(n) for t, _ in inputs.aff_active[i]
                                if t == "company"),
            "industry_rows": sum(1 for i in range(n) for t, _ in inputs.aff_active[i]
                                 if t == "industry"),
            "multi_company_customers": int(multi_company),
            "n_companies": len({o for i in range(n) for t, o in inputs.aff_active[i]
                                if t == "company"}),
            "n_industries": len({o for i in range(n) for t, o in inputs.aff_active[i]
                                 if t == "industry"}),
        },
        "products": [
            {"product_id": k[0], "role": k[1], "rows": int(v)}
            for k, v in sorted(products.items())
        ],
        "config": {
            "max_hops": cfg.max_hops,
            "hop_decay": cfg.hop_decay,
            "prior_strength": cfg.prior_strength,
            "strict_rel_types": bool(cfg.strict_rel_types),
            "strict_holdings_roles": bool(cfg.strict_holdings_roles),
            "strict_org_types": bool(cfg.strict_org_types),
            "role_weights": cfg.role_weights,
            "hop_definition": "1 跳 = 跨过 1 张业务单据（监护人/联名账户/共同借款/保单/同住地址）",
        },
    }
    if model is not None:
        out["channels"] = {
            "weights": model["weights"],
            "weights_raw": model.get("weights_raw", model["weights"]),
            "status": model.get("channel_status", {}),
            "intercept": round(model["intercept"], 6),
            "base_rate": round(model["base_rate"], 6),
            "path_nonzero_rate": round(float((model["path_signal"] > 0).mean()), 4),
        }
    return out


# ---------------------------------------------------------------------------
# 主管线
# ---------------------------------------------------------------------------
def run(cfg: BankConfig, verbose=True):
    os.makedirs(cfg.out_dir, exist_ok=True)
    inputs = load_bank_inputs(cfg)
    model = fit_channels(inputs, cfg)
    ranked = score_candidates(inputs, model, cfg)
    explanations = build_explanations(inputs, cfg, model, ranked)
    covered = covered_candidates(inputs, cfg)
    diag = diagnostics(inputs, cfg, model)

    pd.DataFrame(ranked).to_csv(os.path.join(cfg.out_dir, "ranking.csv"),
                                index=False, encoding="utf-8-sig")
    pd.DataFrame(covered).to_csv(os.path.join(cfg.out_dir, "covered.csv"),
                                 index=False, encoding="utf-8-sig")
    rows = []
    for rec in explanations:
        if not rec["evidence"]:
            rows.append({"customer_id": rec["customer_id"], "customer_rank": rec["rank"],
                         "evidence_type": "", "evidence_rank": 0, "hops": 0,
                         "group_sample": "", "group_lift": "", "sentence": "没有可用的路径或群体证据",
                         "rel_types": "", "edge_rows": "", "endpoint": ""})
            continue
        for k, ev in enumerate(rec["evidence"], start=1):
            rows.append({
                "customer_id": rec["customer_id"], "customer_rank": rec["rank"],
                "evidence_type": ev["evidence_type"], "evidence_rank": k,
                "hops": ev.get("hops", ""), "group_sample": ev.get("sample_size", ""),
                "group_lift": ev.get("lift_shrunk", ""), "sentence": ev["sentence"],
                "rel_types": ev.get("rel_types", ""), "edge_rows": ev.get("edge_rows", ""),
                "endpoint": ev.get("endpoint", ev.get("group_key", "")),
            })
    pd.DataFrame(rows).to_csv(os.path.join(cfg.out_dir, "explanations.csv"),
                              index=False, encoding="utf-8-sig")
    with open(os.path.join(cfg.out_dir, "explanations.json"), "w", encoding="utf-8") as f:
        json.dump(explanations, f, ensure_ascii=False, indent=2)
    with open(os.path.join(cfg.out_dir, "diagnostics.json"), "w", encoding="utf-8") as f:
        json.dump(diag, f, ensure_ascii=False, indent=2)

    if verbose:
        print(f"候选客户 {len(ranked)}；目标持有者 {diag['n_target_holders']}；"
              f"已覆盖被保人 {diag['n_covered_insured']}；"
              f"基线持有率 {diag['base_holder_rate']:.2%}")
        w = model["weights"]
        print(f"通道权重 self={w['self']:.3f} path={w['path']:.3f} group={w['group']:.3f}")
        for key, st in model["channel_status"].items():
            if not st["active"]:
                print(f"  {key} 通道：{st['note']}")
        for row in ranked[:5]:
            print(f"  #{row['rank']:>4} {row['customer_id']} score={row['score']:.4f} "
                  f"[{row['primary_evidence']}] {row['evidence_brief']}")
    return {"ranking": ranked, "covered": covered, "explanations": explanations,
            "diagnostics": diag, "inputs": inputs, "model": model}


# ---------------------------------------------------------------------------
# 时间切分 + 零对照评测
# ---------------------------------------------------------------------------
def _future_labels(frames, target_product, cutoff_abs, horizon):
    hold = frames["holdings"]
    ids = frames["customers"]["customer_id"].map(_s).tolist()
    idx = {cid: i for i, cid in enumerate(ids)}
    y = np.zeros(len(ids), dtype=np.int8)
    for _, row in hold.iterrows():
        prod = _s(row.get("product_id") if "product_id" in row else row.get("product"))
        role = _s(row.get("role")) or "holder"
        if prod != str(target_product) or role != "policyholder":
            continue
        cid = _s(row.get("customer_id"))
        month = parse_month(row.get("start_date"))
        if cid in idx and month is not None and cutoff_abs < month <= cutoff_abs + horizon:
            y[idx[cid]] = 1
    return y


# ---------------------------------------------------------------------------
# 通道体检：单变量 AUC + 95% 置信区间
# ---------------------------------------------------------------------------
def _bootstrap_auc_ci(y, score, n_boot=1000, seed=42):
    """候选池内 bootstrap 的 AUROC 95% 区间（固定 seed，可复现）。"""
    y = np.asarray(y, dtype=np.int64)
    score = np.asarray(score, dtype=np.float64)
    n = y.size
    auc = _safe_auc(y, score)
    if auc is None or n == 0:
        return {"auc": auc, "ci_low": None, "ci_high": None, "n_boot": 0}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(int(n_boot)):
        pick = rng.integers(0, n, n)
        a = _safe_auc(y[pick], score[pick])
        if a is not None:
            vals.append(a)
    if not vals:
        return {"auc": auc, "ci_low": None, "ci_high": None, "n_boot": 0}
    arr = np.asarray(vals)
    return {"auc": round(auc, 6), "ci_low": round(float(np.percentile(arr, 2.5)), 6),
            "ci_high": round(float(np.percentile(arr, 97.5)), 6), "n_boot": len(vals)}


def _safe_auc(y, score):
    if y.size == 0 or y.min() == y.max():
        return None
    return float(roc_auc_score(y, score))


def _raw_channel_scores(model):
    """五个特征的未加权原始分数（自身 / 路径 / 公司 / 行业 / kNN）。"""
    return {
        "self": model["features"][:, 0],
        "path": np.log1p(model["path_signal"]),
        "peer_company": model["peer_company_llr"],
        "peer_industry": model["peer_industry_llr"],
        "lookalike": model["lookalike_llr"],
    }


def channel_health(inputs: BankInputs, cfg: BankConfig, y, cand, model,
                   seed=42, n_boot=1000, null_raw=None):
    """回测通道体检：每条通道单独对标签的单变量 AUC 与 95% 置信区间。

    通道取的都是**未加权**的原始分数。``null_raw`` 是零对照变体的原始分数
    （关系打乱 / 归属打乱 / kNN 随机邻居），只报点估计，和主表并列。
    """
    idxs = np.nonzero(cand)[0]
    yy = np.asarray(y)[idxs]
    scores = _raw_channel_scores(model)

    out = []
    for key, label in CHANNEL_LABELS:
        ci = _bootstrap_auc_ci(yy, scores[key][idxs], n_boot=n_boot, seed=seed)
        auc, low, high = ci["auc"], ci["ci_low"], ci["ci_high"]
        if auc is None or low is None:
            status, note = "undefined", "标签或通道分数没有方差，算不出 AUC"
        elif low <= 0.5 <= high:
            status, note = "no_signal", NO_SIGNAL_NOTE
        elif high < 0.5:
            status, note = "negative", "单变量 AUC 显著低于 0.5：训练期方向为负，不能正向使用"
        else:
            status, note = "positive", ""
        nulls = {}
        if null_raw:
            for name, arrs in null_raw.items():
                if key not in arrs:
                    continue
                a = _safe_auc(yy, np.asarray(arrs[key])[idxs])
                nulls[name] = round(a, 6) if a is not None else None
        out.append({"channel": key, "label": label, "auc": auc,
                    "ci_low": low, "ci_high": high,
                    "crosses_random": low is not None and low <= 0.5 <= high,
                    "status": status, "note": note,
                    "n": int(yy.size), "n_pos": int(yy.sum()),
                    "null_auc": nulls})
    return out


def _subset_auc_table(y, raw, full, mask, seed, n_boot=500):
    """子群表：每条通道与全模型的 AUC + bootstrap 95% 区间。"""
    idx = np.nonzero(mask)[0]
    yy = np.asarray(y)[idx]
    if yy.size == 0 or yy.min() == yy.max():
        return {"n": int(yy.size), "n_pos": int(yy.sum()),
                "base_rate": round(float(yy.mean()), 4) if yy.size else 0.0,
                "channels": {}, "full": None}
    channels = {}
    for key, label in CHANNEL_LABELS:
        ci = _bootstrap_auc_ci(yy, raw[key][idx], n_boot=n_boot, seed=seed)
        channels[key] = {"label": label, **ci}
    full_ci = _bootstrap_auc_ci(yy, full[idx], n_boot=n_boot, seed=seed)
    return {"n": int(yy.size), "n_pos": int(yy.sum()),
            "base_rate": round(float(yy.mean()), 4),
            "channels": channels, "full": full_ci}


# 证据校准的展示名：名单页按"证据类型"显示命中率，不与通道体检的 AUC 混用
EVIDENCE_NAMES = {
    "self": "自身特征高于基线",
    "path": "家庭路径证据",
    "peer_company": "同公司证据",
    "peer_industry": "同行业证据",
    "lookalike": "相似人群证据（近邻已购率高于基线）",
}


def evidence_calibration(inputs: BankInputs, y, cand, model, raw=None):
    """回测窗口内，每类证据"出现时"的命中率、样本量与基线。

    口径：``fired = 该通道未加权原始分数 > 0``（即这条证据把候选人推到基线之上），
    命中率 = fired 的人里在评估窗口真的新买了的人占比；样本量 n 就是 fired 的人数。
    它回答的是"这类证据准不准"，不是"这条通道的排序能力"（后者看 AUROC）。
    没有回测标签时调用方必须显示"未回测，无校准"，不能拿别的数字顶替。
    """
    raw = _raw_channel_scores(model) if raw is None else raw
    idxs = np.nonzero(cand)[0]
    yy = np.asarray(y, dtype=np.int64)[idxs]
    base = float(yy.mean()) if yy.size else 0.0
    out = []
    for key, label in CHANNEL_LABELS:
        fired = np.asarray(raw[key], dtype=np.float64)[idxs] > 0
        n_fired = int(fired.sum())
        hits = int(yy[fired].sum())
        hit_rate = (hits / n_fired) if n_fired else None
        low, high = _wilson_interval(hits, n_fired) if n_fired else (None, None)
        out.append({
            "channel": key,
            "label": label,
            "evidence": EVIDENCE_NAMES.get(key, label),
            "n_fired": n_fired,
            "hits": hits,
            "hit_rate": round(hit_rate, 6) if hit_rate is not None else None,
            # Wilson 95% 区间：n 差别很大（2,862 与 11,595）时，倍数不能直接横比，
            # 要先看区间是否重叠
            "ci_low": round(low, 6) if low is not None else None,
            "ci_high": round(high, 6) if high is not None else None,
            "base_rate": round(base, 6),
            "lift": (round(hit_rate / base, 4)
                     if hit_rate is not None and base > 0 else None),
            "note": "" if n_fired else "回测窗口内没有出现该类正向证据，无法校准",
        })
    return {"n": int(yy.size), "n_pos": int(yy.sum()),
            "base_rate": round(base, 6), "channels": out}


def topk_hit_curve(y, scores, max_pct=50):
    """top-k 名单的累计命中数（1%…max_pct%），金额折算卡按触达比例取用。"""
    y = np.asarray(y, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    ys = y[np.argsort(-scores, kind="stable")]
    cum = np.cumsum(ys)
    n = int(ys.size)
    pcts, ks, hits = [], [], []
    for p in range(1, max_pct + 1):
        k = max(1, int(round(n * p / 100.0)))
        pcts.append(p)
        ks.append(int(k))
        hits.append(int(cum[k - 1]))
    return {"pcts": pcts, "k": ks, "hits": hits}


def cohort_breakdown(inputs: BankInputs, y, cand, model, raw=None):
    """每个 cohort 切面的回测口径：候选数、正例、基线与各类证据命中率。"""
    raw = _raw_channel_scores(model) if raw is None else raw
    masks = cohort_masks(inputs)
    out = []
    for key, label, desc in COHORT_OPTIONS:
        calib = evidence_calibration(inputs, y, cand & masks[key], model, raw=raw)
        out.append({"key": key, "label": label, "description": desc, **calib})
    return out


# ---------------------------------------------------------------------------
# 组内评测：同群通道在"同一家公司/同一个行业内部"能不能排出先后
# ---------------------------------------------------------------------------
def _wilson_interval(k, n, z=1.96):
    """二项比例的 Wilson 区间（小样本比正态近似稳，n 不同也能横向比）。"""
    n = int(n)
    k = int(k)
    if n <= 0:
        return None, None
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def within_group_auc(y, score, groups):
    """只在同一个组织内部比较正负例的 AUROC（跨组不配对），并列记 0.5。

    这是"客户经理手上是一份公司/行业名单，要在这批人里挑下一个"的直接指标：
    全局 AUROC 测的是"行业 A 的人比行业 B 的人更爱买"，组内 AUROC 才测
    "同组里能不能分出谁更可能买"。按每组正负例对数（n_pos × n_neg）加权汇总。

    同群通道在组内是常数（见 :func:`compute_peer_channel` 的 leave-one-out），
    因此它的组内 AUROC 恒为 0.5；全模型因为自身/路径/kNN 有组内差异，会给出
    真正可用的组内排序能力。
    """
    y = np.asarray(y, dtype=np.int64)
    score = np.asarray(score, dtype=np.float64)
    groups = np.asarray(groups, dtype=object)
    num = 0.0
    den = 0
    used = 0
    total_groups = 0
    for g in np.unique(groups):
        if str(g) == "":
            continue
        total_groups += 1
        mask = groups == g
        yy = y[mask]
        if yy.size < 2 or yy.min() == yy.max():
            continue
        n_pos = int(yy.sum())
        n_neg = int(yy.size - n_pos)
        auc = float(roc_auc_score(yy, score[mask]))
        num += auc * n_pos * n_neg
        den += n_pos * n_neg
        used += 1
    return {
        "auc": round(num / den, 6) if den else None,
        "pairs": int(den),
        "n_groups": int(total_groups),
        "n_groups_scored": int(used),
    }


def primary_group_keys(inputs: BankInputs, kind, idx):
    """候选人在该 org_type 下的主归属（多重归属时取排序后第一个）。

    返回 ``(keys, n_unassigned)``；没有该类型归属的人 key 为空串，不参与组内比较。
    """
    keys = []
    n_unassigned = 0
    for i in idx:
        orgs = sorted({k[1] for k in inputs.memberships[i] if k[0] == kind})
        if orgs:
            keys.append(orgs[0])
        else:
            keys.append("")
            n_unassigned += 1
    return np.asarray(keys, dtype=object), int(n_unassigned)


ORG_KIND_LABELS = {"company": "同公司", "industry": "同行业"}


def group_auc_table(inputs: BankInputs, y, cand, model, raw=None,
                    kinds=("company", "industry")):
    """按公司 / 行业分组的组内 AUROC：每条通道 + 全模型。

    这里不改任何通道定义，只补一个"同组内部排序"的评测口径；它回答的是
    "把范围缩到一家公司/一个行业之后，这份名单还能不能分出先后"。
    """
    raw = _raw_channel_scores(model) if raw is None else raw
    idxs = np.nonzero(cand)[0]
    yy = np.asarray(y, dtype=np.int64)[idxs]
    out = []
    for kind in kinds:
        keys, n_unassigned = primary_group_keys(inputs, kind, idxs)
        rec = {"kind": kind, "label": ORG_KIND_LABELS[kind],
               "n_candidates": int(idxs.size), "n_unassigned": n_unassigned,
               "n_groups": int(len({k for k in keys if k})), "channels": {}}
        for key, _ in CHANNEL_LABELS:
            rec["channels"][key] = within_group_auc(yy, raw[key][idxs], keys)
        rec["full"] = within_group_auc(yy, model["score"][idxs], keys)
        out.append(rec)
    return out


def _future_adopt_month(frames, target_product, cutoff_abs, horizon):
    """评估窗口内新买目标产品的绝对月份；没买记 -1（供"提前量"用）。"""
    hold = frames["holdings"]
    ids = frames["customers"]["customer_id"].map(_s).tolist()
    idx = {cid: i for i, cid in enumerate(ids)}
    month = np.full(len(ids), -1, dtype=np.int64)
    for _, row in hold.iterrows():
        prod = _s(row.get("product_id") if "product_id" in row else row.get("product"))
        role = _s(row.get("role")) or "holder"
        if prod != str(target_product) or role != "policyholder":
            continue
        cid = _s(row.get("customer_id"))
        m = parse_month(row.get("start_date"))
        if cid in idx and m is not None and cutoff_abs < m <= cutoff_abs + horizon:
            j = idx[cid]
            if month[j] < 0 or m < month[j]:
                month[j] = m
    return month


LEAD_TIME_BUCKETS = ((1, 3), (4, 6), (7, 9), (10, 12))


def lead_time_breakdown(y, adopt_month, scores, cutoff_abs, pcts=(5, 10)):
    """名单的"提前量"：命中的是马上要买的人，还是第 11 个月才买的人。

    - ``hits_by_bucket``：top-k 名单里命中的客户，按"距切点第几个月购买"分段的命中数；
    - ``capture_by_bucket``：分段召回 —— 该段的所有正例里有多少被 top-k 覆盖；
    - ``share_lead_ge6``：命中者中购买发生在第 6 个月及以后的占比（提前量 ≥6 个月）。
    """
    y = np.asarray(y, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    adopt = np.asarray(adopt_month, dtype=np.int64)
    n = int(y.size)
    months = np.where(adopt >= 0, adopt - int(cutoff_abs), -1)
    out = []
    order = np.argsort(-scores, kind="stable")
    for pct in pcts:
        k = max(1, int(round(n * pct / 100.0)))
        top = order[:k]
        hit = top[y[top] == 1]
        hit_m = months[hit]
        hits_by = []
        capture_by = []
        for lo, hi in LEAD_TIME_BUCKETS:
            in_bucket = (months >= lo) & (months <= hi) & (y == 1)
            n_pos_bucket = int(in_bucket.sum())
            n_hit = int(((hit_m >= lo) & (hit_m <= hi)).sum())
            hits_by.append({"bucket": f"{lo}-{hi}", "hits": n_hit})
            capture_by.append({
                "bucket": f"{lo}-{hi}", "n_pos": n_pos_bucket, "hits": n_hit,
                "capture": round(n_hit / n_pos_bucket, 6) if n_pos_bucket else None,
            })
        out.append({
            "pct": int(pct), "k": int(k), "hits": int(hit.size),
            "hits_by_bucket": hits_by, "capture_by_bucket": capture_by,
            "share_lead_ge6": round(float((hit_m >= 6).mean()), 6) if hit.size else None,
        })
    return out


def stratified_auc(y, raw, full, self_score, lookalike_random=None, n_bins=5):
    """按自身通道分数分位分层：kNN 的增量是在"自身弱"的人身上，还是平均为零。

    全样本平均会稀释 kNN 的价值——自身特征完整的人本来就排得好，kNN 加不了分。
    这里把候选池按 ``self_score`` 等频分成 ``n_bins`` 层，逐层算各通道与全模型的
    AUC，并给出"全模型 − 自身"与"kNN − 随机邻居"的层内差值。
    """
    y = np.asarray(y, dtype=np.int64)
    full = np.asarray(full, dtype=np.float64)
    self_score = np.asarray(self_score, dtype=np.float64)
    order = np.argsort(self_score, kind="stable")
    bins = []
    for b in range(int(n_bins)):
        lo = int(round(b * order.size / n_bins))
        hi = int(round((b + 1) * order.size / n_bins))
        part = order[lo:hi]
        if part.size == 0:
            continue
        yy = y[part]
        rec = {"bin": b + 1, "n": int(part.size), "n_pos": int(yy.sum()),
               "self_low": round(float(self_score[part].min()), 6),
               "self_high": round(float(self_score[part].max()), 6),
               "auc": {}, "full_minus_self": None, "knn_minus_random": None}
        for key, _ in CHANNEL_LABELS:
            rec["auc"][key] = _safe_auc(yy, np.asarray(raw[key])[part])
        rec["auc"]["full"] = _safe_auc(yy, full[part])
        if rec["auc"]["self"] is not None and rec["auc"]["full"] is not None:
            rec["full_minus_self"] = round(rec["auc"]["full"] - rec["auc"]["self"], 6)
        if lookalike_random is not None and rec["auc"]["lookalike"] is not None:
            rand = _safe_auc(yy, np.asarray(lookalike_random)[part])
            if rand is not None:
                rec["knn_minus_random"] = round(rec["auc"]["lookalike"] - rand, 6)
        bins.append(rec)
    return {"by": "self_llr", "n_bins": int(n_bins), "bins": bins}


def _family_components(inputs: BankInputs):
    """把成年客户并成家庭：夫妻单据（联名账户/共同借款）+ 共同监护同一个孩子。"""
    n = inputs.n
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    child_parents = {}
    for rec in inputs.rel_rows:
        u, v, rt = rec["u"], rec["v"], rec["rel_type"]
        if rt in ("joint_account", "co_borrower"):
            if inputs.eligible[u] and inputs.eligible[v]:
                union(u, v)
        elif rt in ("guardian", "policyholder_insured"):
            if inputs.eligible[u] and not inputs.eligible[v]:
                p, c = u, v
            elif inputs.eligible[v] and not inputs.eligible[u]:
                p, c = v, u
            else:
                continue
            if inputs.age(c) < 18:
                child_parents.setdefault(p, set()).add(c)
    by_child = {}
    for p, kids in child_parents.items():
        for c in kids:
            by_child.setdefault(c, []).append(p)
    for ps in by_child.values():
        for q in ps[1:]:
            union(ps[0], q)

    comps = {}
    for i in range(n):
        if inputs.eligible[i]:
            comps.setdefault(find(i), []).append(i)
    return comps, find


def family_task(inputs: BankInputs, frames, cutoff_abs, horizon, target_product,
                raw, full, seed=42, n_boot=500):
    """父母给孩子买目标产品：家庭级候选、家庭级标签。

    * 候选 = 有未成年子女的家庭；决策人取收入档最高的家长（并列取客户号最小）。
    * 标签 = 未来 ``horizon`` 个月内该家庭新增一份以未成年子女为被保人的目标产品
      保单；用 holdings 的 ``policy_id`` 连投保人 - 被保人得到。
    * 已经给孩子买过目标产品的家庭从候选池剔除（与个体任务的"未持有"口径一致）。
    """
    comps, find = _family_components(inputs)
    birth = {p["customer_id"]: p["birth_year"] for p in inputs.people}
    policies = {}
    for row in frames["holdings"].itertuples(index=False):
        pid = _s(getattr(row, "policy_id", ""))
        if not pid:
            continue
        policies.setdefault(pid, []).append(row)

    covered, events = set(), set()
    for roles in policies.values():
        holders = [r for r in roles if (_s(getattr(r, "role", "")) == "policyholder")]
        insured = [r for r in roles if (_s(getattr(r, "role", "")) == "insured")]
        if not holders or not insured:
            continue
        h = holders[0]
        prod = _s(getattr(h, "product_id", getattr(h, "product", "")))
        if prod != str(target_product):
            continue
        h_cid = _s(getattr(h, "customer_id", ""))
        c_cid = _s(getattr(insured[0], "customer_id", ""))
        if h_cid not in inputs.index or c_cid not in inputs.index:
            continue
        month = parse_month(getattr(h, "start_date", None))
        if month is None or c_cid not in birth:
            continue
        if month // 12 - birth[c_cid] >= 18:      # 被保人不是未成年子女
            continue
        root = find(inputs.index[h_cid])
        if month <= cutoff_abs:
            covered.add(root)
        elif month <= cutoff_abs + horizon:
            events.add(root)

    rows, labels = [], []
    for root, members in comps.items():
        parents = [i for i in members if inputs.has_minor_child[i]]
        if not parents or root in covered:
            continue
        decision = min(parents, key=lambda i: (-inputs.people[i]["income_band"], i))
        rows.append(decision)
        labels.append(1 if root in events else 0)
    idx = np.asarray(rows, dtype=np.int64)
    yy = np.asarray(labels, dtype=np.int64)
    if idx.size == 0 or yy.min() == yy.max():
        return {"n": int(idx.size), "n_pos": int(yy.sum()) if yy.size else 0,
                "base_rate": round(float(yy.mean()), 4) if yy.size else 0.0,
                "channels": {}, "full": None}
    channels = {}
    for key, label in CHANNEL_LABELS:
        ci = _bootstrap_auc_ci(yy, raw[key][idx], n_boot=n_boot, seed=seed)
        channels[key] = {"label": label, **ci}
    full_ci = _bootstrap_auc_ci(yy, full[idx], n_boot=n_boot, seed=seed)
    return {"n": int(idx.size), "n_pos": int(yy.sum()),
            "base_rate": round(float(yy.mean()), 4),
            "channels": channels, "full": full_ci,
            "decision_makers": [inputs.ids[i] for i in idx[:20]]}


def evaluate(cfg: BankConfig, seed=42, null_controls=True, frames=None):
    """时间切分评测：训练窗口定权重，评估窗口只验一次。

    * 训练快照 = ``cutoff - horizon``（默认 12 个月，与评估窗口等长）；训练标签 =
      ``(cutoff - horizon, cutoff]`` 内的新增持有（流量，而不是存量客户），这样权重
      学的是"未来会不会买"。
    * 评估快照 = ``cutoff``；标签 = ``(cutoff, cutoff+horizon]`` 内的新增持有。
    * 特征只用快照之前的关系 / 归属 / 持有记录。
    """
    import time
    frames = read_tables(cfg) if frames is None else frames
    all_months = []
    for key, col in (("relations", "ts"), ("affiliations", "start_date"),
                     ("holdings", "start_date")):
        if col in frames[key].columns:
            all_months.extend([m for m in frames[key][col].map(parse_month).tolist()
                               if m is not None])
    max_month = max(all_months) if all_months else 2024 * 12
    horizon = int(cfg.horizon_months)
    cutoff_abs = parse_month(cfg.as_of) if cfg.as_of else max_month - horizon
    # 训练/评估都用 12 个月新增标签，只错开一年：训练快照更靠近评估期，
    # 相似人群通道的"已购者"池才有足够存量（训练太早会只剩少量已购者，
    # kNN 近邻已购率全是噪声，权重会学成负数）。
    train_horizon = horizon
    train_abs = cutoff_abs - horizon
    train_cfg = dataclasses.replace(cfg, as_of=month_label_abs(train_abs))
    eval_cfg = dataclasses.replace(cfg, as_of=month_label_abs(cutoff_abs))

    y_train = _future_labels(frames, cfg.target_product, train_abs, train_horizon)
    y_future = _future_labels(frames, cfg.target_product, cutoff_abs, horizon)

    timing = {}
    t0 = time.perf_counter()
    inp_tr = load_bank_inputs(train_cfg, frames)
    timing["load_train"] = round(time.perf_counter() - t0, 2)
    t0 = time.perf_counter()
    fitted = fit_model(inp_tr, train_cfg, y=y_train)
    timing["fit_train"] = round(time.perf_counter() - t0, 2)
    t0 = time.perf_counter()
    inp_ev = load_bank_inputs(eval_cfg, frames)
    timing["load_eval"] = round(time.perf_counter() - t0, 2)
    t0 = time.perf_counter()
    applied = apply_model(inp_ev, eval_cfg, fitted)
    timing["apply_eval"] = round(time.perf_counter() - t0, 2)

    inputs, model = inp_ev, applied
    cand = candidate_mask(inputs)
    y = y_future[cand]
    idxs = np.nonzero(cand)[0]

    def metrics(scores):
        return lift_metrics(y, np.asarray(scores, dtype=np.float64), pcts=(1, 5, 10))

    def inactive():
        """权重被置零的通道本轮不参与打分：如实报"不参与"，不输出反序 AUC。"""
        out = {"n_eval": int(y.size), "n_pos": int(y.sum()),
               "base_rate": round(float(y.mean()), 6) if y.size else 0.0,
               "auroc": None, "ap": None, "active": False, "note": CHANNEL_ZERO_NOTE}
        for p in (1, 5, 10):
            out[f"precision_{p}"] = None
            out[f"lift_{p}"] = None
            out[f"hits_{p}"] = None
            out[f"k_{p}"] = max(1, int(round(y.size * p / 100.0))) if y.size else 0
        return out

    def channel_arm(weight, scores):
        if weight <= 0:
            return inactive()
        out = metrics(scores)
        out["active"] = True
        out["note"] = ""
        return out

    def arm_set(inp, mod, tag=""):
        w = mod["weights"]
        z = mod["z"][idxs]
        c_self = w["self"] * z[:, 0]
        c_path = w["path"] * z[:, 1]
        c_pc = w["peer_company"] * z[:, 2]
        c_pi = w["peer_industry"] * z[:, 3]
        c_lk = w["lookalike"] * z[:, 4]
        deg = np.asarray([len(inp.adj[i]) for i in idxs], dtype=np.float64)
        out = {
            "random": metrics(np.random.default_rng(seed).random(idxs.size)),
            "degree_only": metrics(deg),
            "self_only": metrics(c_self),
            "path_only": channel_arm(w["path"], c_path),
            "peer_company_only": channel_arm(w["peer_company"], c_pc),
            "peer_industry_only": channel_arm(w["peer_industry"], c_pi),
            "lookalike_only": channel_arm(w["lookalike"], c_lk),
            "peer_only": channel_arm(w["peer_company"] + w["peer_industry"], c_pc + c_pi),
            "full": metrics(mod["score"][idxs]),
        }
        # 旧 UI / 旧报告的兼容别名：group_only / org_only = 同群采纳两条合并后的臂
        out["group_only"] = out["peer_only"]
        out["org_only"] = out["peer_only"]
        if tag:
            return {f"{k}_{tag}": v for k, v in out.items()}
        return out

    arms = arm_set(inputs, model)
    raw = _raw_channel_scores(model)

    null_raw = {}
    if null_controls:
        t0 = time.perf_counter()
        # 关系打乱：家庭路径应塌到随机，同群采纳应基本不变
        sh_rel = dict(frames)
        sh_rel["relations"] = shuffle_relation_table(frames["relations"], seed=seed + 1)
        inp_r = load_bank_inputs(eval_cfg, sh_rel)
        fit_r = fit_model(load_bank_inputs(train_cfg, sh_rel), train_cfg, y=y_train)
        mod_r = apply_model(inp_r, eval_cfg, fit_r)
        arms.update(_rename_arms(arm_set(inp_r, mod_r), "relations_shuffled"))
        null_raw["relations_shuffled"] = _raw_channel_scores(mod_r)

        # 组织归属打乱：同群采纳应塌到随机，路径应基本不变
        sh_aff = dict(frames)
        sh_aff["affiliations"] = shuffle_membership_table(frames["affiliations"], seed=seed + 2)
        inp_a = load_bank_inputs(eval_cfg, sh_aff)
        fit_a = fit_model(load_bank_inputs(train_cfg, sh_aff), train_cfg, y=y_train)
        mod_a = apply_model(inp_a, eval_cfg, fit_a)
        arms.update(_rename_arms(arm_set(inp_a, mod_a), "affiliations_shuffled"))
        null_raw["affiliations_shuffled"] = _raw_channel_scores(mod_a)
        timing["null_controls"] = round(time.perf_counter() - t0, 2)

    # 相似人群零对照：邻居数仍为 K，但随机选人
    t0 = time.perf_counter()
    lk_rand, _, _ = compute_lookalike_channel(inputs, eval_cfg,
                                              random_neighbors=True, seed=seed + 3)
    null_raw["lookalike_random_neighbors"] = {"lookalike": lk_rand}
    lk_idx = lk_rand[idxs]
    arms["lookalike_only_random_neighbors"] = channel_arm(
        model["weights"]["lookalike"], lk_idx)
    lk_arrs = dict(raw)
    lk_arrs["lookalike"] = lk_rand
    arms["full_lookalike_random_neighbors"] = metrics(
        _score_from_arrays(model, inputs, lk_arrs)[idxs])
    timing["lookalike_random"] = round(time.perf_counter() - t0, 2)

    for m in arms.values():
        m.setdefault("active", True)
        m.setdefault("note", "")

    t0 = time.perf_counter()
    health = channel_health(inputs, eval_cfg, y_future, cand, model,
                            seed=seed, n_boot=1000, null_raw=null_raw)
    timing["channel_health"] = round(time.perf_counter() - t0, 2)

    # 子群 1：没有任何亲属关系边（不含 shared_address）的候选人
    no_kin = cand & ~kinship_nodes(inputs)
    t0 = time.perf_counter()
    sub_no_kin = _subset_auc_table(y_future, raw, model["score"], no_kin,
                                   seed=seed, n_boot=500)
    timing["subgroup_no_kinship"] = round(time.perf_counter() - t0, 2)

    # 子群 2：父母给孩子买（家庭任务）
    t0 = time.perf_counter()
    family = family_task(inputs, frames, cutoff_abs, horizon, cfg.target_product,
                         raw, model["score"], seed=seed, n_boot=500)
    if null_controls:
        family["nulls"] = {}
        for name in ("relations_shuffled", "affiliations_shuffled"):
            arrs = null_raw.get(name)
            if not arrs:
                continue
            fam_null = family_task(inputs, frames, cutoff_abs, horizon,
                                   cfg.target_product, arrs,
                                   _score_from_arrays(model, inputs, arrs),
                                   seed=seed, n_boot=0)
            family["nulls"][name] = {"full": fam_null["full"],
                                     "channels": fam_null["channels"]}
        lk_arrs = dict(raw)
        lk_arrs["lookalike"] = lk_rand
        fam_rand = family_task(inputs, frames, cutoff_abs, horizon,
                               cfg.target_product, lk_arrs,
                               _score_from_arrays(model, inputs, lk_arrs),
                               seed=seed, n_boot=0)
        family["nulls"]["lookalike_random_neighbors"] = {
            "full": fam_rand["full"], "channels": fam_rand["channels"]}
    timing["subgroup_family"] = round(time.perf_counter() - t0, 2)

    # 证据校准（名单页直接展示）：每类证据"出现时"的命中率 / 样本量 / 基线
    t0 = time.perf_counter()
    calibration = evidence_calibration(inputs, y_future, cand, model, raw=raw)
    cohorts = cohort_breakdown(inputs, y_future, cand, model, raw=raw)
    timing["evidence_calibration"] = round(time.perf_counter() - t0, 2)

    # 组内评测：把范围缩到一家公司/一个行业后，各通道还能不能排出先后
    t0 = time.perf_counter()
    within = group_auc_table(inputs, y_future, cand, model, raw=raw)
    raw_cand = {key: np.asarray(val)[idxs] for key, val in raw.items()}
    stratified = stratified_auc(y, raw_cand, model["score"][idxs],
                                raw_cand["self"], lookalike_random=lk_rand[idxs])
    timing["within_group"] = round(time.perf_counter() - t0, 2)

    # 提前量：命中的是马上要买的人，还是第 11 个月才买的人
    t0 = time.perf_counter()
    adopt_months = _future_adopt_month(frames, cfg.target_product, cutoff_abs, horizon)[cand]
    lead = {
        "window": f"{month_label_abs(cutoff_abs)} 之后 1–{horizon} 个月",
        "full": lead_time_breakdown(y, adopt_months, model["score"][idxs], cutoff_abs),
        "self_only": lead_time_breakdown(
            y, adopt_months, model["weights"]["self"] * model["z"][idxs, 0], cutoff_abs),
    }
    timing["lead_time"] = round(time.perf_counter() - t0, 2)

    # 金额折算卡的数据：top-k 名单的累计命中数（全模型 vs 只看自身特征）
    uplift = {
        "n_eval": int(idxs.size),
        "n_pos": int(y.sum()),
        "full": topk_hit_curve(y, model["score"][idxs]),
        "self_only": topk_hit_curve(y, model["weights"]["self"] * model["z"][idxs, 0]),
    }

    w = model["weights"]
    return {
        "cutoff": month_label_abs(cutoff_abs),
        "train_cutoff": month_label_abs(train_abs),
        "horizon_months": horizon,
        "target_product": cfg.target_product,
        "n_eval": int(idxs.size),
        "n_pos": int(y.sum()),
        "n_covered_excluded": int((inputs.covered_insured & inputs.eligible
                                   & ~inputs.holders).sum()),
        "base_rate": round(float(y.mean()), 6) if idxs.size else 0.0,
        "arms": arms,
        "channel_health": health,
        "channels": {"weights": w,
                     "weights_raw": model.get("weights_raw", dict(w)),
                     "status": model.get("channel_status", {}),
                     "intercept": round(model["intercept"], 6),
                     "base_rate": round(model["base_rate"], 6)},
        "subgroups": {
            "no_kinship": sub_no_kin,
            "family_task": family,
        },
        "evidence_calibration": calibration,
        "cohorts": cohorts,
        "within_group": within,
        "stratified": stratified,
        "lead_time": lead,
        "uplift_curve": uplift,
        "family_stage_source": inputs.family_stage_source,
        "timing": timing,
        "diagnostics": diagnostics(inputs, eval_cfg, model),
        "null_controls": {
            "relations_shuffled": "同一 rel_type 内随机重连 dst，保度数/类型/时间",
            "affiliations_shuffled": "同一 org_type 内随机置换 customer_id，保组织规模",
            "lookalike_random_neighbors": "邻居数仍为 K，随机选人（保度）",
        },
    }


def _rename_arms(arms, tag):
    keys = ("full", "path_only", "peer_company_only", "peer_industry_only",
            "peer_only", "group_only", "org_only", "lookalike_only")
    return {f"{k}_{tag}": arms[k] for k in keys if k in arms}


def _score_from_arrays(model, inputs, raw):
    """用给定通道原始分数重建全模型分数（零对照子群用）。"""
    feats = np.column_stack([
        model["features"][:, 0],
        raw["path"],
        raw["peer_company"],
        raw["peer_industry"],
        raw["lookalike"],
    ]).astype(np.float64)
    mu = feats[inputs.eligible].mean(axis=0)
    sd = feats[inputs.eligible].std(axis=0)
    sd[sd < 1e-9] = 1.0
    z = np.clip((feats - mu) / sd, -3.0, 3.0)
    wv = np.asarray([model["weights"][k] for k in CHANNEL_KEYS])
    return _expit(z @ wv + model["intercept"])


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_weights(text):
    out = {}
    if not text:
        return out
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"关系权重格式应为 type=value，收到 {part}")
        k, v = part.split("=", 1)
        out[k.strip()] = float(v)
    return out


def add_mine_arguments(p):
    p.add_argument("--customers", required=True)
    p.add_argument("--relations", required=True)
    p.add_argument("--affiliations", required=True)
    p.add_argument("--holdings", required=True)
    p.add_argument("--target-product", default="INS_CI")
    p.add_argument("--out-dir", default="out")
    p.add_argument("--as-of", default=None, help="最晚可用日期，如 2023-12")
    p.add_argument("--max-hops", type=int, default=2)
    p.add_argument("--hop-decay", type=float, default=0.5)
    p.add_argument("--prior-strength", type=float, default=20.0)
    p.add_argument("--role-weights", default=None, help="type=value，逗号分隔")
    p.add_argument("--allow-unknown-rel-types", action="store_true",
                   help="宽松模式：未登记的 rel_type 不报错，按兜底权重 0.3 进路径通道，"
                        "并在体检结果的 rel_type_check 里列出清单与占比")
    p.add_argument("--allow-unknown-holding-roles", action="store_true",
                   help="宽松模式：未登记的 holdings.role 不报错，保留原有非目标角色语义，"
                        "并在体检结果的 holdings_role_check 里列出清单与占比")
    p.add_argument("--allow-unknown-org-types", action="store_true",
                   help="宽松模式：未登记的 affiliations.org_type 不报错，跳过这些行，"
                        "并在体检结果的 org_type_check 里列出清单与占比")
    p.add_argument("--max-explain", type=int, default=500)
    p.add_argument("--top-paths", type=int, default=3)
    p.add_argument("--lookalike-k", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--evaluate", action="store_true", help="跑时间切分 + 零对照评测")
    return p


def cfg_from_args(args) -> BankConfig:
    return BankConfig(
        customers=args.customers,
        relations=args.relations,
        affiliations=args.affiliations,
        holdings=args.holdings,
        target_product=args.target_product,
        out_dir=args.out_dir,
        as_of=args.as_of,
        max_hops=args.max_hops,
        hop_decay=args.hop_decay,
        prior_strength=args.prior_strength,
        role_weights={**BANK_ROLE_WEIGHTS, **parse_weights(args.role_weights)},
        strict_rel_types=not args.allow_unknown_rel_types,
        strict_holdings_roles=not args.allow_unknown_holding_roles,
        strict_org_types=not args.allow_unknown_org_types,
        max_explain=args.max_explain,
        top_paths=args.top_paths,
        lookalike_k=args.lookalike_k,
        seed=args.seed,
    )


def main(argv=None):
    args = add_mine_arguments(argparse.ArgumentParser(description="银行四表四条通道挖掘")).parse_args(argv)
    cfg = cfg_from_args(args)
    if args.evaluate:
        res = evaluate(cfg, seed=args.seed)
        os.makedirs(cfg.out_dir, exist_ok=True)
        with open(os.path.join(cfg.out_dir, "evaluation.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        for arm, m in res["arms"].items():
            print(f"{arm:>26}  AUROC={m['auroc']:.4f}  Lift@5%={m['lift_5']:.2f}")
        return res
    return run(cfg)


if __name__ == "__main__":
    main()
