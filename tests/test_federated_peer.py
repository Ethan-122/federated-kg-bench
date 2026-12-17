"""同群联邦（客户挖掘线）：切分不重叠、计数合并等价、隐私边界、统计量重载。

这一组测试不跑真实业务量级：用一份 60 人的手写四表，验证"只交换 (n, h)"这条协议
本身的性质——两家的客户不重叠、合并计数与合并明细逐位相等、载荷里没有客户号、
组内"谁买了"重排后载荷不变。性能数字由 `experiments/federated_peer` 负责。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fkgb.config import BankConfig
from fkgb.mining.bank import compute_peer_channel, load_bank_inputs, read_tables
from fkgb.mining.federated import (build_payload, local_group_counts, merge_counts,
                                   run, split_institutions, within_group_shuffle_stable)

AS_OF = "2023-12"
CUTOFF_ABS = 2023 * 12 + 11


def _write_fixture(tmp_path):
    """6 家公司 / 3 个行业 / 60 人；近 12 个月新单与未来新单都按组分布。"""
    rows = []
    for i in range(1, 61):
        age = 24 + (i * 7) % 46          # 24–69
        rows.append({
            "customer_id": f"C{i:03d}",
            "birth_year": 2023 - age,
            "gender": "M" if i % 2 else "F",
            "city": ["上海", "杭州"][i % 2],
            "occupation": ["金融", "制造", "教育"][i % 3],
            "income_band": 1 + i % 8,
            "aum_band": 1 + (i * 3) % 8,
            "open_date": "2015-01",
            "has_minor_child": 1 if i % 3 == 0 else 0,
            "n_minor_children": 1 if i % 3 == 0 else 0,
            "youngest_child_age": 6 if i % 3 == 0 else -1,
        })
    cust = pd.DataFrame(rows)

    # 公司：ORG1..ORG6 轮转，每 5 人抽一个无在岗公司（退休/无雇主关系）
    aff = []
    for i in range(1, 61):
        if i % 11 == 0:
            continue
        org = f"ORG{1 + (i % 6)}"
        aff.append({"customer_id": f"C{i:03d}", "org_type": "company",
                    "org_id": org, "start_date": "2018-01", "end_date": ""})
        ind = ["IND_A", "IND_B", "IND_C"][i % 3]
        aff.append({"customer_id": f"C{i:03d}", "org_type": "industry",
                    "org_id": ind, "start_date": "2018-01", "end_date": ""})
    aff = pd.DataFrame(aff)

    hold = []
    for i in range(1, 61):
        cid = f"C{i:03d}"
        if i % 4 == 0:      # 近 12 个月新单（同群通道的 h）
            hold.append({"customer_id": cid, "product_id": "INS_CI", "role": "policyholder",
                         "amount": 5000, "start_date": "2023-06", "policy_id": f"P{i:03d}"})
        elif i % 5 == 0:    # 评估窗内的未来新单（标签）
            hold.append({"customer_id": cid, "product_id": "INS_CI", "role": "policyholder",
                         "amount": 5000, "start_date": "2024-05", "policy_id": f"F{i:03d}"})
        elif i % 7 == 0:    # 更早的存量持有（不进近 12 个月）
            hold.append({"customer_id": cid, "product_id": "INS_CI", "role": "policyholder",
                         "amount": 5000, "start_date": "2021-03", "policy_id": f"O{i:03d}"})
        if i % 6 == 0:
            hold.append({"customer_id": cid, "product_id": "INS_MED", "role": "policyholder",
                         "amount": 900, "start_date": "2022-01", "policy_id": f"M{i:03d}"})
    hold = pd.DataFrame(hold)

    rel = pd.DataFrame([
        {"src": "C001", "dst": "C002", "rel_type": "joint_account", "basis": "联名账户",
         "ts": "2022-01"},
        {"src": "C003", "dst": "C004", "rel_type": "joint_account", "basis": "联名账户",
         "ts": "2022-01"},
        {"src": "C005", "dst": "C006", "rel_type": "co_borrower", "basis": "共同借款",
         "ts": "2022-03"},
    ])

    tmp_path.mkdir(parents=True, exist_ok=True)
    cust.to_csv(tmp_path / "customers.csv", index=False, encoding="utf-8-sig")
    rel.to_csv(tmp_path / "relations.csv", index=False, encoding="utf-8-sig")
    aff.to_csv(tmp_path / "affiliations.csv", index=False, encoding="utf-8-sig")
    hold.to_csv(tmp_path / "holdings.csv", index=False, encoding="utf-8-sig")
    return tmp_path


@pytest.fixture()
def fixture_dir(tmp_path):
    return _write_fixture(tmp_path / "bank")


def test_split_disjoint_complete_and_deterministic(fixture_dir):
    frames = read_tables(BankConfig(
        customers=str(fixture_dir / "customers.csv"),
        relations=str(fixture_dir / "relations.csv"),
        affiliations=str(fixture_dir / "affiliations.csv"),
        holdings=str(fixture_dir / "holdings.csv"),
    ))
    split = split_institutions(frames, AS_OF)
    assign = split["assign"]
    ids = [str(c) for c in frames["customers"]["customer_id"]]
    a = {c for c, v in assign.items() if v == "A"}
    b = {c for c, v in assign.items() if v == "B"}

    assert not (a & b)                       # 两家的客户不重叠
    assert a | b == set(ids)                 # 每个客户恰好一家
    assert len(a) + len(b) == len(ids)
    # 同一份数据重复切分，结果一致（确定性规则，不依赖随机数）
    assert split_institutions(frames, AS_OF)["assign"] == assign
    # 大雇主条线的公司数不多于另一家
    assert split["n_large_companies"] < split["n_companies"]


def test_counts_merge_equals_pooled_detail(fixture_dir):
    result = run(fixture_dir, as_of=AS_OF, n_boot=20)
    eq = result["equivalence"]
    assert eq["merged_counts_equal_pooled_counts"] is True
    assert eq["merged_base_equal_pooled_base"] is True
    assert eq["candidate_union_equals_pooled"] is True
    # 只换计数的 B 与合并明细的 C 逐位相等（同群通道的充分统计量就是 (n, h)）
    assert eq["max_abs_score_diff_B_vs_C"] == {"company": 0.0, "industry": 0.0, "combined": 0.0}
    overlap = result["split"]["overlap"]
    assert overlap["intersection"] == 0
    assert overlap["union"] == overlap["n_a"] + overlap["n_b"]


def test_company_groups_intact_industry_groups_span_institutions(fixture_dir):
    result = run(fixture_dir, as_of=AS_OF, n_boot=20)
    frag = result["fragmentation"]
    for inst in ("A", "B"):
        company = frag["company"][inst]
        # 按雇主切分：每家持有的公司组都是完整的
        assert company["groups_with_all_members"] == company["groups_visible"]
        # 行业组跨两家：没有任何一家拿到某个行业的全部成员
        assert frag["industry"][inst]["groups_with_all_members"] < frag["industry"][inst]["groups_pooled"]


def test_payload_contains_only_counts(fixture_dir):
    result = run(fixture_dir, as_of=AS_OF, n_boot=20)
    audit = result["exchange"]["audit"]
    assert audit["customer_ids_leaked"] == 0
    assert audit["all_numeric_fields_are_ints"] is True
    assert audit["keys_are_org_ids_only"] is True
    payload = result["exchange"]["payload"]
    for item in payload:
        assert set(item) == {"client", "n_eligible", "n_recent", "groups"}
        for kind in ("company", "industry"):
            for pair in item["groups"][kind].values():
                assert len(pair) == 2 and all(isinstance(v, int) for v in pair)
    assert audit["bytes"] < sum(result["exchange"]["detail_table_bytes"].values())


def test_within_group_shuffle_keeps_counts(fixture_dir):
    frames = read_tables(BankConfig(
        customers=str(fixture_dir / "customers.csv"),
        relations=str(fixture_dir / "relations.csv"),
        affiliations=str(fixture_dir / "affiliations.csv"),
        holdings=str(fixture_dir / "holdings.csv"),
        as_of=AS_OF,
    ))
    cfg = BankConfig(customers="", relations="", affiliations="", holdings="", as_of=AS_OF)
    inputs = load_bank_inputs(cfg, frames)
    for kind in ("company", "industry"):
        assert within_group_shuffle_stable(inputs, kind, seed=0) is True


def test_peer_channel_stats_override_matches_local_stats(fixture_dir):
    frames = read_tables(BankConfig(
        customers=str(fixture_dir / "customers.csv"),
        relations=str(fixture_dir / "relations.csv"),
        affiliations=str(fixture_dir / "affiliations.csv"),
        holdings=str(fixture_dir / "holdings.csv"),
        as_of=AS_OF,
    ))
    cfg = BankConfig(customers="", relations="", affiliations="", holdings="", as_of=AS_OF)
    inputs = load_bank_inputs(cfg, frames)
    for kind in ("company", "industry"):
        default_score, _, base = compute_peer_channel(inputs, cfg, kind=kind)
        counts = local_group_counts(inputs, kind)
        override_score, _, _ = compute_peer_channel(
            inputs, cfg, kind=kind, stats=counts["groups"], base=base)
        assert np.allclose(default_score, override_score)


def test_merge_counts_adds_groups_and_totals():
    left = {"n_eligible": 10, "n_recent": 2, "groups": {"ORG1": (6, 1), "ORG2": (4, 1)}}
    right = {"n_eligible": 8, "n_recent": 3, "groups": {"ORG1": (3, 2), "ORG3": (5, 1)}}
    merged = merge_counts([{"groups": {"company": left["groups"]},
                            "n_eligible": left["n_eligible"],
                            "n_recent": left["n_recent"]},
                           {"groups": {"company": right["groups"]},
                            "n_eligible": right["n_eligible"],
                            "n_recent": right["n_recent"]}], "company")
    assert merged["n_eligible"] == 18 and merged["n_recent"] == 5
    assert merged["groups"] == {"ORG1": (9, 3), "ORG2": (4, 1), "ORG3": (5, 1)}
    payload = build_payload("A", {"company": left, "industry": left})
    assert payload["groups"]["company"]["ORG1"] == [6, 1]
