"""银行四表：数据形态、角色推导、双通道与零对照。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fkgb.config import BankConfig
from fkgb.mining import bank as engine
from fkgb.synth import bank as synth
from fkgb.workbench.app import normalize_slot


def _frames(rows, rels, affs, holds):
    return {
        "customers": pd.DataFrame(rows),
        "relations": pd.DataFrame(rels),
        "affiliations": pd.DataFrame(affs),
        "holdings": pd.DataFrame(holds),
    }


def _customer(cid, birth, gender="F", city="上海", occ="金融", inc=5, aum=5):
    return {"customer_id": cid, "birth_year": birth, "gender": gender, "city": city,
            "occupation": occ, "income_band": inc, "aum_band": aum, "open_date": "2015-01"}


def _cfg(tmp_path=None, **kw):
    return BankConfig(customers="", relations="", affiliations="", holdings="",
                      target_product="INS_CI", max_hops=2, seed=1, **kw)


def test_generate_four_tables(tmp_path):
    meta = synth.generate(seed=5, n=700, out_dir=tmp_path, write_nulls=True)
    for name in ("customers.csv", "relations.csv", "affiliations.csv", "holdings.csv",
                 "truth.csv", "meta.json", "relations_shuffled.csv",
                 "affiliations_shuffled.csv"):
        assert (tmp_path / name).exists(), name
    cust = pd.read_csv(tmp_path / "customers.csv", dtype=str)
    rel = pd.read_csv(tmp_path / "relations.csv", dtype=str)
    aff = pd.read_csv(tmp_path / "affiliations.csv", dtype=str)
    hold = pd.read_csv(tmp_path / "holdings.csv", dtype=str)
    assert len(cust) == meta["n"] == 700
    assert set(rel["rel_type"]) <= set(synth.REL_TYPES)
    assert set(aff["org_type"]) <= {"company", "industry"}
    assert set(hold["role"]) <= {"holder", "policyholder", "insured"}
    assert meta["stats"]["missing_in_customers"] == 0
    # 目标产品的持有人不能是未成年人
    birth = cust.set_index("customer_id")["birth_year"].astype(int)
    target_holders = hold[(hold["product_id"] == "INS_CI") & (hold["role"] == "policyholder")]
    for cid in target_holders["customer_id"]:
        assert 2023 - birth.loc[cid] >= 18
    truth = pd.read_csv(tmp_path / "truth.csv", dtype={"customer_id": str})
    assert set(truth["split"]) <= {"train", "eval", "none"}
    assert (truth.loc[truth["split"] == "train", "y"] == 1).all()


def test_role_from_document_direction_and_age():
    rows = [_customer("C1", 1970, "F"), _customer("C2", 1998, "F"),
            _customer("C3", 1996, "M")]
    rels = [
        {"src": "C1", "dst": "C2", "rel_type": "policyholder_insured",
         "basis": "保单 POL1", "ts": "2010-03"},
        {"src": "C2", "dst": "C3", "rel_type": "joint_account",
         "basis": "联名账户开户协议", "ts": "2022-01"},
    ]
    holds = [
        {"customer_id": "C1", "product_id": "INS_CI", "role": "policyholder",
         "amount": 10000, "start_date": "2023-02", "policy_id": "P1"},
        {"customer_id": "C1", "product_id": "INS_MED", "role": "policyholder",
         "amount": 3000, "start_date": "2010-03", "policy_id": "P2"},
        {"customer_id": "C2", "product_id": "INS_MED", "role": "insured",
         "amount": 90000, "start_date": "2010-03", "policy_id": "P2"},
    ]
    frames = _frames(rows, rels, [], holds)
    inputs = engine.load_bank_inputs(_cfg(), frames)
    child, mother, spouse = (inputs.index[c] for c in ("C2", "C1", "C3"))
    assert engine.role_of(inputs, child, mother, "policyholder_insured", False) == "母亲"
    assert engine.role_of(inputs, child, spouse, "joint_account", True) == "配偶"

    signal, act, holder, paths = engine.compute_path_channel(inputs, _cfg())
    assert act[child] > 0 and holder[child] > 0
    sentence = engine._path_sentence(inputs, _cfg(), child, paths[child][0])
    # 关系（谁给谁投保）与依据（谁持有目标产品）分开两行，不用"且"拼成因果句
    assert "母亲" in sentence
    assert "关系：" in sentence and "保单的投保人" in sentence
    assert "依据：" in sentence and "持有" in sentence
    assert "，且" not in sentence


def test_group_rate_shrinks_small_sample():
    rows = [_customer(f"C{i:02d}", 1985) for i in range(1, 21)]
    affs = [{"customer_id": f"C{i:02d}", "org_type": "company", "org_id": "ORG1",
             "start_date": "2020-01", "end_date": ""} for i in range(1, 5)]
    holds = [{"customer_id": f"C{i:02d}", "product_id": "INS_CI", "role": "policyholder",
              "amount": 1000, "start_date": "2022-01", "policy_id": ""} for i in range(1, 4)]
    inputs = engine.load_bank_inputs(_cfg(), _frames(rows, [], affs, holds))
    group_llr, best, base = engine.compute_group_channel(inputs, _cfg(prior_strength=20.0))
    i = inputs.index["C04"]                 # 公司第 4 人，未持有
    g = [x for x in best[i] if x["kind"] == "company"][0]
    assert g["n"] == 4 and g["h"] == 3
    assert g["rate_raw"] == 0.75
    assert 0.2 < g["rate"] < 0.35           # 3/4 被收缩到全局均值附近
    assert g["reliability"] < 0.2


def test_workbench_aliases():
    df = pd.DataFrame({
        "客户号": ["C1"], "出生年": [1990], "性别": ["F"], "城市": ["上海"],
        "职业": ["金融"], "收入档": [5], "资产档": [4], "开户年月": ["2018-05"],
    })
    out = normalize_slot("customers", df)
    assert {"customer_id", "birth_year", "gender", "city", "occupation",
            "income_band", "aum_band", "open_date"} <= set(out.columns)
    hold = pd.DataFrame({"客户号": ["C1"], "产品": ["INS_CI"], "角色": ["policyholder"],
                         "金额": [100], "购买日期": ["2023-01"]})
    out = normalize_slot("holdings", hold)
    assert "policy_id" in out.columns and "product_id" in out.columns
    cn = normalize_slot("holdings", pd.DataFrame({
        "客户号": ["C1"], "产品": ["INS_CI"], "角色": ["投保人"],
        "金额": [100], "购买日期": ["2023-01"], "保单号": ["P1"],
    }))
    assert cn.loc[0, "role"] == "policyholder"
    aff = normalize_slot("affiliations", pd.DataFrame({
        "客户号": ["C1"], "组织类型": ["公司"], "组织": ["ORG1"],
        "开始日期": ["2020-01"], "结束日期": [""],
    }))
    assert aff.loc[0, "org_type"] == "company"


def test_family_age_invariants(tmp_path):
    """家庭年龄口径：父母生育年龄 >= 18；guardian 落在子女 18 岁前且监护人已成年；
    子女为父母投保要求父母 >= 60、子女成年且有收入记录。"""
    seed, n = 11, 3000
    synth.generate(seed=seed, n=n, out_dir=tmp_path, write_nulls=False)
    cust = pd.read_csv(tmp_path / "customers.csv", dtype={"customer_id": str})
    birth = dict(zip(cust["customer_id"], cust["birth_year"].astype(int)))
    occ = dict(zip(cust["customer_id"], cust["occupation"].astype(str)))
    rel = pd.read_csv(tmp_path / "relations.csv", dtype=str)
    hold = pd.read_csv(tmp_path / "holdings.csv", dtype=str)

    # 1) 建户时的父母 - 子女年龄差：按 generate 的 RNG 顺序复现家庭结构
    rng_people = np.random.default_rng(seed * 1000 + 11)
    people, _ = synth._build_households(rng_people, n)
    rng_link = np.random.default_rng(seed * 1000 + 19)
    synth._link_cross_household_parents(rng_link, people)
    n_pairs = 0
    for child, p in enumerate(people):
        for parent in p["parents"]:
            assert people[parent]["age0"] - p["age0"] >= synth.MIN_PARENT_AGE_GAP
            n_pairs += 1
    assert n_pairs > 0

    # 2) guardian 单据：子女未满 18 岁、监护人已成年
    guard = rel[rel["rel_type"] == "guardian"]
    assert len(guard) > 0
    for row in guard.itertuples(index=False):
        month = engine.parse_month(row.ts)
        assert (month - birth[row.dst] * 12) / 12.0 < 18
        assert (month - birth[row.src] * 12) / 12.0 >= 18

    # 3) 子女为父母投保的目标产品保单
    pol = {}
    for row in hold.itertuples(index=False):
        if row.product_id == "INS_CI" and row.policy_id:
            pol.setdefault(row.policy_id, {})[row.role] = row.customer_id
    checked = 0
    for roles in pol.values():
        holder, insured = roles.get("policyholder"), roles.get("insured")
        if not holder or not insured or holder == insured:
            continue
        if birth[holder] - birth[insured] < 16:      # 被保人不是投保人的长辈
            continue
        checked += 1
        assert 2021 - birth[insured] >= synth.CHILD_INSURES_PARENT_MIN_AGE
        assert 2021 - birth[holder] >= 18
        assert occ[holder] != "学生"
    assert checked > 0


def test_evaluation_time_split_and_null_controls(tmp_path):
    synth.generate(seed=7, n=900, out_dir=tmp_path, write_nulls=False)
    cfg = BankConfig(
        customers=str(tmp_path / "customers.csv"),
        relations=str(tmp_path / "relations.csv"),
        affiliations=str(tmp_path / "affiliations.csv"),
        holdings=str(tmp_path / "holdings.csv"),
        target_product="INS_CI", out_dir=str(tmp_path / "out"), seed=7,
        max_hops=2, max_explain=10,
    )
    res = engine.evaluate(cfg, seed=7, null_controls=True)
    assert res["train_cutoff"] < res["cutoff"]
    assert res["n_pos"] > 0
    required = {"random", "self_only", "path_only", "group_only", "full",
                "full_relations_shuffled", "full_affiliations_shuffled",
                "path_only_relations_shuffled", "group_only_affiliations_shuffled"}
    assert required <= set(res["arms"])
    for arm in required:
        m = res["arms"][arm]
        if m["active"]:
            assert 0.0 <= m["auroc"] <= 1.0
        else:
            # 通道训练期为负 → 置零，指标记 None 并写明"本轮不参与"
            assert m["auroc"] is None and "不参与" in m["note"]
    # 关系打乱后，路径通道的 AUROC 应接近随机；组织归属打乱后，群体通道应接近随机
    # （通道权重被置零时该臂不参与，等价于已经失去信号）
    for arm in ("path_only_relations_shuffled", "group_only_affiliations_shuffled"):
        m = res["arms"][arm]
        assert (not m["active"]) or m["auroc"] < 0.60
    # 通道体检：五条通道各一行，带 95% 置信区间
    health = {h["channel"]: h for h in res["channel_health"]}
    assert set(health) == {"self", "path", "group_company",
                           "group_industry", "group_profile"}
    for h in health.values():
        assert h["ci_low"] <= h["auc"] <= h["ci_high"]


def test_insured_counts_as_covered():
    """role=insured 也算已有该产品：从候选池剔除，单独进"已覆盖 · 可加保"清单。"""
    rows = [_customer("C1", 1975, "F"), _customer("C2", 2000, "F"),
            _customer("C3", 1990, "M"), _customer("C4", 1988, "M")]
    holds = [
        # 母亲 C1 投保，女儿 C2 是被保人
        {"customer_id": "C1", "product_id": "INS_CI", "role": "policyholder",
         "amount": 8000, "start_date": "2019-05", "policy_id": "P9"},
        {"customer_id": "C2", "product_id": "INS_CI", "role": "insured",
         "amount": 8000, "start_date": "2019-05", "policy_id": "P9"},
        # 另一个产品本人的保单，不应影响目标产品的口径
        {"customer_id": "C3", "product_id": "INS_MED", "role": "policyholder",
         "amount": 2000, "start_date": "2020-01", "policy_id": "P10"},
        {"customer_id": "C4", "product_id": "INS_CI", "role": "policyholder",
         "amount": 5000, "start_date": "2021-01", "policy_id": "P11"},
    ]
    inputs = engine.load_bank_inputs(_cfg(), _frames(rows, [], [], holds))
    c1, c2, c3, c4 = (inputs.index[c] for c in ("C1", "C2", "C3", "C4"))
    assert inputs.holders[c1] and inputs.holders[c4]
    assert inputs.covered_insured[c2] and not inputs.covered_insured[c3]
    cand = engine.candidate_mask(inputs)
    assert not cand[c1] and not cand[c2] and cand[c3] and not cand[c4]

    covered = engine.covered_candidates(inputs, _cfg())
    assert [r["customer_id"] for r in covered] == ["C2"]
    row = covered[0]
    assert row["product_id"] == "INS_CI" and row["product_name"] == "重疾险"
    assert row["insured_since"] == "2019-05"
    assert row["policyholders"] == "C1"


def test_channel_weights_are_non_negative():
    """路径 / 群体通道训练期为负时置零，并显式标注；自身通道不受约束。"""
    holders = [_customer(f"A{i:02d}", 1985) for i in range(1, 31)]
    others = [_customer(f"B{i:02d}", 1985) for i in range(1, 31)]
    rows = holders + others
    affs = [{"customer_id": r["customer_id"], "org_type": "company", "org_id": "ORG_A",
             "start_date": "2020-01", "end_date": ""} for r in holders]
    affs += [{"customer_id": r["customer_id"], "org_type": "company", "org_id": "ORG_B",
              "start_date": "2020-01", "end_date": ""} for r in others]
    holds = [{"customer_id": r["customer_id"], "product_id": "INS_CI",
              "role": "policyholder", "amount": 1000, "start_date": "2022-01",
              "policy_id": ""} for r in holders]
    inputs = engine.load_bank_inputs(_cfg(), _frames(rows, [], affs, holds))
    # 存量持有全在 ORG_A，但未来新增全在 ORG_B：群体通道方向为负
    y = np.asarray([0] * 30 + [1] * 30, dtype=np.int8)

    model = engine.fit_model(inputs, _cfg(), y=y)
    assert model["weights_raw"]["group"] < 0
    assert model["weights"]["group"] == 0.0
    status = model["channel_status"]["group"]
    assert status["active"] is False
    assert "不参与" in status["note"]
    assert model["channel_status"]["self"]["active"] is True
    # 权重为 0 时该通道贡献恒为 0，名单不会把它说成主证据
    ranked = engine.score_candidates(inputs, model, _cfg())
    for row in ranked:
        assert row["group_contrib"] == 0.0
        assert row["primary_evidence"] != "群体证据"


def test_channel_health_flags_no_signal():
    """没有任何关系 / 归属时，路径与群体通道恒为 0：区间等于 [0.5, 0.5]，应标注无信号。"""
    rows = [_customer(f"C{i:02d}", 1985, "F" if i % 2 else "M") for i in range(1, 31)]
    holds = [{"customer_id": f"C{i:02d}", "product_id": "INS_CI", "role": "policyholder",
              "amount": 1000, "start_date": "2022-01", "policy_id": ""}
             for i in range(1, 6)]
    inputs = engine.load_bank_inputs(_cfg(), _frames(rows, [], [], holds))
    y = np.asarray([0] * 20 + [1] * 10, dtype=np.int8)   # 候选池里正负例都有
    model = engine.fit_model(inputs, _cfg(), y=y)
    health = {h["channel"]: h for h in engine.channel_health(
        inputs, _cfg(), y, engine.candidate_mask(inputs), model, n_boot=200)}
    assert set(health) == {"self", "path", "group_company",
                           "group_industry", "group_profile"}
    for key in ("path", "group_company", "group_industry", "group_profile"):
        h = health[key]
        assert h["auc"] == 0.5
        assert h["status"] == "no_signal"
        assert h["note"] == engine.NO_SIGNAL_NOTE
