"""银行四表：数据形态、角色推导、四通道与零对照。"""

from __future__ import annotations

import math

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
    required = {"random", "self_only", "path_only", "peer_company_only",
                "peer_industry_only", "lookalike_only", "peer_only", "full",
                "full_relations_shuffled", "full_affiliations_shuffled",
                "path_only_relations_shuffled", "peer_company_only_affiliations_shuffled",
                "lookalike_only_random_neighbors"}
    assert required <= set(res["arms"])
    for arm in required:
        m = res["arms"][arm]
        if m["active"]:
            assert 0.0 <= m["auroc"] <= 1.0
        else:
            # 通道训练期为负 → 置零，指标记 None 并写明"本轮不参与"
            assert m["auroc"] is None and "不参与" in m["note"]
    # 关系打乱后，路径通道的 AUROC 应接近随机；归属打乱后，同群通道应接近随机
    for arm in ("path_only_relations_shuffled", "peer_company_only_affiliations_shuffled"):
        m = res["arms"][arm]
        assert (not m["active"]) or m["auroc"] < 0.60
    # 通道体检：五条通道各一行，带 95% 置信区间与零对照点估计
    health = {h["channel"]: h for h in res["channel_health"]}
    assert set(health) == {"self", "path", "peer_company",
                           "peer_industry", "lookalike"}
    for h in health.values():
        assert h["ci_low"] <= h["auc"] <= h["ci_high"]
        assert "relations_shuffled" in h["null_auc"]
    # 两张子群表：无亲属关系候选 / 父母给孩子买
    assert res["subgroups"]["no_kinship"]["n"] > 0
    assert res["subgroups"]["family_task"]["n"] > 0
    # 证据校准：每类证据的命中率 / 样本量 / 基线，供名单页直接展示
    calib = res["evidence_calibration"]
    assert set(c["channel"] for c in calib["channels"]) == {
        "self", "path", "peer_company", "peer_industry", "lookalike"}
    for c in calib["channels"]:
        assert c["n_fired"] >= 0
        if c["n_fired"]:
            assert 0.0 <= c["hit_rate"] <= 1.0
            assert c["hits"] <= c["n_fired"]
            # Wilson 95% 区间必须包住点估计，且落在 [0, 1] 内
            assert 0.0 <= c["ci_low"] <= c["hit_rate"] <= c["ci_high"] <= 1.0
        else:
            assert c["hit_rate"] is None and c["note"]
    # 人群切面：每个切面都有自己的候选数与基线
    cohorts = {c["key"]: c for c in res["cohorts"]}
    assert set(cohorts) == set(engine.COHORT_KEYS)
    assert cohorts["all"]["n"] == res["n_eval"]
    assert cohorts["no_kinship"]["n"] <= cohorts["all"]["n"]
    # 组内评测：同群通道在组内是常数 → 组内 AUROC 恒为 0.5；全模型仍有组内排序
    within = {rec["kind"]: rec for rec in res["within_group"]}
    assert set(within) == {"company", "industry"}
    for kind, rec in within.items():
        assert set(rec["channels"]) == {"self", "path", "peer_company",
                                        "peer_industry", "lookalike"}
        assert rec["n_candidates"] == res["n_eval"]
        assert rec["full"]["auc"] is not None
        for key in ("peer_company", "peer_industry"):
            got = rec["channels"][key]["auc"]
            if key == f"peer_{kind}":
                # 自己那条同群通道在组内是常数 → 组内 AUROC 必须正好 0.5（并列按 0.5 计）
                assert got is None or abs(got - 0.5) < 1e-9, (kind, key, got)
    # 按自身分数分层：五层人数加起来等于候选数，且每层都有"全模型 − 自身"的差值
    strat = res["stratified"]
    assert strat["n_bins"] == 5 and len(strat["bins"]) == 5
    assert sum(b["n"] for b in strat["bins"]) == res["n_eval"]
    assert all("full" in b["auc"] and "lookalike" in b["auc"] for b in strat["bins"])
    # 提前量：命中者的购买月份分段加起来等于命中数
    lead = res["lead_time"]
    assert [row["pct"] for row in lead["full"]] == [5, 10]
    for row in lead["full"]:
        assert sum(b["hits"] for b in row["hits_by_bucket"]) == row["hits"]
        for cap in row["capture_by_bucket"]:
            assert cap["capture"] is None or 0.0 <= cap["capture"] <= 1.0
    # 金额折算卡：top-k 累计命中数单调递增，且不超过总正例
    curve = res["uplift_curve"]
    assert len(curve["full"]["pcts"]) == len(curve["full"]["hits"]) == 50
    assert curve["full"]["hits"] == sorted(curve["full"]["hits"])
    assert curve["self_only"]["hits"] == sorted(curve["self_only"]["hits"])
    assert curve["n_pos"] == res["n_pos"]
    assert curve["full"]["hits"][-1] <= curve["n_pos"]
    assert curve["self_only"]["hits"][-1] <= curve["n_pos"]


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
    assert model["weights_raw"]["peer_company"] < 0
    assert model["weights"]["peer_company"] == 0.0
    status = model["channel_status"]["peer_company"]
    assert status["active"] is False
    assert "不参与" in status["note"]
    assert model["weights"]["group"] == 0.0
    assert model["channel_status"]["group"]["active"] is False
    assert model["channel_status"]["self"]["active"] is True
    # 权重为 0 时该通道贡献恒为 0，名单不会把它说成主证据
    ranked = engine.score_candidates(inputs, model, _cfg())
    for row in ranked:
        assert row["peer_company_contrib"] == 0.0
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
    assert set(health) == {"self", "path", "peer_company",
                           "peer_industry", "lookalike"}
    for key in ("path", "peer_company", "peer_industry"):
        h = health[key]
        assert h["auc"] == 0.5
        assert h["status"] == "no_signal"
        assert h["note"] == engine.NO_SIGNAL_NOTE
    # 没有任何家庭阶段差异时，kNN 邻居已购率只反映随机抽样，AUC 应在 0.5 附近
    assert abs(health["lookalike"]["auc"] - 0.5) < 0.10


def _unknown_type_frames():
    """两张联名账户 + 两条拼错的关系类型（spouce，应为 joint_account 之类）。"""
    rows = [_customer("C1", 1975, "F"), _customer("C2", 1998, "F"),
            _customer("C3", 1990, "M")]
    rels = [
        {"src": "C1", "dst": "C2", "rel_type": "joint_account",
         "basis": "联名账户开户协议", "ts": "2015-01"},
        {"src": "C1", "dst": "C3", "rel_type": "spouce",
         "basis": "结婚证", "ts": "2016-01"},
        {"src": "C2", "dst": "C3", "rel_type": "spouce",
         "basis": "结婚证", "ts": "2017-01"},
    ]
    return _frames(rows, rels, [], [])


def test_unknown_rel_type_strict_raises_with_actionable_message():
    """默认严格：未知 rel_type 直接报错，错误里要有未知值、行号、该列取值计数与开关。"""
    try:
        engine.load_bank_inputs(_cfg(), _unknown_type_frames())
    except ValueError as exc:
        msg = str(exc)
    else:  # pragma: no cover - 严格模式下不应走到这里
        raise AssertionError("严格模式遇到未登记 rel_type 应当报错")

    assert "spouce" in msg
    assert "2 行" in msg                      # 未知值的行数
    assert "3, 4" in msg                      # 未知值所在 CSV 行号（含表头）
    assert "joint_account=1" in msg           # 该列取值计数，方便对照拼写
    assert "guardian" in msg                  # 允许的类型清单
    assert "allow-unknown-rel-types" in msg   # 宽松模式的开关

    # 拼写正确的数据在严格模式下照常装载
    ok_frames = _unknown_type_frames()
    ok_frames["relations"] = ok_frames["relations"].iloc[[0]].copy()
    inputs = engine.load_bank_inputs(_cfg(), ok_frames)
    check = engine.diagnostics(inputs, _cfg())["rel_type_check"]
    assert check["strict"] is True
    assert check["n_unknown_rows"] == 0
    assert check["unknown"] == []


def test_unknown_rel_type_lenient_keeps_edge_and_reports_audit():
    """宽松模式：未知类型按兜底权重 0.3 进图，并在体检结果里给出清单与占比。"""
    cfg = _cfg(strict_rel_types=False)
    inputs = engine.load_bank_inputs(cfg, _unknown_type_frames())
    audit = engine.diagnostics(inputs, cfg)["rel_type_check"]
    assert audit["strict"] is False
    assert audit["n_rows"] == 3
    assert audit["n_unknown_rows"] == 2
    assert audit["share"] == 0.6667
    assert [v["rel_type"] for v in audit["unknown"]] == ["spouce"]
    assert audit["unknown"][0]["rows"] == 2
    assert audit["unknown"][0]["weight"] == 0.3
    assert audit["unknown"][0]["sample_lines"] == [3, 4]

    # 未知类型确实进图，且走 role_weight_of 的兜底 0.3
    i1 = inputs.index["C1"]
    edges = [(rt, cfg.role_weight_of(rt)) for _v, rt, *_rest in inputs.adj[i1]]
    assert ("spouce", 0.3) in edges
    assert ("joint_account", 1.0) in edges


def test_custom_role_weight_declares_rel_type():
    """显式在 role_weights 里给自定义类型设权重，就等于承认它，严格模式不再报错。"""
    cfg = _cfg(role_weights={"joint_account": 1.0, "spouce": 0.8})
    inputs = engine.load_bank_inputs(cfg, _unknown_type_frames())
    audit = engine.diagnostics(inputs, cfg)["rel_type_check"]
    assert audit["n_unknown_rows"] == 0
    assert "spouce" in audit["allowed"]


def _unknown_value_frames(role="持有", org_type="公司"):
    rows = [_customer("C1", 1980, "F"), _customer("C2", 1985, "M")]
    rels = [{"src": "C1", "dst": "C2", "rel_type": "joint_account",
             "basis": "联名账户开户协议", "ts": "2015-01"}]
    affs = [
        {"customer_id": "C1", "org_type": "company", "org_id": "ORG1",
         "start_date": "2020-01", "end_date": ""},
        {"customer_id": "C2", "org_type": org_type, "org_id": "ORG1",
         "start_date": "2020-01", "end_date": ""},
    ]
    holds = [
        {"customer_id": "C1", "product_id": "INS_CI", "role": "policyholder",
         "amount": 1000, "start_date": "2022-01", "policy_id": ""},
        {"customer_id": "C2", "product_id": "WM_SAFE", "role": role,
         "amount": 1000, "start_date": "2022-01", "policy_id": ""},
    ]
    return _frames(rows, rels, affs, holds)


def test_unknown_holding_role_strict_raises_and_lenient_reports():
    """默认严格：未知 role 直接报错，错误里有未知值、行号与该列取值计数。"""
    try:
        engine.load_bank_inputs(_cfg(), _unknown_value_frames(role="持有", org_type="company"))
    except ValueError as exc:
        msg = str(exc)
    else:  # pragma: no cover - 严格模式下不应走到这里
        raise AssertionError("严格模式遇到未登记 role 应当报错")

    assert "持有表 role" in msg
    assert "持有" in msg
    assert "1 行" in msg
    assert "3, 4" not in msg          # 行号按命中行给，不把正确行算进去
    assert "policyholder=1" in msg
    assert "allow-unknown-holding-roles" in msg

    cfg = _cfg(strict_holdings_roles=False)
    inputs = engine.load_bank_inputs(
        cfg, _unknown_value_frames(role="持有", org_type="company"))
    audit = engine.diagnostics(inputs, cfg)["holdings_role_check"]
    assert audit["strict"] is False
    assert audit["n_rows"] == 2
    assert audit["n_unknown_rows"] == 1
    assert audit["unknown"][0]["value"] == "持有"
    assert audit["unknown"][0]["sample_lines"] == [3]
    # 宽松模式保持旧语义：未知角色不计入自有理财特征，也不改变候选池
    assert inputs.n_wealth[inputs.index["C2"]] == 0
    assert engine.candidate_mask(inputs)[inputs.index["C2"]]


def test_unknown_org_type_strict_raises_and_lenient_skips_row():
    """默认严格：未知 org_type 直接报错；宽松模式跳过该行并写进体检。"""
    try:
        engine.load_bank_inputs(_cfg(), _unknown_value_frames(role="holder", org_type="公司"))
    except ValueError as exc:
        msg = str(exc)
    else:  # pragma: no cover - 严格模式下不应走到这里
        raise AssertionError("严格模式遇到未登记 org_type 应当报错")

    assert "归属表 org_type" in msg
    assert "公司" in msg
    assert "company=1" in msg
    assert "allow-unknown-org-types" in msg

    cfg = _cfg(strict_org_types=False)
    inputs = engine.load_bank_inputs(
        cfg, _unknown_value_frames(role="holder", org_type="公司"))
    audit = engine.diagnostics(inputs, cfg)["org_type_check"]
    assert audit["strict"] is False
    assert audit["n_unknown_rows"] == 1
    assert audit["unknown"][0]["value"] == "公司"
    assert inputs.aff_active[inputs.index["C2"]] == []
    assert inputs.aff_active[inputs.index["C1"]] == [("company", "ORG1")]


def test_missing_required_columns_raise():
    """关系表缺 rel_type、持有表缺 role 时直接报错，而不是跑出零关系/零持有。"""
    frames = _unknown_value_frames(role="holder", org_type="company")
    frames["relations"] = frames["relations"].drop(columns=["rel_type"])
    try:
        engine.load_bank_inputs(_cfg(), frames)
    except ValueError as exc:
        msg = str(exc)
    else:  # pragma: no cover - 缺列时必须报错
        raise AssertionError("关系表缺 rel_type 应当报错")
    assert "关系表缺少必需列" in msg and "rel_type" in msg

    frames = _unknown_value_frames(role="holder", org_type="company")
    frames["holdings"] = frames["holdings"].drop(columns=["role"])
    try:
        engine.load_bank_inputs(_cfg(), frames)
    except ValueError as exc:
        msg = str(exc)
    else:  # pragma: no cover - 缺列时必须报错
        raise AssertionError("持有表缺 role 应当报错")
    assert "持有表缺少必需列" in msg and "role" in msg


def test_workbench_inspect_surfaces_unknown_role_and_org_type(tmp_path):
    """工作台宽松模式把未知 role / org_type 顶到体检检查项。"""
    from fkgb.workbench import app as workbench

    synth.generate(seed=11, n=900, out_dir=tmp_path, write_nulls=False)
    sess = workbench.Session()
    for slot in workbench.SLOTS:
        sess.frames[slot] = pd.read_csv(tmp_path / f"{slot}.csv", dtype=str)
        sess.names[slot] = slot
    hold0 = sess.frames["holdings"].loc[0, "role"]
    sess.frames["holdings"].loc[0, "role"] = "持有"
    strict_role = workbench.inspect_session(sess, "INS_CI", 2)
    assert strict_role["ok"] is False
    assert any("持有表 role" in c["message"] for c in strict_role["checks"])

    sess.frames["holdings"].loc[0, "role"] = hold0
    sess.frames["affiliations"].loc[0, "org_type"] = "公司"
    strict_org = workbench.inspect_session(sess, "INS_CI", 2)
    assert strict_org["ok"] is False
    assert any("归属表 org_type" in c["message"] for c in strict_org["checks"])

    sess.frames["holdings"].loc[0, "role"] = "持有"
    sess.allow_unknown_holding_roles = True
    sess.allow_unknown_org_types = True
    lenient = workbench.inspect_session(sess, "INS_CI", 2)
    assert lenient["ok"] is True
    assert lenient["diagnostics"]["holdings_role_check"]["n_unknown_rows"] >= 1
    assert lenient["diagnostics"]["org_type_check"]["n_unknown_rows"] >= 1
    assert any("持有表 role" in c["message"] and "宽松模式" in c["message"]
               for c in lenient["checks"])
    assert any("归属表 org_type" in c["message"] and "宽松模式" in c["message"]
               for c in lenient["checks"])


def test_workbench_inspect_surfaces_unknown_rel_types(tmp_path):
    """工作台：严格模式把错误顶到检查项；宽松模式在体检里列出未知类型。"""
    from fkgb.workbench import app as workbench

    synth.generate(seed=11, n=900, out_dir=tmp_path, write_nulls=False)
    sess = workbench.Session()
    for slot in workbench.SLOTS:
        sess.frames[slot] = pd.read_csv(tmp_path / f"{slot}.csv", dtype=str)
        sess.names[slot] = slot
    rel = sess.frames["relations"]
    rel.loc[rel.index[0], "rel_type"] = "spouce"

    strict = workbench.inspect_session(sess, "INS_CI", 2)
    assert strict["ok"] is False
    assert any("spouce" in c["message"] for c in strict["checks"])

    sess.allow_unknown_rel_types = True
    lenient = workbench.inspect_session(sess, "INS_CI", 2)
    assert lenient["ok"] is True
    check = lenient["diagnostics"]["rel_type_check"]
    assert check["n_unknown_rows"] >= 1
    assert any("宽松模式" in c["message"] and "spouce" in c["message"]
               for c in lenient["checks"])



    meta = synth.generate(seed=3, n=1200, out_dir=tmp_path, write_nulls=False)
    stats = meta["stats"]
    assert stats["n_industries"] == 24
    assert stats["n_companies"] >= 24
    # 15% 左右的雇员跨行业就业：行业不是公司的完全嵌套
    share = stats["organization"]["cross_industry_share_actual"]
    assert 0.05 < share < 0.30
    # 行业采纳率要拉开差距，而不是只差 1-2 个百分点
    rng = stats["industry_adoption_range"]
    assert rng["max"] - rng["min"] > 0.05
    assert meta["child_target_simulation"]["n_families"] > 0
    assert meta["child_target_simulation"]["share"] > 0.10

    cust = pd.read_csv(tmp_path / "customers.csv")
    assert {"has_minor_child", "n_minor_children", "youngest_child_age"} <= set(cust.columns)
    minor = cust[cust["has_minor_child"] == 1]
    assert (minor["n_minor_children"] >= 1).all()
    assert (minor["youngest_child_age"] >= 0).all()
    none = cust[cust["has_minor_child"] == 0]
    assert (none["n_minor_children"] == 0).all()
    assert (none["youngest_child_age"] == -1).all()
    assert stats["family_stage"]["n_adults_with_minor_child"] > 0
    assert stats["family_stage"]["n_child_target_policies"] > 0


def test_child_target_policies_come_from_parent_links(tmp_path):
    meta = synth.generate(seed=4, n=1500, out_dir=tmp_path, write_nulls=False)
    cust = pd.read_csv(tmp_path / "customers.csv", dtype={"customer_id": str})
    hold = pd.read_csv(tmp_path / "holdings.csv",
                       dtype={"customer_id": str, "policy_id": str})
    rel = pd.read_csv(tmp_path / "relations.csv", dtype=str)
    birth = dict(zip(cust["customer_id"], cust["birth_year"].astype(int)))
    parent_edge = set()
    for r in rel.itertuples(index=False):
        if r.rel_type in ("guardian", "policyholder_insured"):
            parent_edge.add((r.src, r.dst))
    policies = {}
    for r in hold.itertuples(index=False):
        if r.policy_id:
            policies.setdefault(r.policy_id, []).append(r)
    child_targets = []
    for pid, roles in policies.items():
        holders = [r for r in roles if r.role == "policyholder"]
        insured = [r for r in roles if r.role == "insured"]
        if not holders or not insured:
            continue
        h, c = holders[0], insured[0]
        if h.product_id != "INS_CI" or h.customer_id == c.customer_id:
            continue
        y, m = (int(x) for x in h.start_date.split("-"))
        age_at_policy = (y * 12 + m - 1) // 12 - birth[c.customer_id]
        if age_at_policy < 18:
            child_targets.append((h.customer_id, c.customer_id, pid))
    assert child_targets, "家庭机制应生成以未成年子女为被保人的重疾险"
    for h, c, _ in child_targets:
        assert (h, c) in parent_edge or (c, h) in parent_edge
    # 年龄段参数确实存在，不是随机把被保人指给孩子
    bands = meta["child_target_simulation"]["band_effects"]
    assert set(bands) == {"0-3", "4-6", "7-11", "12-17"}
    assert bands["0-3"] > bands["12-17"]


def test_peer_channel_uses_recent_flow_not_stock():
    rows = [_customer(f"A{i:02d}", 1985) for i in range(1, 41)]
    rows += [_customer(f"B{i:02d}", 1985) for i in range(1, 41)]
    affs = [{"customer_id": r["customer_id"], "org_type": "company",
             "org_id": r["customer_id"][0], "start_date": "2018-01", "end_date": ""}
            for r in rows]
    holds = []
    # A 公司：20 人近 12 个月新单，10 人只有老存量；B 公司只有 2 人近 12 个月新单
    for i in range(1, 21):
        holds.append({"customer_id": f"A{i:02d}", "product_id": "INS_CI",
                      "role": "policyholder", "amount": 1000,
                      "start_date": "2023-06", "policy_id": f"PA{i}"})
    for i in range(21, 31):
        holds.append({"customer_id": f"A{i:02d}", "product_id": "INS_CI",
                      "role": "policyholder", "amount": 1000,
                      "start_date": "2020-01", "policy_id": f"OA{i}"})
    for i in range(1, 3):
        holds.append({"customer_id": f"B{i:02d}", "product_id": "INS_CI",
                      "role": "policyholder", "amount": 1000,
                      "start_date": "2023-06", "policy_id": f"PB{i}"})
    inputs = engine.load_bank_inputs(
        _cfg(as_of="2023-12", horizon_months=12),
        _frames(rows, [], affs, holds))
    llr, best, base = engine.compute_peer_channel(
        inputs, _cfg(prior_strength=20.0), kind="company")
    a = inputs.index["A35"]
    b = inputs.index["B35"]
    assert llr[a] > llr[b] > -1.0
    assert best[a][0]["h_recent"] == 20
    assert best[a][0]["h_stock"] == 30
    assert 0.2 < base < 0.35


def test_lookalike_separates_similar_and_dissimilar():
    holders = [dict(_customer(f"H{i:02d}", 1983, city="上海", occ="金融", inc=8, aum=8))
               for i in range(1, 61)]
    similar = [dict(_customer(f"S{i:02d}", 1983, city="上海", occ="金融", inc=8, aum=8))
               for i in range(1, 31)]
    different = [dict(_customer(f"D{i:02d}", 1998, city="成都", occ="制造", inc=2, aum=2))
                 for i in range(1, 31)]
    rows = holders + similar + different
    holds = [{"customer_id": r["customer_id"], "product_id": "INS_CI",
              "role": "policyholder", "amount": 1000, "start_date": "2022-01",
              "policy_id": f"P{i}"} for i, r in enumerate(holders)]
    inputs = engine.load_bank_inputs(
        _cfg(as_of="2023-12", horizon_months=12, lookalike_k=10),
        _frames(rows, [], [], holds))
    llr, best, base = engine.compute_lookalike_channel(
        inputs, _cfg(lookalike_k=10, prior_strength=20.0))
    s = inputs.index["S01"]
    d = inputs.index["D01"]
    assert 0.45 < base < 0.55
    assert llr[s] > 0.5 and llr[d] < -0.5
    assert best[s][0]["rate_raw"] == 1.0
    assert best[s][0]["similarity"] is not None
    # 保度随机邻居：近邻数仍为 K，但近邻已购率回到基准率附近
    rand_llr, _, _ = engine.compute_lookalike_channel(
        inputs, _cfg(lookalike_k=10, prior_strength=20.0),
        random_neighbors=True, seed=7)
    assert abs(np.mean(rand_llr[[s, d]])) < 0.6


def test_family_task_uses_policy_link_and_family_level_label():
    rows = [
        dict(_customer("A1", 1985, inc=5), has_minor_child=1,
             n_minor_children=1, youngest_child_age=9),
        dict(_customer("A2", 1987, inc=7), has_minor_child=1,
             n_minor_children=1, youngest_child_age=9),
        dict(_customer("A3", 2014), has_minor_child=0,
             n_minor_children=0, youngest_child_age=-1),
        dict(_customer("B1", 1988, inc=4), has_minor_child=1,
             n_minor_children=1, youngest_child_age=11),
        dict(_customer("B2", 1986, inc=8), has_minor_child=1,
             n_minor_children=1, youngest_child_age=11),
        dict(_customer("B3", 2012), has_minor_child=0,
             n_minor_children=0, youngest_child_age=-1),
        dict(_customer("C1", 1990, inc=6), has_minor_child=1,
             n_minor_children=1, youngest_child_age=8),
        dict(_customer("C2", 1989, inc=5), has_minor_child=1,
             n_minor_children=1, youngest_child_age=8),
        dict(_customer("C3", 2015), has_minor_child=0,
             n_minor_children=0, youngest_child_age=-1),
    ]
    rels = [
        {"src": "A1", "dst": "A2", "rel_type": "joint_account", "basis": "联名", "ts": "2015-01"},
        {"src": "A1", "dst": "A3", "rel_type": "guardian", "basis": "开户", "ts": "2016-01"},
        {"src": "B1", "dst": "B2", "rel_type": "joint_account", "basis": "联名", "ts": "2014-01"},
        {"src": "B1", "dst": "B3", "rel_type": "guardian", "basis": "开户", "ts": "2016-01"},
        {"src": "C1", "dst": "C2", "rel_type": "joint_account", "basis": "联名", "ts": "2014-01"},
        {"src": "C1", "dst": "C3", "rel_type": "guardian", "basis": "开户", "ts": "2016-01"},
    ]
    holds = [
        # A 家庭在切点前已给孩子买过 → 从候选池剔除
        {"customer_id": "A1", "product_id": "INS_CI", "role": "policyholder",
         "amount": 1000, "start_date": "2023-01", "policy_id": "P0"},
        {"customer_id": "A3", "product_id": "INS_CI", "role": "insured",
         "amount": 30000, "start_date": "2023-01", "policy_id": "P0"},
        # B 家庭在评估窗内新增一份以未成年子女为被保人的重疾险
        {"customer_id": "B1", "product_id": "INS_CI", "role": "policyholder",
         "amount": 1000, "start_date": "2024-03", "policy_id": "P1"},
        {"customer_id": "B3", "product_id": "INS_CI", "role": "insured",
         "amount": 30000, "start_date": "2024-03", "policy_id": "P1"},
    ]
    frames = _frames(rows, rels, [], holds)
    inputs = engine.load_bank_inputs(_cfg(as_of="2023-12", horizon_months=12), frames)
    raw = {key: np.zeros(inputs.n) for key, _ in engine.CHANNEL_LABELS}
    raw["lookalike"][inputs.index["B2"]] = 1.0
    full = np.zeros(inputs.n)
    full[inputs.index["B2"]] = 0.9
    full[inputs.index["C1"]] = 0.1
    fam = engine.family_task(inputs, frames, engine.parse_month("2023-12"), 12,
                             "INS_CI", raw, full, seed=3, n_boot=50)
    assert fam["n"] == 2          # B、C 两个家庭；A 已投保被剔除
    assert fam["n_pos"] == 1
    # 决策人取收入最高的家长
    assert set(fam["decision_makers"]) == {"B2", "C1"}
    assert fam["channels"]["lookalike"]["auc"] == 1.0
    assert fam["full"]["auc"] == 1.0


def test_counterfactual_scores_and_cohort_flags():
    """反事实列：仅自身 / 仅关系 / 全模型三者口径一致，Δrank = 仅自身名次 − 全模型名次。"""
    holders = [_customer(f"H{i:02d}", 1983) for i in range(1, 21)]
    others = [_customer(f"O{i:02d}", 1985) for i in range(1, 41)]
    kin = _customer("N1", 1984)
    kid = _customer("K1", 2015)
    rows = holders + others + [kin, kid]
    affs = []
    for r in holders:
        affs.append({"customer_id": r["customer_id"], "org_type": "company",
                     "org_id": "ORG_A", "start_date": "2018-01", "end_date": ""})
        affs.append({"customer_id": r["customer_id"], "org_type": "industry",
                     "org_id": "IND_A", "start_date": "2018-01", "end_date": ""})
    for r in others:
        affs.append({"customer_id": r["customer_id"], "org_type": "company",
                     "org_id": "ORG_B", "start_date": "2018-01", "end_date": ""})
        affs.append({"customer_id": r["customer_id"], "org_type": "industry",
                     "org_id": "IND_B", "start_date": "2018-01", "end_date": ""})
    rels = [{"src": "H01", "dst": "H02", "rel_type": "joint_account",
             "basis": "联名", "ts": "2015-01"},
            {"src": "H01", "dst": "N1", "rel_type": "joint_account",
             "basis": "联名", "ts": "2016-01"},
            {"src": "H01", "dst": "K1", "rel_type": "guardian", "basis": "开户", "ts": "2016-01"}]
    holds = [{"customer_id": r["customer_id"], "product_id": "INS_CI",
              "role": "policyholder", "amount": 1000, "start_date": "2022-01",
              "policy_id": f"P{i}"} for i, r in enumerate(holders)]
    inputs = engine.load_bank_inputs(_cfg(), _frames(rows, rels, affs, holds))
    model = engine.fit_model(inputs, _cfg())
    ranked = engine.score_candidates(inputs, model, _cfg())

    n = len(ranked)
    assert sorted(r["rank"] for r in ranked) == list(range(1, n + 1))
    assert sorted(r["self_only_rank"] for r in ranked) == list(range(1, n + 1))
    by_self = sorted(ranked, key=lambda r: -r["self_only_score"])
    for i, r in enumerate(by_self, start=1):
        assert r["self_only_rank"] == i
    for r in ranked:
        assert r["delta_rank"] == r["self_only_rank"] - r["rank"]
        # 全模型分数 = sigmoid(截距 + 四条通道贡献之和)
        logit = math.log(r["score"] / (1 - r["score"]))
        total = (model["intercept"] + r["self_contrib"] + r["path_contrib"]
                 + r["group_contrib"] + r["lookalike_contrib"])
        assert abs(logit - total) < 1e-9
        # 仅关系分数严格由非自身通道组成
        assert 0.0 < r["relations_only_score"] < 1.0

    masks = engine.cohort_masks(inputs)
    assert masks["no_kinship"][inputs.index["O01"]]
    assert not masks["no_kinship"][inputs.index["H01"]]     # 有联名账户
    assert not masks["no_kinship"][inputs.index["N1"]]      # 与 H01 联名
    assert masks["minor_child"][inputs.index["H01"]]         # 监护人 → 有未成年子女
    assert masks["company"][inputs.index["H01"]]
    by_id = {r["customer_id"]: r for r in ranked}
    assert "no_kinship" in by_id["O01"]["cohorts"]
    assert "no_kinship" not in by_id["N1"]["cohorts"]
    assert by_id["N1"]["no_kinship"] is False


def test_workbench_cohort_view_and_export(tmp_path):
    """工作台切面：名单/汇总/导出都按当前切面走，切换切面复用同一次拟合。"""
    from fkgb.workbench import app as workbench

    synth.generate(seed=9, n=1200, out_dir=tmp_path, write_nulls=False)
    sess = workbench.Session()
    for slot in workbench.SLOTS:
        sess.frames[slot] = pd.read_csv(tmp_path / f"{slot}.csv", dtype=str)
        sess.names[slot] = slot

    res = workbench.run_session(sess, "INS_CI", 2, limit=50, cohort="no_kinship")
    assert res["summary"]["cohort"] == "no_kinship"
    assert res["summary"]["n_candidates"] > 0
    assert all("no_kinship" in r["cohorts"] for r in res["rows"])
    assert all(r["delta_rank"] == r["self_only_rank"] - r["rank"] for r in res["rows"])
    assert 0 <= res["summary"]["came_in_via_relations"] <= len(res["rows"])
    # 未跑回测时校准必须明确写"未回测，无校准"，不能拿别的数字顶替
    assert res["calibration"]["available"] is False
    assert "未回测" in res["calibration"]["note"]

    path = sess.cache["ranking_paths"]["no_kinship"]
    df = pd.read_csv(path)
    assert len(df) == res["summary"]["n_candidates"]
    assert {"self_only_score", "relations_only_score", "self_only_rank",
            "delta_rank", "cohorts", "primary_evidence"} <= set(df.columns)

    run_keys = [k for k in sess.cache if isinstance(k, tuple) and k[0] == "run"]
    assert len(run_keys) == 1
    res_all = workbench.run_session(sess, "INS_CI", 2, limit=50, cohort="all")
    assert len([k for k in sess.cache if isinstance(k, tuple) and k[0] == "run"]) == 1
    assert res_all["summary"]["n_candidates"] >= res["summary"]["n_candidates"]
    assert res_all["summary"]["cohort"] == "all"

    # 回测跑完后，同一个名单请求应带回证据校准与折算曲线
    bt = workbench.backtest_session(sess, "INS_CI", 2, False)
    res2 = workbench.run_session(sess, "INS_CI", 2, limit=50, cohort="no_kinship")
    assert res2["calibration"]["available"] is True
    assert res2["calibration"]["cutoff"] == bt["cutoff"]
    assert res2["calibration"]["uplift_curve"]["n_eval"] == bt["n_eval"]
    assert res2["calibration"]["cohort"]["key"] == "no_kinship"


def test_within_group_auc_rewards_only_within_group_order():
    """组内 AUROC：组内同分必须是 0.5，组内可分才高于 0.5；没有归属的人不参与。"""
    y = np.asarray(([1] * 10 + [0] * 10) * 2, dtype=np.int64)
    groups = np.asarray(["A"] * 20 + ["B"] * 20, dtype=object)
    # 组内常数、组间不同：能跨组排序（全局 AUC 高），但组内毫无分辨力
    constant = np.asarray([0.30] * 20 + [-0.20] * 20, dtype=np.float64)
    res = engine.within_group_auc(y, constant, groups)
    assert res["auc"] == 0.5
    assert res["pairs"] == 200 and res["n_groups"] == 2 and res["n_groups_scored"] == 2
    # 组内正例全排在前面 → 1.0
    separated = np.asarray(([1.0] * 10 + [0.0] * 10) * 2, dtype=np.float64)
    assert engine.within_group_auc(y, separated, groups)["auc"] == 1.0
    # 没有归属（空串）不进入组内比较
    none_group = engine.within_group_auc(y, constant, np.asarray([""] * 40, dtype=object))
    assert none_group["auc"] is None and none_group["pairs"] == 0


def test_org_rank_is_inside_primary_company():
    """组内名次：同一家公司内部按全模型分排 1..n，和切面名次相互独立。"""
    people = [_customer(f"A{i:02d}", 1985) for i in range(1, 31)]
    people += [_customer(f"B{i:02d}", 1985) for i in range(1, 11)]
    affs = [{"customer_id": r["customer_id"], "org_type": "company",
             "org_id": "ORG_A", "start_date": "2018-01", "end_date": ""}
            for r in people if r["customer_id"].startswith("A")]
    affs += [{"customer_id": r["customer_id"], "org_type": "company",
              "org_id": "ORG_B", "start_date": "2018-01", "end_date": ""}
             for r in people if r["customer_id"].startswith("B")]
    holds = [{"customer_id": f"A{i:02d}", "product_id": "INS_CI", "role": "policyholder",
              "amount": 1000, "start_date": "2022-01", "policy_id": f"P{i}"}
             for i in range(1, 16)]
    inputs = engine.load_bank_inputs(_cfg(), _frames(people, [], affs, holds))
    model = engine.fit_model(inputs, _cfg())
    ranked = engine.score_candidates(inputs, model, _cfg())

    a_rows = [r for r in ranked if r["primary_company"] == "ORG_A"]
    b_rows = [r for r in ranked if r["primary_company"] == "ORG_B"]
    assert len(a_rows) == 15 and len(b_rows) == 10
    for rows in (a_rows, b_rows):
        assert sorted(r["company_rank"] for r in rows) == list(range(1, len(rows) + 1))
        assert all(r["n_company_candidates"] == len(rows) for r in rows)
        # 组内名次必须与组内分数顺序一致
        by_rank = sorted(rows, key=lambda r: r["company_rank"])
        assert [r["score"] for r in by_rank] == sorted(
            [r["score"] for r in by_rank], reverse=True)
        # 没有行业归属的人行业名次为空
        assert all(r["industry_rank"] is None and r["primary_industry"] == "" for r in rows)
