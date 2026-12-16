"""银行真实形态的合成数据：四张表 + 三股行为机制。

数据模型
--------
1. ``customers.csv``  客户表：customer_id / birth_year / gender / city / occupation /
   income_band / aum_band / open_date。
2. ``relations.csv``  关系表：src / dst / rel_type / basis / ts。关系是业务单据的副产品，
   只有五种：``guardian``（未成年人开户）、``joint_account``（联名账户，多为夫妻）、
   ``co_borrower``（共同借款人）、``policyholder_insured``（投保人-被保人）、
   ``shared_address``（同住地址，弱关系）。角色（父亲/母亲/配偶/子女）由单据方向与
   双方年龄推出，数据里不写"父亲/朋友"这类社会标签。
3. ``affiliations.csv`` 归属表：customer_id / org_type / org_id / start_date / end_date。
   ``org_type`` 为 ``company`` 或 ``industry``；允许换过公司、同时属于公司 + 行业。
4. ``holdings.csv``   持有表：customer_id / product_id / role / amount / start_date /
   policy_id。产品两类：自有理财（role=holder）与保险（投保人 / 被保人分两行）。

三股行为机制（标签从不读取邻居标签）
------------------------------------
* **家庭角色传递**：每个家庭有隐藏的保险倾向 ``h_ins``。父母给孩子投保、
  配偶互相投保、成年子女给年迈父母投保，概率由家庭倾向与年龄差决定；
  未成年开户产生 ``guardian`` 单据，保单本身产生 ``policyholder_insured`` 单据。
* **组织口径效应**：公司有隐藏效应 ``company_eff``（团险/福利口径），行业有
  ``industry_eff``（行业习惯）。它们只进入潜在指数，不进入客户表特征。
* **画像相似**：收入档、城市、职业构成画像分组，组上有隐藏效应 ``bucket_eff``；
  夫妻配对也按收入/城市同配（所以画像相近的家庭行为接近）。

目标产品（默认 ``INS_CI`` 重疾险）的持有由潜在指数决定：
``eta = 0.55*h_ins + 0.45*own_ins + 0.32*income + 0.22*age + 0.60*company
        + 0.35*industry + 0.35*bucket + 0.20*own_wealth + 0.30*parent_h_ins``。
观测到的关系与归属只是这些隐藏变量的**记录痕迹**，不是标签的复制。

时间
----
观察窗 2021-01 起共 48 个月；默认时间切点 ``cutoff`` = 第 36 个月（2023-12），
``truth.csv`` 记录 adopt_month 与 split（train / eval / none）。

产物
----
``generate()`` 写出四表、``truth.csv``、``meta.json``；``write_nulls=True`` 时再写
``relations_shuffled.csv``（同关系类型内随机重连 dst，保度数/类型/时间）与
``affiliations_shuffled.csv``（同 org_type 内随机置换 customer_id，保组织规模）。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

TARGET_PRODUCT = "INS_CI"
HORIZON_MONTHS = 48
CUTOFF_MONTH = 36
MONTH_ORIGIN = (2021, 1)

# 建户硬约束：父母与子女的年龄差下限（父母生育年龄不得低于 18）
MIN_PARENT_AGE_GAP = 18
# 子女为父母投保的年龄门槛：父母至少 60 岁，子女必须成年且有收入记录
CHILD_INSURES_PARENT_MIN_AGE = 60

REL_TYPES = ("guardian", "joint_account", "co_borrower", "policyholder_insured", "shared_address")

PRODUCTS = {
    "WM_SAFE": {"kind": "wealth", "name": "稳健理财90天"},
    "WM_FUND": {"kind": "wealth", "name": "混合基金"},
    "INS_CI": {"kind": "insurance", "name": "重疾险"},
    "INS_MED": {"kind": "insurance", "name": "医疗险"},
    "INS_ANN": {"kind": "insurance", "name": "年金险"},
}

CITIES = ("上海", "北京", "深圳", "杭州", "成都", "武汉", "西安", "宁波")
CITY_WEIGHTS = (0.18, 0.17, 0.15, 0.12, 0.12, 0.10, 0.09, 0.07)

OCCUPATIONS = ("金融", "信息技术", "制造", "医疗健康", "教育", "公共服务", "商贸零售", "自由职业")
OCC_INCOME = {
    "金融": 6.1, "信息技术": 5.9, "制造": 4.3, "医疗健康": 5.3,
    "教育": 4.5, "公共服务": 5.0, "商贸零售": 3.9, "自由职业": 4.0,
    "退休": 3.3, "学生": 2.0,
}
OCC_WEIGHTS = (0.14, 0.16, 0.20, 0.10, 0.09, 0.12, 0.12, 0.07)

INDUSTRIES = ("金融", "信息技术", "制造", "医疗健康", "教育", "公共服务", "商贸零售", "能源")
INDUSTRY_WEIGHTS = (0.12, 0.16, 0.18, 0.10, 0.08, 0.12, 0.14, 0.10)
INDUSTRY_OCCS = {
    "金融": ("金融", "公共服务"),
    "信息技术": ("信息技术", "金融"),
    "制造": ("制造", "商贸零售"),
    "医疗健康": ("医疗健康", "公共服务"),
    "教育": ("教育", "公共服务"),
    "公共服务": ("公共服务", "教育"),
    "商贸零售": ("商贸零售", "金融"),
    "能源": ("制造", "公共服务"),
}

# 机制强度参数（写进 meta.json，报告里引用同一份）
MECHANISM = {
    "family": {
        "household_insurance_sd": 1.00,       # h_ins
        "household_wealth_sd": 0.80,          # h_wealth
        "parent_to_child_weight": 0.55,       # 子女潜在指数里父辈家庭倾向的权重
        "parent_insures_minor_rate": 0.55,    # 未成年子女至少有一张父母保单的比例
        "spouse_insures_rate": 0.12,          # 夫妻互相投保的基础比例
        "adult_child_insures_parent_rate": 0.22,  # 成年子女给 65+ 父母投保的基础比例
        "childhood_policy_rate": 0.60,        # 成年客户在未成年时被父母投保过的比例
        "childhood_effect": 1.60,             # 被父母投保过对成年后目标产品潜指数的加成
    },
    "organization": {
        "company_effect_sd": 0.65,
        "industry_effect_sd": 0.45,
        "company_coef": 1.25,                 # 公司效应进入目标产品潜指数的系数
        "industry_coef": 0.60,
        "n_companies": None,                  # 由样本量决定
        "job_change_rate": 0.20,
    },
    "profile": {
        "bucket_effect_sd": 0.40,
        "bucket_coef": 0.50,
        "income_coef": 0.55,
        "age_coef": 0.22,
        "couple_age_gap_sd": 3.0,
    },
    "target": {
        "product": TARGET_PRODUCT,
        "horizon_months": HORIZON_MONTHS,
        "cutoff_month": CUTOFF_MONTH,
        "base_rate": 0.28,
        "kappa": 0.55,
    },
}


# ---------------------------------------------------------------------------
# 月份工具：内部用绝对月 = year*12 + (month-1)，CSV 写成 YYYY-MM
# ---------------------------------------------------------------------------
def month_label(month: int) -> str:
    y, m = divmod(int(month), 12)
    return f"{y:04d}-{m + 1:02d}"


def month_from_origin(offset: int) -> int:
    """观察窗内偏移（1 = 2021-01）转绝对月。"""
    base = MONTH_ORIGIN[0] * 12 + (MONTH_ORIGIN[1] - 1)
    return base + int(offset) - 1


def expit(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _has_income_record(p):
    """是否有收入记录：成年且不是学生（学生的收入档只是模拟值，不作为缴费能力证据）。"""
    return p["age0"] >= 18 and p["occupation"] not in ("", "学生")


def _new_person(people, hh_id, age, gender, city, relation_role):
    birth_year = 2021 - int(age)
    people.append({
        "hh": hh_id, "birth_year": birth_year, "age0": int(age),
        "gender": gender, "city": city, "role": relation_role,
        "parents": [], "children": [], "partner": None, "hh_size": 0,
        "occupation": "学生" if age < 18 else "",
        "income_band": None, "aum_band": None,
        "company_id": None, "industry_id": None,
        "age": int(age),
    })
    return len(people) - 1


def _build_households(rng, n):
    """按家庭原型抽人；返回 people 与 households。"""
    people, households = [], []
    archetypes = [
        ("single", 0.20), ("couple", 0.28), ("couple1", 0.21), ("couple2", 0.15),
        ("single1", 0.07), ("single2", 0.03), ("threegen", 0.06),
    ]
    names = [a[0] for a in archetypes]
    probs = np.asarray([a[1] for a in archetypes], dtype=np.float64)
    probs /= probs.sum()

    while len(people) < n:
        kind = str(rng.choice(names, p=probs))
        remaining = n - len(people)
        if kind == "single":
            size = 1
        elif kind == "couple":
            size = 2
        elif kind == "couple1":
            size = 3
        elif kind == "couple2":
            size = 4
        elif kind == "single1":
            size = 2
        elif kind == "single2":
            size = 3
        else:
            size = 3
        if size > remaining:
            kind, size = "single", 1

        hid = len(households)
        city = str(rng.choice(CITIES, p=np.asarray(CITY_WEIGHTS) / sum(CITY_WEIGHTS)))
        hh = {
            "id": hid, "city": city,
            "h_ins": float(rng.normal(0.0, MECHANISM["family"]["household_insurance_sd"])),
            "h_wealth": float(rng.normal(0.0, MECHANISM["family"]["household_wealth_sd"])),
            "h_inc": float(rng.normal(0.0, 1.0)),
            "members": [],
        }
        households.append(hh)

        if kind == "threegen":
            age = int(rng.integers(62, 83))
            g1 = _new_person(people, hid, age, str(rng.choice(["M", "F"])), city, "grandparent")
            partner_age = int(np.clip(age + rng.normal(0, 3), 60, 88))
            g2_gender = "F" if people[g1]["gender"] == "M" else "M"
            g2 = _new_person(people, hid, partner_age, g2_gender, city, "grandparent")
            people[g1]["partner"], people[g2]["partner"] = g2, g1
            # 两位祖辈都是父母：子女年龄不得超过任一父母年龄减 18
            child_max = min(people[g1]["age0"], people[g2]["age0"]) - MIN_PARENT_AGE_GAP
            child_age = min(int(rng.integers(25, 46)), child_max)
            child = _new_person(people, hid, child_age, str(rng.choice(["M", "F"])), city, "adult_child")
            people[child]["parents"] = [g1, g2]
            people[g1]["children"].append(child)
            people[g2]["children"].append(child)
            hh["members"] = [g1, g2, child]
        else:
            age = int(rng.integers(26, 59))
            if rng.random() < 0.18:
                age = int(rng.integers(59, 76))
            g1 = _new_person(people, hid, age, str(rng.choice(["M", "F"])), city, "adult")
            hh["members"].append(g1)
            parents = [g1]
            if kind.startswith("couple"):
                partner_age = int(np.clip(age + rng.normal(0, MECHANISM["profile"]["couple_age_gap_sd"]), 22, 82))
                g2_gender = "F" if people[g1]["gender"] == "M" else "M"
                g2 = _new_person(people, hid, partner_age, g2_gender, city, "adult")
                people[g1]["partner"], people[g2]["partner"] = g2, g1
                hh["members"].append(g2)
                parents.append(g2)
            n_child = {"couple1": 1, "couple2": 2, "single1": 1, "single2": 2}.get(kind, 0)
            # 第二配偶同样受约束：取所有父母中最小年龄再减 18
            child_max = max(0, min(people[p]["age0"] for p in parents) - MIN_PARENT_AGE_GAP)
            for _ in range(n_child):
                child_age = min(int(rng.integers(0, 18)), child_max)
                child = _new_person(people, hid, child_age, str(rng.choice(["M", "F"])), city, "minor")
                people[child]["parents"] = list(parents)
                for p in parents:
                    people[p]["children"].append(child)
                hh["members"].append(child)

        for i in hh["members"]:
            people[i]["hh_size"] = len(hh["members"])
    return people, households


def _assign_profiles(rng, people, households):
    """职业、收入档、资产档、开户日期。"""
    for p in people:
        age = p["age0"]
        if age < 18:
            p["occupation"] = "学生"
        elif age >= 60 and rng.random() < 0.62:
            p["occupation"] = "退休"
        elif age <= 22 and rng.random() < 0.55:
            p["occupation"] = "学生"
        else:
            p["occupation"] = str(rng.choice(OCCUPATIONS, p=np.asarray(OCC_WEIGHTS) / sum(OCC_WEIGHTS)))

        hh = households[p["hh"]]
        inc = OCC_INCOME[p["occupation"]] + 0.75 * hh["h_inc"] + 0.35 * rng.normal(0, 1)
        inc += 0.12 * (age - 40) / 10.0
        p["income_band"] = int(np.clip(round(inc), 1, 8))
        aum = 0.82 * p["income_band"] + 0.80 * hh["h_wealth"] + 0.50 * rng.normal(0, 1) + 0.6
        p["aum_band"] = int(np.clip(round(aum), 1, 8))
        if age < 18:
            p["income_band"] = min(p["income_band"], 3)
            p["aum_band"] = min(p["aum_band"], 3)

        # 开户：成年人多为 2010-2023，未成年人 2021-2024（由监护人代办）
        start = -180 if age >= 18 else 1
        end = 36 if age >= 18 else 48
        p["open_month"] = month_label(month_from_origin(int(rng.integers(start, end + 1))))


def _cur(offset):
    """观察窗内偏移（1 = 2021-01）转绝对月。"""
    return month_from_origin(offset)


def _build_organizations(rng, people, n):
    """公司 + 行业归属；返回 company_industry 映射。"""
    n_companies = int(np.clip(round(n / 90.0), 20, 60))
    companies = []
    for i in range(n_companies):
        ind = str(rng.choice(INDUSTRIES, p=np.asarray(INDUSTRY_WEIGHTS) / sum(INDUSTRY_WEIGHTS)))
        companies.append({
            "id": f"ORG{i + 1:03d}",
            "industry": ind,
            "size_weight": float(rng.lognormal(0.0, 0.65)),
            "effect": float(rng.normal(0.0, MECHANISM["organization"]["company_effect_sd"])),
        })
        companies[-1]["preferred"] = INDUSTRY_OCCS[ind]
    industry_effect = {
        ind: float(rng.normal(0.0, MECHANISM["organization"]["industry_effect_sd"]))
        for ind in INDUSTRIES
    }

    weights = np.asarray([c["size_weight"] for c in companies], dtype=np.float64)
    weights /= weights.sum()
    aff_rows = []
    for idx, p in enumerate(people):
        if p["age0"] < 18 or p["occupation"] in ("学生", "自由职业"):
            if p["age0"] >= 18 and p["occupation"] == "自由职业":
                ind = str(rng.choice(INDUSTRIES, p=np.asarray(INDUSTRY_WEIGHTS) / sum(INDUSTRY_WEIGHTS)))
                p["industry_id"] = ind
                aff_rows.append({
                    "customer_id": idx, "org_type": "industry", "org_id": ind,
                    "start": int(rng.integers(-120, 25)), "end": None,
                })
            continue

        retired = p["occupation"] == "退休"
        if retired and rng.random() < 0.30:
            continue
        if not retired and rng.random() > 0.88:
            continue

        cw = weights.copy()
        if not retired:
            for i, c in enumerate(companies):
                if p["occupation"] in c["preferred"]:
                    cw[i] *= 2.2
            cw /= cw.sum()
        c = companies[int(rng.choice(len(companies), p=cw))]

        if retired:
            end = int(rng.integers(-120, -6))
            start = end - int(rng.integers(120, 360))
        else:
            start = int(rng.integers(-150, 25))
            end = None
        p["company_id"] = c["id"]
        p["company_industry"] = c["industry"]
        p["industry_id"] = c["industry"]
        aff_rows.append({"customer_id": idx, "org_type": "company", "org_id": c["id"],
                         "start": start, "end": end})
        aff_rows.append({"customer_id": idx, "org_type": "industry", "org_id": c["industry"],
                         "start": start, "end": end})

        # 换过公司：旧公司 + 旧行业
        if not retired and rng.random() < MECHANISM["organization"]["job_change_rate"]:
            prev = companies[int(rng.integers(0, len(companies)))]
            if rng.random() < 0.5:
                same = [x for x in companies if x["industry"] == c["industry"]]
                prev = same[int(rng.integers(0, len(same)))]
            prev_start = start - int(rng.integers(36, 121))
            prev_end = start - 1
            aff_rows.append({"customer_id": idx, "org_type": "company", "org_id": prev["id"],
                             "start": prev_start, "end": prev_end})
            aff_rows.append({"customer_id": idx, "org_type": "industry", "org_id": prev["industry"],
                             "start": prev_start, "end": prev_end})

    # 归属表的起止日期也转成绝对月，与关系表/持有表统一
    for r in aff_rows:
        r["start"] = _cur(r["start"])
        if r["end"] is not None:
            r["end"] = _cur(r["end"])

    company_effect = {c["id"]: c["effect"] for c in companies}
    company_industry = {c["id"]: c["industry"] for c in companies}
    return aff_rows, company_effect, company_industry, industry_effect, len(companies)


def _link_cross_household_parents(rng, people):
    """给一部分 22-45 岁的成年人补一条跨家庭的亲子关系（父母不在同一住址）。"""
    adults = [i for i, p in enumerate(people) if p["age0"] >= 18]
    candidates = [i for i in adults if 22 <= people[i]["age0"] <= 55 and not people[i]["parents"]]
    rng.shuffle(candidates)
    for child in candidates:
        if rng.random() >= 0.65:
            continue
        age = people[child]["age0"]
        pool = [j for j in adults
                if people[j]["hh"] != people[child]["hh"]
                and people[j]["city"] == people[child]["city"]
                and age + 22 <= people[j]["age0"] <= min(age + 42, 92)]
        if not pool:
            continue
        parent = pool[int(rng.integers(0, len(pool)))]
        people[child]["parents"].append(parent)
        people[parent]["children"].append(child)


def _bucket_effects(rng, people):
    """画像分组效应：收入 3 档 × 城市 × 职业。"""
    cache = {}

    def get(key):
        if key not in cache:
            cache[key] = float(rng.normal(0.0, MECHANISM["profile"]["bucket_effect_sd"]))
        return cache[key]

    out = np.zeros(len(people), dtype=np.float64)
    for i, p in enumerate(people):
        tier = 1 if p["income_band"] <= 3 else (2 if p["income_band"] <= 5 else 3)
        out[i] = get((tier, p["city"], p["occupation"]))
    return out


def _simulate_target(rng, people, company_effect, industry_effect, bucket_eff, childhood_flags):
    """目标产品的潜在指数与逐月采纳；返回 adopt_month 与 eta。"""
    n = len(people)
    eta = np.zeros(n, dtype=np.float64)
    own_ins = rng.normal(0.0, 0.8, n)
    own_wealth = rng.normal(0.0, 0.8, n)
    # 家庭共享的隐藏倾向按人取出
    hh_ins = np.asarray([p.get("h_ins", 0.0) for p in people], dtype=np.float64)
    parent_h = np.zeros(n)
    for i, p in enumerate(people):
        if p["parents"]:
            parent_h[i] = float(np.mean([hh_ins[j] for j in p["parents"]]))

    for i, p in enumerate(people):
        if p["age0"] < 18:
            continue
        company = company_effect.get(p["company_id"], 0.0)
        industry = industry_effect.get(p["industry_id"], 0.0)
        age_peak = float(np.clip((p["age0"] - 42) / 12.0, -1.5, 1.5))
        eta[i] = (
            1.10 * hh_ins[i]
            + 0.20 * own_ins[i]
            + MECHANISM["profile"]["income_coef"] * (p["income_band"] - 4) / 2.0
            + MECHANISM["profile"]["age_coef"] * age_peak
            + MECHANISM["organization"]["company_coef"] * company
            + MECHANISM["organization"]["industry_coef"] * industry
            + MECHANISM["profile"]["bucket_coef"] * bucket_eff[i]
            + 0.15 * own_wealth[i]
            + 0.35 * p["h_wealth"]
            + MECHANISM["family"]["parent_to_child_weight"] * parent_h[i]
            + MECHANISM["family"]["childhood_effect"] * childhood_flags[i]
        )

    eligible = np.asarray([p["age0"] >= 18 for p in people])
    kappa = MECHANISM["target"]["kappa"]
    months = np.arange(1, HORIZON_MONTHS + 1, dtype=np.float64)
    trend = 0.12 * (months - (HORIZON_MONTHS + 1) / 2.0) / (HORIZON_MONTHS / 4.0)

    def ever_prob(a0):
        hz = expit(a0 + kappa * eta[:, None] + trend[None, :])
        return (1.0 - np.prod(1.0 - hz, axis=1)) * eligible

    lo, hi = -12.0, 8.0
    target_rate = MECHANISM["target"]["base_rate"]
    n_eligible = max(int(eligible.sum()), 1)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if ever_prob(mid).sum() / n_eligible < target_rate:
            lo = mid
        else:
            hi = mid
    a0 = 0.5 * (lo + hi)
    hazard = expit(a0 + kappa * eta[:, None] + trend[None, :])
    adopted = rng.random((n, HORIZON_MONTHS)) < hazard
    adopted &= eligible[:, None]
    ever = adopted.any(axis=1)
    month = np.where(ever, adopted.argmax(axis=1) + 1, 0).astype(int)
    return month, eta, {"intercept": round(float(a0), 4), "kappa": kappa,
                        "ever_rate": round(float((month > 0).mean()), 4)}


def _insurance_premium(income_band, product, rng):
    if product == "INS_CI":
        base = 4200 + 1500 * income_band
    elif product == "INS_MED":
        base = 900 + 650 * income_band
    else:
        base = 8000 + 3200 * income_band
    return int(max(300, round(base * rng.lognormal(0.0, 0.35), -2)))


def _build_holdings_and_policies(rng, people, target_month, childhood_flags):
    """生成持有表与保单（投保人 / 被保人分离）。"""
    rows, policies, edges = [], [], []

    def add_policy(holder, insured, product, month, premium):
        pid = f"POL{len(policies) + 1:06d}"
        policies.append({"policy_id": pid, "holder": holder, "insured": insured,
                         "product": product, "month": int(month), "premium": premium})
        rows.append({"i": holder, "product": product, "role": "policyholder",
                     "amount": premium, "month": int(month), "policy_id": pid})
        if insured != holder:
            rows.append({"i": insured, "product": product, "role": "insured",
                         "amount": int(premium * 30), "month": int(month), "policy_id": pid})
            edges.append({"src": holder, "dst": insured, "product": product,
                          "month": int(month), "policy_id": pid})
        return pid

    # 1) 目标产品：重疾险，投保人=成年人本人
    for i, p in enumerate(people):
        if target_month[i] <= 0:
            continue
        insured = i
        r = rng.random()
        if r < 0.12 and p["partner"] is not None:
            insured = p["partner"]
        elif r < 0.25:
            minors = [c for c in p["children"] if people[c]["age0"] < 18]
            if minors:
                insured = minors[int(rng.integers(0, len(minors)))]
        elif r < 0.30 and p["parents"]:
            # 子女为父母投保：父母至少 60 岁，且子女本人有收入记录
            elders = [par for par in p["parents"]
                      if people[par]["age0"] >= CHILD_INSURES_PARENT_MIN_AGE]
            if elders and _has_income_record(p):
                insured = elders[int(rng.integers(0, len(elders)))]
        add_policy(i, insured, TARGET_PRODUCT, _cur(target_month[i]),
                   _insurance_premium(p["income_band"], TARGET_PRODUCT, rng))

    # 2) 未成年子女：父母投保（含重疾险，构成"同类产品"证据）
    for child, p in enumerate(people):
        if p["age0"] >= 18 or not p["parents"]:
            continue
        hh_ins = people[p["parents"][0]]["h_ins"]
        prob = expit(-0.35 + 0.75 * hh_ins + 0.18 * (people[p["parents"][0]]["income_band"] - 4))
        if rng.random() >= prob:
            continue
        holder = p["parents"][int(rng.integers(0, len(p["parents"])))]
        product = str(rng.choice(["INS_MED", "INS_ANN"], p=[0.80, 0.20]))
        add_policy(holder, child, product, _cur(int(rng.integers(1, HORIZON_MONTHS + 1))),
                   _insurance_premium(people[holder]["income_band"], product, rng))

    # 3) 成年客户：自己 / 配偶 / 子女 / 父母
    for i, p in enumerate(people):
        if p["age0"] < 18:
            continue
        prob = expit(-0.45 + 0.55 * p["h_ins"] + 0.25 * (p["income_band"] - 4) / 2.0
                     + 0.15 * (p["age0"] >= 35))
        if rng.random() >= prob:
            continue
        product = str(rng.choice(["INS_MED", "INS_ANN"], p=[0.72, 0.28]))
        month = _cur(int(rng.integers(1, HORIZON_MONTHS + 1)))
        r = rng.random()
        insured = i
        if r < 0.15 and p["partner"] is not None:
            insured = p["partner"]
        elif r < 0.30:
            minors = [c for c in p["children"] if people[c]["age0"] < 18]
            if minors:
                insured = minors[int(rng.integers(0, len(minors)))]
        add_policy(i, insured, product, month,
                   _insurance_premium(p["income_band"], product, rng))

    # 4) 夫妻互保
    for i, p in enumerate(people):
        if p["age0"] < 18 or p["partner"] is None or p["partner"] < i:
            continue
        if rng.random() >= MECHANISM["family"]["spouse_insures_rate"]:
            continue
        j = p["partner"]
        product = str(rng.choice(["INS_MED", "INS_ANN"], p=[0.75, 0.25]))
        add_policy(i, j, product, _cur(int(rng.integers(1, HORIZON_MONTHS + 1))),
                   _insurance_premium(p["income_band"], product, rng))

    # 5) 成年子女给 65+ 父母投保（子女须有收入记录）
    for i, p in enumerate(people):
        if p["age0"] < 18 or not p["parents"] or not _has_income_record(p):
            continue
        for parent in p["parents"]:
            if people[parent]["age0"] < 65:
                continue
            prob = MECHANISM["family"]["adult_child_insures_parent_rate"] \
                + 0.006 * max(0, people[parent]["age0"] - 65)
            if rng.random() >= prob:
                continue
            product = str(rng.choice(["INS_MED", "INS_ANN"], p=[0.70, 0.30]))
            add_policy(i, parent, product, _cur(int(rng.integers(1, HORIZON_MONTHS + 1))),
                       _insurance_premium(p["income_band"], product, rng))

    # 6) 成年客户未成年时被父母投保过（历史保单，ts 在 2021 年之前）
    for i, p in enumerate(people):
        if p["age0"] < 18 or not p["parents"] or childhood_flags[i] < 0.5:
            continue
        holder = p["parents"][int(rng.integers(0, len(p["parents"])))]
        product = str(rng.choice(["INS_MED", "INS_ANN"], p=[0.78, 0.22]))
        # 出生后第 8 年的 1 月（绝对月）
        month = (p["birth_year"] + 8) * 12
        add_policy(holder, i, product, month,
                   _insurance_premium(people[holder]["income_band"], product, rng))

    # 7) 自有理财（本人持有）
    for i, p in enumerate(people):
        if p["age0"] < 18:
            continue
        prob = expit(-0.25 + 0.45 * p["h_wealth"] + 0.30 * (p["income_band"] - 4) / 2.0
                     + 0.25 * (p["aum_band"] - 4) / 2.0)
        if rng.random() >= prob:
            continue
        products = ["WM_SAFE"] if rng.random() < 0.65 else ["WM_FUND"]
        if rng.random() < 0.18:
            products = ["WM_SAFE", "WM_FUND"]
        for prod in products:
            month = _cur(int(rng.integers(1, HORIZON_MONTHS + 1)))
            amount = int(max(1000, round(
                (20000 + 12000 * p["income_band"] + 15000 * p["aum_band"])
                * rng.lognormal(0.0, 0.5), -2)))
            rows.append({"i": i, "product": prod, "role": "holder",
                         "amount": amount, "month": month, "policy_id": ""})

    return rows, policies, edges


def _build_relations(rng, people, policy_edges):
    """从单据生成关系表（去重、带 basis 与 ts）。"""
    rels = {}

    def add(src, dst, rel_type, basis, month):
        if src == dst:
            return
        key = (src, dst, rel_type)
        if key in rels:
            return
        rels[key] = {"src": src, "dst": dst, "rel_type": rel_type,
                     "basis": basis, "month": int(month)}

    for i, p in enumerate(people):
        # 监护人（未成年开户）
        if p["age0"] < 18 and p["parents"]:
            if rng.random() < 0.90:
                guardian = p["parents"][int(rng.integers(0, len(p["parents"])))]
                # 单据必须落在子女满 18 岁之前，且监护人当时已成年
                lo = max(_cur(1), people[guardian]["birth_year"] * 12 + 12 * MIN_PARENT_AGE_GAP)
                hi = min(_cur(HORIZON_MONTHS),
                         p["birth_year"] * 12 + 12 * MIN_PARENT_AGE_GAP - 1)
                add(guardian, i, "guardian", "未成年人开户申请书",
                    int(rng.integers(lo, hi + 1)))
        # 成年人未成年时的开户档案
        elif p["age0"] >= 18 and p["parents"] and rng.random() < 0.55:
            guardian = p["parents"][int(rng.integers(0, len(p["parents"])))]
            month = (p["birth_year"] + 10) * 12
            add(guardian, i, "guardian", "未成年人开户申请书（历史档案）", month)

        # 夫妻：联名账户 / 共同借款 / 同住
        if p["partner"] is not None and p["partner"] > i:
            j = p["partner"]
            if rng.random() < 0.75:
                add(i, j, "joint_account", "联名账户开户协议", _cur(int(rng.integers(-60, 49))))
            if rng.random() < 0.18:
                add(i, j, "co_borrower", "个人住房贷款合同", _cur(int(rng.integers(-36, 37))))
            if rng.random() < 0.85:
                add(i, j, "shared_address", "居住地址登记表", _cur(int(rng.integers(-24, 49))))

        # 两代同住 / 共同借款
        if p["age0"] >= 18 and p["parents"]:
            for parent in p["parents"]:
                if people[parent]["hh"] == p["hh"] and rng.random() < 0.90:
                    add(parent, i, "shared_address", "居住地址登记表", _cur(int(rng.integers(-24, 49))))
                if rng.random() < 0.10:
                    add(parent, i, "co_borrower", "个人住房贷款合同", _cur(int(rng.integers(-36, 37))))

    # 保单：投保人 - 被保人
    for e in policy_edges:
        add(e["src"], e["dst"], "policyholder_insured",
            f"保单 {e['policy_id']}", e["month"])

    return list(rels.values())


def _stats(people, rels, aff_rows, hold_rows, target_month, cutoff_abs):
    """给 meta.json 用的规模与覆盖统计。"""
    n = len(people)
    n_adults = max(1, sum(1 for p in people if p["age0"] >= 18))
    cust_ids = set(range(n))
    rel_nodes = {r["src"] for r in rels} | {r["dst"] for r in rels}
    aff_nodes = {r["customer_id"] for r in aff_rows}
    hold_nodes = {r["i"] for r in hold_rows}
    holder_idx = {r["i"] for r in hold_rows
                  if r["product"] == TARGET_PRODUCT and r["role"] == "policyholder"
                  and r["month"] <= cutoff_abs}
    return {
        "n_customers": n,
        "n_minors": int(sum(1 for p in people if p["age0"] < 18)),
        "n_relations": len(rels),
        "n_affiliations": len(aff_rows),
        "n_holdings": len(hold_rows),
        "coverage": {
            "relations": round(len(rel_nodes) / n, 4),
            "affiliations": round(len(aff_nodes) / n, 4),
            "holdings": round(len(hold_nodes) / n, 4),
        },
        "rel_type_counts": {t: sum(1 for r in rels if r["rel_type"] == t) for t in REL_TYPES},
        "n_holders_at_cutoff": len(holder_idx),
        "target_holders_at_cutoff": round(len(holder_idx) / n_adults, 4),
        "n_ever_target": int((target_month > 0).sum()),
        "n_orgs": len({r["org_id"] for r in aff_rows if r["org_type"] == "company"}),
        "n_industries": len({r["org_id"] for r in aff_rows if r["org_type"] == "industry"}),
        "n_policies": len({r["policy_id"] for r in hold_rows if r["policy_id"]}),
        "missing_in_customers": len((rel_nodes | aff_nodes | hold_nodes) - cust_ids),
    }


def _abs_month(month_offset):
    return month_from_origin(month_offset)


def write_tables(out_dir, people, rels, aff_rows, hold_rows, target_month, meta):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ids = [f"C{i + 1:05d}" for i in range(len(people))]

    pd.DataFrame({
        "customer_id": ids,
        "birth_year": [p["birth_year"] for p in people],
        "gender": [p["gender"] for p in people],
        "city": [p["city"] for p in people],
        "occupation": [p["occupation"] for p in people],
        "income_band": [p["income_band"] for p in people],
        "aum_band": [p["aum_band"] for p in people],
        "open_date": [p["open_month"] for p in people],
    }).to_csv(out / "customers.csv", index=False, encoding="utf-8-sig")

    pd.DataFrame({
        "src": [ids[r["src"]] for r in rels],
        "dst": [ids[r["dst"]] for r in rels],
        "rel_type": [r["rel_type"] for r in rels],
        "basis": [r["basis"] for r in rels],
        "ts": [month_label(r["month"]) for r in rels],
    }).to_csv(out / "relations.csv", index=False, encoding="utf-8-sig")

    aff = sorted(aff_rows, key=lambda r: (r["customer_id"], r["org_type"], r["start"]))
    pd.DataFrame({
        "customer_id": [ids[r["customer_id"]] for r in aff],
        "org_type": [r["org_type"] for r in aff],
        "org_id": [r["org_id"] for r in aff],
        "start_date": [month_label(r["start"]) for r in aff],
        "end_date": ["" if r["end"] is None else month_label(r["end"]) for r in aff],
    }).to_csv(out / "affiliations.csv", index=False, encoding="utf-8-sig")

    hold = sorted(hold_rows, key=lambda r: (r["i"], r["month"], r["product"]))
    pd.DataFrame({
        "customer_id": [ids[r["i"]] for r in hold],
        "product_id": [r["product"] for r in hold],
        "role": [r["role"] for r in hold],
        "amount": [r["amount"] for r in hold],
        "start_date": [month_label(r["month"]) for r in hold],
        "policy_id": [r["policy_id"] for r in hold],
    }).to_csv(out / "holdings.csv", index=False, encoding="utf-8-sig")

    cutoff_abs = _abs_month(CUTOFF_MONTH)
    rows = []
    for i in range(len(people)):
        m = int(target_month[i])
        if m <= 0:
            split = "none"
        elif _abs_month(m) <= cutoff_abs:
            split = "train"
        else:
            split = "eval"
        rows.append({"customer_id": ids[i], "adopt_month": m,
                     "y": int(m > 0), "split": split})
    pd.DataFrame(rows).to_csv(out / "truth.csv", index=False, encoding="utf-8-sig")

    with open(out / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def write_null_controls(out_dir, rels, aff_rows, ids, seed):
    """两个零对照：打乱关系（保度数/类型/时间）与打乱组织归属（保组织规模）。"""
    out = Path(out_dir)
    rng = np.random.default_rng(seed * 1000 + 911)

    rel = pd.DataFrame({
        "src": [ids[r["src"]] for r in rels],
        "dst": [ids[r["dst"]] for r in rels],
        "rel_type": [r["rel_type"] for r in rels],
        "basis": [r["basis"] for r in rels],
        "ts": [month_label(r["month"]) for r in rels],
    })
    new_dst = rel["dst"].to_numpy().copy()
    for rt in rel["rel_type"].unique():
        idx = np.nonzero(rel["rel_type"].to_numpy() == rt)[0]
        if idx.size > 1:
            new_dst[idx] = rel["dst"].to_numpy()[idx[rng.permutation(idx.size)]]
    rel["dst"] = new_dst
    rel.to_csv(out / "relations_shuffled.csv", index=False, encoding="utf-8-sig")

    aff = pd.DataFrame({
        "customer_id": [ids[r["customer_id"]] for r in aff_rows],
        "org_type": [r["org_type"] for r in aff_rows],
        "org_id": [r["org_id"] for r in aff_rows],
        "start_date": [month_label(r["start"]) for r in aff_rows],
        "end_date": ["" if r["end"] is None else month_label(r["end"]) for r in aff_rows],
    })
    new_cid = aff["customer_id"].to_numpy().copy()
    for ot in aff["org_type"].unique():
        idx = np.nonzero(aff["org_type"].to_numpy() == ot)[0]
        if idx.size > 1:
            new_cid[idx] = aff["customer_id"].to_numpy()[idx[rng.permutation(idx.size)]]
    aff["customer_id"] = new_cid
    aff.to_csv(out / "affiliations_shuffled.csv", index=False, encoding="utf-8-sig")


def generate(seed=101, n=4000, out_dir="bank_data", write_nulls=True,
             target_rate=None, horizon=HORIZON_MONTHS, cutoff=CUTOFF_MONTH):
    """生成一档银行四表数据，返回 meta。"""
    if target_rate is not None:
        MECHANISM["target"]["base_rate"] = float(target_rate)
    MECHANISM["target"]["horizon_months"] = int(horizon)
    MECHANISM["target"]["cutoff_month"] = int(cutoff)

    rng_people = np.random.default_rng(seed * 1000 + 11)
    rng_profile = np.random.default_rng(seed * 1000 + 13)
    rng_org = np.random.default_rng(seed * 1000 + 17)
    rng_link = np.random.default_rng(seed * 1000 + 19)
    rng_target = np.random.default_rng(seed * 1000 + 23)
    rng_hold = np.random.default_rng(seed * 1000 + 29)
    rng_rel = np.random.default_rng(seed * 1000 + 31)

    people, households = _build_households(rng_people, n)
    for i, p in enumerate(people):
        hh = households[p["hh"]]
        p["h_ins"] = hh["h_ins"]
        p["h_wealth"] = hh["h_wealth"]
        p["h_inc"] = hh["h_inc"]
    _assign_profiles(rng_profile, people, households)
    _link_cross_household_parents(rng_link, people)
    aff_rows, company_effect, company_industry, industry_effect, n_companies = \
        _build_organizations(rng_org, people, n)
    MECHANISM["organization"]["n_companies"] = n_companies
    bucket_eff = _bucket_effects(rng_profile, people)

    # 未成年时被父母投保过：既是行为机制，也是路径通道的证据
    rng_child = np.random.default_rng(seed * 1000 + 41)
    childhood_flags = np.zeros(len(people), dtype=np.float64)
    for i, p in enumerate(people):
        if p["age0"] >= 18 and p["parents"] and \
                rng_child.random() < MECHANISM["family"]["childhood_policy_rate"]:
            childhood_flags[i] = 1.0

    target_month, eta, adapt_stats = _simulate_target(
        rng_target, people, company_effect, industry_effect, bucket_eff, childhood_flags)
    hold_rows, policies, policy_edges = _build_holdings_and_policies(
        rng_hold, people, target_month, childhood_flags)
    rels = _build_relations(rng_rel, people, policy_edges)

    ids = [f"C{i + 1:05d}" for i in range(len(people))]
    cutoff_abs = _abs_month(cutoff)
    stats = _stats(people, rels, aff_rows, hold_rows, target_month, cutoff_abs)
    stats["n_companies"] = n_companies
    meta = {
        "generator": "fkgb.synth.bank",
        "seed": seed, "n": len(people), "target_product": TARGET_PRODUCT,
        "products": PRODUCTS, "rel_types": list(REL_TYPES),
        "month_origin": f"{MONTH_ORIGIN[0]:04d}-{MONTH_ORIGIN[1]:02d}",
        "horizon_months": horizon, "cutoff_month": cutoff,
        "cutoff_date": month_label(_abs_month(cutoff)),
        "mechanism": MECHANISM,
        "target_simulation": adapt_stats,
        "stats": stats,
        "null_controls": {
            "relations_shuffled.csv": "同一 rel_type 内随机重连 dst；保留每点度数、各类型边数与时间",
            "affiliations_shuffled.csv": "同一 org_type 内随机置换 customer_id；保留组织规模与起止日期",
        },
    }
    write_tables(out_dir, people, rels, aff_rows, hold_rows, target_month, meta)
    if write_nulls:
        write_null_controls(out_dir, rels, aff_rows, ids, seed)
    return meta
