"""Berka PKDD'99 真实关系锚点实验。

问题：真实银行客户之间的共同账户关系，能否为坏账预测提供可利用信号？
- 标签：loan.status 的 B/D = 坏账（正例），A/C = 负例（官方定义见 report.md 引用）。
- 关系：disp 表同一账户下有 2 个客户（Berka 中账户最多 2 个客户）。
- 任务：在 827 个有贷款的客户上预测坏账。
- 对照：A=自身属性；B1=+度数；B2=+邻居客户人口学；B3=+邻居坏账/账户/贷款统计（字面要求，但会诊断为同一账户/同一贷款的重复列）。
- 不确定性：10 次重复 5 折 CV + 行 bootstrap 置信区间 + 1000 次保度随机重连零对照。
"""
import argparse
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import beta, fisher_exact
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from fkgb.eval.lift import summarize_reps, topk_lift

HERE = os.path.dirname(os.path.abspath(__file__))
K_LIST = (0.05, 0.10, 0.20)
EXPECTED_ROWS = {
    "account": 4500,
    "client": 5369,
    "disp": 5369,
    "card": 892,
    "loan": 682,
    "order": 6471,
    "trans": 1056320,
    "district": 77,
}


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_tables(data_dir):
    tables = {}
    for name in EXPECTED_ROWS:
        path = os.path.join(data_dir, name + ".asc")
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        tables[name] = pd.read_csv(path, sep=";", dtype=str)
    return tables


def verify_tables(tables, data_dir):
    rows, hashes = {}, {}
    for name, expected in EXPECTED_ROWS.items():
        n = len(tables[name])
        rows[name] = n
        hashes[name] = sha256(os.path.join(data_dir, name + ".asc"))
        if n != expected:
            log(f"警告：{name} 行数 {n} != 公开统计 {expected}")
        else:
            log(f"{name:9s} rows={n:>8,d}  OK")
    return {"expected_rows": EXPECTED_ROWS, "actual_rows": rows, "sha256": hashes}


def parse_birth(s):
    """birth_number: YYMMDD for men, YYMM+50DD for women."""
    s = str(s).zfill(6)
    yy, mm, dd = int(s[:2]), int(s[2:4]), int(s[4:6])
    female = mm > 50
    if female:
        mm -= 50
    return pd.Timestamp(year=1900 + yy, month=mm, day=dd), int(female)


def to_num(series):
    return pd.to_numeric(series.astype(str).str.replace(",", ".", regex=False), errors="coerce")


def build_cohort(tables):
    loan = tables["loan"].copy()
    disp = tables["disp"].copy()
    client = tables["client"].copy()
    account = tables["account"].copy()
    district = tables["district"].copy()

    # 统一 ID 类型为 int，避免 str/int 合并问题
    disp["client_id"] = to_num(disp["client_id"]).astype(int)
    disp["account_id"] = to_num(disp["account_id"]).astype(int)
    loan["account_id"] = to_num(loan["account_id"]).astype(int)
    client["client_id"] = to_num(client["client_id"]).astype(int)
    account["account_id"] = to_num(account["account_id"]).astype(int)

    # --- 标签（官方定义，原始状态保留）---
    loan["status"] = loan["status"].str.strip()
    loan["bad"] = loan["status"].isin(["B", "D"]).astype(int)
    loan["loan_date"] = pd.to_datetime(loan["date"], format="%y%m%d")
    loan["loan_amount"] = to_num(loan["amount"])
    loan["loan_duration"] = to_num(loan["duration"])
    loan["loan_payments"] = to_num(loan["payments"])

    # --- 账户 / 客户 ---
    account["acct_date"] = pd.to_datetime(account["date"], format="%y%m%d")
    account["freq_code"] = account["frequency"].map(
        {"POPLATEK PO OBRATU": 0, "POPLATEK TYDNE": 1, "POPLATEK MESICNE": 2}
    )
    account["acct_district_id"] = to_num(account["district_id"]).astype(int)

    birth = client["birth_number"].apply(parse_birth)
    client["birth_date"] = [b[0] for b in birth]
    client["sex"] = [b[1] for b in birth]
    client["district_id"] = to_num(client["district_id"]).astype(int)

    district["district_id"] = to_num(district["A1"]).astype(int)
    dcols = [f"A{i}" for i in range(4, 17)]
    for c in dcols:
        district[c] = to_num(district[c])
    dcols = [c for c in dcols if district[c].notna().any()]
    district = district[["district_id"] + dcols]

    # --- 客户 -> 账户 -> 贷款（只取 OWNER：官方文档明确“只有 owner 能申请贷款”）---
    owners = disp[disp["type"] == "OWNER"]
    cohort = owners[["client_id", "account_id"]].merge(
        loan[["loan_id", "account_id", "status", "bad", "loan_date",
              "loan_amount", "loan_duration", "loan_payments"]],
        on="account_id", how="inner",
    )
    cohort["client_id"] = to_num(cohort["client_id"]).astype(int)
    cohort["account_id"] = to_num(cohort["account_id"]).astype(int)
    if cohort["client_id"].duplicated().any():
        raise RuntimeError("存在同一客户多笔贷款，需先定义取哪一笔")
    if loan["account_id"].duplicated().any():
        raise RuntimeError("同一账户有多笔贷款，与官方'每账户最多一笔'不符")

    cohort = cohort.merge(
        client[["client_id", "birth_date", "sex", "district_id"]], on="client_id", how="left"
    )
    cohort = cohort.merge(
        account[["account_id", "acct_date", "freq_code", "acct_district_id"]], on="account_id", how="left"
    )
    cohort = cohort.merge(district, on="district_id", how="left", suffixes=("", "_cli"))

    cohort["age"] = (cohort["loan_date"] - cohort["birth_date"]).dt.days / 365.25
    cohort["acct_age_days"] = (cohort["loan_date"] - cohort["acct_date"]).dt.days
    cohort["loan_year"] = cohort["loan_date"].dt.year
    cohort["loan_monthly"] = cohort["loan_amount"] / cohort["loan_duration"].replace(0, np.nan)
    cohort["loan_total_ratio"] = (
        cohort["loan_payments"] * cohort["loan_duration"] / cohort["loan_amount"].replace(0, np.nan)
    )
    cohort["loan_amount_to_salary"] = cohort["loan_amount"] / (12 * cohort["A11"].replace(0, np.nan))
    cohort["loan_payment_to_salary"] = cohort["loan_payments"] / cohort["A11"].replace(0, np.nan)

    # --- 贷款前的交易统计 ---
    trans = tables["trans"].copy()
    trans["account_id"] = to_num(trans["account_id"]).astype(int)
    trans["trans_date"] = pd.to_datetime(trans["date"], format="%y%m%d")
    trans["amount"] = to_num(trans["amount"])
    trans["balance"] = to_num(trans["balance"])
    trans["is_credit"] = (trans["type"].str.strip() == "PRIJEM").astype(int)

    account_loan_date = cohort.drop_duplicates("account_id").set_index("account_id")["loan_date"]
    tr = trans.merge(
        account_loan_date.reset_index(), on="account_id", how="inner"
    )
    tr = tr[tr["trans_date"] < tr["loan_date"]].copy()
    log(f"贷款前交易行数={len(tr):,d}, 覆盖账户={tr['account_id'].nunique()}")

    g = tr.sort_values("trans_date").groupby("account_id")
    tx = g.agg(
        tx_n=("trans_id", "count"),
        tx_amt_mean=("amount", "mean"),
        tx_amt_std=("amount", "std"),
        tx_amt_min=("amount", "min"),
        tx_amt_max=("amount", "max"),
        tx_bal_mean=("balance", "mean"),
        tx_bal_std=("balance", "std"),
        tx_bal_min=("balance", "min"),
        tx_bal_max=("balance", "max"),
        tx_last_balance=("balance", "last"),
        tx_credit_ratio=("is_credit", "mean"),
        tx_n_ops=("operation", "nunique"),
        tx_last_date=("trans_date", "max"),
    ).reset_index()
    tx["tx_days_since_last"] = (
        account_loan_date.reindex(tx["account_id"]).values - tx["tx_last_date"].values
    ).astype("timedelta64[D]").astype(float)
    tx = tx.drop(columns=["tx_last_date"])

    cohort = cohort.merge(tx, on="account_id", how="left")
    cohort["tx_per_month"] = cohort["tx_n"] / (cohort["acct_age_days"].clip(lower=1) / 30.44)

    # --- 贷款前发卡 ---
    cards = tables["card"].copy()
    cards = cards.merge(disp[["disp_id", "account_id"]], on="disp_id", how="inner")
    cards["account_id"] = to_num(cards["account_id"]).astype(int)
    cards["issued"] = pd.to_datetime(cards["issued"].astype(str).str[:6], format="%y%m%d")
    cards = cards.merge(account_loan_date.reset_index(), on="account_id", how="inner")
    cards = cards[cards["issued"] < cards["loan_date"]]
    card_agg = cards.groupby("account_id").agg(
        card_n=("card_id", "count"),
        card_gold=("type", lambda s: int((s.str.strip() == "gold").sum())),
    ).reset_index()
    cohort = cohort.merge(card_agg, on="account_id", how="left")
    cohort["card_n"] = cohort["card_n"].fillna(0)
    cohort["card_gold"] = cohort["card_gold"].fillna(0)

    # --- 共同账户关系（真实关系，不用属性构造）---
    # Berka 中每个共享账户都是 1 个 OWNER + 1 个 DISPONENT；只有 OWNER 能申请贷款。
    acc_clients = disp.groupby("account_id")["client_id"].nunique()
    shared_acc = set(
        to_num(acc_clients[acc_clients >= 2].reset_index()["account_id"]).astype(int)
    )
    pairs = []          # (owner, disponent)
    pair_types = []
    for acc in sorted(shared_acc):
        rows = disp[disp["account_id"] == acc]
        own = rows.loc[rows["type"] == "OWNER", "client_id"].tolist()
        dis = rows.loc[rows["type"] == "DISPONENT", "client_id"].tolist()
        if len(own) != 1 or len(dis) != 1:
            raise RuntimeError(f"账户 {acc} 的 disposition 不是 1 OWNER + 1 DISPONENT")
        pairs.append((int(own[0]), int(dis[0])))
        pair_types.append("OWNER+DISPONENT")
    pairs = sorted(set(pairs))

    cohort_ids = set(cohort["client_id"])
    cohort_pairs = [(o, d) for o, d in pairs if o in cohort_ids]

    nbr = {o: d for o, d in cohort_pairs}
    cohort["degree"] = cohort["client_id"].map(lambda c: 1 if c in nbr else 0)
    cohort["neighbor_id"] = cohort["client_id"].map(nbr)

    # 全体客户的人口学上下文（用于邻居特征；邻居不必在贷款队列里）
    client_ctx = client.merge(district, on="district_id", how="left", suffixes=("", "_cli"))
    client_ctx = client_ctx.set_index("client_id", drop=False)

    diagnostics = {
        "n_clients_total": int(tables["client"].shape[0]),
        "n_accounts_total": int(tables["account"].shape[0]),
        "n_shared_accounts_all": int(len(shared_acc)),
        "n_clients_in_shared_accounts_all": int(
            disp[disp["account_id"].isin(list(shared_acc))]["client_id"].nunique()
        ),
        "n_coaccount_pairs_all": int(len(pairs)),
        "n_two_owner_accounts": int(sum(1 for t in pair_types if t == "OWNER+OWNER")),
        "n_loan_clients": int(len(cohort)),
        "n_loan_positives": int(cohort["bad"].sum()),
        "positive_rate": float(cohort["bad"].mean()),
        "status_counts": cohort["status"].value_counts().to_dict(),
        "n_cohort_pairs": int(len(cohort_pairs)),
        "n_cohort_clients_with_neighbor": int(cohort["degree"].sum()),
        "n_positives_with_neighbor": int(cohort.loc[cohort["degree"] > 0, "bad"].sum()),
        "n_positives_isolated": int(cohort.loc[cohort["degree"] == 0, "bad"].sum()),
        "n_pairs_both_borrowers": int(
            sum(1 for o, d in cohort_pairs if d in cohort_ids)
        ),
        "n_neighbors_with_own_loan": int(
            sum(1 for o, d in cohort_pairs if d in cohort_ids)
        ),
        "edges_with_positive_endpoint": int(
            sum(1 for o, d in cohort_pairs
                if cohort.set_index("client_id").loc[o, "bad"] == 1
                or (d in cohort_ids and cohort.set_index("client_id").loc[d, "bad"] == 1))
        ),
        "status_by_degree": pd.crosstab(cohort["status"], cohort["degree"]).to_dict(),
    }

    return cohort, cohort_pairs, client_ctx, diagnostics


def own_feature_cols(cohort):
    cols = [
        "age", "sex",
        "A4", "A10", "A11", "A12", "A13", "A14", "A15", "A16",
        "freq_code", "acct_age_days",
        "loan_amount", "loan_duration", "loan_payments", "loan_monthly",
        "loan_total_ratio", "loan_amount_to_salary", "loan_payment_to_salary",
        "loan_year",
        "tx_n", "tx_per_month", "tx_days_since_last",
        "tx_amt_mean", "tx_amt_std", "tx_amt_min", "tx_amt_max",
        "tx_bal_mean", "tx_bal_std", "tx_bal_min", "tx_bal_max",
        "tx_last_balance", "tx_credit_ratio", "tx_n_ops",
        "card_n", "card_gold",
    ]
    return [c for c in cols if c in cohort.columns]


NBR_DEMO_COLS = ["age", "sex", "A4", "A10", "A11", "A12", "A13", "A14", "A15", "A16"]
NBR_LOAN_COLS = ["loan_amount", "loan_duration", "loan_payments", "loan_monthly"]
NBR_ACCT_COLS = [
    "freq_code", "acct_age_days",
    "tx_n", "tx_amt_mean", "tx_bal_mean", "tx_bal_min", "tx_last_balance",
]
NBR_ACCOUNT_COLS = NBR_LOAN_COLS + NBR_ACCT_COLS


def neighbor_matrix(cohort, pairs, client_ctx):
    """按 (owner, neighbor) 对构造邻居特征；孤立客户填 NaN。

    注意：Berka 的共享账户是 OWNER+DISPONENT，邻居（DISPONENT）没有自己的贷款。
    因此 nbr_bad 与 nbr_loan_* 对邻居全部缺失，而不是 0；nbr 的账户/交易统计
    与 owner 是同一账户，属于重复列。
    """
    df = cohort.set_index("client_id", drop=False)
    ctx = client_ctx
    n = len(cohort)
    out = {f"nbr_{c}": np.full(n, np.nan) for c in NBR_DEMO_COLS + NBR_ACCOUNT_COLS}
    out["nbr_bad"] = np.full(n, np.nan)
    out["age_diff"] = np.full(n, np.nan)
    out["same_sex"] = np.full(n, np.nan)
    out["same_district"] = np.full(n, np.nan)

    idx = {cid: i for i, cid in enumerate(cohort["client_id"].tolist())}
    for o, nid in pairs:
        if o not in idx:
            continue
        i = idx[o]
        owner = df.loc[o]
        nb = ctx.loc[nid]
        nbr_age = (owner["loan_date"] - nb["birth_date"]).days / 365.25
        out["nbr_age"][i] = nbr_age
        out["nbr_sex"][i] = nb["sex"]
        for c in ["A4", "A10", "A11", "A12", "A13", "A14", "A15", "A16"]:
            out[f"nbr_{c}"][i] = nb[c]
        out["age_diff"][i] = abs(owner["age"] - nbr_age)
        out["same_sex"][i] = int(owner["sex"] == nb["sex"])
        out["same_district"][i] = int(owner["district_id"] == nb["district_id"])

        if nid in df.index:
            nb2 = df.loc[nid]
            out["nbr_bad"][i] = nb2["bad"]
            for c in NBR_LOAN_COLS + NBR_ACCT_COLS:
                out[f"nbr_{c}"][i] = nb2[c]
        else:
            # 邻居没有自己的贷款；账户/交易统计与 owner 共享同一账户，是重复列
            out["nbr_bad"][i] = np.nan
            for c in NBR_LOAN_COLS:
                out[f"nbr_{c}"][i] = np.nan
            for c in NBR_ACCT_COLS:
                out[f"nbr_{c}"][i] = owner[c]

    return pd.DataFrame(out, index=cohort.index)


def random_bipartite_matching(owners, neighbors, rng):
    """把邻居随机分配给 owner，保持每边度=1。"""
    perm = rng.permutation(np.asarray(neighbors))
    return [(int(o), int(d)) for o, d in zip(owners, perm)]


def make_model(seed):
    return HistGradientBoostingClassifier(
        max_iter=120,
        learning_rate=0.06,
        max_leaf_nodes=15,
        min_samples_leaf=20,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=seed,
    )


def oof_predict(X, y, seed):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    p = np.zeros(len(y), dtype=float)
    Xv = X.values if hasattr(X, "values") else X
    for tr, te in skf.split(Xv, y):
        # 全缺失列（如 B3 臂里 100% 缺失的邻居坏账）在 sklearn>=1.6 的分箱里会直接报错，
        # 这些列本身没有信息量，按训练折丢弃即可，不影响其余列的分箱。
        keep = ~np.isnan(Xv[tr]).all(axis=0)
        m = make_model(seed)
        m.fit(Xv[tr][:, keep], y[tr])
        p[te] = m.predict_proba(Xv[te][:, keep])[:, 1]
    return p


def metrics(y, p, k_list=K_LIST):
    """名单指标（实现见 ``fkgb.eval.lift.topk_lift``，口径逐字保留）。"""
    return topk_lift(y, p, k_list)


def bootstrap_ci(y, preds, n_boot, seed=2026, k_list=K_LIST):
    rng = np.random.default_rng(seed)
    n = len(y)
    arms = list(preds)
    draws = {arm: [] for arm in arms}
    delta_keys = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue
        mb = {}
        for arm in arms:
            mb[arm] = metrics(yb, preds[arm][idx], k_list)
            draws[arm].append(mb[arm])
    # 只保留成功抽样，重新对齐
    for arm in arms:
        draws[arm] = draws[arm]
    ci = {}
    for arm in arms:
        keys = draws[arm][0].keys()
        ci[arm] = {
            k: [float(np.percentile([d[k] for d in draws[arm]], 2.5)),
                float(np.percentile([d[k] for d in draws[arm]], 97.5))]
            for k in keys
        }
    # 配对 Δ：在同一批 bootstrap 样本上计算
    pair_list = [
        ("A", "B1_degree"), ("A", "B2_demo"), ("A", "B3_literal"),
        ("B1_degree", "B2_demo"), ("B1_degree", "B3_literal"), ("B2_demo", "B3_literal"),
    ]
    for a, b in pair_list:
        if a not in preds or b not in preds:
            continue
        da, db = draws[a], draws[b]
        m = min(len(da), len(db))
        ci[f"delta_{b}_minus_{a}"] = {
            k: [float(np.percentile([db[i][k] - da[i][k] for i in range(m)], 2.5)),
                float(np.percentile([db[i][k] - da[i][k] for i in range(m)], 97.5))]
            for k in da[0].keys()
        }
    return ci, len(draws["A"]) if "A" in draws else 0


def group_association(cohort):
    """共同账户组 vs 独立账户组的坏账率对比（仅描述性，不是因果）。"""
    s = cohort[cohort["degree"] > 0]
    e = cohort[cohort["degree"] == 0]
    a, b = int(s["bad"].sum()), int((1 - s["bad"]).sum())
    c, d = int(e["bad"].sum()), int((1 - e["bad"]).sum())
    odds, p = fisher_exact([[a, b], [c, d]])
    def cp_ci(k, n):
        lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
        hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
        return [lo, hi]
    return {
        "shared_n": int(len(s)), "shared_pos": a, "shared_rate": float(a / len(s)),
        "shared_rate_ci95": cp_ci(a, len(s)),
        "exclusive_n": int(len(e)), "exclusive_pos": c, "exclusive_rate": float(c / len(e)),
        "exclusive_rate_ci95": cp_ci(c, len(e)),
        "fisher_odds_ratio": float(odds) if np.isfinite(odds) else None,
        "fisher_p_two_sided": float(p),
    }


def feature_group_auroc(cohort, y, n_repeats=5, seed=42):
    cols = own_feature_cols(cohort)
    loan_terms = {
        "loan_amount", "loan_duration", "loan_payments", "loan_monthly",
        "loan_total_ratio", "loan_amount_to_salary", "loan_payment_to_salary", "loan_year",
    }
    groups = {
        "all_own": cols,
        "no_loan_terms": [c for c in cols if c not in loan_terms],
        "loan_terms_only": [c for c in cols if c in loan_terms],
        "tx_only": [c for c in cols if c.startswith("tx_")],
        "client_demographics_only": ["age", "sex", "A4", "A10", "A11", "A12", "A13", "A14", "A15", "A16"],
    }
    out = {}
    for name, cs in groups.items():
        cs = [c for c in cs if c in cohort.columns]
        X = cohort[cs].astype(float)
        vals = [metrics(y, oof_predict(X, y, seed + r))["auroc"] for r in range(n_repeats)]
        out[name] = {"n_features": len(cs), "auroc_mean": float(np.mean(vals)),
                     "auroc_std": float(np.std(vals, ddof=1))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(HERE, "data", "berka"))
    ap.add_argument("--out-dir", default=os.path.join(HERE, "results"))
    ap.add_argument("--n-repeats", type=int, default=10)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    log("加载数据 ...")
    tables = load_tables(args.data_dir)
    data_check = verify_tables(tables, args.data_dir)

    log("构建客户级样本与真实共同账户关系 ...")
    cohort, pairs, client_ctx, diag = build_cohort(tables)
    log(f"有贷款客户(OWNER)={len(cohort)}, 正例={int(cohort.bad.sum())} ({cohort.bad.mean():.2%})")
    log(f"全体共同账户: 对数={diag['n_coaccount_pairs_all']}, "
        f"共享账户={diag['n_shared_accounts_all']}, 涉及客户={diag['n_clients_in_shared_accounts_all']}, "
        f"双 OWNER 账户={diag['n_two_owner_accounts']}")
    log(f"有贷款的 OWNER-DISPONENT 对={diag['n_cohort_pairs']}, 有邻居的贷款客户={diag['n_cohort_clients_with_neighbor']}")
    log(f"两个端点都是贷款客户的边={diag['n_pairs_both_borrowers']}, 邻居自己有贷款的={diag['n_neighbors_with_own_loan']}")
    log(f"正例中有共同账户邻居={diag['n_positives_with_neighbor']}, 正例中孤立={diag['n_positives_isolated']}")
    log(f"两端任一为正例的共同账户边={diag['edges_with_positive_endpoint']}")

    # 原始状态 × 是否共享账户
    status_by_shared = cohort.groupby("degree")["status"].value_counts().unstack(fill_value=0)
    log("贷款状态 × 是否有共同账户邻居:\n" + status_by_shared.to_string())

    y = cohort["bad"].values.astype(int)
    own_cols = own_feature_cols(cohort)
    nbr = neighbor_matrix(cohort, pairs, client_ctx)

    # 验证“邻居的账户/贷款统计”与自身的关系
    disp_map = (
        tables["disp"].assign(client_id=lambda d: to_num(d["client_id"]).astype(int))
        .set_index("client_id")["account_id"].astype(int)
    )
    active = cohort["degree"] > 0
    dup = {
        "nbr_account_same_ratio": float(
            (cohort.loc[active, "neighbor_id"].astype(int).map(disp_map) ==
             cohort.loc[active, "account_id"]).mean()
        ),
        "nbr_bad_missing_ratio": float(
            nbr.loc[active, "nbr_bad"].isna().mean()
        ),
        "nbr_loan_amount_missing_ratio": float(
            nbr.loc[active, "nbr_loan_amount"].isna().mean()
        ),
        "nbr_bad_values": sorted(
            pd.Series(nbr.loc[active, "nbr_bad"]).dropna().unique().tolist()
        ),
    }
    log(f"邻居账户与自身账户相同比例={dup['nbr_account_same_ratio']:.3f}; "
        f"邻居坏账缺失比例={dup['nbr_bad_missing_ratio']:.3f}; "
        f"邻居贷款金额缺失比例={dup['nbr_loan_amount_missing_ratio']:.3f}; "
        f"邻居坏账取值={dup['nbr_bad_values']}")

    XA = cohort[own_cols].astype(float)
    nbr_demo = nbr[[f"nbr_{c}" for c in NBR_DEMO_COLS] + ["age_diff", "same_sex", "same_district"]]
    XB1 = pd.concat([XA, cohort[["degree"]].astype(float)], axis=1)
    # B2：仅加入“非重复”的邻居人口学信息（年龄/性别/地区），不含邻居贷款与账户统计
    XB2 = pd.concat([XA, cohort[["degree"]].astype(float), nbr_demo], axis=1)
    # B3：字面要求的“邻居坏账 + 邻居账户/贷款统计”，这些在数据里与自身账户/贷款是同一行
    XB3 = pd.concat([XA, cohort[["degree"]].astype(float), nbr], axis=1)

    arms = {"A": XA, "B1_degree": XB1, "B2_demo": XB2, "B3_literal": XB3}
    arm_names = list(arms)

    log("重复 5 折 CV ...")
    rep_metrics = {a: [] for a in arm_names}
    rep_preds = {a: [] for a in arm_names}
    for rep in range(args.n_repeats):
        seed = args.seed + rep
        for a in arm_names:
            p = oof_predict(arms[a], y, seed)
            rep_metrics[a].append(metrics(y, p))
            rep_preds[a].append(p)
        log(f"  repeat {rep + 1}/{args.n_repeats} 完成")

    avg_preds = {a: np.mean(np.vstack(rep_preds[a]), axis=0) for a in arm_names}
    avg_metrics = {a: metrics(y, avg_preds[a]) for a in arm_names}
    rep_summary = summarize_reps(rep_metrics, arm_names)

    # 重复 CV 上的配对差值（同一次重复、同一折，只有特征不同）
    delta_summary = {}
    for a, b in [("A", "B1_degree"), ("A", "B2_demo"), ("A", "B3_literal"),
                 ("B1_degree", "B2_demo"), ("B1_degree", "B3_literal"),
                 ("B2_demo", "B3_literal")]:
        delta_summary[f"{b}_minus_{a}"] = {}
        for key in ["auroc", "lift_5%", "lift_10%", "lift_20%"]:
            vals = [rep_metrics[b][i][key] - rep_metrics[a][i][key] for i in range(args.n_repeats)]
            delta_summary[f"{b}_minus_{a}"][key] = {
                "mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1))
            }

    log("辅助统计：共同账户组 vs 独立账户组 ...")
    group_stats = group_association(cohort)
    log(json.dumps(group_stats, ensure_ascii=False, indent=2))

    log("辅助统计：自身特征分组 AUROC ...")
    feat_groups = feature_group_auroc(cohort, y, n_repeats=5, seed=args.seed)
    log(json.dumps(feat_groups, ensure_ascii=False, indent=2))

    log("行 bootstrap 置信区间 ...")
    boot_ci, n_boot_ok = bootstrap_ci(y, avg_preds, args.n_boot, seed=args.seed + 999)
    log(f"有效 bootstrap 次数={n_boot_ok}")

    # ---- 零对照：保度随机重连（145 个 OWNER 与 145 个 DISPONENT 随机配对）----
    owners = [o for o, d in pairs]
    disponents = [d for o, d in pairs]
    log(f"零对照：{len(owners)} 个 OWNER × {len(disponents)} 个 DISPONENT，随机双射 {args.n_perm} 次 ...")
    cv_seed = args.seed + 777
    pA_fixed = oof_predict(XA, y, cv_seed)
    mA_fixed = metrics(y, pA_fixed)
    pB2_real = oof_predict(XB2, y, cv_seed)
    mB2_real = metrics(y, pB2_real)
    pB3_real = oof_predict(XB3, y, cv_seed)
    mB3_real = metrics(y, pB3_real)

    rng = np.random.default_rng(args.seed + 12345)
    null = {k: [] for k in ["auroc", "lift_5%", "lift_10%", "lift_20%", "delta_auroc",
                            "delta_lift_5%", "delta_lift_10%", "delta_lift_20%"]}
    t0 = time.time()
    for i in range(args.n_perm):
        shuffled = random_bipartite_matching(owners, disponents, rng)
        nbr_i = neighbor_matrix(cohort, shuffled, client_ctx)
        nbr_demo_i = nbr_i[[f"nbr_{c}" for c in NBR_DEMO_COLS] + ["age_diff", "same_sex", "same_district"]]
        XB_i = pd.concat([XA, cohort[["degree"]].astype(float), nbr_demo_i], axis=1)
        p = oof_predict(XB_i, y, cv_seed)
        m = metrics(y, p)
        null["auroc"].append(m["auroc"])
        for k in ["5%", "10%", "20%"]:
            null[f"lift_{k}"].append(m[f"lift_{k}"])
            null[f"delta_lift_{k}"].append(m[f"lift_{k}"] - mA_fixed[f"lift_{k}"])
        null["delta_auroc"].append(m["auroc"] - mA_fixed["auroc"])
        if (i + 1) % 100 == 0:
            log(f"  null {i + 1}/{args.n_perm} ({time.time() - t0:.0f}s)")

    def pval(real, arr, lower_is_better=False):
        arr = np.asarray(arr)
        if lower_is_better:
            return float((1 + np.sum(arr <= real)) / (1 + len(arr)))
        return float((1 + np.sum(arr >= real)) / (1 + len(arr)))

    null_summary = {}
    for k in null:
        arr = np.asarray(null[k])
        null_summary[k] = {
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)),
            "p2.5": float(np.percentile(arr, 2.5)),
            "p50": float(np.percentile(arr, 50)),
            "p97.5": float(np.percentile(arr, 97.5)),
        }
    real_for_null = {
        "auroc": mB2_real["auroc"],
        "lift_5%": mB2_real["lift_5%"],
        "lift_10%": mB2_real["lift_10%"],
        "lift_20%": mB2_real["lift_20%"],
        "delta_auroc": mB2_real["auroc"] - mA_fixed["auroc"],
        "delta_lift_5%": mB2_real["lift_5%"] - mA_fixed["lift_5%"],
        "delta_lift_10%": mB2_real["lift_10%"] - mA_fixed["lift_10%"],
        "delta_lift_20%": mB2_real["lift_20%"] - mA_fixed["lift_20%"],
    }
    pvals = {k: pval(real_for_null[k], null[k]) for k in null}
    percentile = {k: float((np.asarray(null[k]) < real_for_null[k]).mean()) for k in null}

    results = {
        "data_check": data_check,
        "diagnostics": diag,
        "duplication_check": dup,
        "status_by_degree": status_by_shared.to_dict(),
        "feature_counts": {a: int(arms[a].shape[1]) for a in arm_names},
        "cv": {
            "n_repeats": args.n_repeats,
            "avg_pred_metrics": avg_metrics,
            "per_repeat": rep_summary,
            "per_repeat_deltas": delta_summary,
        },
        "group_association": group_stats,
        "feature_groups": feat_groups,
        "bootstrap_ci": boot_ci,
        "null_control": {
            "n_perm": args.n_perm,
            "cv_seed": cv_seed,
            "null_arm": "B2_demo (degree + 邻居人口学，不含重复的邻居账户/贷款列)",
            "A_fixed": mA_fixed,
            "B2_real": mB2_real,
            "B3_real": mB3_real,
            "null_summary": null_summary,
            "real_values": real_for_null,
            "p_values": pvals,
            "real_percentile_in_null": percentile,
        },
    }
    with open(os.path.join(args.out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # 供审阅的客户级表
    keep = ["client_id", "account_id", "neighbor_id", "status", "bad", "degree",
            "age", "sex", "loan_date", "loan_amount", "loan_duration", "loan_payments"]
    cohort[keep].to_csv(os.path.join(args.out_dir, "cohort.csv"), index=False, encoding="utf-8-sig")

    log("完成。结果写入 " + args.out_dir)
    log(json.dumps(avg_metrics, ensure_ascii=False, indent=2))
    log(json.dumps(pvals, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
