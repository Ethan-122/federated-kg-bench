"""补充探查：共享账户贷款的状态/时间/金额，以及负例是否只是删失。"""
import os
import pandas as pd

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "berka")


def load(name):
    return pd.read_csv(os.path.join(DATA, name), sep=";", dtype=str)


loan = load("loan.asc")
disp = load("disp.asc")

acc_clients = disp.groupby("account_id")["client_id"].nunique()
loan["n_clients"] = loan["account_id"].map(acc_clients).astype(int)
loan["shared"] = (loan["n_clients"] >= 2).astype(int)
loan["bad"] = loan["status"].isin(["B", "D"]).astype(int)
loan["year"] = loan["date"].str[:2].astype(int) + 1900
loan["amount"] = loan["amount"].astype(float)
loan["duration"] = loan["duration"].astype(int)
loan["payments"] = loan["payments"].astype(float)

print("status × shared:")
print(pd.crosstab(loan["status"], loan["shared"], margins=True).to_string())

print("\n按 shared 分组的贷款年份:")
print(loan.groupby("shared")["year"].describe().to_string())

print("\n按 status 分组的贷款年份:")
print(loan.groupby("status")["year"].describe().to_string())

print("\n按 shared×status 的金额/期限:")
print(loan.groupby(["shared", "status"])[["amount", "duration", "payments"]].median().to_string())

print("\n共享账户贷款逐个状态:")
print(loan[loan.shared == 1][["loan_id", "account_id", "date", "amount", "duration", "status"]].to_string(index=False))

# 贷款起始日 vs 数据截止日 981231，剩余期限
loan["start"] = pd.to_datetime("19" + loan["date"], format="%Y%m%d")
loan["end"] = loan["start"] + pd.to_timedelta(loan["duration"], unit="D")
cutoff = pd.Timestamp("1998-12-31")
loan["finished_before_cutoff"] = (loan["end"] <= cutoff).astype(int)
print("\n按 shared×status 的贷款在数据截止前是否到期:")
print(pd.crosstab([loan["shared"], loan["status"]], loan["finished_before_cutoff"]).to_string())

# 共享账户里，是否有 status C 且已过到期日的（说明 C 不完全是删失）
print("\n共享账户 status=C 且已到期:", int(((loan.shared == 1) & (loan.status == "C") & (loan.finished_before_cutoff == 1)).sum()))
print("共享账户 status=C 未到期:", int(((loan.shared == 1) & (loan.status == "C") & (loan.finished_before_cutoff == 0)).sum()))
