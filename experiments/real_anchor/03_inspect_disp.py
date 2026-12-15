import os
import pandas as pd

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "berka")
disp = pd.read_csv(os.path.join(DATA, "disp.asc"), sep=";", dtype=str)
disp["account_id"] = disp["account_id"].astype(int)
disp["client_id"] = disp["client_id"].astype(int)
g = disp.groupby("account_id")["type"].agg(lambda s: "+".join(sorted(s)))
print(g.value_counts().to_string())
# 共享账户的类型组合
shared = disp.groupby("account_id").filter(lambda x: len(x) >= 2)
print("\n共享账户类型组合:")
print(shared.groupby("account_id")["type"].agg(lambda s: "+".join(sorted(s))).value_counts().to_string())
# 贷款账户中共享账户的类型组合
loan = pd.read_csv(os.path.join(DATA, "loan.asc"), sep=";", dtype=str)
loan["account_id"] = loan["account_id"].astype(int)
loan_shared = set(loan["account_id"]) & set(shared["account_id"])
print(f"\n贷款账户中的共享账户数={len(loan_shared)}")
print(shared[shared["account_id"].isin(loan_shared)].groupby("account_id")["type"].agg(lambda s: "+".join(sorted(s))).value_counts().to_string())
# 每类客户的贷款情况
loan_acc = set(loan["account_id"])
disp["has_loan"] = disp["account_id"].isin(loan_acc)
print("\ndisp.type × has_loan:")
print(pd.crosstab(disp["type"], disp["has_loan"]).to_string())
print("\n有贷款的 disp 行按 type:")
print(disp[disp.has_loan].groupby("type")["client_id"].nunique().to_string())
