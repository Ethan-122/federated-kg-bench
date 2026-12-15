"""探查 Berka 数据：行数、贷款状态、共同账户关系与标签重叠情况。"""
import os
import pandas as pd

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "berka")


def load(name):
    return pd.read_csv(os.path.join(DATA, name), sep=";", dtype=str)


def main():
    tables = {}
    for name in ["account", "client", "disp", "card", "loan", "order", "trans", "district"]:
        df = load(name + ".asc")
        tables[name] = df
        print(f"{name:9s} rows={len(df):>8,d} cols={len(df.columns)}")

    loan = tables["loan"]
    print("\nloan.status 原始计数:")
    print(loan["status"].value_counts().to_string())

    disp = tables["disp"]
    print("\ndisp.type 计数:")
    print(disp["type"].value_counts().to_string())

    # 每个账户的客户数
    acc_clients = disp.groupby("account_id")["client_id"].nunique()
    print("\n每账户客户数分布:")
    print(acc_clients.value_counts().sort_index().to_string())
    shared_acc = set(acc_clients[acc_clients >= 2].index)
    print(f"共享账户(>=2 客户)={len(shared_acc)}, 涉及客户={disp[disp.account_id.isin(shared_acc)].client_id.nunique()}")

    # 每个客户的账户数
    cli_accs = disp.groupby("client_id")["account_id"].nunique()
    print("\n每客户账户数分布:")
    print(cli_accs.value_counts().sort_index().to_string())

    # 贷款账户归属
    loan_acc = loan["account_id"].unique()
    acc_owner_cnt = disp.groupby("account_id")["client_id"].nunique()
    loan_owner_cnt = acc_owner_cnt.reindex(loan_acc).fillna(0).astype(int)
    print("\n贷款账户的客户数分布:")
    print(loan_owner_cnt.value_counts().sort_index().to_string())
    print(f"贷款账户总数={len(loan_acc)}, 其中共享账户={int((loan_owner_cnt >= 2).sum())}")

    # 客户级贷款：每个客户关联的所有贷款
    disp_loan = disp.merge(loan, on="account_id", how="inner")
    print(f"\n客户-贷款行数={len(disp_loan)}, 涉及客户={disp_loan.client_id.nunique()}, 贷款={disp_loan.loan_id.nunique()}")
    per_client_loans = disp_loan.groupby("client_id")["loan_id"].nunique()
    print("每客户贷款笔数分布:")
    print(per_client_loans.value_counts().sort_index().to_string())

    # 客户级标签：任一笔 B/D
    disp_loan["bad"] = disp_loan["status"].isin(["B", "D"]).astype(int)
    client_bad_any = disp_loan.groupby("client_id")["bad"].max()
    print(f"\n客户级(任一贷款 B/D) 正例={int(client_bad_any.sum())} / {len(client_bad_any)} "
          f"= {client_bad_any.mean():.4f}")

    # 共享贷款账户上的一致性：同一贷款被多个客户共享
    loan_clients = disp_loan.groupby("loan_id")["client_id"].nunique()
    print("\n每笔贷款的关联客户数分布:")
    print(loan_clients.value_counts().sort_index().to_string())

    # 多客户贷款中，客户对同一贷款的标签天然相同
    multi_loan_ids = loan_clients[loan_clients >= 2].index
    multi = disp_loan[disp_loan.loan_id.isin(multi_loan_ids)]
    print(f"多客户贷款笔数={len(multi_loan_ids)}, 涉及客户-贷款行={len(multi)}, 涉及客户={multi.client_id.nunique()}")

    # 有贷款的客户里，有多少处在共同账户对中
    co_pairs = []
    for acc in shared_acc:
        cl = sorted(disp.loc[disp.account_id == acc, "client_id"].unique())
        for i in range(len(cl)):
            for j in range(i + 1, len(cl)):
                co_pairs.append((cl[i], cl[j]))
    print(f"\n共同账户客户对={len(co_pairs)} (去重对={len(set(tuple(sorted(p)) for p in co_pairs))})")

    loan_clients_set = set(client_bad_any.index)
    pair_edges = sorted(set(tuple(sorted(p)) for p in co_pairs))
    both_loan = [(a, b) for a, b in pair_edges if a in loan_clients_set and b in loan_clients_set]
    print(f"两端都有贷款的共账户对={len(both_loan)}, 涉及客户={len(set([x for e in both_loan for x in e]))}")
    print(f"有贷款且至少一个共账户邻居的客户={len(set([x for e in both_loan for x in e]))} / {len(loan_clients_set)}")

    # 两端都有贷款的对里，标签一致情况
    if both_loan:
        agree = sum(1 for a, b in both_loan if client_bad_any[a] == client_bad_any[b])
        print(f"两端都有贷款的对中标签一致={agree}/{len(both_loan)} = {agree/len(both_loan):.3f}")

    # 多客户账户贷款占客户级标签的比重
    multi_clients = set(multi.client_id)
    multi_bad = multi.groupby("client_id")["bad"].max()
    print(f"\n有贷款客户中，其贷款包含共享账户贷款的客户={len(multi_clients)} "
          f"({len(multi_clients)/len(loan_clients_set):.3f})")
    print(f"其中标签为 B/D 的={int(multi_bad.sum())}/{len(multi_bad)}")

    # 时间范围
    print("\nloan.date 范围:", loan["date"].min(), "~", loan["date"].max())
    print("trans.date 范围:", tables["trans"]["date"].min(), "~", tables["trans"]["date"].max())


if __name__ == "__main__":
    main()
