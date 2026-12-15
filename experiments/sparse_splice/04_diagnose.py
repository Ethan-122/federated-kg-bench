#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""04 诊断：覆盖率对名单的实际含义 + 关系特征稀疏度。

只跑 seed0、seg2（验证段），回答三个问题：
1) 20% 身份覆盖后，图上真正可见的持有者有多少？
2) 1/2/3 跳关系特征在客户行上有多少非零、典型取值多大？
3) 20% 覆盖对 top-5% 名单意味着什么：名单里最多有多少人能被关系特征影响？
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
RESULTS = os.path.join(HERE, "results")
from fkgb.config import EngineConfig  # noqa: E402
from fkgb.features.scoring import fit_and_score, load_inputs  # noqa: E402
from fkgb.graph.relgraph import compute_relation_features  # noqa: E402

TARGET_NAME = "RECIBO"


def cfg_of(version, seg, as_of):
    base = os.path.join(DATA, "engine", "seed0", version, seg)
    return EngineConfig(
        customers=os.path.join(base, "customers.csv"),
        relations=os.path.join(base, "relations.csv"),
        holdings=os.path.join(base, "holdings.csv"),
        target_product=TARGET_NAME, out_dir=os.path.join(HERE, "logs", "_tmp"),
        max_hops=3, hop_decay=0.5, seed=42, as_of=as_of)


def main():
    lab = pd.read_csv(os.path.join(DATA, "labels", "seg2.csv")).set_index("customer_id")
    out = {}
    for version in ["A_original_degree", "B_berka_sparse"]:
        cfg = cfg_of(version, "seg2", 12)
        inputs = load_inputs(cfg)
        feats_all = compute_relation_features(inputs, cfg)
        feats = {k: v[: inputs.n_cust] for k, v in feats_all.items()}
        ids = np.array(inputs.ids)
        deg = inputs.graph.degrees(inputs.n_cust)
        linked = deg > 0

        lab_v = lab.reindex(ids)
        pool = (lab_v["present"] & ~lab_v["holder_at_as_of"] &
                lab_v["complete_followup"]).to_numpy()
        y = lab_v["acquired"].to_numpy()

        # 1) 图侧覆盖
        c_ids = set(ids.tolist())
        cc_deg = np.zeros(inputs.n_cust)
        for i, cid in enumerate(ids):
            if not linked[i]:
                continue
            nbrs = inputs.graph.adj[inputs.graph.index[cid]]
            cc_deg[i] = sum(1 for v, _rt, _ln, _fw in nbrs
                            if inputs.graph.node_ids[v] in c_ids)
        holders_visible = int((linked & (lab_v["holder_at_as_of"].to_numpy() == 1)).sum())
        holders_all = int((lab_v["holder_at_as_of"].to_numpy() == 1).sum())
        holder_rate_visible = holders_visible / max(linked.sum(), 1)
        reach = {}
        for h in [1, 2, 3]:
            v = feats[f"rel_reach_h{h}"]
            reach[h] = {
                "mean": round(float(v[linked].mean()), 2),
                "median": float(np.median(v[linked])),
                "p90": float(np.percentile(v[linked], 90)),
            }
        sparsity = {}
        for h in [1, 2, 3]:
            cnt = feats[f"rel_holder_cnt_h{h}"][linked]
            frac = feats[f"rel_holder_frac_h{h}"][linked]
            sparsity[f"h{h}"] = {
                "holder_cnt_mean": round(float(cnt.mean()), 3),
                "holder_cnt_zero_share": round(float((cnt == 0).mean()), 4),
                "holder_cnt_max": float(cnt.max()),
                "holder_frac_mean": round(float(frac.mean()), 5),
                "reach_mean": reach[h]["mean"],
            }

        # 2) top-5% 名单里被覆盖的比例（k0 vs k3）
        scores = {}
        for k in [0, 3]:
            cfgk = EngineConfig(**{**cfg.__dict__, "max_hops": k})
            if k == 0:
                res = fit_and_score(inputs, cfgk)
            else:
                f = {key: v for key, v in feats.items()
                     if int(key.rsplit("_h", 1)[1]) <= k}
                res = fit_and_score(inputs, cfgk, feats=f)
            scores[k] = dict(zip(res["cand_ids"], res["scores"]))

        topinfo = {}
        for k in [0, 3]:
            idx = np.nonzero(pool)[0]
            s = np.array([scores[k][ids[i]] for i in idx])
            top = idx[np.argsort(-s, kind="stable")[: max(1, int(round(len(idx) * 0.05)))]]
            yt = y[top]
            topinfo[f"k{k}"] = {
                "list_size": int(len(top)),
                "linked_share": round(float(linked[top].mean()), 4),
                "hits": int(yt.sum()),
                "hits_linked": int((yt & linked[top]).sum()),
                "hits_unlinked": int((yt & ~linked[top]).sum()),
                "base_rate": round(float(y[idx].mean()), 4),
            }

        out[version] = {
            "n_linked_customers": int(linked.sum()),
            "coverage_of_present": round(float(linked.sum() / len(ids)), 4),
            "mean_total_degree_linked": round(float(deg[linked].mean()), 3),
            "mean_customer_neighbor_degree": round(float(cc_deg[linked].mean()), 3),
            "mean_anonymous_neighbor_degree": round(
                float((deg[linked] - cc_deg[linked]).mean()), 3),
            "visible_holders": holders_visible,
            "all_holders": holders_all,
            "visible_holder_share": round(holders_visible / max(holders_all, 1), 4),
            "holder_rate_among_linked": round(holder_rate_visible, 4),
            "expected_visible_holders_1hop": round(
                float(cc_deg[linked].mean() * holder_rate_visible), 3),
            "reach": reach,
            "feature_sparsity": sparsity,
            "top5_list": topinfo,
        }
        print(version, json.dumps(out[version], ensure_ascii=False, indent=2), flush=True)

    with open(os.path.join(RESULTS, "diagnose.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
