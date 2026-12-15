"""潜在客户挖掘管线：打分 → 名单 → 解释路径 → 关系质量诊断。

输入三张表（客户表、关系表、产品持有表）与一个目标产品，对**尚未持有该产品**的客户
打分排序，输出名单与每个候选的 top-N 解释路径（可读中文句子 + 可回溯的边行号）。

产物（``--out-dir``）：
    ranking.csv         customer_id,score,rank
    explanations.csv    每个候选的 top-N 路径（句子 + 边行号）
    explanations.json   同上，机器可读，可直接渲染成解释图
    diagnostics.json    图规模、度数、逐关系类型的持有同配性（关系质量诊断）
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from ..config import EngineConfig
from ..features.scoring import build_feature_matrix as _build_feature_matrix
from ..features.scoring import fit_and_score, load_inputs, rank_candidates
from ..graph.relgraph import compute_relation_features, enumerate_paths, pick_diverse, render_sentence


def build_explanations(inputs, cfg: EngineConfig, ranked):
    """为前 ``cfg.explain_top`` 个候选（0 = 全部）构造解释路径。"""
    top = len(ranked) if cfg.explain_top <= 0 else min(cfg.explain_top, len(ranked))
    out = []
    for row in ranked[:top]:
        cid = row["customer_id"]
        s_idx = inputs.graph.index[cid]
        paths = pick_diverse(enumerate_paths(inputs, cfg, s_idx), cfg.top_paths)
        rec = {
            "customer_id": cid,
            "rank": row["rank"],
            "score": row["score"],
            "paths": [],
        }
        for pr, p in enumerate(paths, start=1):
            node_ids = [inputs.graph.node_ids[i] for i in p["node_idxs"]]
            edge_lines = [st[0] for st in p["steps"]]
            rel_types = [st[1] for st in p["steps"]]
            rec["paths"].append({
                "path_rank": pr,
                "hops": p["hops"],
                "weight": round(p["weight"], 6),
                "sentence": render_sentence(inputs, cfg, p),
                "node_ids": node_ids,
                "rel_types": rel_types,
                "edge_rows": edge_lines,
            })
        out.append(rec)
    return out


def diagnostics(inputs, cfg: EngineConfig):
    """关系质量诊断：逐关系类型的持有同配性 vs 随机期望。"""
    g = inputs.graph
    cust_holder = inputs.customer_holders()
    base = float(cust_holder.mean()) if cust_holder.size else 0.0
    deg = g.degrees(inputs.n_cust)

    per_type = {}
    for u, v, rt, _line in g.edges:
        if u >= inputs.n_cust or v >= inputs.n_cust:
            continue
        d = per_type.setdefault(rt, {"edges": 0, "both_holder": 0, "one_holder": 0})
        d["edges"] += 1
        h1, h2 = cust_holder[u], cust_holder[v]
        if h1 and h2:
            d["both_holder"] += 1
        elif h1 or h2:
            d["one_holder"] += 1

    for rt, d in per_type.items():
        n_e = max(d["edges"], 1)
        d["both_holder_rate"] = round(d["both_holder"] / n_e, 4)
        d["one_holder_rate"] = round(d["one_holder"] / n_e, 4)
        d["expected_both_holder_rate"] = round(base * base, 4)
        d["holder_concordance_lift"] = (
            round(d["both_holder_rate"] / (base * base), 3) if base > 0 else None
        )

    return {
        "target_product": cfg.target_product,
        "n_customers": int(inputs.n_cust),
        "n_nodes": int(g.n),
        "n_edges": int(len(g.edges)),
        "base_holder_rate": round(base, 4),
        "n_holders": int(cust_holder.sum()),
        "degree": {
            "mean": round(float(deg.mean()), 3),
            "median": float(np.median(deg)),
            "p99": float(np.percentile(deg, 99)),
            "max": float(deg.max()),
            "isolated": int((deg == 0).sum()),
        },
        "per_rel_type": per_type,
        "config": {
            "max_hops": cfg.max_hops,
            "hop_decay": cfg.hop_decay,
            "rel_types": list(cfg.rel_types) if cfg.rel_types else None,
            "rel_weights": cfg.rel_weights,
            "path_patterns": [list(p) for p in cfg.path_patterns] if cfg.path_patterns else None,
            "as_of": cfg.as_of,
        },
    }


def graph_payload(inputs, cfg: EngineConfig, explanations):
    """解释路径的图数据结构（节点/边/候选），供渲染器直接消费。"""
    nodes = {}
    edges = {}
    edge_by_line = {e[3]: e for e in inputs.graph.edges}

    def node_type(nid):
        if nid in inputs.types and inputs.types[nid]:
            return inputs.types[nid]
        idx = inputs.graph.index.get(nid)
        return "客户" if idx is not None and idx < inputs.n_cust else "实体"

    for rec in explanations:
        nodes[rec["customer_id"]] = {
            "label": inputs.names.get(rec["customer_id"], rec["customer_id"]),
            "type": node_type(rec["customer_id"]),
            "role": "candidate",
        }
        for p in rec["paths"]:
            for nid in p["node_ids"]:
                nodes.setdefault(nid, {
                    "label": inputs.names.get(nid, nid),
                    "type": node_type(nid),
                    "role": "holder" if inputs.holder_mask[inputs.graph.index[nid]] else "via",
                })
            for line in p["edge_rows"]:
                u, v, rt, _ = edge_by_line[line]
                edges[str(line)] = {
                    "line": line,
                    "src": inputs.graph.node_ids[u],
                    "dst": inputs.graph.node_ids[v],
                    "rel_type": rt,
                    "src_label": inputs.names.get(inputs.graph.node_ids[u], inputs.graph.node_ids[u]),
                    "dst_label": inputs.names.get(inputs.graph.node_ids[v], inputs.graph.node_ids[v]),
                }
    return {
        "target_product": cfg.target_product,
        "config": {
            "max_hops": cfg.max_hops,
            "hop_decay": cfg.hop_decay,
            "rel_types": list(cfg.rel_types) if cfg.rel_types else None,
        },
        "rel_phrases": {rt: cfg.phrase_of(rt, True) for rt in sorted({e[2] for e in inputs.graph.edges})},
        "nodes": nodes,
        "edges": edges,
        "candidates": explanations,
    }


_graph_payload = graph_payload


def run(cfg: EngineConfig, verbose=True):
    """跑完整管线并写出 4 个产物文件。"""
    os.makedirs(cfg.out_dir, exist_ok=True)
    inputs = load_inputs(cfg)

    res = fit_and_score(inputs, cfg)
    ranked = rank_candidates(res["cand_ids"], res["scores"])
    explanations = build_explanations(inputs, cfg, ranked)

    rank_path = os.path.join(cfg.out_dir, "ranking.csv")
    pd.DataFrame(ranked).to_csv(rank_path, index=False, encoding="utf-8-sig")

    rows = []
    for rec in explanations:
        if not rec["paths"]:
            rows.append({
                "customer_id": rec["customer_id"], "customer_rank": rec["rank"],
                "path_rank": 0, "hops": 0, "path_weight": 0.0,
                "sentence": "在给定关系与跳数内没有找到持有该产品的关联人",
                "rel_types": "", "edge_rows": "", "node_ids": rec["customer_id"],
            })
            continue
        for p in rec["paths"]:
            rows.append({
                "customer_id": rec["customer_id"], "customer_rank": rec["rank"],
                "path_rank": p["path_rank"], "hops": p["hops"], "path_weight": p["weight"],
                "sentence": p["sentence"],
                "rel_types": ">".join(p["rel_types"]),
                "edge_rows": "|".join(f"relations.csv:{ln}" for ln in p["edge_rows"]),
                "node_ids": ">".join(p["node_ids"]),
            })
    exp_path = os.path.join(cfg.out_dir, "explanations.csv")
    pd.DataFrame(rows).to_csv(exp_path, index=False, encoding="utf-8-sig")

    payload = graph_payload(inputs, cfg, explanations)
    payload["meta"] = {
        "n_train": res["n_train"], "n_pos": res["n_pos"], "n_candidates": res["n_cand"],
        "design_names": res["design_names"],
    }
    with open(os.path.join(cfg.out_dir, "explanations.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    diag = diagnostics(inputs, cfg)
    with open(os.path.join(cfg.out_dir, "diagnostics.json"), "w", encoding="utf-8") as f:
        json.dump(diag, f, ensure_ascii=False, indent=2)

    if verbose:
        print(f"训练行 {res['n_train']}（正例 {res['n_pos']}），候选 {res['n_cand']}")
        print(f"候选解释 {len(explanations)} 个；无可用路径的解释条数 "
              f"{sum(1 for r in explanations if not r['paths'])}")
        print(f"名单：{rank_path}")
        print(f"解释：{exp_path}")
        print("\nTop-5 预览：")
        for row in ranked[:5]:
            print(f"  #{row['rank']:>3} {row['customer_id']} score={row['score']:.4f}")
            rec = next(r for r in explanations if r["customer_id"] == row["customer_id"])
            for p in rec["paths"]:
                print(f"       - {p['sentence']}  [边行 {p['edge_rows']}]")

    return {
        "ranking": ranked,
        "explanations": explanations,
        "diagnostics": diag,
        "inputs": inputs,
        "fit": res,
    }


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


_parse_weights = parse_weights


def parse_patterns(text):
    if not text:
        return None
    pats = []
    for part in text.split(";"):
        part = part.strip()
        if not part:
            continue
        pats.append(tuple(x.strip() for x in part.split("->") if x.strip()))
    return tuple(pats)


_parse_patterns = parse_patterns


def add_mine_arguments(p):
    """把挖掘管线命令行参数挂到给定 parser 上（CLI 子命令复用）。"""
    p.add_argument("--customers", required=True)
    p.add_argument("--relations", required=True)
    p.add_argument("--holdings", required=True)
    p.add_argument("--target-product", required=True)
    p.add_argument("--out-dir", default="out")
    p.add_argument("--entities", default=None)
    p.add_argument("--id-col", default="customer_id")
    p.add_argument("--src-col", default="src")
    p.add_argument("--dst-col", default="dst")
    p.add_argument("--rel-col", default="rel_type")
    p.add_argument("--ts-col", default="ts")
    p.add_argument("--hold-id-col", default="customer_id")
    p.add_argument("--hold-product-col", default="product")
    p.add_argument("--hold-date-col", default="date")
    p.add_argument("--as-of", type=float, default=None)
    p.add_argument("--max-hops", type=int, default=3)
    p.add_argument("--hop-decay", type=float, default=0.5)
    p.add_argument("--rel-types", default=None, help="逗号分隔的关系类型白名单，默认全部")
    p.add_argument("--rel-weights", default=None, help="type=value，逗号分隔")
    p.add_argument("--path-patterns", default=None,
                   help="关系类型序列白名单，如 spouse->colleague;colleague->colleague")
    p.add_argument("--max-expand-degree", type=int, default=500)
    p.add_argument("--explain-top", type=int, default=0, help="0 = 对全部候选出解释")
    p.add_argument("--top-paths", type=int, default=3)
    p.add_argument("--max-paths-scan", type=int, default=50000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rel-phrases", default=None, help="type=中文说法，逗号分隔，覆盖默认词表")
    return p


def build_parser():
    p = argparse.ArgumentParser(description="多跳关系找潜在客户")
    return add_mine_arguments(p)


def cfg_from_args(args) -> EngineConfig:
    phrases = {}
    if args.rel_phrases:
        for part in args.rel_phrases.split(","):
            if "=" in part:
                k, v = part.split("=", 1)
                phrases[k.strip()] = (v.strip(), v.strip())
    return EngineConfig(
        customers=args.customers,
        relations=args.relations,
        holdings=args.holdings,
        target_product=args.target_product,
        out_dir=args.out_dir,
        entities=args.entities,
        id_col=args.id_col,
        src_col=args.src_col,
        dst_col=args.dst_col,
        rel_col=args.rel_col,
        ts_col=args.ts_col,
        hold_id_col=args.hold_id_col,
        hold_product_col=args.hold_product_col,
        hold_date_col=args.hold_date_col,
        as_of=args.as_of,
        max_hops=args.max_hops,
        hop_decay=args.hop_decay,
        rel_types=tuple(x.strip() for x in args.rel_types.split(",")) if args.rel_types else None,
        rel_weights=parse_weights(args.rel_weights),
        path_patterns=parse_patterns(args.path_patterns),
        max_expand_degree=args.max_expand_degree,
        explain_top=args.explain_top,
        top_paths=args.top_paths,
        max_paths_scan=args.max_paths_scan,
        seed=args.seed,
        rel_phrases=phrases,
    )


def main(argv=None):
    args = build_parser().parse_args(argv)
    run(cfg_from_args(args))


if __name__ == "__main__":
    main()
