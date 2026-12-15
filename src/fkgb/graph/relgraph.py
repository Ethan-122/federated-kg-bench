"""关系图与多跳路径搜索。

本模块只依赖 numpy：给定节点集合与边表，负责

1. 无向遍历但保留原始方向与 CSV 行号的关系图（``RelGraph``）；
2. 按跳数聚合的邻域统计特征（``compute_relation_features``）；
3. 到目标产品持有者的最短距离（``holder_distances``，用于路径枚举剪枝）；
4. 从候选出发枚举通往持有者的简单路径（``enumerate_paths``）；
5. 把路径渲染成中文句子（``render_sentence``）。

路径枚举是"可解释名单"的来源：所有输出路径都能回溯到具体 CSV 行号。
"""

from __future__ import annotations

import numpy as np

from ..config import EngineConfig


class RelGraph:
    """无向遍历、保留原始方向与边行号的关系图。"""

    def __init__(self, node_ids):
        self.node_ids = list(node_ids)
        self.index = {nid: i for i, nid in enumerate(self.node_ids)}
        self.adj = [[] for _ in self.node_ids]   # (neighbor, rel_type, line, forward)
        self.edges = []                          # (u_idx, v_idx, rel_type, line)

    @property
    def n(self):
        return len(self.node_ids)

    def add_edge(self, u, v, rel_type, line):
        self.adj[u].append((v, rel_type, line, True))
        self.adj[v].append((u, rel_type, line, False))
        self.edges.append((u, v, rel_type, line))

    def degrees(self, n_rows=None):
        deg = np.asarray([len(a) for a in self.adj], dtype=np.float64)
        return deg if n_rows is None else deg[:n_rows]


def compute_relation_features(inputs, cfg: EngineConfig, graph: RelGraph | None = None):
    """按跳数聚合的多跳关系特征（可达数、持有者数、路径权重累计等）。"""
    g = graph if graph is not None else inputs.graph
    L = int(cfg.max_hops)
    n = g.n
    reach = np.zeros((n, L))
    hcnt = np.zeros((n, L))
    pw_all = np.zeros((n, L))
    pw_hold = np.zeros((n, L))
    wcache = {}

    for s in range(n):
        pw = {s: 1.0}
        visited = {s}
        for h in range(L):
            nxt = {}
            for u, w in pw.items():
                for v, rt, _line, _fwd in g.adj[u]:
                    rw = wcache.get(rt)
                    if rw is None:
                        rw = cfg.rel_weight_of(rt) * cfg.hop_decay
                        wcache[rt] = rw
                    nxt[v] = nxt.get(v, 0.0) + w * rw
            if not nxt:
                break
            nxt = {v: w for v, w in nxt.items() if v not in visited}
            if not nxt:
                break
            nodes = np.fromiter(nxt.keys(), dtype=np.int64, count=len(nxt))
            vals = np.fromiter(nxt.values(), dtype=np.float64, count=len(nxt))
            reach[s, h] = nodes.size
            sel = inputs.holder_mask[nodes]
            hcnt[s, h] = float(sel.sum())
            pw_all[s, h] = vals.sum()
            pw_hold[s, h] = vals[sel].sum()
            visited.update(nxt.keys())
            pw = nxt

    feats = {}
    reach_cum = np.cumsum(reach, axis=1)
    hcnt_cum = np.cumsum(hcnt, axis=1)
    pw_all_cum = np.cumsum(pw_all, axis=1)
    pw_hold_cum = np.cumsum(pw_hold, axis=1)
    for h in range(L):
        k = h + 1
        feats[f"rel_reach_h{k}"] = reach[:, h].astype(np.float32)
        feats[f"rel_holder_cnt_h{k}"] = hcnt[:, h].astype(np.float32)
        feats[f"rel_holder_frac_h{k}"] = np.where(
            reach[:, h] > 0, hcnt[:, h] / np.maximum(reach[:, h], 1.0), 0.0
        ).astype(np.float32)
        feats[f"rel_pathw_h{k}"] = pw_hold[:, h].astype(np.float32)
        feats[f"rel_pathw_frac_h{k}"] = np.where(
            pw_all[:, h] > 0, pw_hold[:, h] / np.maximum(pw_all[:, h], 1e-9), 0.0
        ).astype(np.float32)
        # 累计到第 k 跳：跨跳合并后更稳的"可达人群持有率"估计
        feats[f"rel_reach_cum_h{k}"] = reach_cum[:, h].astype(np.float32)
        feats[f"rel_holder_cnt_cum_h{k}"] = hcnt_cum[:, h].astype(np.float32)
        feats[f"rel_holder_frac_cum_h{k}"] = np.where(
            reach_cum[:, h] > 0, hcnt_cum[:, h] / np.maximum(reach_cum[:, h], 1.0), 0.0
        ).astype(np.float32)
        feats[f"rel_pathw_cum_h{k}"] = pw_hold_cum[:, h].astype(np.float32)
        feats[f"rel_pathw_frac_cum_h{k}"] = np.where(
            pw_all_cum[:, h] > 0, pw_hold_cum[:, h] / np.maximum(pw_all_cum[:, h], 1e-9), 0.0
        ).astype(np.float32)
    return feats


def pattern_ok(seq, patterns):
    """路径的关系类型序列是否匹配白名单前缀。"""
    if not patterns:
        return True
    for p in patterns:
        if len(seq) <= len(p) and tuple(p[: len(seq)]) == tuple(seq):
            return True
    return False


# 旧名保留，供既有脚本按原样调用
_pattern_ok = pattern_ok


def holder_distances(inputs) -> np.ndarray:
    """BFS：每个节点到最近「目标产品持有者」的最短跳数，-1 = 不可达。

    只用于深跳枚举的剪枝：距离大于剩余跳数的节点不可能通向持有者，可以直接跳过。
    因为任何合法简单路径的每个中间节点都满足这条不等式，剪枝不会漏掉可解释路径。
    结果缓存在 inputs 上，整轮只算一次。
    """
    cached = getattr(inputs, "_holder_dist", None)
    n = inputs.graph.n
    if cached is not None and len(cached) == n:
        return cached

    g = inputs.graph
    dist = np.full(n, -1, dtype=np.int32)
    frontier = [int(i) for i in np.nonzero(inputs.holder_mask[:n])[0]]
    for v in frontier:
        dist[v] = 0
    hop = 0
    while frontier:
        hop += 1
        nxt = []
        for u in frontier:
            for v, _rt, _line, _fwd in g.adj[u]:
                if dist[v] == -1:
                    dist[v] = hop
                    nxt.append(v)
        frontier = nxt
    inputs._holder_dist = dist
    return dist


def enumerate_paths(inputs, cfg: EngineConfig, start_idx, limit_paths=None):
    """从 start_idx 出发枚举到达「目标产品持有者」的简单路径，按权重降序返回。"""
    g = inputs.graph
    holder = inputs.holder_mask
    results = []
    if cfg.max_hops <= 0:
        return results
    budget = [cfg.max_paths_scan]
    limit = limit_paths if limit_paths is not None else 10 ** 9
    # 双向剪枝：先算每个节点到最近持有者的跳数，正向搜索时跳过走不到的节点。
    dist_to_holder = holder_distances(inputs)
    if dist_to_holder[start_idx] < 0 or dist_to_holder[start_idx] > cfg.max_hops:
        return results

    def dfs(u, path_nodes, steps, w, seq):
        if budget[0] <= 0 or len(results) >= limit:
            return
        for v, rt, line, fwd in g.adj[u]:
            if budget[0] <= 0 or len(results) >= limit:
                return
            budget[0] -= 1
            if v in path_nodes:
                continue
            nseq = seq + (rt,)
            if not pattern_ok(nseq, cfg.path_patterns):
                continue
            # 走完这条边后还剩 max_hops - len(nseq) 跳；v 到持有者的最短距离超过它就剪掉
            if dist_to_holder[v] < 0 or dist_to_holder[v] > cfg.max_hops - len(nseq):
                continue
            ww = w * cfg.rel_weight_of(rt) * cfg.hop_decay
            if holder[v]:
                results.append({
                    "node_idxs": path_nodes + [v],
                    "steps": steps + [(line, rt, fwd)],
                    "hops": len(nseq),
                    "weight": float(ww),
                })
                if len(results) >= limit:
                    return
            if len(nseq) < cfg.max_hops:
                # 中枢节点不展开，避免解释路径被高度数节点吃光
                if len(g.adj[v]) > cfg.max_expand_degree and not holder[v]:
                    continue
                dfs(v, path_nodes + [v], steps + [(line, rt, fwd)], ww, nseq)

    dfs(start_idx, [start_idx], [], 1.0, ())
    results.sort(key=lambda r: (-r["weight"], r["hops"]))
    return results


def pick_diverse(results, k):
    """优先选终点互不相同的路径，不足时按原序补齐。"""
    picked, used_end = [], set()
    for r in results:
        end = r["node_idxs"][-1]
        if end in used_end:
            continue
        picked.append(r)
        used_end.add(end)
        if len(picked) >= k:
            return picked
    for r in results:
        if r in picked:
            continue
        picked.append(r)
        if len(picked) >= k:
            break
    return picked


_pick_diverse = pick_diverse


def render_sentence(inputs, cfg: EngineConfig, path):
    """把一条路径渲染成中文句子。"""
    def disp(nid):
        return inputs.names.get(nid, nid)

    s = f"客户 {disp(inputs.graph.node_ids[path['node_idxs'][0]])}"
    for ni, (line, rt, fwd) in zip(path["node_idxs"][1:], path["steps"]):
        s += f" 的{cfg.phrase_of(rt, fwd)} {disp(inputs.graph.node_ids[ni])}"
    s += f" 持有「{cfg.target_product}」"
    return s
