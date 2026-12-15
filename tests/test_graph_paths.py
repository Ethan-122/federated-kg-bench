"""关系图与多跳路径搜索。"""

from __future__ import annotations

import numpy as np

from fkgb.config import EngineConfig
from fkgb.graph.relgraph import (
    RelGraph,
    compute_relation_features,
    enumerate_paths,
    holder_distances,
    pattern_ok,
    pick_diverse,
    render_sentence,
)


class _Stub:
    """只带 graph / holder_mask / names / types 的最小输入，供路径搜索使用。"""

    def __init__(self, graph, holder_mask, names=None, types=None, n_cust=None):
        self.graph = graph
        self.holder_mask = holder_mask
        self.names = names or {}
        self.types = types or {}
        self.n_cust = len(graph.node_ids) if n_cust is None else n_cust


def _triangle_graph():
    """C0 --colleague-- C1(持有) ，C0 --family-- C2 --family-- C1。"""
    g = RelGraph(["C0", "C1", "C2"])
    g.add_edge(g.index["C0"], g.index["C1"], "colleague", 2)
    g.add_edge(g.index["C0"], g.index["C2"], "family", 3)
    g.add_edge(g.index["C2"], g.index["C1"], "family", 4)
    mask = np.zeros(g.n, dtype=bool)
    mask[g.index["C1"]] = True
    return g, mask


def _cfg(**kw):
    base = dict(customers="", relations="", holdings="", target_product="TARGET")
    base.update(kw)
    return EngineConfig(**base)


def test_holder_distances_bfs():
    g, mask = _triangle_graph()
    stub = _Stub(g, mask)
    dist = holder_distances(stub)
    assert dist[g.index["C0"]] == 1   # 直接相邻
    assert dist[g.index["C1"]] == 0
    assert dist[g.index["C2"]] == 1


def test_enumerate_paths_respects_hops_and_weight():
    g, mask = _triangle_graph()
    stub = _Stub(g, mask)
    cfg = _cfg(max_hops=2, hop_decay=0.5)

    paths = enumerate_paths(stub, cfg, g.index["C0"])
    # 1 跳直连 + 2 跳经 C2，共两条
    assert {p["hops"] for p in paths} == {1, 2}
    one_hop = [p for p in paths if p["hops"] == 1][0]
    two_hop = [p for p in paths if p["hops"] == 2][0]
    assert one_hop["node_idxs"] == [g.index["C0"], g.index["C1"]]
    assert two_hop["node_idxs"] == [g.index["C0"], g.index["C2"], g.index["C1"]]
    # 权重 = 每跳 rel_weight(1.0) * hop_decay
    assert one_hop["weight"] == 0.5
    assert abs(two_hop["weight"] - 0.25) < 1e-12
    # 降序
    assert paths[0]["weight"] >= paths[-1]["weight"]


def test_enumerate_paths_max_hops_one_excludes_two_hop():
    g, mask = _triangle_graph()
    stub = _Stub(g, mask)
    cfg = _cfg(max_hops=1)
    paths = enumerate_paths(stub, cfg, g.index["C0"])
    assert all(p["hops"] == 1 for p in paths)


def test_enumerate_paths_path_pattern_filter():
    g, mask = _triangle_graph()
    stub = _Stub(g, mask)
    cfg = _cfg(max_hops=2, path_patterns=(("family",), ("family", "family")))
    paths = enumerate_paths(stub, cfg, g.index["C0"])
    assert paths and all(p["steps"][0][1] == "family" for p in paths)


def test_enumerate_paths_zero_hops_returns_empty():
    g, mask = _triangle_graph()
    stub = _Stub(g, mask)
    assert enumerate_paths(stub, _cfg(max_hops=0), g.index["C0"]) == []


def test_enumerate_paths_unreachable_candidate():
    g, mask = _triangle_graph()
    mask[g.index["C1"]] = False  # 没有任何持有者
    stub = _Stub(g, mask)
    assert enumerate_paths(stub, _cfg(max_hops=3), g.index["C0"]) == []


def test_pattern_ok_prefix_semantics():
    assert pattern_ok(("family",), None) is True
    assert pattern_ok(("family", "colleague"), (("family", "colleague"),)) is True
    assert pattern_ok(("family",), (("family", "colleague"),)) is True    # 前缀匹配
    assert pattern_ok(("colleague",), (("family",),)) is False


def test_pick_diverse_prefers_distinct_endpoints():
    g, mask = _triangle_graph()
    stub = _Stub(g, mask)
    g2 = RelGraph(["C0", "C1", "C2"])
    g2.add_edge(g2.index["C0"], g2.index["C1"], "family", 2)
    g2.add_edge(g2.index["C0"], g2.index["C2"], "family", 3)
    m2 = np.zeros(g2.n, dtype=bool)
    m2[g2.index["C1"]] = True
    m2[g2.index["C2"]] = True
    paths = enumerate_paths(_Stub(g2, m2), _cfg(max_hops=1), g2.index["C0"])
    picked = pick_diverse(paths, 2)
    ends = {p["node_idxs"][-1] for p in picked}
    assert len(ends) == 2


def test_compute_relation_features_counts_holders():
    g, mask = _triangle_graph()
    stub = _Stub(g, mask)
    feats = compute_relation_features(stub, _cfg(max_hops=2))
    assert feats["rel_reach_h1"].shape == (3,)
    # C0 的 1 跳邻居里恰有一个持有者
    i0 = g.index["C0"]
    assert feats["rel_holder_cnt_h1"][i0] == 1.0
    # 1 跳可达 2 个节点（C1 持有、C2 不持有）
    assert feats["rel_reach_h1"][i0] == 2.0
    assert feats["rel_holder_frac_h1"][i0] == 0.5
    # 2 跳累计仍只有 1 个持有者（C1 自身）
    assert feats["rel_holder_cnt_cum_h2"][i0] == 1.0


def test_render_sentence_uses_phrases():
    g, mask = _triangle_graph()
    stub = _Stub(g, mask, names={"C0": "张三", "C1": "李四", "C2": "王五"})
    cfg = _cfg(max_hops=2)
    paths = enumerate_paths(stub, cfg, g.index["C0"])
    two_hop = [p for p in paths if p["hops"] == 2][0]
    text = render_sentence(stub, cfg, two_hop)
    assert "张三" in text and "王五" in text and "李四" in text
    assert "亲属" in text and "TARGET" in text
