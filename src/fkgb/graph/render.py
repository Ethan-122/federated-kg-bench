#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 engine.py 输出的 explanations.json 渲染成 KG示例图.html 那一类图（离线单文件）。

用法
----
python render_graph.py --explanations out/demo/explanations.json \
                       --candidate C01234 --out out/demo/graph.html

不给 --candidate 时取排名最靠前、且有解释路径的候选。
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

COLORS = {
    "candidate": ("#eaf1ff", "#2563eb"),
    "holder": ("#e7f7f1", "#059669"),
    "via": ("#f1f5f9", "#475569"),
    "product": ("#ffe9ee", "#e11d48"),
}

STYLE = """
:root{--bg:#f5f7fb;--card:#fff;--ink:#1f2937;--muted:#64748b;--line:#e2e8f0;--path:#f59e0b;--target:#dc2626}
*{box-sizing:border-box}html,body{margin:0;padding:0}
body{background:var(--bg);color:var(--ink);line-height:1.6;
 font-family:"Microsoft YaHei","PingFang SC","Noto Sans SC",sans-serif}
.wrap{max-width:1280px;margin:0 auto;padding:24px 20px 40px}
header.top{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:22px 26px;
 box-shadow:0 8px 24px rgba(15,23,42,.05)}
header.top h1{margin:0 0 6px;font-size:23px}
header.top .lead{margin:0;color:var(--muted);font-size:14px}
header.top .lead b{color:#b45309}
.legend{display:flex;gap:8px;flex-wrap:wrap;margin-top:12px}
.chip{display:inline-flex;align-items:center;gap:6px;padding:3px 10px;border-radius:999px;
 font-size:12px;background:#f8fafc;border:1px solid var(--line);color:#334155}
.chip i{width:9px;height:9px;border-radius:50%;display:inline-block;background:var(--c)}
.main{display:grid;grid-template-columns:minmax(0,1fr) 340px;gap:16px;margin-top:16px;align-items:start}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;box-shadow:0 4px 16px rgba(15,23,42,.04)}
.graph-card{padding:10px;min-width:0}
.graph-hint{padding:0 8px 6px;color:var(--muted);font-size:12px}
svg{display:block;width:100%;height:auto}
.node .box{stroke-width:1.6}
.node .nlabel{font-size:14px;font-weight:700;text-anchor:middle}
.node .ntype{font-size:11px;fill:#64748b;text-anchor:middle}
.edge{stroke:#8fa0b5;stroke-width:2.2;fill:none}
.edge.hl{stroke:var(--path);stroke-width:4}
.edge.buy{stroke:var(--target);stroke-width:2.6}
.edge.target{stroke:var(--target);stroke-width:3;stroke-dasharray:8 5}
.elabel text{font-size:12px;fill:#475569}
.elabel rect{fill:#ffffff;stroke:#dbe3ee}
.elabel.hl text{fill:#b45309;font-weight:700}
.elabel.hl rect{fill:#fffbf0;stroke:#fcd34d}
.elabel.buy text{fill:#b91c1c;font-weight:700}
.elabel.buy rect{fill:#fff1f2;stroke:#fca5a5}
.elabel.target text{fill:var(--target);font-weight:700}
.elabel.target rect{fill:#fff5f5;stroke:#fca5a5}
aside.panel{padding:16px}
.panel-head h3{margin:6px 0 2px;font-size:18px}
.panel-head p{margin:0;color:var(--muted);font-size:12px}
.kv{margin-top:10px;border-top:1px solid var(--line)}
.kv-row{display:flex;justify-content:space-between;gap:10px;padding:7px 0;
 border-bottom:1px dashed #eef2f7;font-size:13px}
.kv-row span{color:var(--muted)}
.kv-row b{font-weight:600;text-align:right}
.pathbox{margin-top:12px}
.pathitem{padding:8px 10px;margin-bottom:8px;border-left:3px solid var(--path);background:#fffbeb;
 border-radius:6px;font-size:13px}
.pathitem small{display:block;color:var(--muted);margin-top:4px;font-family:Consolas,monospace}
.triples{margin-top:18px;padding:18px 20px 8px}
.triples h2{margin:0 0 4px;font-size:18px}
.triples p.sub{margin:0 0 12px;color:var(--muted);font-size:13px}
table.trip{width:100%;border-collapse:collapse;font-size:13px}
table.trip th{text-align:left;padding:9px 10px;background:#f8fafc;color:#475569;
 border-bottom:1px solid var(--line);white-space:nowrap;font-weight:700}
table.trip td{padding:8px 10px;border-bottom:1px solid #f1f5f9;vertical-align:top}
table.trip tr.hl td{background:#fffbeb}
.rel{display:inline-block;padding:1px 8px;border-radius:999px;background:#f1f5f9;
 font-family:Consolas,monospace;font-size:12px}
.rel.hl{background:#fef3c7;color:#92400e}
footer{margin-top:22px;text-align:center;color:#94a3b8;font-size:12px}
@media (max-width:1080px){.main{grid-template-columns:1fr}}
"""


def build_layout(cand, target_product, max_hops):
    paths = cand["paths"]
    pos = {}
    lanes = max(len(paths), 1)
    for k, p in enumerate(paths):
        for j, nid in enumerate(p["node_ids"]):
            if nid not in pos:
                pos[nid] = (j, k)
    max_col = max((c for c, _ in pos.values()), default=0) + 1
    positions = {}
    for nid, (col, lane) in pos.items():
        x = 120 + col * 215
        y = 120 + lane * 150
        positions[nid] = (x, y)
    prod_x = 120 + max_col * 215
    prod_y = 120 + ((lanes - 1) * 150) / 2
    positions["__PRODUCT__"] = (prod_x, prod_y)
    width = int(prod_x + 190)
    height = int(max(330, 120 + lanes * 150 + 60))
    return positions, width, height, lanes


def render(cand, data, out_path):
    target_product = data["target_product"]
    phrases = data.get("rel_phrases", {})
    nodes_meta = data["nodes"]
    positions, width, height, _lanes = build_layout(cand, target_product, data["config"]["max_hops"])

    node_svg, edge_svg, label_svg = [], [], []

    # ---- 边 ----
    for p in cand["paths"]:
        nids = p["node_ids"]
        for i, (line, rt) in enumerate(zip(p["edge_rows"], p["rel_types"])):
            a, b = positions[nids[i]], positions[nids[i + 1]]
            edge_svg.append(
                f'<line class="edge hl" x1="{a[0] + 75}" y1="{a[1]}" x2="{b[0] - 75}" y2="{b[1]}"/>'
            )
            mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
            label_svg.append(
                f'<g class="elabel hl" transform="translate({mx:.0f} {my - 12:.0f})">'
                f'<rect x="-34" y="-11" width="68" height="20" rx="6"/>'
                f'<text text-anchor="middle" y="3">{html.escape(phrases.get(rt, rt))}</text></g>'
            )
        holder = nids[-1]
        hx, hy = positions[holder]
        px, py = positions["__PRODUCT__"]
        mid_y = (hy + py) / 2
        edge_svg.append(
            f'<path class="edge buy" d="M{hx + 75},{hy} C{hx + 130},{hy} {px - 130},{py} {px - 75},{py}"/>'
        )
        label_svg.append(
            f'<g class="elabel buy" transform="translate({(hx + px) / 2:.0f} {(mid_y) - 12:.0f})">'
            f'<rect x="-26" y="-11" width="52" height="20" rx="6"/>'
            f'<text text-anchor="middle" y="3">已购</text></g>'
        )

    cx, cy = positions[cand["customer_id"]]
    px, py = positions["__PRODUCT__"]
    edge_svg.append(
        f'<line class="edge target" x1="{cx + 75}" y1="{cy + 34}" x2="{px - 75}" y2="{py + 34}"/>'
    )
    label_svg.append(
        f'<g class="elabel target" transform="translate({(cx + px) / 2:.0f} {cy + 12:.0f})">'
        f'<rect x="-72" y="-11" width="144" height="20" rx="6"/>'
        f'<text text-anchor="middle" y="3">未购 · 本单候选</text></g>'
    )

    # ---- 节点 ----
    def draw_node(nid, label, ntype, role):
        x, y = positions[nid]
        fill, stroke = COLORS.get(role, COLORS["via"])
        node_svg.append(
            f'<g class="node"><rect class="box" x="{x - 75}" y="{y - 32}" width="150" height="64" rx="14" '
            f'fill="{fill}" stroke="{stroke}"/>'
            f'<text class="nlabel" x="{x}" y="{y - 2}" fill="{stroke}">{html.escape(label)}</text>'
            f'<text class="ntype" x="{x}" y="{y + 18}">{html.escape(ntype)}</text></g>'
        )

    for nid, (x, y) in positions.items():
        if nid == "__PRODUCT__":
            draw_node(nid, target_product, "产品", "product")
            continue
        meta = nodes_meta.get(nid, {"label": nid, "type": "", "role": "via"})
        if nid == cand["customer_id"]:
            role = "candidate"
        elif meta.get("role") == "holder":
            role = "holder"
        else:
            role = "via"
        draw_node(nid, meta.get("label", nid), meta.get("type", ""), role)

    # ---- 三元组表 ----
    rows = []
    seen = set()
    path_pairs = []
    for p in cand["paths"]:
        for i, (line, rt) in enumerate(zip(p["edge_rows"], p["rel_types"])):
            path_pairs.append((p["node_ids"][i], p["node_ids"][i + 1], rt, line))
    for a, b, rt, line in path_pairs:
        key = (a, b, rt, line)
        if key in seen:
            continue
        seen.add(key)
        rows.append(
            f'<tr class="hl"><td>{line}</td><td>{html.escape(a)}</td>'
            f'<td><span class="rel hl">{html.escape(phrases.get(rt, rt))}</span></td>'
            f'<td>{html.escape(b)}</td><td>高亮路径上的边（relations.csv 行号可追溯）</td></tr>'
        )

    paths_html = "".join(
        f'<div class="pathitem">{html.escape(p["sentence"])}'
        f'<small>{p["hops"]} 跳 · 权重 {p["weight"]} · 边行 {p["edge_rows"]}</small></div>'
        for p in cand["paths"]
    )

    svg = (
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="多跳关系解释图">'
        f'<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
        f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#94a3b8"/></marker></defs>'
        + "".join(edge_svg) + "".join(label_svg) + "".join(node_svg) + "</svg>"
    )

    page = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>多跳关系解释 · {html.escape(cand["customer_id"])}</title>
<style>{STYLE}</style></head><body><div class="wrap">
<header class="top">
  <h1>多跳关系找潜在客户 · 候选解释图</h1>
  <p class="lead">候选 <b>{html.escape(cand["customer_id"])}</b>（排名 {cand["rank"]}，分数 {cand["score"]:.4f}），
  目标产品 <b>{html.escape(target_product)}</b>。示意图由 <b>explanations.json</b> 直接渲染，非真实客户。</p>
  <div class="legend">
    <span class="chip" style="--c:#2563eb"><i></i>候选客户</span>
    <span class="chip" style="--c:#059669"><i></i>持有该产品的关联人</span>
    <span class="chip" style="--c:#475569"><i></i>中间人</span>
    <span class="chip" style="--c:#e11d48"><i></i>目标产品</span>
  </div>
</header>
<div class="main">
  <section class="card graph-card">
    <div class="graph-hint">高亮线 = 打分用到的 top-{len(cand["paths"])} 解释路径；红色实线 = 关联人已持有；红色虚线 = 候选尚未持有。</div>
    {svg}
  </section>
  <aside class="card panel">
    <div class="panel-head">
      <h3>{html.escape(cand["customer_id"])}</h3>
      <p>排名 {cand["rank"]} · 分数 {cand["score"]:.4f}</p>
    </div>
    <div class="kv">
      <div class="kv-row"><span>解释路径数</span><b>{len(cand["paths"])}</b></div>
      <div class="kv-row"><span>最短跳数</span><b>{min([p["hops"] for p in cand["paths"]], default=0)}</b></div>
      <div class="kv-row"><span>目标产品</span><b>{html.escape(target_product)}</b></div>
    </div>
    <div class="pathbox">{paths_html}</div>
  </aside>
</div>
<section class="card triples">
  <h2>底下就是这些句子：路径上的三元组</h2>
  <p class="sub">行号对应 relations.csv 的文件行，可直接回表核对。</p>
  <table class="trip">
    <thead><tr><th>行号</th><th>头实体</th><th>关系</th><th>尾实体</th><th>说明</th></tr></thead>
    <tbody>{"".join(rows) or "<tr><td colspan=5>该候选没有可用解释路径</td></tr>"}</tbody>
  </table>
</section>
<footer>离线单文件 · 无外部依赖 · 由 engine.py 的 explanations.json 生成</footer>
</div></body></html>"""

    Path(out_path).write_text(page, encoding="utf-8")
    return out_path


def main():
    ap = argparse.ArgumentParser(description="把 explanations.json 渲染成示意图")
    ap.add_argument("--explanations", required=True)
    ap.add_argument("--candidate", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    data = json.loads(Path(a.explanations).read_text(encoding="utf-8"))
    cands = data["candidates"]
    if a.candidate:
        hit = [c for c in cands if c["customer_id"] == a.candidate]
        if not hit:
            raise SystemExit(f"候选 {a.candidate} 不在 explanations.json 里")
        cand = hit[0]
    else:
        with_path = [c for c in cands if c["paths"]]
        if not with_path:
            raise SystemExit("没有任何候选带解释路径，无法渲染")
        cand = with_path[0]

    out = render(cand, data, a.out)
    print(f"已写出 {out}（候选 {cand['customer_id']}，{len(cand['paths'])} 条路径）")


if __name__ == "__main__":
    main()
