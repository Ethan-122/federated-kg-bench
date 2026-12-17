"""临界效应量网格：扫 ``industry_effect_sd``，量出"同群·行业 AUROC = 自身 AUROC"的点。

这是**测量**，不是调参过线
------------------------
生成器里的 ``industry_effect_sd`` 是自己设的参数，把它调到指标过线等于自己出题自己答。
本脚本只做一件事：在网格上重生成数据、重跑回测，记录每个点的
"同群·行业单变量 AUROC"与"自身特征单变量 AUROC"，再用相邻两点线性插值出交点。
交点落在什么位置就报什么位置；如果为了过线需要大到业务上不可信的量级，如实写出来。

设计口径
--------
* 只扫 ``industry_effect_sd``，同一 seed 下 ``rng.normal(0, sd)`` 用的是同一组标准正态
  抽样，因此网格点之间是**同一份人口/同一组随机数、只改行业效应幅度**，差值可归因；
* 每个点关掉零对照（``null_controls=False``）：交点只用两条单变量 AUROC，
  零对照不进这个判断，关掉只为省时间（口径写在报告里）；
* 行业效应的 logit 标准差 = ``industry_effect_sd × industry_coef × kappa``。

用法::

    python experiments/potential_customer/effect_grid.py \
        --grid 1.0,1.5,2.0,2.5,3.0,4.0,6.0,8.0 --seeds 1
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

from fkgb.config import BankConfig
from fkgb.mining.bank import evaluate
from fkgb.synth import bank as bank_synth


def _channel_auc(ev, key):
    for rec in ev["channel_health"]:
        if rec["channel"] == key:
            return rec["auc"]
    return None


def _round(value, nd=4):
    return None if value is None else round(float(value), nd)


def _crossings(points, key="diff"):
    """相邻两点之间所有符号改变处线性插值，按 `industry_effect_sd` 升序返回。

    差值曲线可能多次穿过 0（行业通道先追平、后又被自身反超），所以不能只报"第一个交点"。
    """
    pts = sorted(points, key=lambda r: r["industry_effect_sd"])
    out = []
    for lo, hi in zip(pts, pts[1:]):
        d_lo, d_hi = lo[key], hi[key]
        if d_lo is None or d_hi is None or d_hi == d_lo:
            continue
        if d_lo * d_hi > 0:
            continue
        x = lo["industry_effect_sd"] + (0.0 - d_lo) * (
            hi["industry_effect_sd"] - lo["industry_effect_sd"]) / (d_hi - d_lo)
        out.append({
            "bracket": [lo["industry_effect_sd"], hi["industry_effect_sd"]],
            "diff_bracket": [d_lo, d_hi],
            "direction": "负→正" if d_lo < 0 <= d_hi else "正→负",
            "industry_effect_sd": float(x),
            "logit_sd": float(x * lo["industry_coef"] * lo["kappa"]),
            "method": "linear",
        })
    return out


def _crossing(points, key="diff"):
    """兼容旧口径：只取第一个交点；没有交点时给出说明。"""
    found = _crossings(points, key)
    if found:
        return found[0]
    sign = "全负" if points and points[-1][key] is not None and points[-1][key] < 0 else "全正"
    return {"bracket": None, "diff_bracket": None, "industry_effect_sd": None,
            "logit_sd": None, "method": f"none（网格内{sign}）"}


def _aggregate_points(records, points):
    """每个网格点的 seed 均值。"""
    per_point = []
    for sd in points:
        sub = [r for r in records if r["industry_effect_sd"] == sd]
        if not sub:
            continue

        def _mean(key):
            vals = [r[key] for r in sub if r[key] is not None]
            return round(float(np.mean(vals)), 4) if vals else None

        per_point.append({
            "industry_effect_sd": sd,
            "logit_sd": round(sd * sub[0]["industry_coef"] * sub[0]["kappa"], 4),
            "industry_coef": sub[0]["industry_coef"], "kappa": sub[0]["kappa"],
            "n_seeds": len(sub),
            "self_auc": _mean("self_auc"), "industry_auc": _mean("industry_auc"),
            "diff": _mean("diff"), "company_auc": _mean("company_auc"),
            "path_auc": _mean("path_auc"), "lookalike_auc": _mean("lookalike_auc"),
            "full_auroc": _mean("full_auroc"),
            "industry_weight": _mean("industry_weight"),
            "gen_seconds": _mean("gen_seconds"), "eval_seconds": _mean("eval_seconds"),
        })
    return per_point


def _render_md(payload):
    """生成 results/effect_grid*.md 的正文。"""
    baseline = payload["baseline"]
    seeds = payload["design"]["seeds"]
    per_point = payload["points"]
    crossing = payload["crossing"]
    crossings = payload.get("crossings") or []
    n = payload["design"]["n"]
    lines = ["## 临界效应量网格：同群·行业 AUROC 追上自身 AUROC 需要多大行业效应", "",
             f"网格点（`industry_effect_sd`）× seed {seeds}；每点重新生成 {n:,} 人并重跑回测；"
             f"零对照{'开' if payload['design']['null_controls'] else '关（交点只用两条单变量 AUROC）'}。", "",
             "| industry_effect_sd | 行业效应 logit sd | 自身 AUROC | 同群·行业 AUROC | 差（行业−自身） "
             "| 全模型 AUROC | 行业权重 | 生成/评估秒 |",
             "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for p in per_point:
        lines.append(
            f"| {p['industry_effect_sd']:g} | {p['logit_sd']:.3f} | {p['self_auc']:.3f} | "
            f"{p['industry_auc']:.3f} | {p['diff']:+.3f} | {p['full_auroc']:.3f} | "
            f"{p['industry_weight']:.2f} | {p['gen_seconds']:.0f}/{p['eval_seconds']:.0f} |")
    lines += [""]
    if not crossings:
        lines.append(f"**交点**：{crossing['method']}，网格内两条曲线没有交叉。")
    else:
        parts = [f"`industry_effect_sd` ≈ **{c['industry_effect_sd']:.2f}**"
                 f"（logit sd ≈ {c['logit_sd']:.2f}，{c['direction']}，"
                 f"区间 [{c['bracket'][0]:g}, {c['bracket'][1]:g}]）"
                 for c in crossings]
        lines.append(f"**交点（共 {len(crossings)} 个，线性插值）**：" + "；".join(parts) + "。")
        lo = min(c["industry_effect_sd"] for c in crossings)
        hi = max(c["industry_effect_sd"] for c in crossings)
        lines.append(
            f"基线的行业效应 logit sd 是 {baseline['logit_sd']:.3f}（`industry_effect_sd`="
            f"{baseline['industry_effect_sd']:g}），交点相当于基线的 "
            f"**{lo / baseline['industry_effect_sd']:.1f}–{hi / baseline['industry_effect_sd']:.1f} 倍**。")
        if len(crossings) > 1:
            best = max(per_point, key=lambda p: p["diff"])
            lines.append(
                f"多次穿越说明差值曲线不是单调的：行业通道最高只能在 "
                f"`industry_effect_sd`={best['industry_effect_sd']:g} 处拿到差 {best['diff']:+.3f}，"
                f"此后自身 AUROC 继续上升（{per_point[0]['self_auc']:.3f} → "
                f"{per_point[-1]['self_auc']:.3f}），行业通道被反超回去。")
    lines += ["", "逐 seed 同点记录见 `effect_grid.json` 的 `records`；"
                  "同 seed 下网格点复用同一组标准正态抽样，差值可归因于行业效应幅度。"]
    note = payload["design"].get("timing_note")
    if note:
        lines += ["", f"耗时口径：{note}"]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description="临界效应量网格（行业效应 vs 自身特征）")
    ap.add_argument("--grid", default="1.0,1.5,2.0,2.5,3.0,4.0,6.0,8.0")
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--n", type=int, default=30000)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--suffix", default="", help="输出文件名后缀（如 _seed23），避免覆盖主网格")
    ap.add_argument("--null-controls", action="store_true",
                    help="打开零对照（更慢；交点不需要，默认关）")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--keep-data", action="store_true")
    ap.add_argument("--reuse-data", action="store_true",
                    help="网格点目录已有四表时跳过生成、只重跑评估（中断后续跑用）")
    ap.add_argument("--from-json", default=None,
                    help="不重新生成数据，只按已有 JSON 的 records 重算网格点与交点并改写产物")
    args = ap.parse_args()

    points = [float(x) for x in args.grid.split(",") if x.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"effect_grid{args.suffix}"
    (out_dir.parent / "logs").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(out_dir.parent / "logs" / f"{stem}.log",
                                      encoding="utf-8"),
                  logging.StreamHandler()],
    )

    org = bank_synth.MECHANISM["organization"]
    baseline_sd = float(org["industry_effect_sd"])
    industry_coef = float(org["industry_coef"])
    kappa = float(bank_synth.MECHANISM["target"]["kappa"])

    if args.from_json:
        # 只重算聚合与交点（例如补充"多次穿越"的判读），不重新生成数据
        src = Path(args.from_json)
        payload = json.loads(src.read_text(encoding="utf-8"))
        records = payload["records"]
        points = sorted({r["industry_effect_sd"] for r in records})
        payload["points"] = _aggregate_points(records, points)
        payload["crossings"] = _crossings(payload["points"])
        payload["crossing"] = (payload["crossings"][0] if payload["crossings"]
                               else _crossing(payload["points"]))
        payload["crossing_per_seed"] = {
            seed: _crossings([r for r in records if r["seed"] == seed])
            for seed in payload["design"]["seeds"]}
        _write(payload, out_dir, stem)
        return

    data_root = Path(args.data_root) if args.data_root else Path(tempfile.mkdtemp())
    records = []
    try:
        for sd in points:
            for seed in seeds:
                org["industry_effect_sd"] = sd
                seed_dir = data_root / f"sd_{sd:g}" / f"seed_{seed}"
                t0 = time.perf_counter()
                if args.reuse_data and (seed_dir / "meta.json").exists():
                    # 复用已生成的四表（只重跑评估）；用于中断后续跑或只重算聚合
                    meta = json.loads((seed_dir / "meta.json").read_text(encoding="utf-8"))
                    t_gen = 0.0
                else:
                    meta = bank_synth.generate(seed=seed, n=args.n, out_dir=seed_dir,
                                               write_nulls=False)
                    t_gen = time.perf_counter() - t0
                cfg = BankConfig(
                    customers=str(seed_dir / "customers.csv"),
                    relations=str(seed_dir / "relations.csv"),
                    affiliations=str(seed_dir / "affiliations.csv"),
                    holdings=str(seed_dir / "holdings.csv"),
                    target_product="INS_CI",
                    out_dir=str(seed_dir / "out"),
                    max_hops=2, prior_strength=20.0, lookalike_k=50, seed=seed,
                )
                t0 = time.perf_counter()
                ev = evaluate(cfg, seed=seed, null_controls=args.null_controls)
                t_eval = time.perf_counter() - t0
                self_auc = _channel_auc(ev, "self")
                ind_auc = _channel_auc(ev, "peer_industry")
                rec = {
                    "industry_effect_sd": sd,
                    "logit_sd": round(sd * industry_coef * kappa, 4),
                    "industry_coef": industry_coef, "kappa": kappa,
                    "seed": seed,
                    "self_auc": _round(self_auc),
                    "industry_auc": _round(ind_auc),
                    "company_auc": _round(_channel_auc(ev, "peer_company")),
                    "path_auc": _round(_channel_auc(ev, "path")),
                    "lookalike_auc": _round(_channel_auc(ev, "lookalike")),
                    "full_auroc": _round(ev["arms"]["full"]["auroc"]),
                    "self_arm_auroc": _round(ev["arms"]["self_only"]["auroc"]),
                    "industry_arm_auroc": _round(ev["arms"]["peer_industry_only"]["auroc"]),
                    "industry_weight": round(ev["channels"]["weights"]["peer_industry"], 4),
                    "base_rate": ev["base_rate"],
                    "n_eval": ev["n_eval"], "n_pos": ev["n_pos"],
                    "industry_adoption_range": meta["stats"]["industry_adoption_range"],
                    "gen_seconds": round(t_gen, 1), "eval_seconds": round(t_eval, 1),
                    "total_seconds": round(t_gen + t_eval, 1),
                }
                if rec["self_auc"] is not None and rec["industry_auc"] is not None:
                    rec["diff"] = round(rec["industry_auc"] - rec["self_auc"], 4)
                else:
                    rec["diff"] = None
                records.append(rec)
                logging.info(
                    "sd=%.2f seed=%s 自身 %.4f 行业 %.4f 差 %+.4f（生成 %.1fs 评估 %.1fs）",
                    sd, seed, rec["self_auc"] or float("nan"),
                    rec["industry_auc"] or float("nan"), rec["diff"] or float("nan"),
                    rec["gen_seconds"], rec["eval_seconds"])
    finally:
        org["industry_effect_sd"] = baseline_sd

    # 每个网格点的 seed 均值；交点用均值曲线插值
    per_point = _aggregate_points(records, points)
    crossings = _crossings(per_point)
    crossing = crossings[0] if crossings else _crossing(per_point)
    crossing_per_seed = {seed: _crossings([r for r in records if r["seed"] == seed])
                         for seed in seeds}

    payload = {
        "experiment": "potential_customer_effect_grid",
        "question": "同群·行业通道 AUROC 等于自身特征 AUROC 时，行业效应需要多大？",
        "swept": "synth.bank MECHANISM['organization']['industry_effect_sd']",
        "baseline": {"industry_effect_sd": baseline_sd,
                     "industry_coef": industry_coef, "kappa": kappa,
                     "logit_sd": round(baseline_sd * industry_coef * kappa, 4)},
        "design": {
            "seeds": seeds, "n": args.n, "null_controls": bool(args.null_controls),
            "paired": "同一 seed 下 rng.normal(0, sd) 复用同一组标准正态抽样，"
                      "网格点之间只改行业效应幅度",
            "metric": "channel_health 里未加权的 peer_industry / self 单变量 AUROC",
            "interpolation": "相邻网格点线性插值，报出所有符号改变处（差值可能多次穿越 0）",
        },
        "points": per_point,
        "records": records,
        "crossing": crossing,
        "crossings": crossings,
        "crossing_per_seed": crossing_per_seed,
    }
    _write(payload, out_dir, stem)
    if not args.keep_data:
        shutil.rmtree(data_root, ignore_errors=True)


def _write(payload, out_dir, stem):
    with open(out_dir / f"{stem}.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    text = _render_md(payload)
    (out_dir / f"{stem}.md").write_text(text, encoding="utf-8")
    print(text)



if __name__ == "__main__":
    main()
