"""排查工作台回测 INS_MED（医疗险）群体通道 AUROC < 0.5 的诊断脚本。

复现口径与工作台 ``/api/backtest`` 完全一致：四张 CSV 按 ``dtype=str`` 读入后经
``normalize_slot`` 归一，再调用 ``fkgb.mining.bank.evaluate(seed=42)``。

训练窗口与 ``evaluate()`` 对齐：训练快照 ``cutoff - horizon``（默认 12 个月），
训练标签同为 12 个月新增，见下方「口径变更」。要复现旧的 24 个月窗口加
``--train-months 24``（只用于对照，不能与当前主线结果并列引用）。

用法::

    py experiments/potential_customer/diagnose_ins_med.py            # 全部阶段
    py experiments/potential_customer/diagnose_ins_med.py --stage arms
    py experiments/potential_customer/diagnose_ins_med.py --train-months 24   # 旧口径对照

阶段
----
``arms``     复现工作台回测的每条 arm（AUROC / Lift），确认异常可复现。
``merge``    群体通道：候选池上与真实标签的相关性、按公司/行业/画像拆分、
             收缩强度 k 的敏感性、公司级别的"存量持有率 vs 未来新增率"。
``pool``     候选池口径核对：训练池 / 评估池 / 标签窗口是否重叠、是否混入已持有者。
``control``  同一流程换 INS_CI 的对照数字。
``seeds``    换多个合成数据 seed 重跑，按五特征顺序报告各自的臂与训练期 AUC；
             ``--train-months`` 对这里同样生效。

口径变更（2026-12）
-------------------
``build_eval`` 原先用 ``cutoff - 2 * horizon`` 作训练快照、训练标签也是 24 个月，
而主评估 ``evaluate()`` 早已改为 ``cutoff - horizon``（12 个月训练窗）。两者训练期
重叠方式不同，旧数字不能与仓库里的主线结果比较。现已改为 12 个月。

同一份 4,000 人演示数据（seed 101）、``seed=42``、``merge`` 阶段的前后对照
（``--train-months 24`` 可复现"旧"列）：

* 训练快照：2021-12 → **2022-12**
* 训练期新增标签基数：22.0% → **11.1%**
* 拟合权重 self / path：0.142 / 0.169 → **0.325 / 0.164**
* 拟合权重 公司 / 行业：0 / 0.027 → **0.032 / 0**
* 训练期群体 llr vs 训练标签 AUC：0.509 → **0.506**
* 评估期群体 llr 单变量 AUC（与训练窗无关）：0.524 → **0.524**
* 评估期全模型 AUROC：0.590 → **0.585**
* 评估候选 / 正例：1,381 / 174（两窗口相同，只换训练期）

结论方向没变：医疗险的同群通道**测不出**（评估期公司+行业合计的群体 llr 单变量
AUC 0.524，95% CI [0.481, 0.568] 跨 0.5；分通道公司 0.521 [0.474, 0.565]、
行业 0.537 [0.495, 0.581] 也都跨 0.5），评估候选 1,381 人 / 174 正例，训练期群体
llr 对训练标签的 AUC 0.506 也在 0.5 附近。变的是"哪个子通道被置零"：
旧窗口下公司通道训练期为负被置零、行业通道 +0.027；新窗口反过来——公司 +0.032、
行业为负被置零。因此「训练期群体权重为负、整条通道置零」这句只在新口径的行业
子通道上成立，不能再说成整个群体通道。

文档里 ``group_only 0.479 / 权重 −0.065`` 那组数字来自更早的数据生成与候选池
口径（当时评估候选 1,667、正例 231），在本仓库当前的 4,000 人演示数据上即使把
窗口退回 24 个月也复现不出来（旧窗口重跑仍是 0.521）。引用负结果时请用上面这张表。
"""

from __future__ import annotations

import argparse
import dataclasses
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from fkgb.config import BankConfig  # noqa: E402
from fkgb.mining import bank as engine  # noqa: E402
from fkgb.workbench.app import SLOTS, normalize_slot  # noqa: E402

DEMO = REPO / "experiments" / "potential_customer" / "data" / "demo" / "bank4k"
OUT_JSON = REPO / "experiments" / "potential_customer" / "logs" / "diagnose_ins_med.json"


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def load_workbench_frames(demo_dir=DEMO):
    """与 workbench ``Session.save`` 相同的读取 / 归一方式（全部按 str 读）。"""
    frames = {}
    for slot in SLOTS:
        text = (Path(demo_dir) / f"{slot}.csv").read_bytes().decode("utf-8-sig",
                                                                   errors="replace")
        df = pd.read_csv(io.StringIO(text), dtype=str)
        frames[slot] = normalize_slot(slot, df)
    return frames


def cfg_for(product, as_of=None, max_hops=2, prior_strength=20.0):
    return BankConfig(customers="", relations="", affiliations="", holdings="",
                      target_product=product, as_of=as_of, max_hops=max_hops,
                      prior_strength=prior_strength)


def _safe_auc(y, s):
    y = np.asarray(y)
    if y.size == 0 or y.min() == y.max():
        return None
    return float(roc_auc_score(y, np.asarray(s, dtype=np.float64)))


def bootstrap_auc(y, s, n_boot=1000, seed=42):
    """候选池内 bootstrap 的 AUROC 95% 区间。"""
    y = np.asarray(y)
    s = np.asarray(s, dtype=np.float64)
    rng = np.random.default_rng(seed)
    vals = []
    n = y.size
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        a = _safe_auc(y[idx], s[idx])
        if a is not None:
            vals.append(a)
    if not vals:
        return {"auc": _safe_auc(y, s), "ci_low": None, "ci_high": None,
                "p_le_half": None}
    arr = np.asarray(vals)
    return {"auc": _safe_auc(y, s),
            "ci_low": float(np.percentile(arr, 2.5)),
            "ci_high": float(np.percentile(arr, 97.5)),
            "p_le_half": float((arr <= 0.5).mean())}


def bootstrap_corr(y, s, n_boot=1000, seed=42):
    """候选池内 bootstrap 的点二列相关（Pearson）与 Spearman 区间。"""
    from scipy.stats import spearmanr
    y = np.asarray(y, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    rng = np.random.default_rng(seed)
    pr, sr = [], []
    n = y.size
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        pr.append(float(np.corrcoef(y[idx], s[idx])[0, 1]))
        sr.append(float(spearmanr(y[idx], s[idx]).statistic))
    def _ci(arr):
        return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]
    return {"pearson": float(np.corrcoef(y, s)[0, 1]),
            "pearson_ci": _ci(pr),
            "spearman": float(spearmanr(y, s).statistic),
            "spearman_ci": _ci(sr),
            "share_bootstrap_negative": float((np.asarray(pr) < 0).mean())}


def _train_feature_matrix(ev):
    """复刻 ``fit_model`` 里的训练矩阵 Z（自身通道用 5 折 out-of-fold，否则会与
    返回的 ``features``（in-sample）混淆）。返回 (Z, 训练所用 mask 使用的 base)。"""
    from sklearn.model_selection import StratifiedKFold
    from fkgb.mining.bank import _logit, _new_self_model
    inp_tr, y = ev["inp_tr"], np.asarray(ev["y_train"], dtype=np.int8)
    el = inp_tr.eligible
    y_el = y[el]
    base_logit = _logit(float(y_el.mean()))
    X_el = inp_tr.self_X[el]
    oof = np.zeros(len(y_el), dtype=np.float64)
    skf = StratifiedKFold(n_splits=5, shuffle=True,
                          random_state=max(int(ev["train_cfg"].seed), 1))
    for tr, va in skf.split(X_el, y_el):
        m = _new_self_model()
        m.fit(X_el[tr], y_el[tr])
        oof[va] = m.predict_proba(X_el[va])[:, 1]
    self_llr_train = np.zeros(inp_tr.n, dtype=np.float64)
    self_llr_train[el] = np.clip(
        np.log(np.clip(oof, 1e-6, 1 - 1e-6) / np.clip(1 - oof, 1e-6, 1)) - base_logit,
        -8.0, 8.0)
    F = np.column_stack([self_llr_train,
                         np.log1p(ev["fitted"]["path_signal"]),
                         ev["fitted"]["group_llr"]]).astype(np.float64)
    mu = F[el].mean(axis=0)
    sd = F[el].std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = np.clip((F - mu) / sd, -3.0, 3.0)
    return Z, y


def _year_months(frames):
    all_months = []
    for key, col in (("relations", "ts"), ("affiliations", "start_date"),
                     ("holdings", "start_date")):
        if col in frames[key].columns:
            all_months.extend([m for m in frames[key][col].map(engine.parse_month).tolist()
                               if m is not None])
    return all_months


def build_eval(frames, product, max_hops=2, prior_strength=20.0, train_months=12):
    """复刻 ``engine.evaluate`` 的快照 / 标签 / 拟合，返回全部中间量。

    ``train_months`` 默认 12，与 ``evaluate()`` 的 ``cutoff - horizon`` 一致；
    传 24 只用于复现旧口径做对照。
    """
    base_cfg = cfg_for(product, max_hops=max_hops, prior_strength=prior_strength)
    horizon = int(base_cfg.horizon_months)
    max_month = max(_year_months(frames))
    cutoff_abs = max_month - horizon
    train_abs = cutoff_abs - int(train_months)
    train_cfg = dataclasses.replace(base_cfg,
                                    as_of=engine.month_label_abs(train_abs))
    eval_cfg = dataclasses.replace(base_cfg, as_of=engine.month_label_abs(cutoff_abs))

    y_train = engine._future_labels(frames, product, train_abs, int(train_months))
    y_future = engine._future_labels(frames, product, cutoff_abs, horizon)

    inp_tr = engine.load_bank_inputs(train_cfg, frames)
    fitted = engine.fit_model(inp_tr, train_cfg, y=y_train)
    inp_ev = engine.load_bank_inputs(eval_cfg, frames)
    applied = engine.apply_model(inp_ev, eval_cfg, fitted)

    cand = engine.candidate_mask(inp_ev)
    return {
        "product": product, "base_cfg": base_cfg, "eval_cfg": eval_cfg,
        "train_cfg": train_cfg, "cutoff_abs": cutoff_abs, "train_abs": train_abs,
        "y_train": y_train, "y_future": y_future,
        "inp_tr": inp_tr, "fitted": fitted, "inp_ev": inp_ev, "applied": applied,
        "cand": cand, "y": y_future[cand],
    }


# ---------------------------------------------------------------------------
# 阶段：复现工作台 arms
# ---------------------------------------------------------------------------
def stage_arms(frames, products):
    out = {}
    for product in products:
        res = engine.evaluate(cfg_for(product), seed=42, null_controls=False, frames=frames)
        out[product] = {
            "cutoff": res["cutoff"], "train_cutoff": res["train_cutoff"],
            "n_eval": res["n_eval"], "n_pos": res["n_pos"],
            "eval_base_rate": res["base_rate"],
            "train_base_rate": res["channels"]["base_rate"],
            "weights": res["channels"]["weights"],
            "arms": {k: {"auroc": v["auroc"], "lift_1": v["lift_1"],
                         "lift_5": v["lift_5"], "hits_1": v["hits_1"],
                         "hits_5": v["hits_5"], "k_1": v["k_1"], "k_5": v["k_5"]}
                     for k, v in res["arms"].items()},
        }
    return out


# ---------------------------------------------------------------------------
# 阶段：群体通道拆解
# ---------------------------------------------------------------------------
KINDS = ("company", "industry", "profile")


def _kind_llr(ev, kind, prior_strength=None):
    cfg = ev["eval_cfg"]
    if prior_strength is not None:
        cfg = dataclasses.replace(cfg, prior_strength=prior_strength)
    llr, _, base = engine.compute_group_channel(ev["inp_ev"], cfg, kinds=(kind,))
    return llr, base


def _group_level(ev, kind="company"):
    """组级：存量持有率（特征看到的） vs 未持有成员未来新增率（标签）。"""
    inp, y = ev["inp_ev"], ev["y_future"]
    rows = []
    for key, members in inp.group_members.items():
        if key[0] != kind:
            continue
        arr = np.asarray(members, dtype=np.int64)
        nh = arr[~inp.holders[arr]]
        if nh.size == 0:
            continue
        rows.append({
            "key": key[1], "n_members": int(arr.size),
            "stock_rate": float(inp.holders[arr].mean()),
            "n_nonholder": int(nh.size),
            "future_rate_nonholder": float(y[nh].mean()),
        })
    df = pd.DataFrame(rows).sort_values("stock_rate", ascending=False)
    w = df["n_nonholder"].to_numpy(dtype=np.float64)
    a = df["stock_rate"].to_numpy(dtype=np.float64)
    b = df["future_rate_nonholder"].to_numpy(dtype=np.float64)

    def _wcorr(x, yv, ww):
        mx = np.average(x, weights=ww)
        my = np.average(yv, weights=ww)
        cov = np.average((x - mx) * (yv - my), weights=ww)
        sx = np.sqrt(np.average((x - mx) ** 2, weights=ww))
        sy = np.sqrt(np.average((yv - my) ** 2, weights=ww))
        return float(cov / (sx * sy)) if sx > 0 and sy > 0 else None

    return {
        "kind": kind,
        "n_groups": int(len(df)),
        "weighted_corr_stock_vs_future": _wcorr(a, b, w),
        "future_rate_spread": {"min": float(b.min()), "max": float(b.max()),
                               "sd": float(b.std(ddof=1))},
        "stock_rate_spread": {"min": float(a.min()), "max": float(a.max()),
                              "sd": float(a.std(ddof=1))},
        "head": df.head(5).to_dict("records"),
        "tail": df.tail(5).to_dict("records"),
    }


def stage_merge(frames, products, train_months=12):
    out = {}
    for product in products:
        ev = build_eval(frames, product, train_months=train_months)
        inp_ev, applied, fitted, inp_tr = ev["inp_ev"], ev["applied"], ev["fitted"], ev["inp_tr"]
        cand, y = ev["cand"], ev["y"]
        idxs = np.nonzero(cand)[0]

        # 模型里 group 通道的原始分数与贡献
        g_all = applied["group_llr"][idxs]
        w_group = fitted["weights"]["group"]
        z_group = applied["z"][idxs, 2]

        rec = {
            "n_eval": int(idxs.size), "n_pos": int(y.sum()),
            "eval_base_rate": float(y.mean()),
            "stock_holder_rate_at_cutoff": float(inp_ev.holders[inp_ev.eligible].mean()),
            "n_eligible": int(inp_ev.eligible.sum()),
            "n_holders_at_cutoff": int(inp_ev.holders.sum()),
            "learned_group_weight": float(w_group),
            "group_llr": {"mean": float(g_all.mean()), "sd": float(g_all.std()),
                          "min": float(g_all.min()), "max": float(g_all.max())},
            "ranking": {
                "group_llr_raw_auc": bootstrap_auc(y, g_all),
                "group_llr_corr": bootstrap_corr(y, g_all),
                "group_arm_auc(-z)": bootstrap_auc(y, -z_group),
                "full_score_auc": bootstrap_auc(y, applied["score"][idxs]),
            },
            "per_kind": {},
            "shrinkage_sweep": {},
            "large_company_only": {},
            "trained_snapshot": {},
            "train_population_mismatch": {},
            "group_level": {},
        }

        # 按公司 / 行业 / 画像分别看
        for kind in KINDS:
            llr, base = _kind_llr(ev, kind)
            v = llr[idxs]
            rec["per_kind"][kind] = {
                "base_stock_rate": float(base),
                "nonzero_rate": float((v != 0).mean()),
                "auc_future": bootstrap_auc(y, v),
                "auc_stock_eligible": bootstrap_auc(
                    inp_ev.holders[inp_ev.eligible],
                    llr[inp_ev.eligible]),
                "auc_future_eligible": bootstrap_auc(
                    ev["y_future"][inp_ev.eligible], llr[inp_ev.eligible]),
                "mean_llr_pos": float(v[y == 1].mean()) if y.any() else None,
                "mean_llr_neg": float(v[y == 0].mean()) if (y == 0).any() else None,
            }

        # 只看成员数 >=30 的公司：排除小样本噪声
        comp_llr, _, _ = engine.compute_group_channel(inp_ev, ev["eval_cfg"],
                                                     kinds=("company",))
        sizes = {key[1]: len(v) for key, v in inp_ev.group_members.items()
                 if key[0] == "company"}
        big = cand.copy()
        for i in np.nonzero(cand)[0]:
            ok = any(sizes.get(k[1], 0) >= 30 for k in inp_ev.memberships[i]
                     if k[0] == "company")
            big[i] = ok
        rec["large_company_only"] = {
            "n_eval": int(big.sum()),
            "auc_future": bootstrap_auc(ev["y_future"][big], comp_llr[big]),
        }

        # 收缩强度敏感性（只动 prior_strength，其余不变）
        for k in (0.0, 1.0, 5.0, 20.0, 50.0, 200.0):
            cfg_k = dataclasses.replace(ev["eval_cfg"], prior_strength=k)
            llr_all, _, _ = engine.compute_group_channel(inp_ev, cfg_k)
            rec["shrinkage_sweep"][f"k={k:g}"] = {
                "auc_future": _safe_auc(y, llr_all[idxs]),
                "nonzero_rate": float((llr_all[idxs] != 0).mean()),
            }

        # 训练快照上：同一群体分数与训练标签（训练窗口内新增）的关系
        tr_el = inp_tr.eligible
        tr_llr = ev["fitted"]["group_llr"]
        rec["trained_snapshot"] = {
            "as_of": ev["train_cfg"].as_of,
            "n_eligible": int(tr_el.sum()),
            "label_base_rate": float(ev["y_train"][tr_el].mean()),
            "stock_holder_rate": float(inp_tr.holders[tr_el].mean()),
            "auc_group_llr_vs_train_label": bootstrap_auc(ev["y_train"][tr_el],
                                                          tr_llr[tr_el]),
            "auc_group_llr_vs_stock": bootstrap_auc(inp_tr.holders[tr_el],
                                                    tr_llr[tr_el]),
            "per_kind": {},
        }
        for kind in KINDS:
            llr_tr, _, _ = engine.compute_group_channel(inp_tr, ev["train_cfg"],
                                                        kinds=(kind,))
            rec["trained_snapshot"]["per_kind"][kind] = {
                "auc_vs_train_label": _safe_auc(ev["y_train"][tr_el], llr_tr[tr_el]),
                "auc_vs_stock": _safe_auc(inp_tr.holders[tr_el], llr_tr[tr_el]),
            }

        # 训练人口口径：当前实现用"全部成年客户（含已持有者）"训练组合权重，
        # 但评估名单只含未持有者。这里做一次只含未持有者的对照拟合（诊断用，不改实现）。
        from sklearn.linear_model import LogisticRegression
        Z_tr, y_tr = _train_feature_matrix(ev)
        for tag, mask in (("all_eligible", tr_el),
                          ("nonholders_only", tr_el & ~inp_tr.holders)):
            if mask.sum() == 0 or y_tr[mask].min() == y_tr[mask].max():
                continue
            combo = LogisticRegression(max_iter=1000, C=0.3)
            combo.fit(Z_tr[mask], y_tr[mask])
            coef = combo.coef_[0].tolist()
            rec["train_population_mismatch"][tag] = {
                "n_train": int(mask.sum()),
                "weights": {"self": float(coef[0]), "path": float(coef[1]),
                            "group": float(coef[2])},
                "group_arm_auc_eval": _safe_auc(
                    y, float(coef[2]) * applied["z"][idxs, 2]),
            }
        rec["train_population_mismatch"]["actual_fitted_weights"] = \
            {k: float(v) for k, v in fitted["weights"].items()}

        # 公司级别的存量 vs 未来
        for kind in ("company", "industry"):
            rec["group_level"][kind] = _group_level(ev, kind)

        # 画像分组本身的规模
        prof_sizes = [len(v) for k2, v in inp_ev.group_members.items() if k2[0] == "profile"]
        rec["profile_group_sizes"] = {
            "n_groups": len(prof_sizes),
            "median": float(np.median(prof_sizes)) if prof_sizes else 0,
            "n_le_5": int(sum(1 for s in prof_sizes if s <= 5)),
            "n_le_20": int(sum(1 for s in prof_sizes if s <= 20)),
        }
        out[product] = rec
    return out


# ---------------------------------------------------------------------------
# 阶段：候选池口径
# ---------------------------------------------------------------------------
def stage_pool(frames, products, train_months=12):
    out = {}
    cust_ids = [str(c) for c in frames["customers"]["customer_id"]]
    for product in products:
        ev = build_eval(frames, product, train_months=train_months)
        inp_ev, y_train, y_future = ev["inp_ev"], ev["y_train"], ev["y_future"]
        cand = ev["cand"]
        # 对齐检查：BankInputs 的 id 顺序必须与 customers 表一致
        aligned = list(inp_ev.ids) == cust_ids

        # 评估候选里是否混进已持有者（按定义应为 0）
        cand_holders = int((inp_ev.holders & cand).sum())
        # 未来正例中是否有"cutoff 时已持有"的人（应为 0）
        fut_pos = y_future.astype(bool)
        fut_pos_already_holder = int((fut_pos & inp_ev.holders).sum())
        # 评估正例里有多少人在训练窗口也是新增（同一人两段都买了）
        both = int((fut_pos & cand & y_train.astype(bool)).sum())
        # 训练池 / 评估池人口差异
        tr_el = ev["inp_tr"].eligible
        ev_el = inp_ev.eligible

        # 候选池里"以被保人身份已持有目标产品"的人：新口径下已从候选池剔除，
        # 这里按"成年未持有投保人"统计，用来量化候选池口径的影响。
        ins_only = np.zeros(len(cust_ids), dtype=bool)
        for _, row in frames["holdings"].iterrows():
            prod = engine._s(row.get("product_id"))
            role = engine._s(row.get("role")) or "holder"
            month = engine.parse_month(row.get("start_date"))
            cid = engine._s(row.get("customer_id"))
            if prod != product or role != "insured" or month is None:
                continue
            if month > ev["cutoff_abs"] or cid not in inp_ev.index:
                continue
            j = inp_ev.index[cid]
            if inp_ev.eligible[j] and not inp_ev.holders[j]:
                ins_only[j] = True
        ins_cand = ins_only & inp_ev.eligible & ~inp_ev.holders
        out[product] = {
            "candidates_target_insured_only": int(ins_cand.sum()),
            "future_rate_insured_only": (float(y_future[ins_cand].mean())
                                         if ins_cand.any() else None),
            "future_rate_other_candidates": (float(y_future[cand & ~ins_only].mean())
                                             if (cand & ~ins_only).any() else None),
            "ids_aligned": bool(aligned),
            "n_customers": int(len(cust_ids)),
            "train_population": int(tr_el.sum()),
            "train_population_holders": int((ev["inp_tr"].holders & tr_el).sum()),
            "eval_eligible": int(ev_el.sum()),
            "eval_holders": int((inp_ev.holders & ev_el).sum()),
            "eval_candidates": int(cand.sum()),
            "candidates_that_are_holders": cand_holders,
            "future_positives": int(fut_pos.sum()),
            "future_positives_that_are_holders_at_cutoff": fut_pos_already_holder,
            "eval_positives_also_train_positives": both,
            "train_label_positives": int(y_train.sum()),
            "train_base_rate_all": float(y_train.mean()),
            "train_base_rate_eligible": float(y_train[tr_el].mean()),
            "eval_base_rate_candidates": float(y_future[cand].mean()),
        }
    return out


# ---------------------------------------------------------------------------
# 阶段：换数据集 seed 看"群体通道反序"是系统性还是抽样噪声
# ---------------------------------------------------------------------------
def stage_seeds(seeds, n, products, train_months=12):
    import tempfile

    from fkgb.synth.bank import generate

    tmp = Path(tempfile.mkdtemp(prefix="fkgb_seedcheck_"))
    out = {"workdir": str(tmp), "n": n, "train_months": int(train_months),
           "per_seed": {}}
    for seed in seeds:
        d = tmp / f"seed_{seed}"
        generate(seed=seed, n=n, out_dir=d, write_nulls=False)
        frames = {}
        for slot in SLOTS:
            df = pd.read_csv(d / f"{slot}.csv", dtype=str)
            frames[slot] = normalize_slot(slot, df)
        rec = {}
        for product in products:
            ev = build_eval(frames, product, train_months=train_months)
            inp, applied, fitted = ev["inp_ev"], ev["applied"], ev["fitted"]
            idxs = np.nonzero(ev["cand"])[0]
            y = ev["y"]
            w = fitted["weights"]
            z = applied["z"][idxs]
            # 与五特征顺序一致：self / path / peer_company / peer_industry / lookalike
            arms = {
                "self_arm": w["self"] * z[:, 0],
                "path_arm": w["path"] * z[:, 1],
                "peer_company_raw": applied["peer_company_llr"][idxs],
                "peer_company_arm": w["peer_company"] * z[:, 2],
                "peer_industry_raw": applied["peer_industry_llr"][idxs],
                "peer_industry_arm": w["peer_industry"] * z[:, 3],
                "lookalike_arm": w["lookalike"] * z[:, 4],
                "full": applied["score"][idxs],
            }
            tr_el = ev["inp_tr"].eligible
            rec[product] = {
                "weights": {k: float(v) for k, v in w.items()},
                "stock_rate_at_cutoff": float(inp.holders[inp.eligible].mean()),
                "n_eval": int(idxs.size), "n_pos": int(y.sum()),
                "train_peer_company_auc_vs_label": _safe_auc(
                    ev["y_train"][tr_el], fitted["peer_company_llr"][tr_el]),
                "train_peer_company_auc_vs_stock": _safe_auc(
                    ev["inp_tr"].holders[tr_el], fitted["peer_company_llr"][tr_el]),
                "train_peer_industry_auc_vs_label": _safe_auc(
                    ev["y_train"][tr_el], fitted["peer_industry_llr"][tr_el]),
                "train_peer_industry_auc_vs_stock": _safe_auc(
                    ev["inp_tr"].holders[tr_el], fitted["peer_industry_llr"][tr_el]),
                "train_stock_rate": float(
                    ev["inp_tr"].holders[ev["inp_tr"].eligible].mean()),
                "eval_peer_company_auc_vs_future": _safe_auc(
                    y, applied["peer_company_llr"][idxs]),
                "eval_peer_industry_auc_vs_future": _safe_auc(
                    y, applied["peer_industry_llr"][idxs]),
                "arms": {k: {"auroc": v.get("auroc"), "lift_5": v.get("lift_5"),
                             "lift_1": v.get("lift_1")}
                         for k, v in {name: engine.lift_metrics(y, sc)
                                      for name, sc in arms.items()}.items()},
            }
        out["per_seed"][seed] = rec
    arm_keys = ("self_arm", "path_arm", "peer_company_raw", "peer_company_arm",
                "peer_industry_raw", "peer_industry_arm", "lookalike_arm", "full")
    out["summary"] = {
        p: {
            key: {
                "mean": float(np.mean([out["per_seed"][s][p]["arms"][key]["auroc"]
                                       for s in seeds])),
                "sd": float(np.std([out["per_seed"][s][p]["arms"][key]["auroc"]
                                    for s in seeds], ddof=1)) if len(seeds) > 1 else 0.0,
            }
            for key in arm_keys
        }
        for p in products
    }
    return out


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo-dir", default=str(DEMO))
    ap.add_argument("--products", default="INS_MED,INS_CI")
    ap.add_argument("--stage", default="all",
                    choices=("all", "arms", "merge", "pool", "control", "seeds"))
    ap.add_argument("--seeds", default="101,102,103,104,105")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--train-months", type=int, default=12,
                    help="训练窗口长度（月），默认 12 与 evaluate() 一致；24 为旧口径对照")
    ap.add_argument("--out", default=str(OUT_JSON))
    args = ap.parse_args(argv)

    frames = load_workbench_frames(args.demo_dir)
    products = tuple(p.strip() for p in args.products.split(",") if p.strip())
    result = {"train_months": int(args.train_months)}
    if args.stage in ("all", "arms"):
        result["arms"] = stage_arms(frames, products)
    if args.stage in ("all", "merge", "control"):
        result["merge"] = stage_merge(frames, products, train_months=args.train_months)
    if args.stage in ("all", "pool"):
        result["pool"] = stage_pool(frames, products, train_months=args.train_months)
    if args.stage == "seeds":
        seeds = [int(s) for s in str(args.seeds).split(",") if s.strip()]
        result["seeds"] = stage_seeds(seeds, args.n, products,
                                      train_months=args.train_months)

    print(json.dumps(result, ensure_ascii=False, indent=2, default=float))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            json.dumps(result, ensure_ascii=False, indent=2, default=float),
            encoding="utf-8")
    return result


if __name__ == "__main__":
    main()
