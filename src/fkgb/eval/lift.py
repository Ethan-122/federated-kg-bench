"""名单型指标：Lift@k、AUROC / PR-AUC、按期次评估、临界点插值。

这里的实现全部来自既有实验脚本，行为逐字保留（包括取整方式与排序稳定性），
以便新老结果可比：

* ``lift_at_k`` / ``evaluate_binary`` —— 关系强度敏感性实验（百分比份额，四舍五入）
* ``lift_metrics``                    —— Pokec + Santander 拼接实验（1/5/10%，含命中数）
* ``topk_lift``                       —— Berka 真实关系锚点（向上取整，lift_1/lift_5）
* ``evaluate_periods``                —— DGraphFin 关系增益对照（按期次拆分）
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

DEFAULT_METRIC_NAMES = ["auroc", "pr_auc", "lift_1", "lift_5"]


def _safe_auc(y, score):
    if y.size and 0 < y.sum() < y.size:
        return float(roc_auc_score(y, score)), float(average_precision_score(y, score))
    return None, None


def lift_at_k(y_true, scores, fraction):
    """top-fraction 名单的命中率 / 池内正例率。"""
    y_true = np.asarray(y_true)
    n = len(y_true)
    k = max(1, int(round(n * fraction)))
    order = np.argsort(-np.asarray(scores), kind="stable")
    top = y_true[order[:k]]
    base = y_true.mean()
    if base <= 0:
        return float("nan")
    return float(top.mean() / base)


def evaluate_binary(y_true, scores):
    """二分类名单指标：AUROC / PR-AUC / Lift@1% / Lift@5%。"""
    y_true = np.asarray(y_true)
    return {
        "auroc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "lift_1": lift_at_k(y_true, scores, 0.01),
        "lift_5": lift_at_k(y_true, scores, 0.05),
    }


def lift_metrics(y, score, pcts=(1, 5, 10)):
    """含命中数、名单长度与基率的 Lift 报告（Pokec 拼接实验口径）。"""
    y = np.asarray(y, dtype=np.int64)
    score = np.asarray(score, dtype=np.float64)
    order = np.argsort(-score, kind="stable")
    ys = y[order]
    n = len(y)
    base = float(y.mean()) if n else 0.0
    out = {"n_eval": int(n), "n_pos": int(y.sum()), "base_rate": round(base, 6)}
    for p in pcts:
        k = max(1, int(round(n * p / 100.0)))
        hits = int(ys[:k].sum())
        out[f"precision_{p}"] = round(hits / k, 6)
        out[f"lift_{p}"] = round((hits / k) / base, 4) if base > 0 else None
        out[f"hits_{p}"] = hits
        out[f"k_{p}"] = k
    auroc, ap = _safe_auc(y, score)
    out["auroc"] = round(auroc, 6) if auroc is not None else None
    out["ap"] = round(ap, 6) if ap is not None else None
    return out


def topk_lift(y, p, k_list=(0.01, 0.05)):
    """Berka 锚点实验口径：top 名单长度向上取整，指标名形如 ``lift_1%``。"""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    res = {"auroc": float(roc_auc_score(y, p)), "n": int(len(y)), "pos": int(y.sum()),
           "base_rate": float(y.mean())}
    order = np.argsort(-p, kind="mergesort")
    for k in k_list:
        n_top = max(1, int(np.ceil(len(y) * k)))
        top = order[:n_top]
        pos = int(y[top].sum())
        prec = pos / n_top
        key = f"{int(round(k * 100))}%"
        res[f"lift_{key}"] = float(prec / y.mean())
        res[f"top_{key}"] = int(n_top)
        res[f"pos_in_top_{key}"] = pos
    return res


def evaluate_periods(y_true, score, periods, period_idx):
    """整体 AUROC/AP + 按期次的 Precision / Lift@1,5,10%（DGraphFin 口径）。"""
    y_true = np.asarray(y_true)
    score = np.asarray(score)
    out = {
        "n": int(y_true.size),
        "pos": int(y_true.sum()),
        "base_rate": float(y_true.mean()) if y_true.size else 0.0,
    }
    auroc, ap = _safe_auc(y_true, score)
    out["auroc"] = auroc
    out["ap"] = ap
    out["periods"] = []
    period_idx = np.asarray(period_idx)
    for p in periods:
        sel = period_idx == p
        yt = y_true[sel]
        sc = score[sel]
        rec = {"period": p, "n": int(yt.size), "pos": int(yt.sum()),
               "base_rate": float(yt.mean()) if yt.size else 0.0, "lifts": {}}
        order = np.argsort(-sc)
        for kp in (1, 5, 10):
            take = max(1, int(round(yt.size * kp / 100.0)))
            hits = float(yt[order[:take]].sum())
            prec = hits / take
            rec["lifts"][f"{kp}%"] = {
                "k": int(take), "precision": float(prec),
                "lift": float(prec / yt.mean()) if yt.size and yt.mean() > 0 else None,
                "hits": hits,
            }
        out["periods"].append(rec)
    return out


def delta_metrics(c, base, names=DEFAULT_METRIC_NAMES):
    """两组指标的差值（c - base）。"""
    return {m: float(c[m] - base[m]) for m in names}


def first_crossing(xs, ys):
    """返回 ys 由负转正（>=0）的线性插值横坐标；若始终为负返回 None。"""
    for i, v in enumerate(ys):
        if v >= 0:
            if i == 0:
                return 0.0
            x0, x1 = xs[i - 1], xs[i]
            y0, y1 = ys[i - 1], ys[i]
            if y1 == y0:
                return float(x1)
            return float(x0 + (0.0 - y0) * (x1 - x0) / (y1 - y0))
    return None


def mean_std(values):
    """均值 ± 样本标准差（n<=1 时标准差记 0）。"""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size <= 1:
        return float(arr.mean()) if arr.size else float("nan"), 0.0
    return float(arr.mean()), float(arr.std(ddof=1))


def summarize_reps(rep_metrics, arms):
    """多次重复的均值/标准差汇总。"""
    out = {}
    for arm in arms:
        keys = rep_metrics[arm][0].keys()
        out[arm] = {
            k: {
                "mean": float(np.mean([m[k] for m in rep_metrics[arm]])),
                "std": float(np.std([m[k] for m in rep_metrics[arm]], ddof=1)),
            }
            for k in keys
        }
    return out
