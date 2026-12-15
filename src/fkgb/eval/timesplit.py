"""时间切分：只用 as_of 之前的信息，评估窗口内的新增行为。

两条约定（所有实验共用）：

1. **特征只看过去**：边/持有记录按 ``ts <= as_of`` 截断后才进入特征构造，
   避免用评估窗口内的关系解释窗口内的新持有。
2. **标签只看未来**：正例定义为窗口 ``(as_of, as_of + horizon]`` 内持有状态 0→1。

``select_k_verify`` 实现"前段选 k、后段只验一次"：在前段（seg1）按指标挑最优跳数 k*，
再把同一个 k* 拿到后段（seg2）汇报一次，避免在同一段上既选 k 又报指标。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def filter_as_of(df: pd.DataFrame, ts_col: str, cutoff: float) -> pd.DataFrame:
    """只保留 ``ts <= cutoff`` 的行；时间列无法转数字的行被丢弃。"""
    if ts_col not in df.columns or cutoff is None:
        return df
    ts = pd.to_numeric(df[ts_col], errors="coerce")
    return df[ts <= cutoff]


def make_segments(df: pd.DataFrame, ts_col: str, cutoffs, names=None):
    """按 cutoffs 切成互不重叠的区间，返回 ``[(name, lo, hi)]``（区间为 (lo, hi]）。

    ``cutoffs`` 形如 ``[8, 12, 16]``，会生成 ``(0, 8]``、``(8, 12]``、``(12, 16]`` 三段。
    """
    cutoffs = list(cutoffs)
    bounds = [0] + cutoffs
    names = names or [f"seg{i + 1}" for i in range(len(bounds) - 1)]
    return [(names[i], bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]


def select_k_verify(curve_by_segment: dict, ks, prefix="seg1", verify="seg2", base_k=None):
    """前段选 k，后段只验一次。

    ``curve_by_segment`` 形如 ``{"seg1": {0: 2.1, 1: 2.4, ...}, "seg2": {...}}``，
    值为该段的指标（越高越好，通常是 Lift@5%）。

    返回 ``{"k_star", "prefix_value", "verify_value", "verify_base", "verify_delta"}``：
    k* 在前段取得最大值；``verify_base`` 是同一后段上 ``base_k``（默认最小的 k）的指标。
    """
    ks = list(ks)
    if prefix not in curve_by_segment or verify not in curve_by_segment:
        raise KeyError("curve_by_segment 需要同时包含前段与后段")
    pre, ver = curve_by_segment[prefix], curve_by_segment[verify]
    k_star = max(ks, key=lambda k: pre[k])
    bk = min(ks) if base_k is None else base_k
    return {
        "k_star": k_star,
        "prefix_value": float(pre[k_star]),
        "verify_value": float(ver[k_star]),
        "verify_base": float(ver[bk]),
        "verify_delta": float(ver[k_star] - ver[bk]),
    }


def first_index_reached(series, threshold=0.0):
    """序列首次 >= threshold 的位置，None = 未达到。"""
    arr = np.asarray(series, dtype=np.float64)
    idx = np.nonzero(arr >= threshold)[0]
    return int(idx[0]) if idx.size else None
