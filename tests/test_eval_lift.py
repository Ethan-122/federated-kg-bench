"""名单型指标：Lift、按期次评估、临界点、均值标准差。"""

from __future__ import annotations

import numpy as np
import pytest

from fkgb.eval.lift import (
    delta_metrics,
    evaluate_binary,
    evaluate_periods,
    first_crossing,
    lift_at_k,
    lift_metrics,
    mean_std,
    topk_lift,
)


def test_lift_at_k_perfect_ranking():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0])
    # top 10% = 1 个，命中 1 个；基线正例率 0.2 → Lift = 5.0
    assert lift_at_k(y, scores, 0.10) == 5.0


def test_lift_at_k_ties_follow_stable_order():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    scores = np.zeros(10)          # 全部同分：稳定排序保留原顺序，top 20% 命中 1 个
    assert lift_at_k(y, scores, 0.20) == 2.5


def test_lift_at_k_no_positive_returns_nan():
    y = np.zeros(5, dtype=int)
    assert np.isnan(lift_at_k(y, np.arange(5.0), 0.2))


def test_lift_metrics_shape_and_values():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    scores = np.linspace(1.0, 0.0, 10)
    out = lift_metrics(y, scores, pcts=(1, 5))
    assert out["n_eval"] == 10 and out["n_pos"] == 2
    assert out["base_rate"] == 0.2
    assert out["k_1"] == 1 and out["hits_1"] == 1
    assert out["lift_1"] == 5.0
    assert out["k_5"] == 1 and out["hits_5"] == 1
    assert out["auroc"] == 1.0            # 完全可分


def test_evaluate_binary_metrics():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    scores = np.array([0.9, 0.1, 0.8, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.0])
    out = evaluate_binary(y, scores)
    assert set(out) == {"auroc", "pr_auc", "lift_1", "lift_5"}
    assert 0.0 <= out["auroc"] <= 1.0


def test_topk_lift_uses_ceil_and_pct_names():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    scores = np.linspace(1.0, 0.0, 10)
    out = topk_lift(y, scores, k_list=(0.01, 0.05))
    # ceil(10*0.01)=1，ceil(10*0.05)=1
    assert out["top_1%"] == 1 and out["top_5%"] == 1
    assert out["pos_in_top_1%"] == 1
    assert out["lift_1%"] == 5.0
    assert out["n"] == 10 and out["pos"] == 2


def test_evaluate_periods_splits_by_period():
    y = np.array([1, 0, 1, 0])
    scores = np.array([0.9, 0.1, 0.8, 0.2])
    period = np.array([1, 1, 2, 2])
    out = evaluate_periods(y, scores, periods=[1, 2], period_idx=period)
    assert out["n"] == 4 and out["pos"] == 2
    assert out["auroc"] == 1.0
    assert [p["period"] for p in out["periods"]] == [1, 2]
    first = out["periods"][0]
    assert first["n"] == 2 and first["pos"] == 1
    assert set(first["lifts"]) == {"1%", "5%", "10%"}
    assert first["lifts"]["1%"]["k"] == 1


def test_delta_metrics_subtracts():
    a = {"auroc": 0.7, "pr_auc": 0.1, "lift_1": 2.0, "lift_5": 1.5}
    b = {"auroc": 0.8, "pr_auc": 0.2, "lift_1": 3.0, "lift_5": 1.0}
    d = delta_metrics(b, a)
    assert d["auroc"] == pytest.approx(0.1)
    assert d["lift_5"] == pytest.approx(-0.5)


def test_first_crossing_interpolates():
    assert first_crossing([0.0, 1.0], [-1.0, 1.0]) == 0.5
    assert first_crossing([0.0, 1.0], [-2.0, -1.0]) is None
    assert first_crossing([0.5, 1.0], [0.0, 1.0]) == 0.0


def test_mean_std_sample_std():
    m, sd = mean_std([1.0, 2.0, 3.0])
    assert abs(m - 2.0) < 1e-12
    assert abs(sd - 1.0) < 1e-12      # 样本标准差 ddof=1
    m1, sd1 = mean_std([5.0])
    assert m1 == 5.0 and sd1 == 0.0
