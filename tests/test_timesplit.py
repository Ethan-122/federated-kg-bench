"""时间切分：as_of 截断、分段、前段选 k 后段只验一次。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fkgb.eval.timesplit import (
    filter_as_of,
    first_index_reached,
    make_segments,
    select_k_verify,
)


def _df():
    return pd.DataFrame(
        {
            "customer_id": ["C0", "C1", "C2", "C3"],
            "ts": [3, 8, 12, 20],
            "amount": [1.0, 2.0, 3.0, 4.0],
        }
    )


def test_filter_as_of_keeps_past_only():
    out = filter_as_of(_df(), "ts", 8)
    assert out["customer_id"].tolist() == ["C0", "C1"]


def test_filter_as_of_none_keeps_everything():
    df = _df()
    assert len(filter_as_of(df, "ts", None)) == len(df)


def test_filter_as_of_missing_column_is_noop():
    df = _df()
    assert len(filter_as_of(df, "not_a_column", 5)) == len(df)


def test_filter_as_of_drops_unparsable_timestamps():
    df = pd.DataFrame({"ts": ["1", "oops", "3"], "v": [1, 2, 3]})
    out = filter_as_of(df, "ts", 2)
    assert out["v"].tolist() == [1]


def test_make_segments_bounds():
    segs = make_segments(_df(), "ts", [8, 12, 16])
    assert segs == [("seg1", 0, 8), ("seg2", 8, 12), ("seg3", 12, 16)]


def test_make_segments_custom_names():
    segs = make_segments(_df(), "ts", [8, 12], names=["train", "test"])
    assert [s[0] for s in segs] == ["train", "test"]


def test_train_test_split_has_no_overlap():
    df = _df()
    train = filter_as_of(df, "ts", 8)
    test = df[~df.index.isin(train.index)]
    assert set(train["customer_id"]).isdisjoint(set(test["customer_id"]))
    assert len(train) + len(test) == len(df)


def test_select_k_verify_picks_prefix_max_and_reports_verify_delta():
    curve = {
        "seg1": {0: 5.0, 1: 5.2, 2: 5.6, 3: 5.4},
        "seg2": {0: 5.0, 1: 5.1, 2: 5.05, 3: 4.9},
    }
    out = select_k_verify(curve, ks=[0, 1, 2, 3])
    assert out["k_star"] == 2
    assert out["prefix_value"] == 5.6
    assert out["verify_value"] == 5.05
    assert out["verify_base"] == 5.0
    assert abs(out["verify_delta"] - 0.05) < 1e-12


def test_select_k_verify_missing_segment_raises():
    with pytest.raises(KeyError):
        select_k_verify({"seg1": {0: 1.0}}, ks=[0])


def test_first_index_reached():
    assert first_index_reached([-1.0, -0.5, 0.0, 1.0]) == 2
    assert first_index_reached([-1.0, -0.2]) is None
    assert first_index_reached(np.array([0.1, 0.2]), threshold=0.15) == 1
