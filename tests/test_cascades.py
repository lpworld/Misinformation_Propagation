from __future__ import annotations

import math

import pandas as pd

from analysis import cascades


def _make_conv(rows: list[tuple[float, float | None, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id_float": [r[0] for r in rows],
            "in_reply_to_status_id_str": [r[1] if r[1] is not None else float("nan") for r in rows],
            "conversationId": [r[2] for r in rows],
            "epoch": [r[3] for r in rows],
        }
    )


def test_single_root_no_replies():
    df = _make_conv([(1.0, None, 1.0, 100.0)])
    s = cascades.cascade_stats(df)
    assert s.root_id == 1.0
    assert s.depth == 0
    assert s.breadth == 1
    assert s.direct_replies == 0
    assert s.n_orphans == 0


def test_star_one_level():
    df = _make_conv(
        [
            (1.0, None, 1.0, 100.0),
            (2.0, 1.0, 1.0, 110.0),
            (3.0, 1.0, 1.0, 120.0),
            (4.0, 1.0, 1.0, 130.0),
        ]
    )
    s = cascades.cascade_stats(df)
    assert s.root_id == 1.0
    assert s.depth == 1
    assert s.breadth == 3
    assert s.direct_replies == 3
    assert s.n_orphans == 0


def test_chain_three_quote():
    df = _make_conv(
        [
            (1.0, None, 1.0, 100.0),
            (2.0, 1.0, 1.0, 110.0),
            (3.0, 2.0, 1.0, 120.0),
            (4.0, 3.0, 1.0, 130.0),
        ]
    )
    s = cascades.cascade_stats(df)
    assert s.depth == 3
    assert s.breadth == 1
    assert s.direct_replies == 1


def test_branching_tree():
    df = _make_conv(
        [
            (1.0, None, 1.0, 100.0),
            (2.0, 1.0, 1.0, 110.0),
            (3.0, 1.0, 1.0, 120.0),
            (4.0, 2.0, 1.0, 130.0),
            (5.0, 2.0, 1.0, 140.0),
            (6.0, 3.0, 1.0, 150.0),
            (7.0, 6.0, 1.0, 160.0),
        ]
    )
    s = cascades.cascade_stats(df)
    assert s.depth == 3
    assert s.breadth == 3
    assert s.direct_replies == 2


def test_orphan_count():
    df = _make_conv(
        [
            (1.0, None, 1.0, 100.0),
            (2.0, 1.0, 1.0, 110.0),
            (3.0, 99.0, 1.0, 120.0),
            (4.0, 99.0, 1.0, 130.0),
        ]
    )
    s = cascades.cascade_stats(df)
    assert s.root_id == 1.0
    assert s.n_orphans == 2
    assert s.depth == 1
    assert s.direct_replies == 1


def test_root_fallback_when_id_missing():
    df = _make_conv(
        [
            (5.0, None, 99.0, 200.0),
            (6.0, 5.0, 99.0, 210.0),
            (7.0, 5.0, 99.0, 220.0),
        ]
    )
    s = cascades.cascade_stats(df)
    assert s.root_id == 5.0
    assert s.depth == 1
    assert s.direct_replies == 2


def test_time_to_peak_simple():
    rows = [(1.0, None, 1.0, 0.0)]
    rows.append((2.0, 1.0, 1.0, 1800.0))
    for i in range(5):
        rows.append((10.0 + i, 1.0, 1.0, 5400.0 + i))
    rows.append((20.0, 1.0, 1.0, 10800.0))
    df = _make_conv(rows)
    s = cascades.cascade_stats(df)
    assert s.time_to_peak_seconds == 3600.0


def test_all_cascade_stats_filters_min_size():
    rows = [
        (1.0, None, 1.0, 100.0),
        (2.0, 1.0, 1.0, 110.0),
        (3.0, None, 3.0, 200.0),
    ]
    df = _make_conv(rows)
    out = cascades.all_cascade_stats(df, min_size=2)
    assert list(out["conversation_id"]) == [1.0]


def test_reply_tree_quality_aggregates():
    rows = [
        (1.0, None, 1.0, 100.0),
        (2.0, 1.0, 1.0, 110.0),
        (3.0, 2.0, 1.0, 120.0),
        (10.0, None, 10.0, 200.0),
        (11.0, 10.0, 10.0, 210.0),
        (12.0, 10.0, 10.0, 220.0),
    ]
    df = _make_conv(rows)
    stats = cascades.all_cascade_stats(df)
    q = cascades.reply_tree_quality(stats)
    assert q["n_cascades"] == 2
    assert math.isclose(q["frac_depth_ge_2"], 0.5)
    assert math.isclose(q["frac_breadth_ge_2"], 0.5)
