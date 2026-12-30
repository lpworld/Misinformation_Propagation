from __future__ import annotations

import numpy as np
import pytest

from ranker.scoring import (
    PUBLISHED_WEIGHTS,
    ScoringConfig,
    aggregate_score,
    make_default_configs,
)


def _probs(n: int, p_reply: float, p_retweet: float, p_like: float, p_quote: float) -> dict[str, np.ndarray]:
    return {
        "reply": np.full(n, p_reply, dtype=np.float64),
        "retweet": np.full(n, p_retweet, dtype=np.float64),
        "like": np.full(n, p_like, dtype=np.float64),
        "quote": np.full(n, p_quote, dtype=np.float64),
    }


def test_additive_matches_dot_product() -> None:
    cfg = make_default_configs()["additive"]
    p = _probs(3, 0.1, 0.2, 0.3, 0.05)
    s = aggregate_score(p, cfg)
    expected = (
        PUBLISHED_WEIGHTS["reply"] * 0.1
        + PUBLISHED_WEIGHTS["retweet"] * 0.2
        + PUBLISHED_WEIGHTS["like"] * 0.3
        + PUBLISHED_WEIGHTS["quote"] * 0.05
    )
    assert np.allclose(s, expected)


def test_multiplicative_gate_zero_reflective_kills_score() -> None:
    cfg = make_default_configs()["multiplicative"]
    p = _probs(2, p_reply=0.0, p_retweet=0.99, p_like=0.99, p_quote=0.0)
    s = aggregate_score(p, cfg)
    assert np.allclose(s, 0.0)


def test_multiplicative_gate_nonzero_reflective_amplified_by_reactive() -> None:
    cfg = make_default_configs()["multiplicative"]
    p_low = _probs(1, p_reply=0.5, p_retweet=0.0, p_like=0.0, p_quote=0.5)
    p_high = _probs(1, p_reply=0.5, p_retweet=0.9, p_like=0.0, p_quote=0.5)
    s_low = aggregate_score(p_low, cfg)
    s_high = aggregate_score(p_high, cfg)
    assert s_high > s_low > 0.0


def test_multiplicative_alpha_zero_collapses_to_reflective_only() -> None:
    cfg = ScoringConfig(
        regime="multiplicative",
        weights=dict(PUBLISHED_WEIGHTS),
        alpha=0.0,
        reflective_heads=("reply", "quote"),
        reactive_heads=("retweet", "like"),
    )
    p1 = _probs(1, p_reply=0.5, p_retweet=0.1, p_like=0.1, p_quote=0.5)
    p2 = _probs(1, p_reply=0.5, p_retweet=0.99, p_like=0.99, p_quote=0.5)
    assert np.allclose(aggregate_score(p1, cfg), aggregate_score(p2, cfg))


def test_reweighted_lower_reply_weight_lowers_score_when_reply_high() -> None:
    cfgs = make_default_configs()
    add = cfgs["additive"]
    reweighted = cfgs["additive_reweighted"]
    p = _probs(1, p_reply=0.8, p_retweet=0.05, p_like=0.05, p_quote=0.05)
    s_add = aggregate_score(p, add)
    s_ret = aggregate_score(p, reweighted)
    assert s_add > s_ret


def test_aggregate_score_shape() -> None:
    cfg = make_default_configs()["additive"]
    p = _probs(7, 0.1, 0.1, 0.1, 0.1)
    assert aggregate_score(p, cfg).shape == (7,)


def test_unknown_regime_raises() -> None:
    p = _probs(1, 0.1, 0.1, 0.1, 0.1)
    with pytest.raises(ValueError):
        aggregate_score(p, ScoringConfig(regime="bogus"))


def test_ratio_form_penalizes_reactive_heavy_content() -> None:
    from ranker.scoring import make_robustness_configs

    cfg = make_robustness_configs()["ratio_form"]
    add_cfg = make_default_configs()["additive"]
    p_low_reactive = _probs(1, p_reply=0.5, p_retweet=0.0, p_like=0.0, p_quote=0.5)
    p_high_reactive = _probs(1, p_reply=0.5, p_retweet=0.9, p_like=0.9, p_quote=0.5)
    s_lf_rc = aggregate_score(p_low_reactive, cfg)
    s_hf_rc = aggregate_score(p_high_reactive, cfg)
    s_lf_add = aggregate_score(p_low_reactive, add_cfg)
    s_hf_add = aggregate_score(p_high_reactive, add_cfg)
    assert np.isclose(s_lf_rc, s_lf_add)
    assert s_hf_rc < s_hf_add


def test_reflective_threshold_suppresses_low_reflective_content() -> None:
    from ranker.scoring import make_robustness_configs

    cfg = make_robustness_configs()["reflective_threshold"]
    p_low_reflective = _probs(1, p_reply=0.0, p_retweet=0.9, p_like=0.9, p_quote=0.0)
    p_high_reflective = _probs(1, p_reply=0.9, p_retweet=0.9, p_like=0.9, p_quote=0.9)
    s_low = aggregate_score(p_low_reflective, cfg)
    s_high = aggregate_score(p_high_reflective, cfg)
    assert s_low < s_high
    additive = aggregate_score(p_low_reflective, make_default_configs()["additive"])
    assert s_low < 0.5 * additive
