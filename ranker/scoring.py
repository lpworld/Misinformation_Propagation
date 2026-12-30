from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

PUBLISHED_WEIGHTS: dict[str, float] = {
    "reply": 13.5,
    "retweet": 1.0,
    "like": 0.5,
    "quote": 2.0,
}

ScoringRegime = Literal[
    "additive",
    "multiplicative",
    "additive_reweighted",
    "ratio_form",
    "reflective_threshold",
    "reactive_threshold",
]


@dataclass(frozen=True)
class ScoringConfig:

    regime: ScoringRegime
    weights: dict[str, float] = field(default_factory=lambda: dict(PUBLISHED_WEIGHTS))
    alpha: float = 1.0
    reflective_heads: tuple[str, ...] = ("reply", "quote")
    reactive_heads: tuple[str, ...] = ("retweet", "like")
    threshold: float = 1.0
    threshold_scale: float = 0.5


def make_default_configs() -> dict[str, ScoringConfig]:
    base = dict(PUBLISHED_WEIGHTS)
    reweighted = dict(base)
    reweighted["reply"] = base["reply"] / 2.0
    return {
        "additive": ScoringConfig(regime="additive", weights=base),
        "multiplicative": ScoringConfig(regime="multiplicative", weights=base),
        "additive_reweighted": ScoringConfig(regime="additive_reweighted", weights=reweighted),
    }


def make_robustness_configs() -> dict[str, ScoringConfig]:
    base = dict(PUBLISHED_WEIGHTS)
    return {
        "ratio_form": ScoringConfig(regime="ratio_form", weights=base),
        "reflective_threshold": ScoringConfig(regime="reflective_threshold", weights=base),
    }


def _to_array(probs: dict[str, np.ndarray], head_names: tuple[str, ...]) -> np.ndarray:
    cols = [np.asarray(probs[k], dtype=np.float64).ravel() for k in head_names]
    n = cols[0].shape[0]
    for k, c in zip(head_names, cols):
        if c.shape[0] != n:
            raise ValueError(f"probabilities for head {k!r} have length {c.shape[0]}, expected {n}")
    return np.stack(cols, axis=1)


def aggregate_score(
    probs: dict[str, np.ndarray],
    config: ScoringConfig,
) -> np.ndarray:
    head_names = tuple(config.weights.keys())
    P = _to_array(probs, head_names)
    w = np.asarray([config.weights[k] for k in head_names], dtype=np.float64)

    if config.regime in ("additive", "additive_reweighted"):
        return P @ w

    if config.regime == "multiplicative":
        reflective_idx = [i for i, k in enumerate(head_names) if k in config.reflective_heads]
        reactive_idx = [i for i, k in enumerate(head_names) if k in config.reactive_heads]
        if not reflective_idx or not reactive_idx:
            raise ValueError(
                "multiplicative regime requires non-empty reflective_heads and reactive_heads "
                "intersecting with the weights dict"
            )
        S_reflective = P[:, reflective_idx] @ w[reflective_idx]
        S_reactive = P[:, reactive_idx] @ w[reactive_idx]
        return S_reflective * (1.0 + config.alpha * S_reactive)

    if config.regime == "ratio_form":
        reflective_idx = [i for i, k in enumerate(head_names) if k in config.reflective_heads]
        reactive_idx = [i for i, k in enumerate(head_names) if k in config.reactive_heads]
        if not reflective_idx or not reactive_idx:
            raise ValueError(
                "ratio_form requires non-empty reflective_heads and reactive_heads"
            )
        S_additive = P @ w
        S_reflective = P[:, reflective_idx] @ w[reflective_idx]
        S_reactive = P[:, reactive_idx] @ w[reactive_idx]
        ratio = S_reactive / (S_reflective + 1e-6)
        return S_additive / (1.0 + config.alpha * ratio)

    if config.regime == "reflective_threshold":
        reflective_idx = [i for i, k in enumerate(head_names) if k in config.reflective_heads]
        if not reflective_idx:
            raise ValueError("reflective_threshold requires non-empty reflective_heads")
        S_additive = P @ w
        S_reflective = P[:, reflective_idx] @ w[reflective_idx]
        z = (S_reflective - config.threshold) / max(config.threshold_scale, 1e-6)
        gate = 1.0 / (1.0 + np.exp(-z))
        return S_additive * gate

    if config.regime == "reactive_threshold":
        reactive_idx = [i for i, k in enumerate(head_names) if k in config.reactive_heads]
        if not reactive_idx:
            raise ValueError("reactive_threshold requires non-empty reactive_heads")
        S_additive = P @ w
        S_reactive = P[:, reactive_idx] @ w[reactive_idx]
        z = (S_reactive - config.threshold) / max(config.threshold_scale, 1e-6)
        gate = 1.0 / (1.0 + np.exp(-z))
        return S_additive * gate

    raise ValueError(f"unknown regime: {config.regime!r}")


__all__ = [
    "PUBLISHED_WEIGHTS",
    "ScoringConfig",
    "ScoringRegime",
    "aggregate_score",
    "make_default_configs",
    "make_robustness_configs",
]
