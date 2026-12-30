from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

from ranker.architecture import HEAD_NAMES
from ranker.features import FeatureScaler, extract_features
from ranker.scoring import ScoringConfig, aggregate_score

logger = logging.getLogger(__name__)


def fit_diurnal_weights(df: pd.DataFrame, *, normalize: bool = True) -> np.ndarray:
    if "epoch" not in df.columns:
        raise ValueError("df missing 'epoch' column")
    epoch = pd.to_numeric(df["epoch"], errors="coerce").dropna().to_numpy()
    if epoch.size == 0:
        return np.ones(24, dtype=np.float64)
    hours = ((epoch / 3600.0) % 24.0).astype(int)
    counts = np.bincount(hours, minlength=24).astype(np.float64)
    if counts.sum() <= 0:
        return np.ones(24, dtype=np.float64)
    if normalize:
        counts = counts * (24.0 / counts.sum())
    return counts


def uniform_diurnal_weights() -> np.ndarray:
    return np.ones(24, dtype=np.float64)


@dataclass(frozen=True)
class SimConfig:

    n_time_bins: int = 24
    decay_tau_hours: float = 6.0
    baseline_exposures: float = 200.0
    exposure_min: float = 0.0
    exposure_max: float = 50_000.0
    score_normalization: str = "median"
    use_circadian: bool = True
    activity_pi: float | None = None
    dispersion_r: float | None = None
    seed: int = 1337


def _normalize_scores(S: np.ndarray, mode: str) -> np.ndarray:
    if mode == "median":
        ref = float(np.median(S))
    elif mode == "mean":
        ref = float(np.mean(S))
    else:
        raise ValueError(f"unknown score_normalization mode: {mode!r}")
    if not np.isfinite(ref) or ref <= 0:
        return np.ones_like(S, dtype=np.float64)
    return S / ref


def _build_schedule(
    total_exp: np.ndarray,
    seed_hours: np.ndarray,
    n_bins: int,
    tau: float,
    diurnal_weights: np.ndarray,
    use_circadian: bool,
) -> np.ndarray:
    t = np.arange(n_bins, dtype=np.float64)
    decay = np.exp(-t / max(tau, 1e-6))

    if use_circadian:
        seed_h = seed_hours.astype(int)[:, None]
        bin_t = t.astype(int)[None, :]
        hour_grid = (seed_h + bin_t) % 24
        diurnal = diurnal_weights[hour_grid]
        weights = decay[None, :] * diurnal
    else:
        weights = np.broadcast_to(decay[None, :], (total_exp.shape[0], n_bins)).copy()

    weights /= weights.sum(axis=1, keepdims=True)
    return weights * total_exp[:, None]


@dataclass
class SimResult:
    per_bin: pd.DataFrame
    per_cascade: pd.DataFrame
    regime: str


def _model_device(model: nn.Module) -> torch.device:
    return next(model.parameters()).device


def _seed_probs(
    seeds: pd.DataFrame,
    ranker: nn.Module,
    scaler: FeatureScaler,
    *,
    batch_size: int = 16_384,
) -> dict[str, np.ndarray]:
    X_raw = extract_features(seeds)
    X = scaler.transform(X_raw)
    device = _model_device(ranker)

    out: dict[str, list[np.ndarray]] = {k: [] for k in HEAD_NAMES}
    with torch.no_grad():
        ranker.eval()
        for start in range(0, X.shape[0], batch_size):
            xb = torch.from_numpy(X[start : start + batch_size]).float().to(device)
            probs = ranker.predict_proba(xb)
            for k in HEAD_NAMES:
                out[k].append(probs[k].cpu().numpy().astype(np.float64))
    return {k: np.concatenate(v) for k, v in out.items()}


def simulate_cascades(
    seeds: pd.DataFrame,
    user_pool: pd.DataFrame,
    ranker: nn.Module,
    scaler: FeatureScaler,
    scoring_config: ScoringConfig,
    sim_config: SimConfig | None = None,
    *,
    diurnal_weights: np.ndarray | None = None,
    score_multiplier: np.ndarray | None = None,
) -> SimResult:
    sim_config = sim_config or SimConfig()
    rng = np.random.default_rng(sim_config.seed)

    n_seeds = len(seeds)
    if n_seeds == 0:
        raise ValueError("seeds is empty")

    probs = _seed_probs(seeds, ranker, scaler)
    S = aggregate_score(probs, scoring_config)
    if score_multiplier is not None:
        m = np.asarray(score_multiplier, dtype=np.float64).ravel()
        if m.shape[0] != n_seeds:
            raise ValueError(
                f"score_multiplier has length {m.shape[0]}, expected {n_seeds}"
            )
        S = S * m
    S_rel = _normalize_scores(S, sim_config.score_normalization)

    total_exp = np.clip(
        sim_config.baseline_exposures * S_rel,
        sim_config.exposure_min,
        sim_config.exposure_max,
    ).astype(np.float64)

    seed_epoch = pd.to_numeric(seeds["epoch"], errors="coerce").fillna(0.0).to_numpy()
    seed_hours = (seed_epoch / 3600.0) % 24.0

    if diurnal_weights is None:
        diurnal_weights = uniform_diurnal_weights()
    elif diurnal_weights.shape != (24,):
        raise ValueError("diurnal_weights must be length 24")

    schedule = _build_schedule(
        total_exp=total_exp,
        seed_hours=seed_hours,
        n_bins=sim_config.n_time_bins,
        tau=sim_config.decay_tau_hours,
        diurnal_weights=np.asarray(diurnal_weights, dtype=np.float64),
        use_circadian=sim_config.use_circadian,
    )

    n_bins = sim_config.n_time_bins
    counts: dict[str, np.ndarray] = {}

    use_nb = sim_config.dispersion_r is not None
    if use_nb:
        r = float(sim_config.dispersion_r)
        if r <= 0:
            raise ValueError(f"dispersion_r must be positive, got {r}")
        denom = total_exp.copy()
        denom[denom <= 0] = 1.0
        schedule_norm = schedule / denom[:, None]

    for k in HEAD_NAMES:
        if not use_nb:
            lam = schedule * probs[k][:, None]
            counts[k] = rng.poisson(lam).astype(np.int64)
        else:
            mu_total = total_exp * probs[k]
            lambda_total = np.zeros(n_seeds, dtype=np.float64)
            mask = mu_total > 0
            if mask.any():
                lambda_total[mask] = rng.gamma(
                    shape=r, scale=mu_total[mask] / r,
                )
            lambda_per_bin = lambda_total[:, None] * schedule_norm
            counts[k] = rng.poisson(lambda_per_bin).astype(np.int64)

    if sim_config.activity_pi is not None:
        if not 0.0 <= sim_config.activity_pi <= 1.0:
            raise ValueError(
                f"activity_pi must be in [0, 1], got {sim_config.activity_pi}"
            )
        is_active = (rng.random(n_seeds) < sim_config.activity_pi).astype(np.int64)
        for k in HEAD_NAMES:
            counts[k] = counts[k] * is_active[:, None]
    else:
        is_active = np.ones(n_seeds, dtype=np.int64)

    cascade_axis = np.repeat(np.arange(n_seeds, dtype=np.int64), n_bins)
    bin_axis_full = np.tile(np.arange(n_bins, dtype=np.int64), n_seeds)
    per_bin = pd.DataFrame({
        "cascade_id": cascade_axis,
        "t_hour": bin_axis_full,
        **{f"n_{k}": counts[k].reshape(-1) for k in HEAD_NAMES},
    })

    totals = {f"n_{k}": counts[k].sum(axis=1) for k in HEAD_NAMES}
    per_cascade = pd.DataFrame({
        "cascade_id": np.arange(n_seeds, dtype=np.int64),
        **totals,
        "score": S,
        "score_rel": S_rel,
        "total_exposures": total_exp,
        "is_active": is_active,
        **{f"p_{k}": probs[k] for k in HEAD_NAMES},
    })

    logger.info(
        "simulated %d cascades under regime=%s: median total reply=%d retweet=%d like=%d",
        n_seeds, scoring_config.regime,
        int(np.median(counts["reply"].sum(axis=1))),
        int(np.median(counts["retweet"].sum(axis=1))),
        int(np.median(counts["like"].sum(axis=1))),
    )
    return SimResult(per_bin=per_bin, per_cascade=per_cascade, regime=scoring_config.regime)


__all__ = [
    "SimConfig",
    "SimResult",
    "fit_diurnal_weights",
    "simulate_cascades",
    "uniform_diurnal_weights",
]
