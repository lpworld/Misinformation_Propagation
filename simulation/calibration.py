from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ranker.scoring import ScoringConfig, aggregate_score

from analysis.validation import observed_root_reply_counts

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CalibrationResult:

    target_mode: str
    target_mean: float
    expected_factor: float
    baseline_exposures: float
    n_observed: int
    n_seeds: int
    activity_pi: float | None = None
    target_p_zero: float | None = None
    target_conditional_mean: float | None = None
    dispersion_r: float | None = None
    target_conditional_var: float | None = None


def _compute_S_rel(
    seed_probs: dict[str, np.ndarray],
    scoring_config: ScoringConfig,
    score_normalization: str,
) -> tuple[np.ndarray, float]:
    S = aggregate_score(seed_probs, scoring_config)
    if score_normalization == "median":
        ref = float(np.median(S))
    elif score_normalization == "mean":
        ref = float(np.mean(S))
    else:
        raise ValueError(f"unknown score_normalization: {score_normalization!r}")
    if not np.isfinite(ref) or ref <= 0:
        S_rel = np.ones_like(S, dtype=np.float64)
    else:
        S_rel = (S / ref).astype(np.float64)
    p_reply = np.asarray(seed_probs["reply"], dtype=np.float64)
    factor = float(np.mean(S_rel * p_reply))
    return S_rel, factor


def calibrate_baseline_exposures(
    *,
    observed_df: pd.DataFrame,
    seed_probs: dict[str, np.ndarray],
    scoring_config: ScoringConfig,
    target: str = "mean",
    score_normalization: str = "median",
    floor_factor: float = 1e-6,
) -> CalibrationResult:
    obs = observed_root_reply_counts(observed_df)
    if obs.size == 0:
        raise ValueError("no observed roots; cannot calibrate")

    p_reply = np.asarray(seed_probs["reply"], dtype=np.float64)
    S_rel, factor_raw = _compute_S_rel(seed_probs, scoring_config, score_normalization)
    factor = max(factor_raw, floor_factor)
    target_mean = float(np.mean(obs))

    if target == "mean":
        baseline = target_mean / factor
        logger.info(
            "calibrated baseline_exposures=%.2f (target=mean, "
            "target_mean=%.3f, E[S_rel*p_reply]=%.4f, n_obs=%d, n_seeds=%d)",
            baseline, target_mean, factor, int(obs.size), int(p_reply.size),
        )
        return CalibrationResult(
            target_mode="mean",
            target_mean=target_mean,
            expected_factor=factor,
            baseline_exposures=baseline,
            n_observed=int(obs.size),
            n_seeds=int(p_reply.size),
        )

    if target in ("zero_inflated", "zero_inflated_nb"):
        p_zero = float(np.mean(obs == 0))
        activity_pi = float(np.clip(1.0 - p_zero, floor_factor, 1.0))
        nonzero = obs[obs > 0]
        if nonzero.size == 0:
            raise ValueError(
                f"no non-zero observed roots; {target} calibration would "
                "set activity_pi=0 and produce all-zero simulations"
            )
        cond_mean = float(np.mean(nonzero))
        baseline = cond_mean / factor

        if target == "zero_inflated":
            logger.info(
                "calibrated baseline_exposures=%.2f activity_pi=%.4f "
                "(target=zero_inflated, P_obs(reply=0)=%.4f, "
                "E_obs[reply|reply>0]=%.3f, E[S_rel*p_reply]=%.4f, "
                "n_obs=%d, n_seeds=%d)",
                baseline, activity_pi, p_zero, cond_mean, factor,
                int(obs.size), int(p_reply.size),
            )
            return CalibrationResult(
                target_mode="zero_inflated",
                target_mean=target_mean,
                expected_factor=factor,
                baseline_exposures=baseline,
                n_observed=int(obs.size),
                n_seeds=int(p_reply.size),
                activity_pi=activity_pi,
                target_p_zero=p_zero,
                target_conditional_mean=cond_mean,
            )

        r_floor = 0.05
        r_ceiling = 100.0
        trim_frac = 0.05
        if nonzero.size >= 20:
            cutoff = float(np.quantile(nonzero, 1.0 - trim_frac))
            trimmed = nonzero[nonzero <= cutoff]
            cond_var_trim = float(np.var(trimmed, ddof=1)) if trimmed.size >= 2 else float("nan")
            cond_mean_trim = float(np.mean(trimmed)) if trimmed.size else cond_mean
        else:
            cond_var_trim = float(np.var(nonzero, ddof=1)) if nonzero.size >= 2 else float("nan")
            cond_mean_trim = cond_mean
        cond_var = float(np.var(nonzero, ddof=1)) if nonzero.size >= 2 else float("nan")

        if not np.isfinite(cond_var_trim) or cond_var_trim <= cond_mean_trim:
            dispersion_r = r_ceiling
            logger.info(
                "trimmed conditional variance (%.3f) ≤ trimmed mean (%.3f); "
                "NB reduces to Poisson — using r=%.2f",
                cond_var_trim, cond_mean_trim, dispersion_r,
            )
        else:
            dispersion_r = (cond_mean_trim ** 2) / (cond_var_trim - cond_mean_trim)
            dispersion_r = float(np.clip(dispersion_r, r_floor, r_ceiling))

        logger.info(
            "calibrated baseline_exposures=%.2f activity_pi=%.4f "
            "dispersion_r=%.4f (target=zero_inflated_nb, "
            "P_obs(reply=0)=%.4f, E_obs[reply|reply>0]=%.3f, "
            "Var_obs[reply|reply>0]=%.3f, E[S_rel*p_reply]=%.4f, "
            "n_obs=%d, n_seeds=%d)",
            baseline, activity_pi, dispersion_r, p_zero, cond_mean, cond_var,
            factor, int(obs.size), int(p_reply.size),
        )
        return CalibrationResult(
            target_mode="zero_inflated_nb",
            target_mean=target_mean,
            expected_factor=factor,
            baseline_exposures=baseline,
            n_observed=int(obs.size),
            n_seeds=int(p_reply.size),
            activity_pi=activity_pi,
            target_p_zero=p_zero,
            target_conditional_mean=cond_mean,
            dispersion_r=dispersion_r,
            target_conditional_var=cond_var,
        )

    raise ValueError(f"unknown target mode: {target!r}")


__all__ = ["CalibrationResult", "calibrate_baseline_exposures"]
