from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

LOW = "low_credibility"
HIGH = "high_credibility"


def cascade_size(per_cascade: pd.DataFrame) -> np.ndarray:
    return (
        per_cascade["n_reply"]
        + per_cascade["n_retweet"]
        + per_cascade["n_quote"]
    ).to_numpy(dtype=np.float64)


def exposure(per_cascade: pd.DataFrame) -> np.ndarray:
    return per_cascade["total_exposures"].to_numpy(dtype=np.float64)


def time_to_peak_per_cascade(per_bin: pd.DataFrame) -> pd.DataFrame:
    if per_bin.empty:
        return pd.DataFrame(columns=["regime", "replicate", "cascade_id", "t_peak"])
    grouped = per_bin.loc[
        per_bin.groupby(
            ["regime", "replicate", "cascade_id"], sort=False
        )["n_reply"].idxmax(),
        ["regime", "replicate", "cascade_id", "t_hour"],
    ].rename(columns={"t_hour": "t_peak"})
    return grouped.reset_index(drop=True)


@dataclass(frozen=True)
class RegimeGap:

    regime: str
    metric: str
    n_low_per_replicate: int
    n_high_per_replicate: int
    n_replicates: int
    per_replicate_low_mean: np.ndarray
    per_replicate_high_mean: np.ndarray
    per_replicate_gap: np.ndarray
    gap_mean: float
    gap_ci_lo: float
    gap_ci_hi: float


@dataclass(frozen=True)
class CrossRegimeContrast:

    metric: str
    regime_a: str
    regime_b: str
    per_replicate_diff: np.ndarray
    diff_mean: float
    diff_ci_lo: float
    diff_ci_hi: float


@dataclass(frozen=True)
class BootstrapGap:

    metric: str
    regime: str
    n_low: int
    n_high: int
    n_bootstrap: int
    gap_point: float
    gap_ci_lo: float
    gap_ci_hi: float


@dataclass(frozen=True)
class BootstrapContrast:

    metric: str
    regime_a: str
    regime_b: str
    n_low: int
    n_high: int
    n_bootstrap: int
    diff_point: float
    diff_ci_lo: float
    diff_ci_hi: float


def _percentile_ci(x: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    lo = float(np.percentile(x, 100 * alpha / 2))
    hi = float(np.percentile(x, 100 * (1 - alpha / 2)))
    return lo, hi


def compute_regime_gap(
    per_cascade: pd.DataFrame,
    *,
    regime: str,
    metric_name: str,
    metric_values: np.ndarray,
) -> RegimeGap:
    df = per_cascade.copy()
    df["_metric"] = metric_values
    df = df[df["regime"] == regime]
    df = df[df["credibility_label"].isin([LOW, HIGH])]

    per_rep = df.groupby(["replicate", "credibility_label"])["_metric"].mean().unstack()
    per_rep = per_rep.reindex(columns=[LOW, HIGH])
    if per_rep.isna().any().any():
        missing = per_rep.isna().sum().to_dict()
        raise ValueError(
            f"regime={regime!r} metric={metric_name!r}: a replicate is missing "
            f"low or high cascades — counts {missing}. Check stratified seed sampling."
        )

    rep_low = per_rep[LOW].to_numpy(dtype=np.float64)
    rep_high = per_rep[HIGH].to_numpy(dtype=np.float64)
    rep_gap = rep_low - rep_high
    ci_lo, ci_hi = _percentile_ci(rep_gap)

    n_low = int(df[df["credibility_label"] == LOW].groupby("replicate").size().median())
    n_high = int(df[df["credibility_label"] == HIGH].groupby("replicate").size().median())

    return RegimeGap(
        regime=regime,
        metric=metric_name,
        n_low_per_replicate=n_low,
        n_high_per_replicate=n_high,
        n_replicates=int(rep_gap.size),
        per_replicate_low_mean=rep_low,
        per_replicate_high_mean=rep_high,
        per_replicate_gap=rep_gap,
        gap_mean=float(np.mean(rep_gap)),
        gap_ci_lo=ci_lo,
        gap_ci_hi=ci_hi,
    )


def cross_regime_contrast(
    gap_a: RegimeGap,
    gap_b: RegimeGap,
) -> CrossRegimeContrast:
    if gap_a.metric != gap_b.metric:
        raise ValueError(f"metric mismatch: {gap_a.metric} vs {gap_b.metric}")
    if gap_a.n_replicates != gap_b.n_replicates:
        raise ValueError(
            f"replicate-count mismatch: {gap_a.n_replicates} vs {gap_b.n_replicates}"
        )
    diff = gap_b.per_replicate_gap - gap_a.per_replicate_gap
    ci_lo, ci_hi = _percentile_ci(diff)
    return CrossRegimeContrast(
        metric=gap_a.metric,
        regime_a=gap_a.regime,
        regime_b=gap_b.regime,
        per_replicate_diff=diff,
        diff_mean=float(np.mean(diff)),
        diff_ci_lo=ci_lo,
        diff_ci_hi=ci_hi,
    )


def _replicate_mean_per_cascade(
    per_cascade: pd.DataFrame,
    metric_values: np.ndarray,
) -> pd.DataFrame:
    work = per_cascade[["regime", "replicate", "cascade_id", "credibility_label"]].copy()
    work["_v"] = metric_values
    out = (
        work.groupby(["regime", "cascade_id", "credibility_label"], sort=False)["_v"]
        .mean()
        .reset_index()
        .rename(columns={"_v": "value"})
    )
    return out


def _wide_per_regime(
    repl_mean: pd.DataFrame, regimes: tuple[str, ...]
) -> pd.DataFrame:
    wide = repl_mean.pivot_table(
        index=["cascade_id", "credibility_label"],
        columns="regime",
        values="value",
    )
    wide = wide.dropna(subset=list(regimes))
    return wide.reset_index()


def cascade_bootstrap_gap(
    repl_mean_wide: pd.DataFrame,
    *,
    regime: str,
    metric_name: str,
    n_bootstrap: int = 1000,
    rng: np.random.Generator | None = None,
) -> BootstrapGap:
    rng = rng or np.random.default_rng(1337)
    low = repl_mean_wide[repl_mean_wide["credibility_label"] == LOW][regime].to_numpy(dtype=np.float64)
    high = repl_mean_wide[repl_mean_wide["credibility_label"] == HIGH][regime].to_numpy(dtype=np.float64)
    if low.size == 0 or high.size == 0:
        raise ValueError(f"empty {regime}/{metric_name} pool: low={low.size} high={high.size}")

    point = float(low.mean() - high.mean())
    boots = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        s_low = rng.choice(low, size=low.size, replace=True)
        s_high = rng.choice(high, size=high.size, replace=True)
        boots[b] = s_low.mean() - s_high.mean()
    ci_lo = float(np.percentile(boots, 2.5))
    ci_hi = float(np.percentile(boots, 97.5))
    return BootstrapGap(
        metric=metric_name, regime=regime,
        n_low=int(low.size), n_high=int(high.size),
        n_bootstrap=n_bootstrap,
        gap_point=point, gap_ci_lo=ci_lo, gap_ci_hi=ci_hi,
    )


def cascade_bootstrap_contrast(
    repl_mean_wide: pd.DataFrame,
    *,
    regime_a: str,
    regime_b: str,
    metric_name: str,
    n_bootstrap: int = 1000,
    rng: np.random.Generator | None = None,
) -> BootstrapContrast:
    rng = rng or np.random.default_rng(1337)
    low_mask = repl_mean_wide["credibility_label"] == LOW
    high_mask = repl_mean_wide["credibility_label"] == HIGH
    a_low = repl_mean_wide.loc[low_mask, regime_a].to_numpy(dtype=np.float64)
    a_high = repl_mean_wide.loc[high_mask, regime_a].to_numpy(dtype=np.float64)
    b_low = repl_mean_wide.loc[low_mask, regime_b].to_numpy(dtype=np.float64)
    b_high = repl_mean_wide.loc[high_mask, regime_b].to_numpy(dtype=np.float64)
    if a_low.size != b_low.size or a_high.size != b_high.size:
        raise ValueError("paired bootstrap requires same cascade_ids per regime")

    gap_a_point = float(a_low.mean() - a_high.mean())
    gap_b_point = float(b_low.mean() - b_high.mean())
    point = gap_b_point - gap_a_point

    n_low = a_low.size
    n_high = a_high.size
    boots = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        idx_low = rng.integers(0, n_low, size=n_low)
        idx_high = rng.integers(0, n_high, size=n_high)
        gap_a = a_low[idx_low].mean() - a_high[idx_high].mean()
        gap_b = b_low[idx_low].mean() - b_high[idx_high].mean()
        boots[b] = gap_b - gap_a
    ci_lo = float(np.percentile(boots, 2.5))
    ci_hi = float(np.percentile(boots, 97.5))
    return BootstrapContrast(
        metric=metric_name, regime_a=regime_a, regime_b=regime_b,
        n_low=int(n_low), n_high=int(n_high),
        n_bootstrap=n_bootstrap,
        diff_point=point, diff_ci_lo=ci_lo, diff_ci_hi=ci_hi,
    )


def run_stage2(
    per_cascade: pd.DataFrame,
    per_bin: pd.DataFrame,
    *,
    regimes: tuple[str, ...],
    baseline_regime: str = "additive",
    n_bootstrap: int = 1000,
    bootstrap_seed: int = 1337,
) -> dict:
    if baseline_regime not in regimes:
        raise ValueError(
            f"baseline_regime {baseline_regime!r} not in regimes {regimes!r}"
        )

    size = cascade_size(per_cascade)
    reach = exposure(per_cascade)

    t2p_df = time_to_peak_per_cascade(per_bin)
    pc = per_cascade.merge(
        t2p_df, on=["regime", "replicate", "cascade_id"], how="left"
    )
    t2p = pc["t_peak"].fillna(0.0).to_numpy(dtype=np.float64)

    metric_arrays = {
        "cascade_size": size,
        "exposure": reach,
        "time_to_peak": t2p,
    }

    gaps: dict[str, dict[str, RegimeGap]] = {}
    for metric_name, vals in metric_arrays.items():
        gaps[metric_name] = {}
        for regime in regimes:
            gaps[metric_name][regime] = compute_regime_gap(
                per_cascade, regime=regime,
                metric_name=metric_name, metric_values=vals,
            )

    contrasts: dict[str, dict[str, CrossRegimeContrast]] = {}
    for metric_name in metric_arrays:
        contrasts[metric_name] = {}
        for regime in regimes:
            if regime == baseline_regime:
                continue
            contrasts[metric_name][regime] = cross_regime_contrast(
                gaps[metric_name][baseline_regime],
                gaps[metric_name][regime],
            )

    rng_b = np.random.default_rng(bootstrap_seed)
    bs_gaps: dict[str, dict[str, BootstrapGap]] = {}
    bs_contrasts: dict[str, dict[str, BootstrapContrast]] = {}
    for metric_name, vals in metric_arrays.items():
        repl_mean_long = _replicate_mean_per_cascade(pc, vals)
        wide = _wide_per_regime(repl_mean_long, regimes=regimes)
        bs_gaps[metric_name] = {}
        for regime in regimes:
            bs_gaps[metric_name][regime] = cascade_bootstrap_gap(
                wide, regime=regime, metric_name=metric_name,
                n_bootstrap=n_bootstrap, rng=rng_b,
            )
        bs_contrasts[metric_name] = {}
        for regime in regimes:
            if regime == baseline_regime:
                continue
            bs_contrasts[metric_name][regime] = cascade_bootstrap_contrast(
                wide, regime_a=baseline_regime, regime_b=regime,
                metric_name=metric_name, n_bootstrap=n_bootstrap, rng=rng_b,
            )

    return {
        "gaps": gaps,
        "contrasts": contrasts,
        "bootstrap_gaps": bs_gaps,
        "bootstrap_contrasts": bs_contrasts,
    }


__all__ = [
    "HIGH",
    "LOW",
    "BootstrapContrast",
    "BootstrapGap",
    "CrossRegimeContrast",
    "RegimeGap",
    "exposure",
    "cascade_bootstrap_contrast",
    "cascade_bootstrap_gap",
    "cascade_size",
    "compute_regime_gap",
    "cross_regime_contrast",
    "run_stage2",
    "time_to_peak_per_cascade",
]
