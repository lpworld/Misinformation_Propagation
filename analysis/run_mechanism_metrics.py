from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analysis.hypothesis import HIGH, LOW
from ranker.scoring import (
    PUBLISHED_WEIGHTS,
    ScoringConfig,
    aggregate_score,
    make_default_configs,
    make_robustness_configs,
)

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]

SEED = 1337

HEADS = ("reply", "retweet", "like", "quote")
ALL_REGIMES = (
    "additive",
    "multiplicative",
    "additive_reweighted",
    "ratio_form",
    "reflective_threshold",
)
QUANTILES = (0.10, 0.50, 0.90)
SCORE_TOL = 1e-6


def _scoring_configs() -> dict[str, ScoringConfig]:
    configs = dict(make_default_configs())
    configs.update(make_robustness_configs())
    return configs


def _percentile_rank(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    sorted_x = x[order]
    i = 0
    avg_ranks = np.empty(n, dtype=np.float64)
    while i < n:
        j = i
        while j + 1 < n and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        avg_ranks[i : j + 1] = avg
        i = j + 1
    ranks[order] = avg_ranks
    return ranks / n


def _summarize_array(x: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    out: dict[str, float] = {
        "n": int(x.size),
        "mean": float(np.mean(x)) if x.size else float("nan"),
        "std": float(np.std(x, ddof=1)) if x.size > 1 else float("nan"),
    }
    for q in QUANTILES:
        out[f"p{int(q * 100)}"] = float(np.quantile(x, q)) if x.size else float("nan")
    return out


def _per_label_stats(values: np.ndarray, labels: np.ndarray) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for label in (LOW, HIGH):
        mask = labels == label
        out[label] = _summarize_array(values[mask]) if mask.any() else {"n": 0}
    return out


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def recompute_scores(
    probs: dict[str, np.ndarray],
    configs: dict[str, ScoringConfig],
) -> dict[str, np.ndarray]:
    return {regime: aggregate_score(probs, cfg) for regime, cfg in configs.items()}


def sanity_check_scores(
    recomputed: dict[str, np.ndarray],
    cached: pd.DataFrame,
    tol: float = SCORE_TOL,
) -> dict[str, float]:
    checks = {
        "additive": "score_additive",
        "multiplicative": "score_multiplicative",
        "additive_reweighted": "score_additive_reweighted",
    }
    devs: dict[str, float] = {}
    for regime, col in checks.items():
        if col not in cached.columns:
            continue
        dev = float(np.max(np.abs(recomputed[regime] - cached[col].to_numpy(dtype=np.float64))))
        devs[regime] = dev
        if dev > tol:
            raise ValueError(
                f"sanity check failed: recomputed {regime!r} deviates from cached "
                f"{col!r} by {dev:.3e} > tol {tol:.0e}"
            )
    return devs


def compute_mechanism_quantities(
    probs: dict[str, np.ndarray],
    scores: dict[str, np.ndarray],
    threshold: float,
    threshold_scale: float,
) -> dict[str, np.ndarray]:
    w = PUBLISHED_WEIGHTS
    s_reflective = w["reply"] * probs["reply"] + w["quote"] * probs["quote"]
    s_reactive = w["retweet"] * probs["retweet"] + w["like"] * probs["like"]

    gate = _sigmoid((s_reflective - threshold) / max(threshold_scale, 1e-6))

    add = scores["additive"]
    eps = 1e-12
    mult_multiplicative = scores["multiplicative"] / (add + eps)
    mult_threshold = scores["reflective_threshold"] / (add + eps)

    rank_add = _percentile_rank(add)
    rank_abl = _percentile_rank(scores["multiplicative"])
    rank_threshold = _percentile_rank(scores["reflective_threshold"])

    return {
        "s_reflective_weighted": s_reflective,
        "s_reactive_weighted": s_reactive,
        "gate": gate,
        "mult_multiplicative": mult_multiplicative,
        "mult_reflective_threshold": mult_threshold,
        "rank_additive": rank_add,
        "rank_multiplicative": rank_abl,
        "rank_reflective_threshold": rank_threshold,
        "disp_multiplicative": rank_abl - rank_add,
        "disp_reflective_threshold": rank_threshold - rank_add,
    }


def build_summary(
    *,
    mech: dict[str, np.ndarray],
    scores: dict[str, np.ndarray],
    labels: np.ndarray,
    score_devs: dict[str, float],
) -> dict[str, Any]:
    sections: dict[str, Any] = {}

    sections["distributions"] = {
        "s_reflective_weighted": _per_label_stats(mech["s_reflective_weighted"], labels),
        "s_reactive_weighted": _per_label_stats(mech["s_reactive_weighted"], labels),
        "gate": _per_label_stats(mech["gate"], labels),
        "mult_multiplicative": _per_label_stats(mech["mult_multiplicative"], labels),
        "mult_reflective_threshold": _per_label_stats(mech["mult_reflective_threshold"], labels),
        "disp_multiplicative": _per_label_stats(mech["disp_multiplicative"], labels),
        "disp_reflective_threshold": _per_label_stats(mech["disp_reflective_threshold"], labels),
    }

    sections["regime_scores"] = {
        regime: _per_label_stats(arr, labels) for regime, arr in scores.items()
    }

    def _by_class(fn) -> dict[str, float]:
        out: dict[str, float] = {}
        for label in (LOW, HIGH):
            mask = labels == label
            out[label] = float(fn(mask)) if mask.any() else float("nan")
        return out

    gate = mech["gate"]
    comparison: dict[str, dict[str, float]] = {
        "mean_s_reflective": _by_class(lambda m: np.mean(mech["s_reflective_weighted"][m])),
        "mean_s_reactive": _by_class(lambda m: np.mean(mech["s_reactive_weighted"][m])),
        "mean_gate": _by_class(lambda m: np.mean(gate[m])),
        "frac_gate_below_0.5": _by_class(lambda m: np.mean(gate[m] < 0.5)),
        "mean_mult_multiplicative": _by_class(lambda m: np.mean(mech["mult_multiplicative"][m])),
        "mean_mult_reflective_threshold": _by_class(lambda m: np.mean(mech["mult_reflective_threshold"][m])),
        "mean_disp_multiplicative": _by_class(lambda m: np.mean(mech["disp_multiplicative"][m])),
        "mean_disp_reflective_threshold": _by_class(lambda m: np.mean(mech["disp_reflective_threshold"][m])),
        "frac_demoted_multiplicative": _by_class(lambda m: np.mean(mech["disp_multiplicative"][m] < 0)),
        "frac_demoted_reflective_threshold": _by_class(lambda m: np.mean(mech["disp_reflective_threshold"][m] < 0)),
    }
    for key, blob in comparison.items():
        blob["low_minus_high"] = blob[LOW] - blob[HIGH]
    sections["comparison"] = comparison

    lower_gate_low = comparison["mean_gate"][LOW] < comparison["mean_gate"][HIGH]
    higher_supp_low = comparison["frac_gate_below_0.5"][LOW] > comparison["frac_gate_below_0.5"][HIGH]
    more_neg_disp_abl = comparison["mean_disp_multiplicative"][LOW] < comparison["mean_disp_multiplicative"][HIGH]
    more_neg_disp_threshold = comparison["mean_disp_reflective_threshold"][LOW] < comparison["mean_disp_reflective_threshold"][HIGH]
    sections["verdict"] = {
        "low_cred_lower_mean_gate": bool(lower_gate_low),
        "low_cred_higher_suppressed_fraction": bool(higher_supp_low),
        "low_cred_more_negative_disp_multiplicative": bool(more_neg_disp_abl),
        "low_cred_more_negative_disp_reflective_threshold": bool(more_neg_disp_threshold),
        "mechanism_demotes_low_cred_more": bool(
            lower_gate_low and higher_supp_low and more_neg_disp_abl and more_neg_disp_threshold
        ),
    }

    sections["sanity_check"] = {
        "max_abs_dev": score_devs,
        "tol": SCORE_TOL,
        "passed": all(d <= SCORE_TOL for d in score_devs.values()),
    }

    return sections


def per_seed_frame(
    *,
    labels: np.ndarray,
    mech: dict[str, np.ndarray],
    scores: dict[str, np.ndarray],
    followers: np.ndarray,
) -> pd.DataFrame:
    out = pd.DataFrame({"credibility_label": labels})
    out["user_followersCount"] = followers
    out["s_reflective_weighted"] = mech["s_reflective_weighted"]
    out["s_reactive_weighted"] = mech["s_reactive_weighted"]
    out["gate"] = mech["gate"]
    for regime in ALL_REGIMES:
        out[f"score_{regime}"] = scores[regime]
    out["mult_multiplicative"] = mech["mult_multiplicative"]
    out["mult_reflective_threshold"] = mech["mult_reflective_threshold"]
    out["rank_additive"] = mech["rank_additive"]
    out["rank_multiplicative"] = mech["rank_multiplicative"]
    out["rank_reflective_threshold"] = mech["rank_reflective_threshold"]
    out["disp_multiplicative"] = mech["disp_multiplicative"]
    out["disp_reflective_threshold"] = mech["disp_reflective_threshold"]
    return out


def _fmt(v: float, digits: int = 4) -> str:
    if v is None or not np.isfinite(v):
        return "—"
    return f"{v:.{digits}f}"


def write_markdown(summary: dict[str, Any], n_low: int, n_high: int, path: Path) -> None:
    comp = summary["comparison"]
    verdict = summary["verdict"]
    dist = summary["distributions"]

    rows = [
        ("mean S_reflective (weighted)", "mean_s_reflective"),
        ("mean S_reactive (weighted)", "mean_s_reactive"),
        ("mean gate g", "mean_gate"),
        ("frac suppressed by threshold (g < 0.5)", "frac_gate_below_0.5"),
        ("mean multiplicative multiplier", "mean_mult_multiplicative"),
        ("mean reflective_threshold multiplier", "mean_mult_reflective_threshold"),
        ("mean rank-displacement (multiplicative)", "mean_disp_multiplicative"),
        ("mean rank-displacement (reflective_threshold)", "mean_disp_reflective_threshold"),
        ("frac demoted (multiplicative, disp < 0)", "frac_demoted_multiplicative"),
        ("frac demoted (reflective_threshold, disp < 0)", "frac_demoted_reflective_threshold"),
    ]

    lines: list[str] = []
    lines.append("# Mechanism process-metrics: how the score-aggregation gate acts by credibility\n")
    lines.append(
        f"Run: {pd.Timestamp.utcnow().isoformat()}  \n"
        "Internal quantities of the architectural score-aggregation layer, "
        "showing **how** the multiplicative (`multiplicative`) and `reflective_threshold` "
        "forms reweight content relative to the additive baseline. Operates on "
        "the cached Phase-4 per-seed ranker predictions.\n"
    )
    lines.append(
        f"**Sample**: {n_low + n_high:,} seeds — {n_low:,} low-credibility "
        f"+ {n_high:,} high-credibility.  \n"
        f"**Weights** (published): reply={PUBLISHED_WEIGHTS['reply']}, "
        f"quote={PUBLISHED_WEIGHTS['quote']}, retweet={PUBLISHED_WEIGHTS['retweet']}, "
        f"like={PUBLISHED_WEIGHTS['like']}.  \n"
        "**Gate**: `g = sigmoid((S_reflective - threshold) / threshold_scale)`, threshold=1.0, "
        "threshold_scale=0.5. **Rank**: percentile over all seeds; displacement = "
        "rank_regime − rank_additive (negative = demoted).\n"
    )

    sc = summary["sanity_check"]
    lines.append("## Sanity check\n")
    devs = ", ".join(f"`{k}`={v:.2e}" for k, v in sc["max_abs_dev"].items())
    lines.append(
        f"Recomputed vs cached score max-abs-dev: {devs} "
        f"(tol {sc['tol']:.0e}). **Passed: {sc['passed']}**.\n"
    )

    lines.append("## By-class comparison (low vs high)\n")
    lines.append("| quantity | low-credibility | high-credibility | low − high |")
    lines.append("|----------|----------------:|-----------------:|-----------:|")
    for label, key in rows:
        blob = comp[key]
        lines.append(
            f"| {label} | {_fmt(blob[LOW])} | {_fmt(blob[HIGH])} | "
            f"{_fmt(blob['low_minus_high'])} |"
        )
    lines.append("")

    lines.append("## Distribution quantiles (p10 / p50 / p90) by class\n")
    lines.append("| quantity | label | p10 | p50 | p90 |")
    lines.append("|----------|-------|----:|----:|----:|")
    for qty in ("gate", "disp_multiplicative", "disp_reflective_threshold"):
        for label in (LOW, HIGH):
            s = dist[qty][label]
            lines.append(
                f"| {qty} | {label} | {_fmt(s.get('p10', float('nan')))} | "
                f"{_fmt(s.get('p50', float('nan')))} | {_fmt(s.get('p90', float('nan')))} |"
            )
    lines.append("")

    lines.append("## Interpretation\n")
    direction_ok = verdict["mechanism_demotes_low_cred_more"]
    if direction_ok:
        interp = (
            "The mechanism acts asymmetrically in the predicted direction: "
            "low-credibility seeds carry a lower mean reflective-threshold gate "
            f"({_fmt(comp['mean_gate'][LOW])} vs {_fmt(comp['mean_gate'][HIGH])}) and a "
            f"larger threshold-suppressed fraction ({_fmt(comp['frac_gate_below_0.5'][LOW])} vs "
            f"{_fmt(comp['frac_gate_below_0.5'][HIGH])}), because their weighted reflective "
            "(effortful) engagement is lower. "
            "Consequently both the multiplicative `multiplicative` gate and the "
            "`reflective_threshold` gate demote low-credibility content more in "
            f"percentile rank (mean displacement {_fmt(comp['mean_disp_multiplicative'][LOW])} / "
            f"{_fmt(comp['mean_disp_reflective_threshold'][LOW])} for low vs "
            f"{_fmt(comp['mean_disp_multiplicative'][HIGH])} / "
            f"{_fmt(comp['mean_disp_reflective_threshold'][HIGH])} for high). "
            "This is the internal-mechanics counterpart to the Stage-2 cascade-gap "
            "result: the architectural gate, not the parameter values, is what "
            "differentially suppresses reactive-leaning low-credibility content."
        )
    else:
        interp = (
            "The mechanism does NOT cleanly demote low-credibility content more "
            "across all four indicators — see the comparison table above and "
            "diagnose before using these numbers in the mechanism subsection. "
            f"(low/high mean gate {_fmt(comp['mean_gate'][LOW])}/"
            f"{_fmt(comp['mean_gate'][HIGH])}; "
            f"low/high mean multiplicative displacement {_fmt(comp['mean_disp_multiplicative'][LOW])}/"
            f"{_fmt(comp['mean_disp_multiplicative'][HIGH])}.)"
        )
    lines.append(interp + "\n")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def run(diagnostic_path: Path, out_dir: Path, report_path: Path) -> None:
    np.random.seed(SEED)

    logger.info("loading %s", diagnostic_path)
    df = pd.read_parquet(diagnostic_path)
    labels = df["credibility_label"].to_numpy()
    followers = df["user_followersCount"].astype(np.float64).to_numpy()
    n_low = int((labels == LOW).sum())
    n_high = int((labels == HIGH).sum())
    logger.info("seeds: low=%d high=%d total=%d", n_low, n_high, len(df))

    probs = {head: df[f"p_{head}"].to_numpy(dtype=np.float64) for head in HEADS}

    configs = _scoring_configs()
    logger.info("recomputing scores for regimes: %s", ", ".join(configs))
    scores = recompute_scores(probs, configs)

    score_devs = sanity_check_scores(scores, df)
    logger.info(
        "sanity check passed: max-abs-dev %s",
        {k: f"{v:.2e}" for k, v in score_devs.items()},
    )

    threshold_cfg = configs["reflective_threshold"]
    mech = compute_mechanism_quantities(
        probs, scores, threshold=threshold_cfg.threshold, threshold_scale=threshold_cfg.threshold_scale
    )

    summary = build_summary(mech=mech, scores=scores, labels=labels, score_devs=score_devs)
    summary["meta"] = {
        "diagnostic_path": str(diagnostic_path.relative_to(ROOT)),
        "seed": SEED,
        "n_low": n_low,
        "n_high": n_high,
        "published_weights": dict(PUBLISHED_WEIGHTS),
        "scoring_configs": {regime: asdict(cfg) for regime, cfg in configs.items()},
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    per_seed = per_seed_frame(labels=labels, mech=mech, scores=scores, followers=followers)
    per_seed_path = out_dir / "mechanism_per_seed.parquet"
    per_seed.to_parquet(per_seed_path, index=False)
    logger.info("wrote per-seed parquet → %s", per_seed_path)

    summary_path = out_dir / "mechanism_summary.json"
    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x),
        ),
        encoding="utf-8",
    )
    logger.info("wrote summary json     → %s", summary_path)

    write_markdown(summary, n_low=n_low, n_high=n_high, path=report_path)
    logger.info("wrote markdown report  → %s", report_path)

    v = summary["verdict"]
    logger.info(
        "verdict: mechanism_demotes_low_cred_more=%s "
        "(lower_gate=%s, higher_suppressed=%s, more_neg_disp_multiplicative=%s, "
        "more_neg_disp_threshold=%s)",
        v["mechanism_demotes_low_cred_more"],
        v["low_cred_lower_mean_gate"],
        v["low_cred_higher_suppressed_fraction"],
        v["low_cred_more_negative_disp_multiplicative"],
        v["low_cred_more_negative_disp_reflective_threshold"],
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--diagnostic",
        type=Path,
        default=ROOT / "data" / "processed" / "phase4" / "ranker_predictions" / "diagnostic.parquet",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "data" / "processed" / "phase4" / "mechanism",
    )
    p.add_argument(
        "--report",
        type=Path,
        default=ROOT / "reports" / "mechanism_metrics_report.md",
    )
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args()
    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    run(args.diagnostic.resolve(), args.out_dir.resolve(), args.report.resolve())


if __name__ == "__main__":
    main()
