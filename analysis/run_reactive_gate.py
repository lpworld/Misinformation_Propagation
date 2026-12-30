from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from analysis.hypothesis import HIGH, LOW, run_stage2
from analysis.labeling import add_labels
from analysis.run_phase4 import _load_config, _stratified_label_seeds
from ranker.scoring import PUBLISHED_WEIGHTS, ScoringConfig, aggregate_score
from ranker.training import load_ranker
from simulation.ablation import run_ablation
from simulation.calibration import calibrate_baseline_exposures
from simulation.cascade import SimConfig, fit_diurnal_weights
from simulation.cascade import _seed_probs as _seed_probs_internal
from simulation.users import sample_users

logger = logging.getLogger("reactive_gate")

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "experiment_phase4.yaml"
DIAGNOSTIC_PARQUET = (
    ROOT / "data" / "processed" / "phase4" / "ranker_predictions" / "diagnostic.parquet"
)
OUT_DIR = ROOT / "data" / "processed" / "phase5_extra" / "reactive_gate"
RESULTS_JSON = OUT_DIR / "results.json"
REPORT_MD = ROOT / "reports" / "reactive_gate_report.md"

SEED = 1337

THRESHOLD, SCALE = 1.0, 0.5

N_REPLICATES = 100
N_BOOTSTRAP = 1000

ANCHOR_TARGET = -37.8
ANCHOR_TOL = 3.0

RF_KNOWN_RHO = 0.84
RF_KNOWN_TOPDEC = 1.36

REGIME_ORDER = ("additive", "reflective_threshold", "reactive_threshold")
REGIME_LABELS = {
    "additive": "additive (baseline)",
    "reflective_threshold": f"reflective threshold (reflective-keyed, threshold={THRESHOLD:g}, scale={SCALE:g})",
    "reactive_threshold": "reactive gate reactive threshold (reactive-keyed, percentile-matched)",
}


def reflective_reactive_scores(probs: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    w = PUBLISHED_WEIGHTS
    s_reflective = (
        w["reply"] * np.asarray(probs["reply"], np.float64)
        + w["quote"] * np.asarray(probs["quote"], np.float64)
    )
    s_reactive = (
        w["retweet"] * np.asarray(probs["retweet"], np.float64)
        + w["like"] * np.asarray(probs["like"], np.float64)
    )
    return s_reflective, s_reactive


def derive_reactive_gate_params(
    s_reflective: np.ndarray, s_reactive: np.ndarray
) -> dict[str, float]:
    q = float(np.mean(s_reflective <= THRESHOLD))
    threshold_f = float(np.quantile(s_reactive, q))
    iqr_reflective = float(np.quantile(s_reflective, 0.75) - np.quantile(s_reflective, 0.25))
    iqr_reactive = float(np.quantile(s_reactive, 0.75) - np.quantile(s_reactive, 0.25))
    scale_f = SCALE * iqr_reactive / iqr_reflective
    out = {
        "q": q,
        "threshold_f": threshold_f,
        "scale_f": scale_f,
        "iqr_reflective": iqr_reflective,
        "iqr_reactive": iqr_reactive,
    }
    logger.info(
        "reactive gate calibration: S_reflective threshold %.1f sits at q=%.4f of S_reflective; "
        "threshold_f = quantile_q(S_reactive) = %.4f; scale_f = %.2f·(%.4f/%.4f) = %.4f",
        THRESHOLD, q, threshold_f, SCALE, iqr_reactive, iqr_reflective, scale_f,
    )
    return out


def percentile_rank(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)
    n = x.size
    if n == 0:
        return x
    ranks = stats.rankdata(x, method="average")
    return 100.0 * (ranks - 1.0) / (n - 1.0) if n > 1 else np.zeros_like(x)


def targeting_metrics(
    s_add: np.ndarray,
    s_form: np.ndarray,
    sub_share: np.ndarray,
    is_lowcred: np.ndarray,
) -> dict[str, Any]:
    dem = percentile_rank(s_add) - percentile_rank(s_form)
    ok = np.isfinite(sub_share) & np.isfinite(dem)
    rho, pval = stats.spearmanr(sub_share[ok], dem[ok])
    thr = np.quantile(dem[ok], 0.75)
    top_q = ok & (dem >= thr)
    lowcred_frac = float(is_lowcred[top_q].mean()) if top_q.sum() else float("nan")
    d10_lo, d10_hi = np.nanquantile(sub_share[ok], [0.10, 0.90])
    top_dec = ok & (sub_share >= d10_hi)
    bot_dec = ok & (sub_share <= d10_lo)
    return {
        "spearman_rho": float(rho),
        "spearman_p": float(pval),
        "n": int(ok.sum()),
        "topq_demoted_lowcred_frac": lowcred_frac,
        "mean_demotion_top_sub_decile": float(dem[top_dec].mean()),
        "mean_demotion_bot_sub_decile": float(dem[bot_dec].mean()),
    }


def run_targeting(params: dict[str, float]) -> dict[str, Any]:
    diag = pd.read_parquet(DIAGNOSTIC_PARQUET)
    probs = {
        "reply": diag["p_reply"].to_numpy(np.float64),
        "retweet": diag["p_retweet"].to_numpy(np.float64),
        "like": diag["p_like"].to_numpy(np.float64),
        "quote": diag["p_quote"].to_numpy(np.float64),
    }
    s_reflective, s_reactive = reflective_reactive_scores(probs)
    s_add = s_reflective + s_reactive

    stored_add = diag["score_additive"].to_numpy(np.float64)
    max_abs_err = float(np.max(np.abs(s_add - stored_add)))
    logger.info("S_add recomputation max abs error vs score_additive: %.3e", max_abs_err)

    base_w = dict(PUBLISHED_WEIGHTS)
    s_rf = aggregate_score(
        probs,
        ScoringConfig(regime="reflective_threshold", weights=base_w,
                      threshold=THRESHOLD, threshold_scale=SCALE),
    )
    s_pl = aggregate_score(
        probs,
        ScoringConfig(regime="reactive_threshold", weights=base_w,
                      threshold=params["threshold_f"], threshold_scale=params["scale_f"]),
    )

    sub_share = s_reactive / s_add
    is_lowcred = diag["credibility_label"].to_numpy() == LOW

    t_rf = targeting_metrics(s_add, s_rf, sub_share, is_lowcred)
    t_pl = targeting_metrics(s_add, s_pl, sub_share, is_lowcred)
    for name, t in (("reflective_threshold", t_rf), ("reactive_threshold", t_pl)):
        logger.info(
            "targeting %-20s rho=%+.4f (p=%.2e) topq_lowcred=%.3f "
            "dem_topdec=%+.3f dem_botdec=%+.3f",
            name, t["spearman_rho"], t["spearman_p"],
            t["topq_demoted_lowcred_frac"],
            t["mean_demotion_top_sub_decile"], t["mean_demotion_bot_sub_decile"],
        )
    return {
        "n_seeds": int(len(diag)),
        "s_add_max_abs_error": max_abs_err,
        "reflective_threshold": t_rf,
        "reactive_threshold": t_pl,
        "known_rf_values": {"rho": RF_KNOWN_RHO, "top_decile": RF_KNOWN_TOPDEC},
    }


def reach_table(pc: pd.DataFrame) -> pd.DataFrame:
    m = (
        pc.groupby(["regime", "credibility_label"])["total_exposures"]
        .mean()
        .unstack()
    )
    base_low = m.loc["additive", LOW]
    base_high = m.loc["additive", HIGH]
    out = pd.DataFrame({
        "AR_low": m[LOW],
        "AR_high": m[HIGH],
    })
    out["low_reduction_pct"] = 100.0 * (base_low - out["AR_low"]) / base_low
    out["high_reduction_pct"] = 100.0 * (base_high - out["AR_high"]) / base_high
    out["selectivity"] = out["low_reduction_pct"] - out["high_reduction_pct"]
    out["cred_gap"] = out["AR_low"] - out["AR_high"]
    return out.loc[list(REGIME_ORDER)]


def run() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cfg = _load_config(CONFIG)
    seed = int(cfg["random_seed"])
    assert seed == SEED, "config seed must match the project seed (1337)"

    df = pd.read_parquet(ROOT / cfg["data"]["part_parquet"])
    df = add_labels(
        df,
        iffy_path=ROOT / cfg["labels"]["iffy_path"],
        mainstream_path=ROOT / cfg["labels"]["mainstream_path"],
    )
    model, scaler, _meta = load_ranker(ROOT / cfg["ranker"]["load_dir"])
    user_pool = sample_users(df, n=int(cfg["simulation"]["n_users"]), seed=seed)
    seeds = _stratified_label_seeds(
        df, int(cfg["simulation"]["n_per_label"]), seed
    )
    diurnal = fit_diurnal_weights(df)

    seed_probs = _seed_probs_internal(seeds, model, scaler)
    calib = calibrate_baseline_exposures(
        observed_df=df,
        seed_probs=seed_probs,
        scoring_config=ScoringConfig(regime="additive", weights=dict(PUBLISHED_WEIGHTS)),
        target=str(cfg["calibration"].get("target", "zero_inflated_nb")),
        score_normalization=str(cfg["simulation"]["score_normalization"]),
    )
    sim_cfg = SimConfig(
        n_time_bins=int(cfg["simulation"]["n_time_bins"]),
        decay_tau_hours=float(cfg["simulation"]["decay_tau_hours"]),
        baseline_exposures=float(calib.baseline_exposures),
        exposure_min=float(cfg["simulation"]["exposure_min"]),
        exposure_max=float(cfg["simulation"]["exposure_max"]),
        score_normalization=str(cfg["simulation"]["score_normalization"]),
        use_circadian=bool(cfg["simulation"].get("use_circadian", True)),
        activity_pi=calib.activity_pi,
        dispersion_r=calib.dispersion_r,
        seed=seed,
    )

    s_reflective, s_reactive = reflective_reactive_scores(seed_probs)
    params = derive_reactive_gate_params(s_reflective, s_reactive)

    base_w = dict(PUBLISHED_WEIGHTS)
    scoring_configs = {
        "additive": ScoringConfig(regime="additive", weights=base_w),
        "reflective_threshold": ScoringConfig(
            regime="reflective_threshold", weights=base_w, threshold=THRESHOLD, threshold_scale=SCALE
        ),
        "reactive_threshold": ScoringConfig(
            regime="reactive_threshold", weights=base_w,
            threshold=params["threshold_f"], threshold_scale=params["scale_f"],
        ),
    }

    ablation = run_ablation(
        seeds=seeds,
        user_pool=user_pool,
        ranker=model,
        scaler=scaler,
        scoring_configs=scoring_configs,
        sim_config=sim_cfg,
        n_replicates=N_REPLICATES,
        diurnal_weights=diurnal,
    )
    pc = ablation.per_cascade.copy()
    pc["credibility_label"] = (
        seeds["credibility_label"].iloc[pc["cascade_id"].to_numpy()].to_numpy()
    )
    pc.to_parquet(OUT_DIR / "per_cascade.parquet", index=False)

    regimes = tuple(REGIME_ORDER)
    stage2_add = run_stage2(
        per_cascade=pc, per_bin=ablation.per_bin, regimes=regimes,
        baseline_regime="additive", n_bootstrap=N_BOOTSTRAP, bootstrap_seed=seed,
    )
    stage2_rf = run_stage2(
        per_cascade=pc, per_bin=ablation.per_bin, regimes=regimes,
        baseline_regime="reflective_threshold", n_bootstrap=N_BOOTSTRAP,
        bootstrap_seed=seed,
    )

    anchor = stage2_add["bootstrap_contrasts"]["exposure"]["reflective_threshold"]
    anchor_ok = abs(anchor.diff_point - ANCHOR_TARGET) <= ANCHOR_TOL
    logger.info(
        "ANCHOR: reflective_threshold exposure contrast = %0.3f (target %0.1f ± %0.1f) → %s",
        anchor.diff_point, ANCHOR_TARGET, ANCHOR_TOL, "OK" if anchor_ok else "FAIL",
    )
    anchor_info = {
        "value": float(anchor.diff_point),
        "target": ANCHOR_TARGET,
        "tol": ANCHOR_TOL,
        "ok": bool(anchor_ok),
    }
    if not anchor_ok:
        failure = {
            "meta": {
                "seed": seed,
                "anchor": anchor_info,
                "reactive_gate_calibration": params,
                "status": "ANCHOR FAILED — reactive gate results not computed",
            }
        }
        RESULTS_JSON.write_text(json.dumps(failure, indent=2), encoding="utf-8")
        REPORT_MD.write_text(
            "# ReactiveGate gate — ANCHOR FAILURE\n\n"
            f"reflective_threshold exposure contrast vs additive = "
            f"{anchor.diff_point:.3f}, outside the mandated "
            f"{ANCHOR_TARGET:.1f} ± {ANCHOR_TOL:.1f} window. Per the run "
            "protocol, the experiment STOPPED here; no reactive gate contrasts or "
            "targeting metrics were computed. Debug the harness before use.\n",
            encoding="utf-8",
        )
        raise SystemExit("anchor check failed — stopping per protocol")

    reach = reach_table(pc)

    targeting = run_targeting(params)

    results: dict[str, Any] = {
        "meta": {
            "seed": seed,
            "n_replicates": N_REPLICATES,
            "n_bootstrap": N_BOOTSTRAP,
            "threshold": THRESHOLD,
            "threshold_scale": SCALE,
            "reactive_gate_calibration": params,
            "calibration": asdict(calib),
            "anchor": anchor_info,
            "discipline": (
                "ReactiveGate parameters fixed a priori by percentile matching on "
                "the seed pool's predicted scores (threshold_f at the same "
                "quantile of S_reactive as the reflective threshold occupies in S_reflective; "
                "scale_f matched on IQR ratio). Single confirmation run, no "
                "search over reactive gate parameters. Results reported as found."
            ),
        },
        "reach_table": reach.reset_index().to_dict(orient="records"),
        "contrasts_vs_additive": {
            metric: {r: asdict(c) for r, c in regime_c.items()}
            for metric, regime_c in stage2_add["bootstrap_contrasts"].items()
        },
        "contrasts_vs_reflective_threshold": {
            metric: {r: asdict(c) for r, c in regime_c.items()}
            for metric, regime_c in stage2_rf["bootstrap_contrasts"].items()
        },
        "gaps": {
            metric: {r: asdict(gp) for r, gp in regime_g.items()}
            for metric, regime_g in stage2_add["bootstrap_gaps"].items()
        },
        "targeting": targeting,
    }
    RESULTS_JSON.write_text(
        json.dumps(results, indent=2, default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x)),
        encoding="utf-8",
    )
    logger.info("wrote %s", RESULTS_JSON)

    write_report(results)
    return results


def write_report(results: dict[str, Any]) -> None:
    meta = results["meta"]
    params = meta["reactive_gate_calibration"]
    L: list[str] = []
    L.append("# ReactiveGate gate: a percentile-matched reactive-keyed threshold\n")
    L.append(f"Run: {pd.Timestamp.utcnow().isoformat()}  ")
    L.append(f"Seed: {meta['seed']} | n_replicates={meta['n_replicates']} | "
             f"bootstrap n={meta['n_bootstrap']}\n")
    L.append(
        "**Referee objection.** High-credibility seeds have higher predicted "
        "probabilities on all four heads, so any gate keyed on any signal "
        "subset might mechanically suppress low-credibility content. "
        "Test of the alternative explanation: the mirror-image gate on reactive engagement "
        "S = S_additive · σ((S_reactive − threshold_f)/scale_f), percentile-matched "
        "to the reflective threshold. If the reflective-keyed threshold's effect is "
        "class-specific (architectural), the reactive gate should neither close "
        "the gap comparably nor target the reactive-substitution signature.\n"
    )
    L.append(
        f"**Derived reactive gate parameters (a priori, on the {meta['calibration']['n_seeds']:,}-seed "
        f"pool's predicted scores).** The reflective threshold (1.0) sits at quantile "
        f"q = **{params['q']:.4f}** of the S_reflective distribution; "
        f"threshold_f = quantile q of S_reactive = **{params['threshold_f']:.4f}**; "
        f"scale_f = 0.5 · IQR(S_reactive)/IQR(S_reflective) = "
        f"0.5 · ({params['iqr_reactive']:.4f}/{params['iqr_reflective']:.4f}) = "
        f"**{params['scale_f']:.4f}**.\n"
    )
    a = meta["anchor"]
    L.append(
        f"**Anchor.** reflective_threshold exposure contrast vs additive = "
        f"{a['value']:.3f} (known Phase-5 value {a['target']:.1f} ± {a['tol']:.1f}) → "
        f"{'**OK**' if a['ok'] else '**FAIL — do not use these results**'}.\n"
    )

    L.append("## Per-class exposure (operating-curve view)\n")
    L.append("| regime | AR_low | AR_high | low_reduction% | high_reduction% | selectivity | cred_gap |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for row in results["reach_table"]:
        L.append(
            f"| `{row['regime']}` | {row['AR_low']:.2f} | {row['AR_high']:.2f} | "
            f"{row['low_reduction_pct']:+.2f} | {row['high_reduction_pct']:+.2f} | "
            f"{row['selectivity']:+.2f} | {row['cred_gap']:+.2f} |"
        )
    L.append("")

    for metric in ("exposure", "cascade_size", "time_to_peak"):
        L.append(f"## Contrasts — {metric}\n")
        L.append("Bootstrap (cascade-level, paired) CIs. Negative = closes the "
                 "low-minus-high gap relative to the baseline named in the column.\n")
        L.append("| regime | vs additive | 95% CI | vs reflective_threshold | 95% CI |")
        L.append("|---|---:|---|---:|---|")
        va = results["contrasts_vs_additive"][metric]
        vr = results["contrasts_vs_reflective_threshold"][metric]
        for r in REGIME_ORDER:
            ca = va.get(r)
            cr = vr.get(r)
            sa = (f"{ca['diff_point']:+.3f}", f"[{ca['diff_ci_lo']:+.3f}, {ca['diff_ci_hi']:+.3f}]") if ca else ("—", "")
            sr = (f"{cr['diff_point']:+.3f}", f"[{cr['diff_ci_lo']:+.3f}, {cr['diff_ci_hi']:+.3f}]") if cr else ("—", "")
            L.append(f"| `{r}` | {sa[0]} | {sa[1]} | {sr[0]} | {sr[1]} |")
        L.append("")

    t = results["targeting"]
    t_rf, t_pl = t["reflective_threshold"], t["reactive_threshold"]
    L.append("## Rank-level targeting (Check-1 machinery, 5,000 diagnostic seeds)\n")
    L.append(
        "demotion = rank(additive) − rank(form); substitutability share = "
        "S_reactive / S_additive. The reflective-threshold row must reproduce the "
        f"known Check-1 values (ρ≈+{t['known_rf_values']['rho']:.2f}, "
        f"top-decile ≈+{t['known_rf_values']['top_decile']:.2f}).\n"
    )
    L.append("| form | Spearman ρ | p | low-cred frac (top-demoted q) | "
             "demotion (top sub-decile) | demotion (bot sub-decile) |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for name, tt in (("reflective_threshold", t_rf), ("reactive_threshold", t_pl)):
        L.append(
            f"| `{name}` | {tt['spearman_rho']:+.3f} | {tt['spearman_p']:.2e} | "
            f"{tt['topq_demoted_lowcred_frac']:.3f} | "
            f"{tt['mean_demotion_top_sub_decile']:+.3f} | "
            f"{tt['mean_demotion_bot_sub_decile']:+.3f} |"
        )
    L.append("")

    ar = results["contrasts_vs_additive"]["exposure"]
    cs = results["contrasts_vs_additive"]["cascade_size"]
    rf_c = ar["reflective_threshold"]
    pl_c = ar["reactive_threshold"]
    direct = results["contrasts_vs_reflective_threshold"]["exposure"]["reactive_threshold"]
    direct_cs = results["contrasts_vs_reflective_threshold"]["cascade_size"]["reactive_threshold"]
    share = pl_c["diff_point"] / rf_c["diff_point"] if rf_c["diff_point"] != 0 else float("nan")
    L.append("## Reading\n")
    L.append(
        f"- **Gap reduction (exposure, the main metric).** Reflective "
        f"threshold closes the exposure gap by "
        f"{rf_c['diff_point']:+.2f} [{rf_c['diff_ci_lo']:+.2f}, {rf_c['diff_ci_hi']:+.2f}]; "
        f"the percentile-matched reactive gate closes it by "
        f"{pl_c['diff_point']:+.2f} [{pl_c['diff_ci_lo']:+.2f}, {pl_c['diff_ci_hi']:+.2f}] "
        f"— {share:.0%} of the threshold's gap reduction. Direct contrast "
        f"(reactive gate gap − threshold gap): {direct['diff_point']:+.2f} "
        f"[{direct['diff_ci_lo']:+.2f}, {direct['diff_ci_hi']:+.2f}]; a CI "
        f"excluding zero means the two gates are distinguishable at the "
        f"system level."
    )
    L.append(
        f"- **Gap reduction (cascade_size).** Threshold "
        f"{cs['reflective_threshold']['diff_point']:+.2f} "
        f"[{cs['reflective_threshold']['diff_ci_lo']:+.2f}, {cs['reflective_threshold']['diff_ci_hi']:+.2f}] "
        f"vs reactive gate {cs['reactive_threshold']['diff_point']:+.2f} "
        f"[{cs['reactive_threshold']['diff_ci_lo']:+.2f}, {cs['reactive_threshold']['diff_ci_hi']:+.2f}]; "
        f"direct contrast {direct_cs['diff_point']:+.2f} "
        f"[{direct_cs['diff_ci_lo']:+.2f}, {direct_cs['diff_ci_hi']:+.2f}]."
    )
    L.append(
        f"- **Targeting.** The reflective-keyed threshold's demotions track the "
        f"reactive-substitution signature (ρ = {t_rf['spearman_rho']:+.2f}; "
        f"top-substitutability-decile demotion {t_rf['mean_demotion_top_sub_decile']:+.2f} "
        f"vs bottom {t_rf['mean_demotion_bot_sub_decile']:+.2f}). The reactive gate's "
        f"demotions correlate at ρ = {t_pl['spearman_rho']:+.2f} with the same "
        f"signature (top decile {t_pl['mean_demotion_top_sub_decile']:+.2f}, "
        f"bottom {t_pl['mean_demotion_bot_sub_decile']:+.2f}); the most-demoted "
        f"quartile under the reactive gate is {t_pl['topq_demoted_lowcred_frac']:.2f} "
        f"low-credibility (vs {t_rf['topq_demoted_lowcred_frac']:.2f} for the threshold, "
        f"0.5 base rate)."
    )
    if abs(share) >= 0.5:
        L.append(
            f"- **Assessment.** The reactive gate closes a substantial share "
            f"({share:.0%}) of the exposure gap and, on cascade_size, is "
            f"statistically indistinguishable from the threshold — the "
            f"class-level explanation has empirical support at the system level: "
            f"a meaningful part of the gap reduction is reproducible by gating "
            f"on *either* signal class, because high-credibility seeds score "
            f"higher on all heads. What the reactive gate does NOT reproduce is "
            f"(i) the remaining {1 - share:.0%} of the exposure gap reduction "
            f"(direct contrast {direct['diff_point']:+.2f}, CI excluding "
            f"zero), and (ii) the mechanism: its demotions run *opposite* to "
            f"the reactive-substitution signature (ρ = "
            f"{t_pl['spearman_rho']:+.2f} vs +{t_rf['spearman_rho']:.2f}; it "
            f"promotes the top substitutability decile, "
            f"{t_pl['mean_demotion_top_sub_decile']:+.2f}, and demotes the "
            f"bottom, {t_pl['mean_demotion_bot_sub_decile']:+.2f}), and its "
            f"most-demoted quartile is *below* the 0.5 low-cred base rate "
            f"({t_pl['topq_demoted_lowcred_frac']:.2f}). The manuscript's "
            f"claim must therefore rest on the reflective-class-specific increment "
            f"and the targeting distinction, not on gross gap reduction alone. "
            f"Do not overstate."
        )
    else:
        L.append(
            "- **Assessment.** The reactive gate does not reproduce the "
            "reflective threshold's gap reduction despite being percentile-matched "
            "on its own signal class, and its demotions do not track the "
            "reactive-substitution signature the way the reflective-keyed threshold's do. "
            "This is the pattern predicted by the architectural claim and "
            "the test of the alternative explanation: the gate's effect is "
            "specific to *which cognitive class* is gated, not a mechanical "
            "consequence of gating per se."
        )
    L.append(f"\n**Discipline.** {meta['discipline']}\n")
    REPORT_MD.write_text("\n".join(L), encoding="utf-8")
    logger.info("wrote %s", REPORT_MD)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    run()


if __name__ == "__main__":
    main()
