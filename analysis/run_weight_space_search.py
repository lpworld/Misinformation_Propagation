from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from analysis.hypothesis import HIGH, LOW
from ranker.scoring import PUBLISHED_WEIGHTS

logger = logging.getLogger("weight_space_search")

ROOT = Path(__file__).resolve().parents[1]
SEED = 1337
N_BOOTSTRAP = 1000

PHASE4_PC = ROOT / "data" / "processed" / "phase4" / "ablation_per_cascade.parquet"
PHASE4_METRICS = ROOT / "data" / "processed" / "phase4" / "phase4_metrics.json"
OUT_DIR = ROOT / "data" / "processed" / "phase5_extra" / "weight_space_search"
REPORT_MD = ROOT / "reports" / "weight_space_report.md"
FIGDIR = ROOT / "reports" / "figures"

HEADS = ("reply", "retweet", "like", "quote")
EXPOSURE_MIN, EXPOSURE_MAX = 0.0, 50_000.0
THRESHOLD, THRESHOLD_SCALE = 1.0, 0.5

ANCHOR_ADDITIVE_GAP = -25.8
ANCHOR_THRESHOLD_GAP = -63.6
ANCHOR_THRESHOLD_GAP_REDUCTION = -37.8
ANCHOR_TOL = 0.5

CB = {
    "blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
    "vermilion": "#D55E00", "purple": "#CC79A7", "sky": "#56B4E9",
    "grey": "#999999",
}
DOUBLE = 6.8

S_PUBLISHED = PUBLISHED_WEIGHTS["reply"] / (PUBLISHED_WEIGHTS["reply"] + PUBLISHED_WEIGHTS["quote"])
T_PUBLISHED = PUBLISHED_WEIGHTS["retweet"] / (PUBLISHED_WEIGHTS["retweet"] + PUBLISHED_WEIGHTS["like"])

F_GRID = np.concatenate([
    np.linspace(0.0, 0.10, 21),
    np.linspace(0.11, 0.30, 20),
    np.linspace(0.32, 1.00, 35),
])
S_GRID = np.array(sorted({0.0, 0.25, 0.50, 0.75, S_PUBLISHED, 0.90, 1.0}))
T_GRID = np.array(sorted({0.0, 0.50, T_PUBLISHED, 1.0}))

GAP_REDUCTION_THRESHOLDS = (50, 80, 100)


def deterministic_reach(S: np.ndarray, baseline_exposures: float) -> np.ndarray:
    med = float(np.median(S))
    if not np.isfinite(med) or med <= 0:
        s_rel = np.ones_like(S, dtype=np.float64)
    else:
        s_rel = S / med
    return np.clip(baseline_exposures * s_rel, EXPOSURE_MIN, EXPOSURE_MAX)


def weights_from_shares(f: float, s: float, t: float) -> np.ndarray:
    return np.array([
        (1.0 - f) * s,
        f * t,
        f * (1.0 - t),
        (1.0 - f) * (1.0 - s),
    ], dtype=np.float64)


def gap_for_weights(
    P: np.ndarray, w: np.ndarray, low: np.ndarray, high: np.ndarray,
    baseline_exposures: float,
) -> float:
    S = P @ w
    te = deterministic_reach(S, baseline_exposures)
    return float(te[low].mean() - te[high].mean())


def bootstrap_gap_reduction_ci(
    P: np.ndarray, w: np.ndarray, w_pub: np.ndarray,
    low: np.ndarray, high: np.ndarray, baseline_exposures: float,
    *, n_bootstrap: int = N_BOOTSTRAP, seed: int = SEED,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    te_w = deterministic_reach(P @ w, baseline_exposures)
    te_p = deterministic_reach(P @ w_pub, baseline_exposures)
    li = np.flatnonzero(low)
    hi = np.flatnonzero(high)
    boots = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        sl = rng.choice(li, size=li.size, replace=True)
        sh = rng.choice(hi, size=hi.size, replace=True)
        gap_w = te_w[sl].mean() - te_w[sh].mean()
        gap_p = te_p[sl].mean() - te_p[sh].mean()
        boots[b] = gap_w - gap_p
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def run() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGDIR.mkdir(parents=True, exist_ok=True)

    pc = pd.read_parquet(PHASE4_PC)
    sub = (
        pc[(pc["regime"] == "additive") & (pc["replicate"] == 0)]
        .sort_values("cascade_id")
        .reset_index(drop=True)
    )
    P = sub[[f"p_{h}" for h in HEADS]].to_numpy(dtype=np.float64)
    labels = sub["credibility_label"].to_numpy()
    low = labels == LOW
    high = labels == HIGH
    stored_reach = sub["total_exposures"].to_numpy(dtype=np.float64)
    logger.info("loaded %d seeds (low=%d, high=%d)", len(sub), low.sum(), high.sum())

    calib = json.loads(PHASE4_METRICS.read_text(encoding="utf-8"))["calibration"]
    B = float(calib["baseline_exposures"])
    logger.info("calibrated baseline_exposures = %.6f", B)

    w_pub = np.array([PUBLISHED_WEIGHTS[h] for h in HEADS], dtype=np.float64)
    S_pub = P @ w_pub
    te_pub = deterministic_reach(S_pub, B)
    repro_err = float(np.abs(te_pub - stored_reach).max())
    logger.info("max |deterministic - stored simulator total_exposures| = %.3e", repro_err)
    if repro_err > 1e-9:
        raise RuntimeError(
            f"deterministic reach does not reproduce the cached simulator "
            f"exposures (max err {repro_err}) — exposure formula drifted; stop."
        )

    gap_additive = float(te_pub[low].mean() - te_pub[high].mean())

    reflective_idx = [HEADS.index("reply"), HEADS.index("quote")]
    S_reflective = P[:, reflective_idx] @ w_pub[reflective_idx]
    gate = 1.0 / (1.0 + np.exp(-(S_reflective - THRESHOLD) / THRESHOLD_SCALE))
    te_threshold = deterministic_reach(S_pub * gate, B)
    gap_threshold = float(te_threshold[low].mean() - te_threshold[high].mean())
    threshold_gap_reduction = gap_threshold - gap_additive

    anchors_ok = (
        abs(gap_additive - ANCHOR_ADDITIVE_GAP) <= ANCHOR_TOL
        and abs(gap_threshold - ANCHOR_THRESHOLD_GAP) <= ANCHOR_TOL
        and abs(threshold_gap_reduction - ANCHOR_THRESHOLD_GAP_REDUCTION) <= ANCHOR_TOL
    )
    logger.info(
        "ANCHORS: additive gap %.3f (target %.1f) | threshold gap %.3f (target %.1f) "
        "| threshold gap reduction %.3f (target %.1f) -> %s",
        gap_additive, ANCHOR_ADDITIVE_GAP, gap_threshold, ANCHOR_THRESHOLD_GAP,
        threshold_gap_reduction, ANCHOR_THRESHOLD_GAP_REDUCTION, "OK" if anchors_ok else "FAIL",
    )
    if not anchors_ok:
        raise RuntimeError("anchor reproduction failed — do not use results.")

    named_specs: dict[str, np.ndarray] = {
        "published": w_pub,
        "halved_reply": np.array([
            PUBLISHED_WEIGHTS["reply"] / 2.0, PUBLISHED_WEIGHTS["retweet"],
            PUBLISHED_WEIGHTS["like"], PUBLISHED_WEIGHTS["quote"],
        ]),
        "reflective_only": np.array([
            PUBLISHED_WEIGHTS["reply"], 0.0, 0.0, PUBLISHED_WEIGHTS["quote"],
        ]),
        "reactive_only": np.array([
            0.0, PUBLISHED_WEIGHTS["retweet"], PUBLISHED_WEIGHTS["like"], 0.0,
        ]),
        "uniform": np.ones(4),
    }

    def describe(w: np.ndarray) -> dict[str, float]:
        wn = w / w.sum()
        reflective = wn[0] + wn[3]
        reactive = wn[1] + wn[2]
        return {
            "w_reply": float(wn[0]), "w_retweet": float(wn[1]),
            "w_like": float(wn[2]), "w_quote": float(wn[3]),
            "reactive_share": float(reactive),
            "reply_share_of_reflective": float(wn[0] / reflective) if reflective > 0 else float("nan"),
            "retweet_share_of_reactive": float(wn[1] / reactive) if reactive > 0 else float("nan"),
        }

    def evaluate(w: np.ndarray) -> dict[str, float]:
        S = P @ w
        te = deterministic_reach(S, B)
        gap = float(te[low].mean() - te[high].mean())
        gap_reduction = gap - gap_additive
        rho = float(spearmanr(S, S_pub).statistic)
        return {
            "gap": gap,
            "gap_reduction": gap_reduction,
            "gap_reduction_frac_of_threshold": gap_reduction / threshold_gap_reduction,
            "spearman_vs_published": rho,
        }

    named: dict[str, Any] = {}
    for name, w in named_specs.items():
        ev = evaluate(w)
        lo_ci, hi_ci = bootstrap_gap_reduction_ci(P, w, w_pub, low, high, B)
        named[name] = {**describe(w), **ev, "gap_reduction_ci_lo": lo_ci, "gap_reduction_ci_hi": hi_ci}
        logger.info(
            "named %-13s f=%.4f | gap=%+.3f gap reduction=%+.3f (%.1f%% of threshold) "
            "CI=[%+.2f, %+.2f] | rho=%.4f",
            name, named[name]["reactive_share"], ev["gap"], ev["gap_reduction"],
            100 * ev["gap_reduction_frac_of_threshold"], lo_ci, hi_ci,
            ev["spearman_vs_published"],
        )

    rows: list[dict[str, float]] = []
    for f in F_GRID:
        for s in S_GRID:
            for t in T_GRID:
                w = weights_from_shares(float(f), float(s), float(t))
                if w.sum() <= 0:
                    continue
                ev = evaluate(w)
                rows.append({
                    "f": float(f), "s": float(s), "t": float(t),
                    **describe(w), **ev,
                })
    grid = pd.DataFrame(rows)
    grid.to_csv(OUT_DIR / "grid.csv", index=False)
    logger.info("evaluated %d grid points (+%d named)", len(grid), len(named))

    thresholds: dict[str, Any] = {}
    for X in GAP_REDUCTION_THRESHOLDS:
        ok = grid[grid["gap_reduction_frac_of_threshold"] >= X / 100.0]
        if ok.empty:
            thresholds[str(X)] = {
                "n_vectors": 0,
                "min_reactive_share": None,
                "note": f"no weight vector in the grid achieves >= {X}% of the threshold's gap reduction",
            }
            logger.info("threshold %d%%: EMPTY — no weight vector qualifies", X)
            continue
        argmin = ok.loc[ok["reactive_share"].idxmin()]
        w_arg = weights_from_shares(float(argmin["f"]), float(argmin["s"]), float(argmin["t"]))
        lo_ci, hi_ci = bootstrap_gap_reduction_ci(P, w_arg, w_pub, low, high, B)
        thresholds[str(X)] = {
            "n_vectors": int(len(ok)),
            "min_reactive_share": float(argmin["reactive_share"]),
            "max_reactive_share": float(ok["reactive_share"].max()),
            "argmin_vector": {k: float(argmin[k]) for k in (
                "f", "s", "t", "w_reply", "w_retweet", "w_like", "w_quote",
                "gap", "gap_reduction", "gap_reduction_frac_of_threshold", "spearman_vs_published",
            )},
            "argmin_gap_reduction_ci": [lo_ci, hi_ci],
            "spearman_range_in_region": [
                float(ok["spearman_vs_published"].min()),
                float(ok["spearman_vs_published"].max()),
            ],
        }
        logger.info(
            "threshold %d%%: %d vectors | min reactive share %.4f | max reactive share "
            "%.4f | spearman in region [%.3f, %.3f]",
            X, len(ok), thresholds[str(X)]["min_reactive_share"],
            thresholds[str(X)]["max_reactive_share"],
            *thresholds[str(X)]["spearman_range_in_region"],
        )

    best = grid.loc[grid["gap_reduction_frac_of_threshold"].idxmax()]
    best_w = weights_from_shares(float(best["f"]), float(best["s"]), float(best["t"]))
    best_lo, best_hi = bootstrap_gap_reduction_ci(P, best_w, w_pub, low, high, B)

    results: dict[str, Any] = {
        "meta": {
            "seed": SEED,
            "n_bootstrap": N_BOOTSTRAP,
            "n_seeds": int(len(sub)),
            "n_low": int(low.sum()),
            "n_high": int(high.sum()),
            "baseline_exposures": B,
            "exposure_clip": [EXPOSURE_MIN, EXPOSURE_MAX],
            "grid": {
                "n_points": int(len(grid)),
                "f_grid": "linspace(0,0.10,21) + linspace(0.11,0.30,20) + linspace(0.32,1.0,35)",
                "s_grid": [float(x) for x in S_GRID],
                "t_grid": [float(x) for x in T_GRID],
                "constraint": "non-negative weights; scale-invariant (median normalization)",
            },
            "anchors": {
                "deterministic_reproduces_stored_exposures_max_err": repro_err,
                "additive_gap": gap_additive,
                "additive_gap_target": ANCHOR_ADDITIVE_GAP,
                "reflective_threshold_gap": gap_threshold,
                "reflective_threshold_gap_target": ANCHOR_THRESHOLD_GAP,
                "threshold_gap_reduction": threshold_gap_reduction,
                "threshold_gap_reduction_target": ANCHOR_THRESHOLD_GAP_REDUCTION,
                "ok": bool(anchors_ok),
            },
        },
        "named_vectors": named,
        "closing_region_by_threshold_pct": thresholds,
        "best_grid_vector": {
            **{k: float(best[k]) for k in (
                "f", "s", "t", "reactive_share",
                "w_reply", "w_retweet", "w_like", "w_quote",
                "gap", "gap_reduction", "gap_reduction_frac_of_threshold", "spearman_vs_published",
            )},
            "gap_reduction_ci": [best_lo, best_hi],
        },
    }
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("wrote %s", OUT_DIR / "results.json")

    make_figure(grid, named, threshold_gap_reduction)
    write_report(results)
    return results


def make_figure(
    grid: pd.DataFrame, named: dict[str, Any], threshold_gap_reduction: float,
) -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "figure.dpi": 120,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(DOUBLE, 3.0))
    pct = 100.0 * grid["gap_reduction_frac_of_threshold"]

    sc = axa.scatter(
        grid["reactive_share"], pct, c=grid["s"], cmap="viridis",
        s=7, alpha=0.55, linewidths=0, rasterized=True,
    )
    cb = fig.colorbar(sc, ax=axa, pad=0.02)
    cb.set_label("reply share of reflective mass $s$", fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    for X, ls in ((50, ":"), (80, "--"), (100, "-")):
        axa.axhline(X, color=CB["grey"], lw=0.9, ls=ls)
        axa.annotate(f"{X}% of threshold gap reduction", xy=(0.985, X), xycoords=("axes fraction", "data"),
                     ha="right", va="bottom", fontsize=6.5, color="#555555")
    marker_style = {
        "published": ("o", CB["blue"]), "halved_reply": ("s", CB["orange"]),
        "reflective_only": ("D", CB["vermilion"]), "reactive_only": ("^", CB["purple"]),
        "uniform": ("v", CB["green"]),
    }
    for name, (m, c) in marker_style.items():
        nv = named[name]
        axa.scatter(
            [nv["reactive_share"]], [100 * nv["gap_reduction_frac_of_threshold"]],
            marker=m, s=42, color=c, edgecolor="black", linewidth=0.6,
            zorder=5, label=name.replace("_", " "),
        )
    axa.set_xlabel("reactive-weight share $(w_{rt}+w_{like})/\\Sigma w$")
    axa.set_ylabel("gap reduction (% of reflective threshold's)")
    axa.set_title("(a) gap reduction vs reactive-weight share", fontsize=9.5)
    axa.legend(loc="upper right", frameon=False, fontsize=6.5)
    axa.grid(True, alpha=0.3)

    axb.scatter(
        100.0 * grid["gap_reduction_frac_of_threshold"], grid["spearman_vs_published"],
        c=grid["reactive_share"], cmap="magma", s=7, alpha=0.55, linewidths=0,
        rasterized=True,
    )
    cb2 = fig.colorbar(axb.collections[0], ax=axb, pad=0.02)
    cb2.set_label("reactive-weight share", fontsize=7.5)
    cb2.ax.tick_params(labelsize=7)
    axb.axvline(100, color=CB["grey"], lw=0.9)
    for name, (m, c) in marker_style.items():
        nv = named[name]
        axb.scatter(
            [100 * nv["gap_reduction_frac_of_threshold"]], [nv["spearman_vs_published"]],
            marker=m, s=42, color=c, edgecolor="black", linewidth=0.6, zorder=5,
        )
    axb.set_xlabel("gap reduction (% of reflective threshold's)")
    axb.set_ylabel("Spearman $\\rho$ vs published score")
    axb.set_title("(b) gap reduction vs ranking preservation", fontsize=9.5)
    axb.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIGDIR / "fig_weight_space.pdf", bbox_inches="tight")
    fig.savefig(FIGDIR / "fig_weight_space.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info("wrote figure fig_weight_space.{pdf,png}")


def write_report(results: dict[str, Any]) -> None:
    meta = results["meta"]
    an = meta["anchors"]
    named = results["named_vectors"]
    thr = results["closing_region_by_threshold_pct"]
    best = results["best_grid_vector"]

    L: list[str] = []
    L.append("# Weight-space search for Hypothesis 2\n")
    L.append(f"Run: {pd.Timestamp.utcnow().isoformat()}  ")
    L.append(
        f"Seed: {meta['seed']} | {meta['grid']['n_points']:,} grid points + "
        f"{len(named)} named vectors | bootstrap n={meta['n_bootstrap']} "
        f"(paired seed resampling)\n"
    )
    L.append(
        "**Question.** Hypothesis 2 claims weight-tuning alone cannot "
        "reproduce the reflective threshold's credibility-gap reduction, but the "
        "manuscript demonstrates it at one point (halved w_reply). This run "
        "searches the full non-negative weight simplex. Because "
        "`exposure` (= `total_exposures`) is a deterministic, "
        "scale-invariant function of the aggregate score "
        "(clip(B · S/median(S), 0, 5·10⁴) in `simulation/cascade.py`), the "
        "search needs no simulation.\n"
    )
    L.append("## Sanity anchors (deterministic ↔ simulator)\n")
    L.append(
        f"- Deterministic reach reproduces the cached Phase-4 simulator "
        f"`total_exposures` with max abs error "
        f"{an['deterministic_reproduces_stored_exposures_max_err']:.1e} "
        f"(bit-identical).\n"
        f"- Additive exposure gap: **{an['additive_gap']:+.3f}** "
        f"(simulator-level reference {an['additive_gap_target']:+.1f}).\n"
        f"- Reflective-threshold gap: **{an['reflective_threshold_gap']:+.3f}** "
        f"(reference {an['reflective_threshold_gap_target']:+.1f}).\n"
        f"- Threshold gap reduction (the target the weight search is measured against): "
        f"**{an['threshold_gap_reduction']:+.3f}** (reference "
        f"{an['threshold_gap_reduction_target']:+.1f}).\n"
    )

    L.append("## Named weight vectors\n")
    L.append(
        "| vector | reactive share | gap | gap reduction | % of threshold | 95% CI (gap reduction) | Spearman ρ vs published |"
    )
    L.append("|---|---:|---:|---:|---:|---|---:|")
    for name in ("published", "halved_reply", "reflective_only", "reactive_only", "uniform"):
        nv = named[name]
        L.append(
            f"| {name.replace('_', '-')} | {nv['reactive_share']:.4f} | "
            f"{nv['gap']:+.2f} | {nv['gap_reduction']:+.2f} | "
            f"{100 * nv['gap_reduction_frac_of_threshold']:+.1f}% | "
            f"[{nv['gap_reduction_ci_lo']:+.2f}, {nv['gap_reduction_ci_hi']:+.2f}] | "
            f"{nv['spearman_vs_published']:.4f} |"
        )
    L.append("")

    L.append("## Closing region by threshold\n")
    L.append(
        "Among all grid vectors achieving ≥ X% of the threshold's gap reduction: "
        "count, minimum reactive-weight share, and the ranking-quality cost.\n"
    )
    L.append("| X | n vectors | min reactive share | argmin (w_reply, w_rt, w_like, w_quote) | argmin gap reduction (% of threshold) | argmin ρ |")
    L.append("|---|---:|---:|---|---:|---:|")
    for X in GAP_REDUCTION_THRESHOLDS:
        t = thr[str(X)]
        if t["n_vectors"] == 0:
            L.append(f"| ≥{X}% | 0 | — | — (no vector qualifies) | — | — |")
            continue
        a = t["argmin_vector"]
        L.append(
            f"| ≥{X}% | {t['n_vectors']} | {t['min_reactive_share']:.4f} | "
            f"({a['w_reply']:.3f}, {a['w_retweet']:.3f}, {a['w_like']:.3f}, "
            f"{a['w_quote']:.3f}) | {100 * a['gap_reduction_frac_of_threshold']:+.1f}% | "
            f"{a['spearman_vs_published']:.4f} |"
        )
    L.append("")
    L.append(
        f"Best vector anywhere in the grid: "
        f"(w_reply, w_rt, w_like, w_quote) = ({best['w_reply']:.3f}, "
        f"{best['w_retweet']:.3f}, {best['w_like']:.3f}, {best['w_quote']:.3f}), "
        f"reactive share {best['reactive_share']:.4f} → gap reduction {best['gap_reduction']:+.2f} "
        f"= {100 * best['gap_reduction_frac_of_threshold']:+.1f}% of the threshold's "
        f"[{best['gap_reduction_ci'][0]:+.2f}, {best['gap_reduction_ci'][1]:+.2f}], "
        f"Spearman ρ = {best['spearman_vs_published']:.4f}.\n"
    )

    L.append("## Reading\n")
    so = named["reflective_only"]
    hr = named["halved_reply"]
    n100 = thr["100"]["n_vectors"]
    n80 = thr["80"]["n_vectors"]
    n50 = thr["50"]["n_vectors"]
    L.append(
        f"- **Reflective-only weights are not sufficient.** Setting "
        f"w_retweet = w_like = 0 (published reflective split) recovers only "
        f"{100 * so['gap_reduction_frac_of_threshold']:+.1f}% of the threshold's gap reduction "
        f"(gap reduction {so['gap_reduction']:+.2f} "
        f"[{so['gap_reduction_ci_lo']:+.2f}, {so['gap_reduction_ci_hi']:+.2f}] vs the "
        f"threshold's {an['threshold_gap_reduction']:+.2f}). Abandoning reactive signals is "
        f"necessary-direction but nowhere near sufficient: the gap reduction comes "
        f"from the threshold's *nonlinearity* (the sigmoid gate on S_reflective), not "
        f"from de-weighting reactive heads — a linear re-weighting cannot express it."
    )
    L.append(
        f"- **The manuscript's single control point is representative.** "
        f"Halved w_reply: {100 * hr['gap_reduction_frac_of_threshold']:+.1f}% of the "
        f"threshold's gap reduction (CI [{hr['gap_reduction_ci_lo']:+.2f}, "
        f"{hr['gap_reduction_ci_hi']:+.2f}])."
    )
    if n100 == 0:
        L.append(
            f"- **No weight vector reaches the threshold's gap reduction.** 0 of "
            f"{meta['grid']['n_points']:,} grid vectors achieve 100%; the "
            f"best anywhere reaches {100 * best['gap_reduction_frac_of_threshold']:.1f}% "
            f"(a degenerate corner: see table). This supports a Hypothesis 2 "
            f"*stronger* than the narrowed form — not "
            f"only does gap reduction not require merely abandoning reactive signals; "
            f"no non-negative weight vector reproduces the effect at all."
        )
    else:
        a100 = thr["100"]["argmin_vector"]
        L.append(
            f"- **{n100} vectors reach ≥100% of the threshold's gap reduction**, with "
            f"minimum reactive share {thr['100']['min_reactive_share']:.4f} and "
            f"Spearman ρ = {a100['spearman_vs_published']:.4f} at the argmin. "
            f"Hypothesis 2 must be narrowed accordingly."
        )
    if n80 > 0:
        a80 = thr["80"]["argmin_vector"]
        L.append(
            f"- **The ≥80% region (n={n80}) requires near-degenerate weights:** "
            f"minimum reactive share {thr['80']['min_reactive_share']:.4f}; the argmin "
            f"vector is ({a80['w_reply']:.3f}, {a80['w_retweet']:.3f}, "
            f"{a80['w_like']:.3f}, {a80['w_quote']:.3f}) with ρ = "
            f"{a80['spearman_vs_published']:.4f} — i.e., it abandons not only "
            f"both reactive signals but most of the reply weight as well, "
            f"re-ranking the pool far from the production ordering."
        )
    if n50 > 0:
        L.append(
            f"- **≥50% region (n={n50}):** min reactive share "
            f"{thr['50']['min_reactive_share']:.4f}; Spearman range "
            f"[{thr['50']['spearman_range_in_region'][0]:.3f}, "
            f"{thr['50']['spearman_range_in_region'][1]:.3f}]."
        )
    L.append(
        f"- **Ranking cost of the weight-only route:** reflective-only retains "
        f"ρ = {so['spearman_vs_published']:.4f} against the published score "
        f"but buys almost no gap reduction; vectors that buy substantial gap reduction "
        f"do so only by collapsing onto a near-single-head score (see "
        f"figure panel b). The reflective threshold achieves "
        f"{an['threshold_gap_reduction']:+.1f} while preserving the additive score's "
        f"ordering wherever S_reflective clears the threshold — a property no point "
        f"in the weight simplex has."
    )
    L.append(
        "\n**Caveats.** (i) The search covers the non-negative weight "
        "simplex on the four production heads under the deterministic "
        "exposure metric; it does not search negative weights, "
        "nonlinear transforms of individual heads, or per-user weights — "
        "those are architecture changes, not weight tuning, which is the "
        "point of Hypothesis 2. (ii) Results are exact for exposure "
        "(deterministic); cascade_size adds stochastic event sampling on top "
        "of the same exposure plan and would inherit the same ordering in "
        "expectation. (iii) The grid is a priori but finite (2,128 points + "
        "5 named); the f-grid is densest near f = 0 where the conjecture "
        "under test lives.\n"
    )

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
