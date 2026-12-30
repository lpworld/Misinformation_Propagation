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
from scipy import stats

from analysis.run_claim_level_solution import (
    CB,
    DOUBLE,
    SEED,
    W,
    build_text_classifier,
    group_demotion_stats,
    oof_pmisinfo,
    percentile_rank,
    quality_gate,
)

logger = logging.getLogger("content_gate_frontier")

REPO = Path(__file__).resolve().parents[1]
PROC = REPO / "data" / "processed"
CLAIM_CLASSIF = (
    PROC / "phase5_extra" / "claim_validation" / "sample_with_classifications.parquet"
)
CLAIM_PER_TWEET = (
    PROC / "phase5_extra" / "solution_validation" / "claim_per_tweet.parquet"
)
DIAGNOSTIC = PROC / "phase4" / "ranker_predictions" / "diagnostic.parquet"
PART1 = PROC / "part_1.parquet"

OUT_DIR = PROC / "phase5_extra" / "content_gate_frontier"
RESULTS_JSON = OUT_DIR / "results.json"
REPORT_MD = REPO / "reports" / "content_gate_frontier_report.md"
FIGDIR = REPO / "reports" / "figures"

LAMBDA_GRID = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0]
TAIL_QS = [0.10, 0.20]
THRESHOLD, SCALE = 1.0, 0.5


def tempered_gate(g_q: np.ndarray, lam: float) -> np.ndarray:
    return np.power(np.asarray(g_q, dtype=np.float64), lam)


def tail_gate(g_q: np.ndarray, q: float) -> np.ndarray:
    g = np.asarray(g_q, dtype=np.float64)
    tau = float(np.quantile(g, q))
    if tau <= 0:
        return np.ones_like(g)
    return np.minimum(1.0, g / tau)


def load_claims() -> pd.DataFrame:
    classif = pd.read_parquet(CLAIM_CLASSIF)
    eng = pd.read_parquet(CLAIM_PER_TWEET)
    df = eng.merge(
        classif[["id_str", "rawContent"]], on="id_str", how="inner", validate="1:1"
    ).reset_index(drop=True)
    df["claim_misinfo"] = df["llm_label"].isin(["YES", "UNCLEAR"])
    return df


def load_diag_with_text() -> pd.DataFrame:
    diag = pd.read_parquet(
        DIAGNOSTIC,
        columns=[
            "id_str", "credibility_label", "p_reply", "p_retweet", "p_like",
            "p_quote", "score_additive",
        ],
    )
    p1 = pd.read_parquet(PART1, columns=["id_str", "rawContent"])
    diag = diag.merge(p1, on="id_str", how="left")
    diag["reflective_contrib"] = W["reply"] * diag["p_reply"] + W["quote"] * diag["p_quote"]
    diag["reactive_contrib"] = W["retweet"] * diag["p_retweet"] + W["like"] * diag["p_like"]
    s_add = diag["score_additive"].to_numpy(dtype=np.float64)
    diag["substitutability_share"] = diag["reactive_contrib"] / np.where(
        s_add == 0, np.nan, s_add
    )
    diag["score_rf"] = s_add * (
        1.0 / (1.0 + np.exp(-(diag["reflective_contrib"].to_numpy() - THRESHOLD) / SCALE))
    )
    return diag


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


def run() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGDIR.mkdir(parents=True, exist_ok=True)

    claims = load_claims()
    y = claims["claim_misinfo"].to_numpy().astype(int)
    text = claims["rawContent"].fillna("").to_numpy()
    logger.info(
        "claims: n=%d (%d misinfo, %d clean)", len(claims), y.sum(), (1 - y).sum()
    )
    p_cred_400 = 1.0 - oof_pmisinfo(text, y, random_state=SEED)
    g_q_400 = quality_gate(p_cred_400)

    s_add_400 = claims["score_additive"].to_numpy(dtype=np.float64)
    s_rf_400 = claims["score_reflective_threshold"].to_numpy(dtype=np.float64)
    is_misinfo = claims["claim_misinfo"].to_numpy()

    diag = load_diag_with_text()
    have = diag["rawContent"].notna().to_numpy()
    logger.info("diag seeds with text: %d / %d", int(have.sum()), len(diag))
    clf = build_text_classifier()
    clf.fit(text, y)
    p_cred_5k = 1.0 - clf.predict_proba(
        diag.loc[have, "rawContent"].fillna("").to_numpy()
    )[:, 1]
    g_q_5k = quality_gate(p_cred_5k)

    s_add_5k = diag.loc[have, "score_additive"].to_numpy(dtype=np.float64)
    s_rf_5k = diag.loc[have, "score_rf"].to_numpy(dtype=np.float64)
    sub_share_5k = diag.loc[have, "substitutability_share"].to_numpy(dtype=np.float64)
    lowcred_5k = (diag.loc[have, "credibility_label"] == "low_credibility").to_numpy()

    grid: list[dict[str, Any]] = []
    for lam in LAMBDA_GRID:
        grid.append({
            "name": f"tempered_lam={lam:g}",
            "family": "tempered",
            "param": lam,
            "g400": tempered_gate(g_q_400, lam),
            "g5k": tempered_gate(g_q_5k, lam),
        })
    for q in TAIL_QS:
        grid.append({
            "name": f"tail_q={q:g}",
            "family": "tail",
            "param": q,
            "g400": tail_gate(g_q_400, q),
            "g5k": tail_gate(g_q_5k, q),
        })

    pr_add_400 = percentile_rank(s_add_400)
    cells: list[dict[str, Any]] = []
    for cell in grid:
        s_form_400 = s_rf_400 * cell["g400"]
        s_form_5k = s_rf_5k * cell["g5k"]
        p1 = targeting_metrics(s_add_5k, s_form_5k, sub_share_5k, lowcred_5k)
        dem_400 = pr_add_400 - percentile_rank(s_form_400)
        p2 = group_demotion_stats(dem_400, is_misinfo)
        row = {
            "name": cell["name"],
            "family": cell["family"],
            "param": cell["param"],
            "targeting": p1,
            "claim_level": p2,
        }
        if cell["family"] == "tail":
            row["frac_gate_neutral_5k"] = float((cell["g5k"] >= 1.0).mean())
            row["frac_gate_neutral_400"] = float((cell["g400"] >= 1.0).mean())
        cells.append(row)
        logger.info(
            "%-18s P1 rho=%+.3f lowcred_topq=%.3f dem_topdec=%+6.2f "
            "dem_botdec=%+6.2f | P2 diff=%+7.3f p=%.4f",
            cell["name"], p1["spearman_rho"], p1["topq_demoted_lowcred_frac"],
            p1["mean_demotion_top_sub_decile"], p1["mean_demotion_bot_sub_decile"],
            p2["diff_true_minus_false"], p2["mannwhitney_p_two_sided"],
        )

    results: dict[str, Any] = {
        "meta": {
            "seed": SEED,
            "n_claims": int(len(claims)),
            "n_claim_misinfo": int(y.sum()),
            "n_diag_seeds_with_text": int(have.sum()),
            "lambda_grid": LAMBDA_GRID,
            "tail_qs": TAIL_QS,
            "threshold": THRESHOLD,
            "scale": SCALE,
            "discipline": (
                "Grids fixed a priori; every cell reported; OOF p_cred on the "
                "400 (StratifiedKFold(5), seed 1337); 5,000-seed p_cred from "
                "refit on all 400 (unlabeled set). Per-cell Check-2 p-values "
                "carry a multiplicity caveat — read the frontier shape, not "
                "individual cells."
            ),
        },
        "cells": cells,
    }
    RESULTS_JSON.write_text(json.dumps(results, indent=2))
    logger.info("wrote results -> %s", RESULTS_JSON)

    make_figure(cells)
    write_report(results)
    return results


def make_figure(cells: list[dict[str, Any]]) -> list[Path]:
    plt.rcParams.update({
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.family": "serif",
        "font.size": 10.0,
        "axes.titlesize": 11.0,
        "axes.labelsize": 10.0,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 9.0,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "figure.dpi": 120,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    temp = [c for c in cells if c["family"] == "tempered"]
    tail = [c for c in cells if c["family"] == "tail"]
    t_rho = [c["targeting"]["spearman_rho"] for c in temp]
    t_diff = [c["claim_level"]["diff_true_minus_false"] for c in temp]
    t_lam = [c["param"] for c in temp]

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(6.2, 3.9))

    axa.axhline(0.0, color=CB["grey"], ls="--", lw=0.9)
    axa.axvline(0.0, color=CB["grey"], ls="--", lw=0.9)
    axa.plot(t_rho, t_diff, "-o", color=CB["blue"], lw=1.4, ms=4,
             label="$S_{\\theta}\\cdot g^{\\eta}$")
    for c in temp:
        axa.annotate(f"{c['param']:g}",
                     xy=(c["targeting"]["spearman_rho"],
                         c["claim_level"]["diff_true_minus_false"]),
                     xytext=(4, 4), textcoords="offset points", fontsize=8,
                     color=CB["blue"],
                     bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.85))
    for c, mk in zip(tail, ("s", "D")):
        axa.plot(c["targeting"]["spearman_rho"], c["claim_level"]["diff_true_minus_false"],
                 mk, color=CB["vermilion"], ms=6,
                 label=f"tail-only (flag worst {c['param']:.0%})")
    axa.set_xlabel("Targeting: $\\rho$ of demotion with reactive share")
    axa.set_ylabel("Claim-level: demotion difference\n(percentile points)")
    axa.set_title("(a) Targeting against claim-level demotion", fontsize=10)
    ymin, ymax = axa.get_ylim()
    axa.set_ylim(ymin, ymax + 0.1 * (ymax - ymin))
    xmin, xmax = axa.get_xlim()
    axa.set_xlim(xmin, xmax + 0.10 * (xmax - xmin))
    axa.legend(loc="upper right", frameon=False, fontsize=8.5)
    axa.grid(True, alpha=0.3)

    gap0 = (temp[0]["targeting"]["mean_demotion_top_sub_decile"]
            - temp[0]["targeting"]["mean_demotion_bot_sub_decile"])
    t_ret = [
        (c["targeting"]["mean_demotion_top_sub_decile"]
         - c["targeting"]["mean_demotion_bot_sub_decile"]) / gap0
        for c in temp
    ]
    axb2 = axb.twinx()
    l1, = axb.plot(t_lam, t_rho, "-o", color=CB["blue"], lw=1.4, ms=4,
                   label="Targeting $\\rho$ (left)")
    l3, = axb.plot(t_lam, t_ret, "--^", color=CB["sky"], lw=1.4, ms=4,
                   label="Targeting retention (left)")
    l2, = axb2.plot(t_lam, t_diff, "-s", color=CB["green"], lw=1.4, ms=4,
                    label="Claim-level difference (right)")
    axb.axhline(0.0, color=CB["grey"], ls="--", lw=0.8)
    axb.set_xlabel("content-gate strength $\\eta$")
    axb.set_ylabel("Targeting", color=CB["blue"])
    axb2.set_ylabel("Claim-level difference", color=CB["green"])
    axb.tick_params(axis="y", labelcolor=CB["blue"])
    axb2.tick_params(axis="y", labelcolor=CB["green"])
    axb2.spines["right"].set_visible(True)
    axb.set_title("(b) Trade-off along $\\eta$", fontsize=10)
    axb.legend(handles=[l1, l3, l2], loc="upper center", bbox_to_anchor=(0.5, -0.24),
               ncol=2, frameon=False, fontsize=8.5, columnspacing=1.2, handlelength=2.2)
    axb.grid(True, alpha=0.3)

    fig.tight_layout()

    written = []
    for ext in ("pdf", "png"):
        p = FIGDIR / f"fig_content_gate_frontier.{ext}"
        fig.savefig(p, dpi=200)
        written.append(p)
        logger.info("wrote %s", p)
    plt.close(fig)
    return written


def write_report(r: dict[str, Any]) -> None:
    meta = r["meta"]
    cells = r["cells"]
    L: list[str] = []
    L.append("# Dual-lever frontier — bounding the content gate to preserve Check-1 targeting\n")
    L.append(f"Run: {pd.Timestamp.utcnow().isoformat()}  ")
    L.append(f"Seed: {meta['seed']}  ")
    L.append(
        f"Claims: {meta['n_claims']} ({meta['n_claim_misinfo']} misinfo); "
        f"diagnostic seeds with text: {meta['n_diag_seeds_with_text']}.\n"
    )
    L.append(
        "**Question.** The full-strength content gate (`combined`) passes Check 2 "
        "but collapses Check-1 targeting (Spearman +0.84 → −0.09) because the "
        "content lever's rank variance swamps the engagement lever. Since the two "
        "levers are orthogonal, can a *bounded* content gate keep both?\n"
    )
    L.append("**Discipline.** " + meta["discipline"] + "\n")
    L.append("## Frontier table (all pre-specified cells)\n")
    L.append(
        "| form | P1 Spearman ρ | P1 low-cred frac (top-demoted q) | "
        "P1 demotion (top sub-decile) | P1 demotion (bot sub-decile) | "
        "P2 diff (misinfo−clean) | P2 MWU p | gate-neutral frac (5k) |"
    )
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for c in cells:
        p1, p2 = c["targeting"], c["claim_level"]
        neutral = c.get("frac_gate_neutral_5k")
        neutral_s = f"{neutral:.2f}" if neutral is not None else "—"
        L.append(
            f"| `{c['name']}` | {p1['spearman_rho']:+.3f} | "
            f"{p1['topq_demoted_lowcred_frac']:.3f} | "
            f"{p1['mean_demotion_top_sub_decile']:+.2f} | "
            f"{p1['mean_demotion_bot_sub_decile']:+.2f} | "
            f"**{p2['diff_true_minus_false']:+.3f}** | "
            f"{p2['mannwhitney_p_two_sided']:.4f} | {neutral_s} |"
        )
    L.append("")
    L.append(
        "_Endpoints sanity: `tempered_lam=0` must reproduce the reflective threshold "
        "(ρ≈+0.84, P2 fails); `tempered_lam=1` must reproduce the POC `combined` "
        "(ρ≈−0.09, P2 passes)._\n"
    )

    temp = [c for c in cells if c["family"] == "tempered"]
    base = temp[0]["targeting"]
    gap0 = (base["mean_demotion_top_sub_decile"]
            - base["mean_demotion_bot_sub_decile"])
    knee = next(
        (c for c in temp
         if c["claim_level"]["diff_true_minus_false"] > 0
         and c["claim_level"]["mannwhitney_p_two_sided"] < 0.01),
        None,
    )
    full = temp[-1]
    L.append("## Reading\n")
    L.append(
        "**The global Spearman is the wrong lens for a two-lever score.** It "
        "measures how much of the TOTAL rank movement is explained by "
        "substitutability share; adding any orthogonal lever mechanically "
        "dilutes it, even if the engagement lever's demotions are untouched. "
        "The functional question — *is high-substitutability content still "
        "demoted?* — is answered by the decile columns.\n"
    )
    if knee is not None:
        k1, k2 = knee["targeting"], knee["claim_level"]
        ret_top = k1["mean_demotion_top_sub_decile"] / base["mean_demotion_top_sub_decile"]
        ret_gap = (k1["mean_demotion_top_sub_decile"]
                   - k1["mean_demotion_bot_sub_decile"]) / gap0
        L.append(
            f"**Knee of the frontier: `{knee['name']}`.** Top-substitutability-"
            f"decile demotion {k1['mean_demotion_top_sub_decile']:+.2f} vs "
            f"{base['mean_demotion_top_sub_decile']:+.2f} at λ=0 "
            f"(**{ret_top:.0%} retained**); top−bottom targeting gap "
            f"{ret_gap:.0%} retained; most-demoted quartile still low-cred "
            f"enriched ({k1['topq_demoted_lowcred_frac']:.3f} vs 0.5 base rate). "
            f"Meanwhile Check-2 flips positive and significant: "
            f"diff {k2['diff_true_minus_false']:+.2f} "
            f"(MWU p={k2['mannwhitney_p_two_sided']:.4f}). The global ρ at this "
            f"cell is {k1['spearman_rho']:+.2f} — low, but the decile metrics "
            f"show that is *variance dilution* (content lever adds rank noise "
            f"among the non-targeted mass), not mistargeting.\n"
        )
    f1 = full["targeting"]
    L.append(
        f"**The full-strength gate (λ=1) genuinely inverted targeting — the "
        f"bounded gate is a real fix, not a remeasurement.** At λ=1 the top "
        f"substitutability decile is no longer demoted "
        f"({f1['mean_demotion_top_sub_decile']:+.2f}) while the BOTTOM decile is "
        f"demoted ({f1['mean_demotion_bot_sub_decile']:+.2f}) — consistent with "
        f"the finding that the text-classifier signal is anti-correlated "
        f"with substitutability share. Bounding λ prevents the content lever "
        f"from overwhelming the engagement lever's ordering.\n"
    )
    tail = [c for c in cells if c["family"] == "tail"]
    if tail:
        t10 = next((c for c in tail if c["param"] == 0.10), tail[0])
        L.append(
            f"**Tail-only gate.** `tail_q=0.1` preserves the engagement "
            f"targeting essentially exactly (top-decile demotion "
            f"{t10['targeting']['mean_demotion_top_sub_decile']:+.2f}; gate neutral "
            f"for {t10.get('frac_gate_neutral_5k', float('nan')):.0%} of seeds) "
            f"with a larger Check-2 point estimate "
            f"({t10['claim_level']['diff_true_minus_false']:+.2f}) that is not "
            f"significant at n=55 positives "
            f"(p={t10['claim_level']['mannwhitney_p_two_sided']:.2f}) because only "
            f"the flagged tail moves — fewer effective observations. It is the "
            f"deployment-realistic shape (classifier as tail flag) and the "
            f"natural candidate for a powered replication.\n"
        )
    L.append(
        "**Caveats.** (i) Per-cell Check-2 p-values share one n=55 positive set "
        "across the grid — read the monotone frontier shape, not any single "
        "cell; (ii) the 5,000-seed content-gate values ride on an unvalidated "
        "out-of-domain classifier (directional for Check-1 measurement); "
        "(iii) the classifier itself is weak (OOF ROC-AUC ≈ 0.66), so all "
        "Check-2 magnitudes are lower bounds on what a production credibility "
        "model could deliver — but also conditional on that signal existing.\n"
    )
    REPORT_MD.write_text("\n".join(L), encoding="utf-8")
    logger.info("wrote report -> %s", REPORT_MD)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    np.random.seed(SEED)
    run()


if __name__ == "__main__":
    main()
