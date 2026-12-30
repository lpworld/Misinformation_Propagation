from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from analysis.hypothesis import HIGH, LOW
from analysis.run_weight_space_search import (
    ANCHOR_ADDITIVE_GAP,
    ANCHOR_THRESHOLD_GAP_REDUCTION,
    ANCHOR_TOL,
    THRESHOLD,
    THRESHOLD_SCALE,
    HEADS,
    PHASE4_METRICS,
    PHASE4_PC,
    bootstrap_gap_reduction_ci,
    deterministic_reach,
)
from ranker.scoring import PUBLISHED_WEIGHTS

logger = logging.getLogger("xai2026_weight_point")

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "data" / "processed" / "phase5_extra" / "weight_space_search" / "xai2026_point.json"
REPORT_MD = ROOT / "reports" / "xai2026_weight_report.md"

XAI_2026_WEIGHTS = {"reply": 5.0, "retweet": 1.0, "like": 0.5, "quote": 5.0}


def run() -> dict:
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

    calib = json.loads(PHASE4_METRICS.read_text(encoding="utf-8"))["calibration"]
    B = float(calib["baseline_exposures"])

    w_pub = np.array([PUBLISHED_WEIGHTS[h] for h in HEADS], dtype=np.float64)
    S_pub = P @ w_pub
    te_pub = deterministic_reach(S_pub, B)
    repro_err = float(np.abs(te_pub - stored_reach).max())
    if repro_err > 1e-9:
        raise RuntimeError(f"deterministic reach drifted from cache (err {repro_err})")
    gap_additive = float(te_pub[low].mean() - te_pub[high].mean())

    reflective_idx = [HEADS.index("reply"), HEADS.index("quote")]
    S_reflective = P[:, reflective_idx] @ w_pub[reflective_idx]
    gate = 1.0 / (1.0 + np.exp(-(S_reflective - THRESHOLD) / THRESHOLD_SCALE))
    te_threshold = deterministic_reach(S_pub * gate, B)
    gap_threshold = float(te_threshold[low].mean() - te_threshold[high].mean())
    threshold_gap_reduction = gap_threshold - gap_additive
    if (
        abs(gap_additive - ANCHOR_ADDITIVE_GAP) > ANCHOR_TOL
        or abs(threshold_gap_reduction - ANCHOR_THRESHOLD_GAP_REDUCTION) > ANCHOR_TOL
    ):
        raise RuntimeError("anchor reproduction failed — do not use results.")
    logger.info(
        "anchors OK: additive gap %+.3f | threshold gap reduction %+.3f | repro err %.1e",
        gap_additive, threshold_gap_reduction, repro_err,
    )

    w_xai = np.array([XAI_2026_WEIGHTS[h] for h in HEADS], dtype=np.float64)
    S_xai = P @ w_xai
    te_xai = deterministic_reach(S_xai, B)
    gap_xai = float(te_xai[low].mean() - te_xai[high].mean())
    gap_reduction = gap_xai - gap_additive
    frac = gap_reduction / threshold_gap_reduction
    rho = float(spearmanr(S_xai, S_pub).statistic)
    ci_lo, ci_hi = bootstrap_gap_reduction_ci(P, w_xai, w_pub, low, high, B)

    wn = w_xai / w_xai.sum()
    reactive_share = float(wn[HEADS.index("retweet")] + wn[HEADS.index("like")])

    logger.info(
        "xai_2026: gap %+.3f | gap reduction %+.3f (%.1f%% of threshold) CI [%+.2f, %+.2f] "
        "| reactive share %.4f | rho vs published %.4f",
        gap_xai, gap_reduction, 100 * frac, ci_lo, ci_hi, reactive_share, rho,
    )

    results = {
        "weights": XAI_2026_WEIGHTS,
        "source": "xai-org/x-algorithm home-mixer/params/param.rs (2026 release)",
        "reactive_share": reactive_share,
        "gap": gap_xai,
        "additive_gap": gap_additive,
        "threshold_gap_reduction": threshold_gap_reduction,
        "gap_reduction": gap_reduction,
        "gap_reduction_frac_of_threshold": frac,
        "gap_reduction_ci": [ci_lo, ci_hi],
        "spearman_vs_published": rho,
        "anchors": {
            "reach_repro_max_err": repro_err,
            "additive_gap": gap_additive,
            "threshold_gap_reduction": threshold_gap_reduction,
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    L = [
        "# xAI 2026 weight vector as a named point in the E4 weight-space frame\n",
        f"Run: {pd.Timestamp.utcnow().isoformat()}\n",
        "The 2026 open-source release of the X algorithm (xai-org/x-algorithm) "
        "retains the additive aggregation `Final Score = SUM(w_i * P(action_i))` "
        "while replacing the prediction stack. Restricted to our four heads, the "
        "published 2026 weights are reply 5.0, repost 1.0, favorite 0.5, quote 5.0 "
        "(2023 published: reply 13.5, retweet 1.0, like 0.5, quote 2.0). This is a "
        "sharper reply de-weighting than our pre-specified control (halved reply).\n",
        "| quantity | value |",
        "|---|---|",
        f"| exposure gap under 2026 weights | {gap_xai:+.3f} |",
        f"| gap under 2023 published weights (anchor) | {gap_additive:+.3f} |",
        f"| gap reduction vs additive | {gap_reduction:+.3f} [{ci_lo:+.2f}, {ci_hi:+.2f}] |",
        f"| gap reduction as % of reflective threshold's ({threshold_gap_reduction:+.2f}) | {100 * frac:+.1f}% |",
        f"| reactive-weight share | {reactive_share:.4f} |",
        f"| Spearman rho vs published score | {rho:.4f} |",
        "",
        "**Reading.** X's own 2026 production re-weighting, evaluated in the "
        "deterministic E4 frame, "
        + (
            f"leaves the credibility gap statistically unchanged (gap reduction "
            f"{gap_reduction:+.2f}, CI [{ci_lo:+.2f}, {ci_hi:+.2f}] straddling zero, "
            f"under a near-identical ranking, rho {rho:.3f})"
            if ci_lo < 0 < ci_hi
            else (
                f"moves the gap the wrong way ({gap_reduction:+.2f}, i.e. it widens "
                "the low-minus-high gap)"
                if gap_reduction > 0
                else f"recovers only {100 * frac:.1f}% of the reflective threshold's gap reduction"
            )
        )
        + ". This is consistent with the E4 exhaustive result that no "
        "non-negative weight vector reproduces the threshold's effect, and it "
        "upgrades the Hypothesis 2 control from a hypothetical re-weighting to "
        "the platform's own deployed one.\n",
        "**Caveats.** The 2026 stack predicts many more heads (shares, dwell, "
        "clicks, negative feedback) than the four our reconstruction models; "
        "this point evaluates the published weights restricted to the common "
        "four-head subspace. The context-dependent bidirectional-follow reply "
        "boost (15.0) is excluded as a base weight.\n",
    ]
    REPORT_MD.write_text("\n".join(L), encoding="utf-8")
    logger.info("wrote %s and %s", OUT_JSON, REPORT_MD)
    return results


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    run()


if __name__ == "__main__":
    main()
