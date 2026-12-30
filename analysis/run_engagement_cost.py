from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]

WEIGHTS = {"reply": 13.5, "retweet": 1.0, "like": 0.5, "quote": 2.0}
THETAS = (0.5, 1.0, 1.5, 2.0, 2.2)
SCALE = 0.5
STAGE2_BETA = 53.05549886870053
EXPOSURE_CLIP = (0.0, 50000.0)


def _exposure(score: np.ndarray) -> np.ndarray:
    return np.clip(STAGE2_BETA * score / np.median(score), *EXPOSURE_CLIP)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--diagnostic", default="data/processed/phase4/ranker_predictions/diagnostic.parquet")
    ap.add_argument("--curve", default="data/processed/phase5_extra/operating_curve/operating_curve.csv")
    ap.add_argument("--cascades", default="data/processed/phase5_extra/reactive_gate/per_cascade.parquet")
    ap.add_argument("--out", default="data/processed/phase5_extra/engagement_cost")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    d = pd.read_parquet(ROOT / args.diagnostic)
    P = d[["p_reply", "p_retweet", "p_like", "p_quote"]].to_numpy()
    s_reflective = (WEIGHTS["reply"] * d.p_reply + WEIGHTS["quote"] * d.p_quote).to_numpy()
    s_reactive = (WEIGHTS["retweet"] * d.p_retweet + WEIGHTS["like"] * d.p_like).to_numpy()
    s_add = s_reflective + s_reactive
    E_add = _exposure(s_add)
    base_eng = (E_add[:, None] * P).sum()
    order_add = np.argsort(-s_add)
    curve = pd.read_csv(ROOT / args.curve).set_index("threshold")

    rows: list[dict[str, Any]] = []
    for theta in THETAS:
        s_gate = s_add / (1.0 + np.exp(-(s_reflective - theta) / SCALE))
        E = _exposure(s_gate)
        E = E * (E_add.sum() / E.sum())
        order_gate = np.argsort(-s_gate)
        row: dict[str, Any] = {
            "theta": theta,
            "low_cred_reach_share_reduction_pct": float(curve.loc[theta, "low_reduction_pct"]),
            "high_cred_reach_share_reduction_pct": float(curve.loc[theta, "high_reduction_pct"]),
            "expected_engagement_change_pct": float(100 * ((E[:, None] * P).sum() / base_eng - 1)),
        }
        for k in (0.10, 0.20):
            n = int(round(k * len(d)))
            row[f"top{int(k * 100)}_overlap_pct"] = float(100 * len(set(order_add[:n]) & set(order_gate[:n])) / n)
        rows.append(row)
        logger.info("theta=%.1f  benefit=%.2f%%  high-cred=%.2f%%  engagement=%+.1f%%  top10=%.1f%%  top20=%.1f%%",
                    theta, row["low_cred_reach_share_reduction_pct"], row["high_cred_reach_share_reduction_pct"],
                    row["expected_engagement_change_pct"], row["top10_overlap_pct"], row["top20_overlap_pct"])

    pc = pd.read_parquet(ROOT / args.cascades)
    cols = [c for c in pc.columns if c.startswith("n_")]
    g = pc.groupby("regime")
    realized = (g[cols].sum().sum(axis=1) / g["total_exposures"].sum()).to_dict()
    check = {"engagement_per_exposure": realized,
             "threshold_vs_additive_pct": float(100 * (realized["reflective_threshold"] / realized["additive"] - 1)),
             "n_replicates": int(pc.replicate.nunique())}
    logger.info("realized engagement per exposure, threshold vs additive: %+.1f%%", check["threshold_vs_additive_pct"])

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps({"rows": rows, "realized_check": check,
                                                       "meta": {"scale": SCALE, "beta": STAGE2_BETA, "n_seeds": int(len(d))}},
                                                      indent=1), encoding="utf-8")
    logger.info("wrote %s", out_dir / "results.json")


if __name__ == "__main__":
    main()
