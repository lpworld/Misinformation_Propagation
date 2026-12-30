from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analysis.labeling import add_labels
from ranker.training import load_ranker
from simulation.cascade import _seed_probs

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]

WEIGHTS = {"reply": 13.5, "retweet": 1.0, "like": 0.5, "quote": 2.0}
REFLECTIVE = ("reply", "quote")
REACTIVE = ("retweet", "like")
EPS = 1e-6
STAGE2_BETA = 53.05549886870053


def ols_hc1(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = X.shape[0]
    Xc = np.column_stack([np.ones(n), X])
    k = Xc.shape[1]
    inv = np.linalg.inv(Xc.T @ Xc)
    beta = inv @ Xc.T @ y
    resid = y - Xc @ beta
    cov = inv @ ((Xc * resid[:, None] ** 2).T @ Xc) @ inv * (n / (n - k))
    return beta, np.sqrt(np.diag(cov))


def _within(a: np.ndarray, groups: np.ndarray) -> np.ndarray:
    df = pd.DataFrame(a)
    return (df - df.groupby(groups).transform("mean")).to_numpy()


def _class_scores(probs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    s_reflective = sum(WEIGHTS[h] * probs[h] for h in REFLECTIVE)
    s_reactive = sum(WEIGHTS[h] * probs[h] for h in REACTIVE)
    s_add = s_reflective + s_reactive
    return {"s_reflective": s_reflective, "s_reactive": s_reactive, "s_add": s_add, "share_reactive": s_reactive / (s_add + EPS)}


def _fit(y: np.ndarray, cols: list[np.ndarray], names: list[str], groups: np.ndarray | None = None) -> dict[str, Any]:
    X = np.column_stack(cols)
    if groups is not None:
        X, y = _within(X, groups), _within(y[:, None], groups)[:, 0]
    beta, se = ols_hc1(X, y)
    out: dict[str, Any] = {"n": int(len(y))}
    for i, nm in enumerate(names, start=1):
        out[nm] = {"coef": float(beta[i]), "se": float(se[i]), "t": float(beta[i] / se[i])}
    return out


def _observed_block(sub: pd.DataFrame, probs: dict[str, np.ndarray]) -> dict[str, Any]:
    s = _class_scores(probs)
    y = np.log(sub["view_count"].to_numpy(dtype=float))
    log_sadd, share = np.log(s["s_add"] + EPS), s["share_reactive"]
    log_fol = np.log1p(sub["user_followersCount"].to_numpy(dtype=float))
    day = (sub["epoch"].to_numpy(dtype=float) // 86400).astype(int)
    low_reflective = s["s_reflective"] <= np.quantile(s["s_reflective"], 1 / 3)
    block: dict[str, Any] = {
        "n": int(len(sub)),
        "share_reactive_sd": float(share.std()),
        "baseline": _fit(y, [log_sadd, share], ["log_s_add", "share_reactive"]),
        "follower_control": _fit(y, [log_sadd, share, log_fol], ["log_s_add", "share_reactive", "log_followers"]),
        "day_fixed_effects": _fit(y, [log_sadd, share], ["log_s_add", "share_reactive"], day),
        "day_fe_follower_control": _fit(y, [log_sadd, share, log_fol], ["log_s_add", "share_reactive", "log_followers"], day),
        "low_reflective_third": _fit(y[low_reflective], [log_sadd[low_reflective], share[low_reflective]], ["log_s_add", "share_reactive"], day[low_reflective]),
    }
    lab = sub["credibility_label"].to_numpy()
    m = np.isin(lab, ["low_credibility", "high_credibility"])
    if m.sum() > 100:
        low = (lab[m] == "low_credibility").astype(float)
        block["labeled_subset"] = {
            "n_low": int(low.sum()), "n_high": int((1 - low).sum()),
            "raw_gap_log_views": float(y[m][low == 1].mean() - y[m][low == 0].mean()),
            "credibility_given_score": _fit(y[m], [log_sadd[m], share[m], low], ["log_s_add", "share_reactive", "low_credibility"], day[m]),
            "credibility_given_score_and_followers": _fit(
                y[m], [log_sadd[m], share[m], log_fol[m], low], ["log_s_add", "share_reactive", "log_followers", "low_credibility"], day[m]),
        }
    return block


def _simulator_benchmarks(diag: pd.DataFrame) -> dict[str, Any]:
    probs = {h: diag[f"p_{h}"].to_numpy() for h in WEIGHTS}
    s = _class_scores(probs)
    sig = lambda x: 1.0 / (1.0 + np.exp(-x))
    forms = {
        "additive": s["s_add"],
        "reweighted_additive": 6.75 * probs["reply"] + 2.0 * probs["quote"] + s["s_reactive"],
        "F1_multiplicative_alpha1": s["s_reflective"] * (1.0 + s["s_reactive"]),
        "F2_ratio_alpha1": s["s_add"] / (1.0 + s["s_reactive"] / (s["s_reflective"] + 1e-3)),
        "F3_threshold_theta1_scale0.5": s["s_add"] * sig((s["s_reflective"] - 1.0) / 0.5),
    }
    X = np.column_stack([np.log(s["s_add"] + EPS), s["share_reactive"]])
    low_reflective = s["s_reflective"] <= np.quantile(s["s_reflective"], 1 / 3)
    out: dict[str, Any] = {}
    for name, score in forms.items():
        expo = np.log(np.clip(STAGE2_BETA * score / np.median(score), 1e-9, 50000.0))
        b, _ = ols_hc1(X, expo)
        bl, _ = ols_hc1(X[low_reflective], expo[low_reflective])
        out[name] = {"b_log_s_add": float(b[1]), "b_share_reactive": float(b[2]),
                     "low_reflective_third": {"b_log_s_add": float(bl[1]), "b_share_reactive": float(bl[2])}}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="data/processed/part_2.parquet")
    ap.add_argument("--ranker", default="data/processed/phase3_full/ranker")
    ap.add_argument("--diagnostic", default="data/processed/phase4/ranker_predictions/diagnostic.parquet")
    ap.add_argument("--out", default="data/processed/phase5_extra/observational_check")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    np.random.seed(1337)

    df = pd.read_parquet(ROOT / args.part)
    df = add_labels(df, iffy_path=ROOT / "data/labels/iffy_plus.csv", mainstream_path=ROOT / "data/labels/mainstream_domains.txt")
    ranker, scaler, meta = load_ranker(ROOT / args.ranker)
    logger.info("loaded %s rows=%d; ranker trained on n=%s", args.part, len(df), meta.get("metrics", {}).get("n_train"))

    results: dict[str, Any] = {"meta": {"part": args.part, "ranker": args.ranker, "n_rows": int(len(df)),
                                         "outcome": "log view_count", "se": "HC1"}}
    for sample_name, mask in (("originals", df["is_original"].to_numpy().astype(bool)),
                              ("all_tweets", np.ones(len(df), dtype=bool))):
        sub = df[mask & df["view_count"].notna().to_numpy() & (df["view_count"].to_numpy(dtype=float) > 0)].reset_index(drop=True)
        probs = _seed_probs(sub, ranker, scaler)
        block = _observed_block(sub, probs)
        results[sample_name] = block
        for spec in ("baseline", "follower_control", "day_fixed_effects", "day_fe_follower_control", "low_reflective_third"):
            r = block[spec]
            logger.info("%-10s %-26s n=%7d  b1(log S_add)=%+.3f (%.3f)  b2(share_reactive)=%+.3f (%.3f)",
                        sample_name, spec, r["n"], r["log_s_add"]["coef"], r["log_s_add"]["se"],
                        r["share_reactive"]["coef"], r["share_reactive"]["se"])
        if "labeled_subset" in block:
            L = block["labeled_subset"]
            for spec in ("credibility_given_score", "credibility_given_score_and_followers"):
                r = L[spec]
                logger.info("%-10s labeled (%d low / %d high) raw gap=%+.3f  %s: low_cred=%+.3f (%.3f)  b2=%+.3f (%.3f)",
                            sample_name, L["n_low"], L["n_high"], L["raw_gap_log_views"], spec,
                            r["low_credibility"]["coef"], r["low_credibility"]["se"], r["share_reactive"]["coef"], r["share_reactive"]["se"])

    results["simulator_benchmarks"] = _simulator_benchmarks(pd.read_parquet(ROOT / args.diagnostic))
    for k, v in results["simulator_benchmarks"].items():
        logger.info("benchmark %-30s b1=%+.3f b2=%+.3f | low-reflective third b1=%+.3f b2=%+.3f", k, v["b_log_s_add"],
                    v["b_share_reactive"], v["low_reflective_third"]["b_log_s_add"], v["low_reflective_third"]["b_share_reactive"])

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    logger.info("wrote %s", out_dir / "results.json")


if __name__ == "__main__":
    main()
