from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

import analysis.run_operating_curve as oc
from analysis.run_phase4 import _load_config
from ranker.scoring import make_default_configs, make_robustness_configs
from simulation.ablation import run_ablation

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "experiment_phase4.yaml"
OUT_DIR = ROOT / "data" / "processed" / "fixed_exposure_share"
BOOTSTRAP_ITERATIONS = 1000


def _low_share(exposure: np.ndarray, low_idx: np.ndarray, high_idx: np.ndarray) -> float:
    low, high = exposure[low_idx].mean(), exposure[high_idx].mean()
    return float(low / (low + high))


def run(config_path: Path, out_dir: Path, bootstrap_iterations: int) -> dict[str, Any]:
    cfg = _load_config(config_path)
    seed = int(cfg["random_seed"])
    setup = oc._build_shared_setup(cfg, seed, {})
    configs = {**make_default_configs(), **make_robustness_configs()}

    exposure: dict[str, np.ndarray] = {}
    labels: np.ndarray | None = None
    for regime, scoring_config in configs.items():
        result = run_ablation(
            seeds=setup.seeds,
            user_pool=setup.user_pool,
            ranker=setup.model,
            scaler=setup.scaler,
            scoring_configs={regime: scoring_config},
            sim_config=setup.sim_cfg,
            n_replicates=oc.N_REPLICATES,
            diurnal_weights=setup.diurnal,
        )
        per_cascade = result.per_cascade.groupby("cascade_id")["total_exposures"].mean().sort_index()
        exposure[regime] = per_cascade.to_numpy()
        if labels is None:
            labels = setup.label_lookup.iloc[per_cascade.index.to_numpy()].to_numpy()

    low_idx = np.where(labels == oc.LOW)[0]
    high_idx = np.where(labels == oc.HIGH)[0]
    rng = np.random.default_rng(seed)
    draws = [
        (rng.choice(low_idx, low_idx.size), rng.choice(high_idx, high_idx.size))
        for _ in range(bootstrap_iterations)
    ]

    base = _low_share(exposure["additive"], low_idx, high_idx)
    out: dict[str, Any] = {}
    for regime, values in exposure.items():
        if regime == "additive":
            continue
        point = 100.0 * (_low_share(values, low_idx, high_idx) / base - 1.0)
        boots = np.array(
            [
                100.0 * (_low_share(values, a, b) / _low_share(exposure["additive"], a, b) - 1.0)
                for a, b in draws
            ]
        )
        ci_low, ci_high = np.percentile(boots, [2.5, 97.5])
        out[regime] = {
            "low_share_change_pct": float(point),
            "se": float(boots.std(ddof=1)),
            "ci95": [float(ci_low), float(ci_high)],
        }
        logger.info("%-22s %+.2f%% (s.e. %.2f)", regime, point, out[regime]["se"])

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--bootstrap-iterations", type=int, default=BOOTSTRAP_ITERATIONS)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run(args.config, args.out_dir, args.bootstrap_iterations)


if __name__ == "__main__":
    main()
