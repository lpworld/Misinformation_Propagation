# Replication Package

Code, configurations, and a data sample for the paper *Why Does Misinformation Propagate Faster? An Algorithmic Perspective on X*.

## Directory

```
ranker/        Ranker: features, MaskNet architecture, training, and the scoring rules
simulation/    Cascade simulator: user population, seed tweets, calibration, event model, comparison of scoring rules
analysis/      Entry points (run_*.py) and shared analysis modules
configs/       Experiment configurations (demonstration scale and full scale)
tests/         Unit tests
data/
  labels/      Iffy+ list, list of mainstream outlets, NRC emotion lexicon
  processed/   part_sample.parquet, a sample of 30,000 tweets
reports/       Analysis plans of Stage 2; the scripts write their reports and figures here
```

## Running Environment

- Python 3.10 to 3.12.
- Install the package and its dependencies from the package root with `pip install -e .`, and install `pytest` to run the unit tests.
- A CPU is sufficient for the demonstration. The full-scale runs are faster on a CUDA GPU.
- `analysis/run_claim_label_validation.py` calls a large language model through the `anthropic` client (`pip install anthropic`), and it reads `ANTHROPIC_API_KEY` and `LLM_MODEL_ID` from the environment.

## Running Instructions

Run every command from the package root. All entry points set their random seeds (default 1337).

### Demonstration on the Bundled Sample

```
python -m analysis.run_phase2 --config configs/experiment_demo_stage1.yaml
python -m analysis.run_phase4 --config configs/experiment_demo_stage2.yaml
pytest tests/
```

The first command trains a small ranker on the sample, simulates cascades, and writes the Stage 1 validation to `data/processed/demo_stage1/` and `reports/demo_stage1_report.md`. The second command loads that ranker, applies the credibility labels, and writes the Stage 2 hypothesis test to `data/processed/demo_stage2/` and `reports/demo_stage2_report.md`. Both commands finish within a minute.

### Full Scale

Download the USC X 2024 U.S. Election Dataset from `https://github.com/sinking8/usc-x-24-us-election` and place its chunks under `data/raw/usc-x-24/`. Then run the commands in the order below.

| Step | Command | Result in the paper |
|---|---|---|
| 1 | `python -m analysis.run_phase1` | Parsed corpus |
| 2 | `python -m analysis.run_phase3 --config configs/experiment_phase3_full.yaml` | Trained ranker |
| 3 | `python -m analysis.run_phase3_sim` | Calibration and Stage 1 validation (Section 6.1) |
| 4 | `python -m analysis.run_phase4` | Change in the credibility gap (Section 6.2) |
| 5 | `python -m analysis.run_fixed_exposure_share` | Low-credibility share at fixed exposure (Section 6.2) |
| 6 | `python -m analysis.run_weight_space_search` and `python -m analysis.run_xai2026_weight_point` | Re-weighting (Section 6.3) |
| 7 | `python -m analysis.run_ranker_diagnostic` and `python -m analysis.run_mechanism_metrics` | Predicted engagement and gate values (Section 6.4) |
| 8 | `python -m analysis.run_reactive_gate` and `python -m analysis.run_ratio_level_decomposition` | Alternative explanations (Section 6.4) |
| 9 | `python -m analysis.run_phase5` | Robustness Checks 1 to 4 |
| 10 | `python -m analysis.run_phase5_extra` and `python -m analysis.run_rb3b_only` | Robustness Checks 5 to 7 |
| 11 | `python -m analysis.run_feature_subset_sweep` and `python -m analysis.run_model_class_sweep` | Robustness Check 8 |
| 12 | `python -m analysis.run_hyperparam_sensitivity` | Robustness Check 9 |
| 13 | `python -m analysis.run_observational_check` | Exposure against impressions (Section 6.1) |
| 14 | `python -m analysis.run_operating_curve`, `python -m analysis.run_engagement_cost`, and `python -m analysis.run_unlabeled_collateral` | Benefit and engagement cost (Section 7.1) |
| 15 | `python -m analysis.run_claim_label_validation` and `python -m analysis.run_solution_validation` | Validation of the gate (Section 7.2) |
| 16 | `python -m analysis.run_stronger_solution` and `python -m analysis.run_community_notes_probe` | Stronger rules and Community Notes (Online Appendix V) |
| 17 | `python -m analysis.run_claim_level_solution`, `python -m analysis.run_content_gate_frontier`, and `python -m analysis.run_composed_propagation` | Content gate (Online Appendix V) |
| 18 | `python -m analysis.make_figures` | Figures |

Each script reads its configuration from `configs/` by default and writes its outputs under `data/processed/` and `reports/`.
