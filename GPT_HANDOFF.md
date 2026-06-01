# GPT Handoff

Use this file when handing the bundle to another GPT for documentation work.

## Project

- Task: reproducible wafer-map defect classification on the 8-class LSWMD subset
- Classes: `Center`, `Donut`, `Edge-Loc`, `Edge-Ring`, `Loc`, `Random`, `Scratch`, `Near-full`
- Leakage rule: split by `lotName`, never random wafer-level split
- Seed: `42`
- Main exclusion: do not include `none` or empty labels in the main classifier

## Final Model

- Selected model: `HybridRandomForestOOF`
- Test accuracy: `0.9248`
- Test macro F1: `0.9022`
- Validation model selection is saved in `reports/selection_summary.json`

## What Changed Late In The Project

- Added skeleton-based handcrafted features to better capture `Scratch`
- Expanded image tensors from 2 channels to 4 channels:
  - `valid_mask`
  - `defect_mask`
  - `edge_distance`
  - `center_distance`
- Replaced optimistic in-sample stacking with stricter OOF CNN probability stacking
- Final hybrid uses tabular features + OOF CNN probabilities

## Important Interpretation Notes

- The stricter OOF pipeline is the one to describe as the final trustworthy benchmark
- An earlier in-sample hybrid scored slightly higher accuracy, but it is not the preferred final method
- `Scratch` improves strongly with line-aware features and CNN confidence
- `Loc` improves with center-distance and centroid/radial geometry features
- `Edge-Loc` improves, but the best single recall for that class can still come from a non-hybrid tree baseline
- `Donut` and `Near-full` remain data-limited classes

## Files To Ground On

- Main results table: `reports/experiment_results.csv`
- Human summary: `reports/summary.md`
- Final selection metadata: `reports/selection_summary.json`
- Split metadata and leakage check: `artifacts/processed/preprocess_summary.json`
- Sample metadata: `artifacts/processed/metadata.csv`
- Final hybrid checkpoint: `artifacts/models/hybrid_random_forest.joblib`
- OOF CNN summary: `artifacts/models/small_cnn_oof/ensemble_summary.json`

## If You Are Writing Documentation

- Be explicit that the benchmark is lot-based and leakage-aware
- State that the 8-class subset excludes `none` and unlabeled wafers
- Prefer the final OOF hybrid numbers over any earlier experiment
- Mention both overall metrics and class-specific behavior for `Scratch`, `Loc`, and `Edge-Loc`
- Do not claim results beyond the saved artifacts in this folder
