# Wafer Defect Benchmark Summary

Leakage guardrails:
- Main classifier uses only the 8 defect labels and excludes `none` plus empty labels.
- Splits are built with `StratifiedGroupKFold` on `lotName` using seed `42`.
- Saved metadata confirms zero lot overlap across train/val/test.
- Hybrid stacking uses out-of-fold CNN probabilities on the train split to avoid in-sample meta-feature leakage.

What improved:
- Scratch recall improved most with `SmallCNN64OOF` (0.803 vs RandomForest 0.605). Skeleton-based line features plus CNN confidence helped reduce Scratch confusion with Loc and Edge-Loc.
- Loc recall peaked with `HybridRandomForestOOF` (0.815 vs RandomForest 0.766). Center-distance channels together with centroid and radial tabular features helped small localized defects.
- Edge-Loc recall peaked with `ExtraTrees` (0.911 vs RandomForest 0.878). Edge-distance channels plus radial handcrafted features reduced confusion with Edge-Ring.

What did not improve cleanly:
- CNN-only performance can still trail the hybrid model even after adding distance channels; OOF stacking is stricter and can be less optimistic than in-sample stacking.
- Near-full and Donut remain data-limited, so better minority-class recall is harder to buy with architecture changes alone.

Validation-selected best model: `HybridRandomForestOOF`.