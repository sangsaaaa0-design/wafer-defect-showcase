# Wafer Defect Benchmark Bundle

This folder collects the final 8-class wafer defect classification deliverables.

## Included

- `scripts/`
  - `preprocess_lswmd.py`
  - `run_wafer_benchmark.py`
- `wafer_defect_pipeline/`
  - preprocessing, feature extraction, training, and evaluation modules
- `artifacts/processed/`
  - saved tensors, metadata, feature names, and image channel names
- `artifacts/models/`
  - `RandomForest`, `ExtraTrees`, `HybridRandomForestOOF`, and `SmallCNN64OOF` checkpoints
- `reports/`
  - experiment tables, confusion matrices, predictions, feature importances, and summary

## Final Benchmark Settings

- split rule: `lotName` group split
- seed: `42`
- classes: `Center`, `Donut`, `Edge-Loc`, `Edge-Ring`, `Loc`, `Random`, `Scratch`, `Near-full`
- selected best model: `HybridRandomForestOOF`
- test result: accuracy `0.9248`, macro F1 `0.9022`

## Run From This Folder

```powershell
py -3.12 -B scripts\preprocess_lswmd.py
py -3.12 -B scripts\run_wafer_benchmark.py
```

## Run The Visual Showcase App

Double-click:

```text
START_HERE.bat
```

The launcher creates a local virtual environment on first run, installs only the app dependencies, and starts a local Streamlit app automatically.

User requirement:
- Install Python 3.12 first.
- No manual `pip install` step is required.

Launch options:
- `START_HERE.bat`: recommended default launcher
- `run_showcase.bat`: direct launcher script
- `exe_launcher\WaferDefectExplorerLauncher.exe`: lightweight Windows launcher that starts the same setup flow

About the launcher EXE:
- It is a lightweight launcher, not a fully self-contained offline app bundle.
- Python 3.12 still needs to be installed on the target PC.
- After that, the EXE starts the same isolated local `.venv` flow as `run_showcase.bat`.

Isolation and compatibility:
- The app uses a private local `.venv` inside this folder, so existing global packages on the PC do not get reused.
- `run_showcase.bat` now checks for Python `3.12` specifically to reduce dependency compatibility risk.
- The launcher also disables user-site package injection to avoid conflicts from previously installed packages.
- If the local environment ever gets corrupted, run `repair_showcase_env.bat` to rebuild it from scratch.

Showcase highlights:
- English-only UI
- Global model selector for `Hybrid`, `RandomForest`, `ExtraTrees`, and `SmallCNN64OOF`
- Wafer Gallery and Wafer Spotlight views
- Lot Explorer with lot-level statistics and confidence trends
- Model Lab with score comparison and confusion analysis
- Pipeline Studio for preprocessing flow, tensor channels, feature engineering, and CNN structure
- Presentation Mode for live demos

## Notes

- The raw `LSWMD.pkl` file is not copied into this bundle.
- By default the scripts look for `LSWMD.pkl` in this folder.
- If the pickle is stored somewhere else, pass `--input-path` explicitly.
- Preprocessed artifacts are already included under `artifacts/processed/`.
- Default output paths inside this bundle are `artifacts/` and `reports/`.
- The showcase app does not require the raw pickle. It runs directly from the saved artifacts in this bundle.
