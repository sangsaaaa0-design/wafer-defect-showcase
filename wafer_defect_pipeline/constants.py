from pathlib import Path

SEED = 42
TARGET_LABELS = [
    "Center",
    "Donut",
    "Edge-Loc",
    "Edge-Ring",
    "Loc",
    "Random",
    "Scratch",
    "Near-full",
]
LABEL_TO_INDEX = {label: index for index, label in enumerate(TARGET_LABELS)}
INDEX_TO_LABEL = {index: label for label, index in LABEL_TO_INDEX.items()}

DEFAULT_INPUT_PATH = Path("LSWMD.pkl")
DEFAULT_ARTIFACT_ROOT = Path("artifacts")
DEFAULT_REPORT_ROOT = Path("reports")

SPLIT_ORDER = ["train", "val", "test"]
SPLIT_TO_INDEX = {split: index for index, split in enumerate(SPLIT_ORDER)}
