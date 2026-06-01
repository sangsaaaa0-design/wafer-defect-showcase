from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wafer_defect_pipeline.constants import DEFAULT_ARTIFACT_ROOT, DEFAULT_INPUT_PATH, SEED
from wafer_defect_pipeline.preprocessing import build_preprocessed_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess the 8-class LSWMD wafer defect subset.")
    parser.add_argument("--input-path", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--artifact-root", type=Path, default=DEFAULT_ARTIFACT_ROOT)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset = build_preprocessed_dataset(
        input_path=args.input_path,
        artifact_root=args.artifact_root,
        image_size=args.image_size,
        seed=args.seed,
    )
    print(
        f"Saved {len(dataset.metadata)} wafers, {dataset.images.shape} tensors, "
        f"and {dataset.features.shape[1]} handcrafted features to {args.artifact_root}",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
