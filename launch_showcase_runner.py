from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def resolve_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def resolve_batch(root: Path) -> Path:
    candidates = [
        root / "run_showcase.bat",
        root.parent / "run_showcase.bat",
        root / "_internal" / "run_showcase.bat",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Could not find run_showcase.bat in {root}, {root / '_internal'}, or {root.parent}"
    )


def main() -> int:
    root = resolve_root()
    batch_path = resolve_batch(root)

    os.chdir(batch_path.parent)
    process = subprocess.Popen(["cmd", "/c", str(batch_path)], cwd=str(batch_path.parent), shell=False)
    return int(process.wait())


if __name__ == "__main__":
    raise SystemExit(main())
