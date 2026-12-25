"""Build the stress-test datasets under data/stress/.

Run from jigsaw-project/code:
    python experiments/build_stress_datasets.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jigsaw.stress import build_all  # noqa: E402

if __name__ == "__main__":
    build_all(ROOT / "data" / "stress")
