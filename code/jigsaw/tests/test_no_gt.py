"""Guard: the solver core must not read ground truth or reference images."""

import re
from pathlib import Path

CORE = [
    "io.py",
    "compat.py",
    "assemble.py",
    "improve.py",
    "lp_solver.py",
    "learned.py",
    "features_v2.py",
    "global_opt.py",
    "vfm_dinov2.py",
    "vlm_arbiter.py",
    "outpaint.py",
    "seam_net.py",
]


def _strip_docstrings(text: str) -> str:
    # The core modules mention the forbidden paths only in module docstrings.
    return re.sub(r'""".*?"""', "", text, flags=re.S)


def test_core_modules_do_not_reference_gt_or_references():
    root = Path(__file__).resolve().parents[1]
    for name in CORE:
        text = _strip_docstrings((root / name).read_text(encoding="utf-8"))
        assert "ground_truth.csv" not in text, name
        assert "load_ground_truth" not in text, name
        assert "references/" not in text, name
        assert "from .evaluate" not in text, name
