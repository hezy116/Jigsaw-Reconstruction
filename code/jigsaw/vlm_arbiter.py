"""Uncertainty-gated DeepSeek Vision VLM semantic arbiter & feedback re-solver.

Reads ANTHROPIC_AUTH_TOKEN and ANTHROPIC_BASE_URL from environment variables or
``C:\\Users\\T14\\.claude\\settings.json`` at runtime. Never hardcodes or logs keys.
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .compat import CompatMatrices
from .global_opt import solve_hybrid_v2

LABELS = ["A", "B", "C", "D"]
DEFAULT_SETTINGS_PATH = Path(r"C:\Users\T14\.claude\settings.json")


@dataclass
class VLMArbiterResult:
    assignment: dict[int, tuple[int, int]]
    triggered: bool
    best_label: str
    confidence: str
    bad_seams: list[tuple[int, int, str]]
    cyclic_issue: str
    reason: str
    latency_s: float
    used_resolve: bool


def load_deepseek_config(settings_path: Path | None = None) -> tuple[str, str, str]:
    """Load (api_key, base_url, model) from env or settings.json."""
    token = os.environ.get("ANTHROPIC_AUTH_TOKEN", "")
    base_url = os.environ.get("ANTHROPIC_BASE_URL", "")
    model = os.environ.get("DEEPSEEK_VLM_MODEL", "deepseek-flash")

    cfg_path = settings_path or DEFAULT_SETTINGS_PATH
    if (not token or not base_url) and cfg_path.exists():
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        env = data.get("env", {})
        token = token or env.get("ANTHROPIC_AUTH_TOKEN", "")
        base_url = base_url or env.get("ANTHROPIC_BASE_URL", "https://api.deepseek.com/anthropic")
    if not token:
        raise RuntimeError("Missing ANTHROPIC_AUTH_TOKEN for DeepSeek VLM.")
    return token, base_url.rstrip("/"), model


def render_grid_rgb(
    images: np.ndarray,
    piece_ids: list[int],
    assignment: dict[int, tuple[int, int]],
    rows: int,
    cols: int,
) -> np.ndarray:
    """Render an RGB uint8 puzzle reconstruction from piece images + assignment."""
    ph, pw = images.shape[1], images.shape[2]
    canvas = np.zeros((rows * ph, cols * pw, 3), dtype=np.uint8)
    idx = {pid: i for i, pid in enumerate(piece_ids)}
    for pid, (r, c) in assignment.items():
        canvas[r * ph : (r + 1) * ph, c * pw : (c + 1) * pw] = images[idx[pid]]
    return canvas


def render_candidate_sheet(
    images: np.ndarray,
    piece_ids: list[int],
    candidates: list[dict[int, tuple[int, int]]],
    rows: int,
    cols: int,
    panel_max_side: int = 480,
) -> np.ndarray:
    """Render up to 4 candidate reconstructions into a 2x2 labeled contact sheet."""
    cands = candidates[:4]
    panels = []
    for k, assign in enumerate(cands):
        rgb = render_grid_rgb(images, piece_ids, assign, rows, cols)
        h, w = rgb.shape[:2]
        scale = min(1.0, panel_max_side / max(h, w))
        nh, nw = max(32, int(round(h * scale))), max(32, int(round(w * scale)))
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)

        # Add clean outer margin with label and row/col tick indices
        pad_top, pad_left, pad_bot, pad_right = 28, 24, 8, 8
        panel = np.full((nh + pad_top + pad_bot, nw + pad_left + pad_right, 3), 245, dtype=np.uint8)
        panel[pad_top : pad_top + nh, pad_left : pad_left + nw] = resized

        cv2.putText(
            panel,
            f"Candidate {LABELS[k]}",
            (pad_left, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (20, 20, 20),
            2,
            cv2.LINE_AA,
        )
        # Subtle column ticks along top edge, row ticks along left edge
        cw = nw / cols
        rh = nh / rows
        for c_idx in range(cols):
            cx = int(pad_left + (c_idx + 0.35) * cw)
            cv2.putText(panel, str(c_idx), (cx, pad_top - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (90, 90, 90), 1)
        for r_idx in range(rows):
            ry = int(pad_top + (r_idx + 0.6) * rh)
            cv2.putText(panel, str(r_idx), (3, ry), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (90, 90, 90), 1)
        panels.append(panel)

    while len(panels) < 4:
        panels.append(np.full_like(panels[0], 245))

    max_h = max(p.shape[0] for p in panels)
    max_w = max(p.shape[1] for p in panels)
    norm_panels = []
    for p in panels:
        if p.shape[0] == max_h and p.shape[1] == max_w:
            norm_panels.append(p)
        else:
            pad = np.full((max_h, max_w, 3), 245, dtype=np.uint8)
            pad[: p.shape[0], : p.shape[1]] = p
            norm_panels.append(pad)

    top_row = np.hstack([norm_panels[0], norm_panels[1]])
    bot_row = np.hstack([norm_panels[2], norm_panels[3]])
    return np.vstack([top_row, bot_row])


def parse_vlm_json(text: str, n_cands: int = 4) -> dict[str, Any]:
    """Robustly extract structured arbitration JSON from VLM text output."""
    default = {
        "best_label": "A",
        "confidence": "low",
        "cyclic_shift_issue": "none",
        "bad_seams": [],
        "reason": "fallback",
    }
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return default
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return default
    valid_labels = LABELS[:n_cands]
    lbl = str(obj.get("best_label", "A")).strip().upper()
    if lbl not in valid_labels:
        lbl = "A"
    conf = str(obj.get("confidence", "medium")).strip().lower()
    if conf not in ("high", "medium", "low"):
        conf = "medium"
    seams = []
    for item in obj.get("bad_seams", []) or []:
        if isinstance(item, (list, tuple)) and len(item) >= 3:
            try:
                r, c = int(item[0]), int(item[1])
                d = str(item[2]).strip().lower()
                if d in ("right", "down"):
                    seams.append((r, c, d))
            except Exception:
                continue
    return {
        "best_label": lbl,
        "confidence": conf,
        "cyclic_shift_issue": str(obj.get("cyclic_shift_issue", "none")).lower(),
        "bad_seams": seams[:4],
        "reason": str(obj.get("reason", ""))[:200],
    }


def call_deepseek_vision(
    sheet_rgb: np.ndarray,
    rows: int,
    cols: int,
    n_cands: int,
    *,
    settings_path: Path | None = None,
    timeout: int = 90,
) -> tuple[dict[str, Any], float]:
    """Send 2x2 candidate contact sheet to DeepSeek Vision via Anthropic endpoint."""
    token, base_url, model = load_deepseek_config(settings_path)
    bgr = cv2.cvtColor(sheet_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    valid_labels = ", ".join(LABELS[:n_cands])
    prompt = (
        f"You are judging {n_cands} candidate jigsaw reconstructions ({valid_labels}) of a {rows}x{cols} grid image.\n"
        "Look closely at:\n"
        "1. Global semantic coherence (sky/ceilings at top, ground/water at bottom, faces/buildings/text upright & continuous).\n"
        "2. Cyclic wrap-around errors (e.g., left edge of the artwork wrapped onto the right side).\n"
        "3. Disrupted local seams (use the subtle row 0..{r} and col 0..{c} ticks).\n\n"
        "Respond ONLY with a single JSON object (no extra text):\n"
        "{\n"
        f'  "best_label": "{LABELS[0]}",\n'
        '  "confidence": "high|medium|low",\n'
        '  "cyclic_shift_issue": "none|horizontal|vertical|both",\n'
        '  "bad_seams": [[row, col, "right"|"down"]],\n'
        '  "reason": "brief 1-sentence visual justification"\n'
        "}"
    ).replace("{r}", str(rows - 1)).replace("{c}", str(cols - 1))

    payload = {
        "model": model,
        "max_tokens": 1024,
        "thinking": {"type": "disabled"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/jpeg", "data": b64},
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    }

    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{base_url}/v1/messages",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "x-api-key": token,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0

    text_parts = [b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"]
    parsed = parse_vlm_json("\n".join(text_parts), n_cands=n_cands)
    return parsed, dt


def arbitrate_and_refine(
    images: np.ndarray,
    C: CompatMatrices,
    candidates: list[dict[int, tuple[int, int]]],
    uncertainty: dict[str, float | bool],
    rows: int,
    cols: int,
    *,
    gate_ptr: float = 0.04,
    gate_mut: float = 0.10,
    gate_gap: float = 0.0,
    unary: np.ndarray | None = None,
    unary_weight: float = 0.0,
    seam_penalty_factor: float = 2.5,
    settings_path: Path | None = None,
) -> VLMArbiterResult:
    """Gate on uncertainty; if triggered, call DeepSeek VLM and optionally re-solve."""
    ptr_rate = float(uncertainty.get("pointer_viol_rate", 0.0))
    mut_rate = float(uncertainty.get("mutual_viol_rate", 0.0))
    top2_gap = float(uncertainty.get("top2_energy_gap", 999.0))

    if ptr_rate <= gate_ptr and mut_rate <= gate_mut and top2_gap >= gate_gap:
        return VLMArbiterResult(
            assignment=candidates[0],
            triggered=False,
            best_label="A",
            confidence="high",
            bad_seams=[],
            cyclic_issue="none",
            reason="high_confidence_skip",
            latency_s=0.0,
            used_resolve=False,
        )

    n_cands = min(4, len(candidates))
    sheet = render_candidate_sheet(images, C.piece_ids, candidates[:n_cands], rows, cols)
    try:
        parsed, dt = call_deepseek_vision(sheet, rows, cols, n_cands, settings_path=settings_path)
    except Exception as exc:
        return VLMArbiterResult(
            assignment=candidates[0],
            triggered=True,
            best_label="A",
            confidence="low",
            bad_seams=[],
            cyclic_issue="none",
            reason=f"api_error:{type(exc).__name__}",
            latency_s=0.0,
            used_resolve=False,
        )

    best_idx = LABELS.index(parsed["best_label"])
    # Guard: only switch away from A when VLM confidence is not low
    if best_idx > 0 and parsed["confidence"] == "low":
        chosen = candidates[0]
    else:
        chosen = candidates[best_idx]
    bad_seams = parsed["bad_seams"]

    used_resolve = False
    if bad_seams:
        idx_map = {pid: i for i, pid in enumerate(C.piece_ids)}
        grid = {slot: idx_map[pid] for pid, slot in chosen.items()}
        H_ref = np.asarray(C.H, dtype=np.float64).copy()
        V_ref = np.asarray(C.V, dtype=np.float64).copy()
        changed = False
        for r, c, direction in bad_seams:
            if not (0 <= r < rows and 0 <= c < cols):
                continue
            i = grid.get((r, c))
            if i is None:
                continue
            if direction == "right" and c + 1 < cols:
                j = grid[(r, c + 1)]
                H_ref[i, j] *= seam_penalty_factor
                changed = True
            elif direction == "down" and r + 1 < rows:
                j = grid[(r + 1, c)]
                V_ref[i, j] *= seam_penalty_factor
                changed = True
        if changed:
            C_ref = CompatMatrices(H=H_ref, V=V_ref, piece_ids=list(C.piece_ids), method=f"{C.method}_vlmref")
            re_res = solve_hybrid_v2(C_ref, rows, cols, unary=unary, unary_weight=unary_weight, top_k_candidates=2)
            # Accept re-solve if it lowers pointer violation rate vs VLM chosen
            from .global_opt import compute_uncertainty

            u_chosen = compute_uncertainty(C, chosen, rows, cols)
            u_new = compute_uncertainty(C, re_res.assignment, rows, cols)
            if float(u_new["pointer_viol_rate"]) < float(u_chosen["pointer_viol_rate"]):
                chosen = re_res.assignment
                used_resolve = True

    return VLMArbiterResult(
        assignment=chosen,
        triggered=True,
        best_label=parsed["best_label"],
        confidence=parsed["confidence"],
        bad_seams=bad_seams,
        cyclic_issue=parsed["cyclic_shift_issue"],
        reason=parsed["reason"],
        latency_s=dt,
        used_resolve=used_resolve,
    )
