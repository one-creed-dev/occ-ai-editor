"""Unit tests for v7.0 All-Department Screening Room & Shot-Locked Colorist DI."""

from __future__ import annotations

import numpy as np

from core.layer_pipeline import colorist_auto_exposure_bw_di


def test_colorist_lock_per_shot_eliminates_mid_clip_exposure_jumps() -> None:
    """When `lock_per_shot=True`, a mid-shot brightness shift must NOT cause a discontinuous exposure jump."""
    # Build a 12-frame clip that shifts smoothly from dark S-Log3-like grey (0.14) to slightly brighter (0.28)
    frames: list[np.ndarray] = []
    for i in range(12):
        base_val = int(round((0.14 + 0.012 * i) * 255))
        img = np.full((64, 96, 3), base_val, dtype=np.uint8)
        # Add highlight square so p92 > p50
        img[10:25, 10:35, :] = min(255, base_val + 90)
        frames.append(img)

    out, metrics = colorist_auto_exposure_bw_di(frames, lock_per_shot=True, film_grain=0.0)
    assert len(out) == len(frames)
    assert metrics["lock_per_shot"] is True

    # Verify adjacent frame luma jumps remain strictly smooth (< 0.05/frame, zero binary regime flip!)
    means = [float(f.mean()) / 255.0 for f in out]
    max_step = max(abs(means[i] - means[i - 1]) for i in range(1, len(means)))
    assert max_step < 0.05, f"Unexpected mid-shot exposure jump: max_step={max_step:.4f}, means={means}"
