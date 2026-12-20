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


def test_clean_native_occ_timeline_purges_legacy_overlays() -> None:
    """Native OCC timeline must strip all legacy Runway_Kling / Gemini overlay clips."""
    from nodes.creative_edit.showdown import build_clean_native_occ_timeline
    from nodes.creative_edit.timeline import OCCTimeline, TimelineClip

    tl = OCCTimeline(
        timeline_id="tl_test",
        project_id="test_proj",
        duration_ms=10000,
        clips=[
            TimelineClip(clip_uid="tl_020", name="Tex", filename="C0438.MP4", lane=3, timeline_start_ms=0, timeline_end_ms=5000),
            TimelineClip(clip_uid="tl_061", name="OldGlass", filename="Runway_Kling 3_0 Pro.mp4", lane=6, timeline_start_ms=1000, timeline_end_ms=2000),
            TimelineClip(clip_uid="tl_062", name="OldSkull", filename="Runway_Gemini.png", lane=6, timeline_start_ms=2000, timeline_end_ms=3000),
            TimelineClip(clip_uid="tl_071", name="OldSky", filename="Runway_Gemini.png", lane=7, timeline_start_ms=5000, timeline_end_ms=10000),
        ],
    )
    clean = build_clean_native_occ_timeline(tl)
    uids = {c.clip_uid for c in clean.clips}
    assert uids == {"tl_020"}


def test_matte_grid_46_54_proportions() -> None:
    """0:21 matte grid top/bottom split defaults to 46%/54% to trim dead black top space."""
    from nodes.vfx_foundry.matte_grid import _compute_panel_rect

    _, y0_top, _, y1_top = _compute_panel_rect("left_top", 1280, 720, gutter_px=6, right_split_ratio=0.37, top_split_ratio=0.46)
    _, y0_bot, _, y1_bot = _compute_panel_rect("left_bottom", 1280, 720, gutter_px=6, right_split_ratio=0.37, top_split_ratio=0.46)
    assert y0_top == 0
    assert abs((y1_top - y0_top) / 720.0 - 0.456) < 0.02
    assert y0_bot - y1_top == 6
    assert y1_bot == 720

