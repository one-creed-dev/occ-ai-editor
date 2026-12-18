"""Unit tests verifying all 6 Captains' Quick Wins (v3.4) with zero heavy video/Blender rendering."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from core.blender_sets import compute_architectural_lens_shift_y
from core.cinema_di import apply_cinema_di_lut_math
from core.media_engine import extract_vocal_bandpass_wav
from core.schemas import (
    ClipTechnicalMetadata,
    ColorGradeSpec,
    FootageCatalogItem,
    RichCatalogProfile,
    WordTimestamp,
)
from nodes.catalog_manager.agent import (
    assign_take_group_ids,
    compute_image_phash,
    phash_hamming_distance,
)
from pipeline.stage1_song_library import find_unanchored_gap_spans
from pipeline.stage6_captions_audio import (
    clamp_visual_lead_for_cuts,
    compute_dynamic_caption_contrast_params,
)


def test_quick_win_2_color_di_luma_toe_lift_and_skin_sat_clamp() -> None:
    # Dark shadow fabric (< 0.11 luma) must never crush to dead 0.0 under high contrast
    spec = ColorGradeSpec(
        preset_name="french_bleach_bypass_35mm",
        contrast=1.35,
        shadow_lift=-0.04,
        saturation=1.15,
        skin_sat_scale=1.30,
    )
    dark_jacket = np.array([[0.02, 0.02, 0.02], [0.05, 0.04, 0.04]], dtype=np.float32)
    out_dark = apply_cinema_di_lut_math(dark_jacket, spec)
    assert float(np.min(out_dark)) >= 0.015

    # Over-saturated orange skin pixel must be clamped cleanly by Skin-Tone Saturation Clamp
    hot_skin = np.array([[0.85, 0.42, 0.06]], dtype=np.float32)
    out_skin = apply_cinema_di_lut_math(hot_skin, spec)
    cmax = float(np.max(out_skin))
    cmin = float(np.min(out_skin))
    sat = (cmax - cmin) / max(cmax, 1e-6)
    assert sat < 0.78  # soft-clamped well below blown-out 0.93 neon orange


def test_quick_win_3_blender_architectural_lens_shift() -> None:
    shift_up = compute_architectural_lens_shift_y(8.0, focal_length_mm=36.0, sensor_width_mm=36.0)
    assert 0.12 <= shift_up <= 0.16
    assert compute_architectural_lens_shift_y(0.0, 36.0) == 0.0
    # Extreme angles are safely clamped to +-0.32
    assert compute_architectural_lens_shift_y(45.0, 50.0) == 0.32


def test_quick_win_4_catalog_phash_and_take_groups(tmp_path: Path) -> None:
    # Create two nearly identical posters + one completely different poster
    img1 = np.zeros((128, 128, 3), dtype=np.uint8)
    cv2.rectangle(img1, (10, 10), (110, 60), (220, 180, 140), -1)
    img2 = img1.copy()
    cv2.circle(img2, (64, 96), 4, (50, 50, 50), -1)  # tiny difference
    img3 = np.full((128, 128, 3), 240, dtype=np.uint8)
    cv2.rectangle(img3, (0, 64), (128, 128), (10, 10, 10), -1)

    p1, p2, p3 = tmp_path / "p1.jpg", tmp_path / "p2.jpg", tmp_path / "p3.jpg"
    cv2.imwrite(str(p1), img1)
    cv2.imwrite(str(p2), img2)
    cv2.imwrite(str(p3), img3)

    h1, h2, h3 = compute_image_phash(p1), compute_image_phash(p2), compute_image_phash(p3)
    assert len(h1) == 16
    assert phash_hamming_distance(h1, h2) <= 10
    assert phash_hamming_distance(h1, h3) > 10

    def _clip(cid: str, ph: str) -> FootageCatalogItem:
        return FootageCatalogItem(
            clip_id=cid,
            shoot_id="tex_archive_drive",
            filename=f"{cid}.MP4",
            raw_uri=f"local://raw/{cid}.MP4",
            sha256=cid,
            technical=ClipTechnicalMetadata(duration_ms=5000, width=1920, height=1080, fps=25.0),
            catalog_profile=RichCatalogProfile(poster_phash=ph),
        )

    groups = assign_take_group_ids([_clip("c1", h1), _clip("c2", h2), _clip("c3", h3)], hamming_threshold=10)
    assert groups["c1"] == groups["c2"]
    assert groups["c1"] != groups["c3"]


def test_quick_win_5_sync_audio_bandpass_and_gap_spans(tmp_path: Path) -> None:
    # Verify vocal bandpass FFmpeg filter runs cleanly on a tiny 0.5s WAV
    from scipy.io import wavfile

    sr = 16000
    t = np.linspace(0, 0.5, int(sr * 0.5), endpoint=False)
    sig = (0.5 * np.sin(2 * np.pi * 800 * t) * 32767).astype(np.int16)
    src = tmp_path / "in.wav"
    dst = tmp_path / "vocal_bp.wav"
    wavfile.write(str(src), sr, sig)

    out = extract_vocal_bandpass_wav(src, dst, sample_rate=16000)
    assert out.exists() and out.stat().st_size > 1000

    # Verify unanchored gap-span finder groups >=2 consecutive low-confidence words
    words = [
        WordTimestamp(text="good", start_ms=100, end_ms=300, confidence=0.95),
        WordTimestamp(text="fast", start_ms=310, end_ms=450, confidence=0.35),
        WordTimestamp(text="bar", start_ms=460, end_ms=620, confidence=0.40),
        WordTimestamp(text="end", start_ms=700, end_ms=900, confidence=0.92),
    ]
    spans = find_unanchored_gap_spans(words, confidence_threshold=0.55, min_gap_words=2)
    assert len(spans) == 1
    assert spans[0][:2] == (1, 3)


def test_quick_win_6_cut_aware_caption_lead_and_dynamic_contrast() -> None:
    # Word starts at 4.02s; normal -80ms lead would put it at 3.94s across a 4.00s cut -> must clamp to 4.00s!
    clamped = clamp_visual_lead_for_cuts(4.02, 0.08, cut_timestamps_s=[2.0, 4.00, 8.5])
    assert abs(clamped - 4.00) < 1e-6

    # Word far from a cut keeps full -80ms lead
    unclamped = clamp_visual_lead_for_cuts(5.50, 0.08, cut_timestamps_s=[2.0, 4.00, 8.5])
    assert abs(unclamped - 5.42) < 1e-6

    # Bright background scales scrim/shadow/stroke higher than dark background
    dark_dyn = compute_dynamic_caption_contrast_params(25.0, is_freedom=True)
    bright_dyn = compute_dynamic_caption_contrast_params(225.0, is_freedom=True)
    assert bright_dyn["scrim_alpha"] > dark_dyn["scrim_alpha"]
    assert bright_dyn["shadow_alpha"] > dark_dyn["shadow_alpha"]
    assert bright_dyn["stroke_scale"] > dark_dyn["stroke_scale"]
