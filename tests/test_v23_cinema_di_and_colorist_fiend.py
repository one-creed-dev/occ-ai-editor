"""Unit tests for v2.3: Cinema DI engine, 5 French Cinematography styles,
iterative Colorist Fiend multi-pass QC loop, legacy preset aliasing, and /api/transcribe-voice."""

from __future__ import annotations

import wave
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from core.cinema_di import (
    COLOR_ENGINE_VERSION,
    FRENCH_CINEMA_PRESETS,
    analyze_scene_and_adapt_spec,
    apply_cinema_di_to_frame,
    bake_cinema_di_cube_lut,
    resolve_french_preset,
)
from core.config import OCCSettings
from core.schemas import ColorGradeSpec
from nodes.color_grade.qc import run_colorist_fiend_review_loop
from pipeline.api import create_app
from pipeline.stage5_color_grade import COLOR_PRESETS


def _make_synthetic_frame(h: int = 160, w: int = 90, dark: bool = False) -> np.ndarray:
    """Create a synthetic portrait RGB float32 frame with skin tones, midtones, highlights & dark jacket."""
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    y_grad = np.linspace(0.08 if dark else 0.18, 0.28 if dark else 0.52, h, dtype=np.float32)[:, None]
    rgb[..., 0] = y_grad * 0.9
    rgb[..., 1] = y_grad * 0.95
    rgb[..., 2] = y_grad * 1.05
    # Jacket (dark shadow region)
    rgb[int(h * 0.62) :, int(w * 0.15) : int(w * 0.85)] = [0.07, 0.06, 0.05] if dark else [0.16, 0.15, 0.14]
    # Skin tone region (natural melanin-rich / warm I-line skin)
    rgb[int(h * 0.22) : int(h * 0.52), int(w * 0.28) : int(w * 0.72)] = (
        [0.42, 0.30, 0.21] if dark else [0.64, 0.46, 0.34]
    )
    # Specular highlight rim
    rgb[int(h * 0.10) : int(h * 0.18), int(w * 0.35) : int(w * 0.65)] = [0.92, 0.88, 0.82]
    return rgb


def test_five_french_presets_and_legacy_aliases(tmp_path: Path) -> None:
    assert COLOR_ENGINE_VERSION == "v3_french_di_2383"
    assert len(FRENCH_CINEMA_PRESETS) == 5
    expected = {
        "french_nocturne_35mm",
        "french_hard_silver_bw",
        "french_soft_poetic_bw",
        "french_painterly_editorial",
        "french_bleach_bypass",
    }
    assert set(FRENCH_CINEMA_PRESETS.keys()) == expected
    assert set(COLOR_PRESETS.keys()) == expected

    # Legacy alias resolution keeps old saved projects & tests working seamlessly
    assert resolve_french_preset("occ_high_fashion_elusive")[0] == "french_bleach_bypass"
    assert resolve_french_preset("occ_high_contrast_hood")[0] == "french_hard_silver_bw"
    assert resolve_french_preset("occ_warm_cinema")[0] == "french_painterly_editorial"
    assert resolve_french_preset("french_hard_silver_bw")[0] == "french_hard_silver_bw"

    # Bake .cube LUT and apply Cinema DI for every French style
    frame = _make_synthetic_frame()
    for pid, params in COLOR_PRESETS.items():
        spec = ColorGradeSpec(preset_name=pid, **params)
        cube_path = bake_cinema_di_cube_lut(spec, tmp_path / f"{pid}.cube", size=17)
        text = cube_path.read_text(encoding="utf-8")
        assert "LUT_3D_SIZE 17" in text
        graded = apply_cinema_di_to_frame(frame, spec, add_grain=False)
        assert graded.shape == frame.shape
        assert float(graded.min()) >= 0.0 and float(graded.max()) <= 1.0


def test_bw_channel_mixer_produces_monochrome_with_silver_split_tone() -> None:
    frame = _make_synthetic_frame()
    hard_bw_spec = ColorGradeSpec(
        preset_name="french_hard_silver_bw",
        **COLOR_PRESETS["french_hard_silver_bw"],
    )
    soft_bw_spec = ColorGradeSpec(
        preset_name="french_soft_poetic_bw",
        **COLOR_PRESETS["french_soft_poetic_bw"],
    )
    hard_out = apply_cinema_di_to_frame(frame, hard_bw_spec, add_grain=False)
    soft_out = apply_cinema_di_to_frame(frame, soft_bw_spec, add_grain=False)

    # Both B&W looks must be true monochrome (only delicate silver/selenium split toning)
    for out in (hard_out, soft_out):
        max_channel_spread = float(np.mean(np.max(out, axis=-1) - np.min(out, axis=-1)))
        assert max_channel_spread < 0.04

    # Soft Poetic B&W should have a noticeably higher shadow floor than Hard Silver B&W
    assert float(np.percentile(soft_out, 5)) > float(np.percentile(hard_out, 5))


def test_scene_adaptation_protects_dark_scenes_from_crushing() -> None:
    dark_frame = _make_synthetic_frame(dark=True)
    spec = ColorGradeSpec(
        preset_name="french_nocturne_35mm",
        **COLOR_PRESETS["french_nocturne_35mm"],
    )
    adapted, stats = analyze_scene_and_adapt_spec(dark_frame, spec)
    assert stats["subject_p50"] < 0.30
    assert adapted.exposure_ev >= spec.exposure_ev
    assert adapted.shadow_lift >= spec.shadow_lift


def test_colorist_fiend_iterates_when_pass1_fails_scopes(tmp_path: Path) -> None:
    vid_path = tmp_path / "dark_test.mp4"
    writer = cv2.VideoWriter(
        str(vid_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (90, 160),
    )
    dark_rgb = _make_synthetic_frame(dark=True) * 0.35
    dark_bgr = cv2.cvtColor(np.clip(dark_rgb * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    for _ in range(15):
        writer.write(dark_bgr)
    writer.release()

    harsh_spec = ColorGradeSpec(
        preset_name="french_nocturne_35mm",
        exposure_ev=-0.45,
        contrast=1.35,
        saturation=0.92,
        shadow_lift=-0.10,
        black_floor=0.0,
        halation_strength=0.14,
        grain_strength=4.5,
    )
    sheet_out = tmp_path / "qc_out" / "color_qc_contact_sheet.jpg"

    result = run_colorist_fiend_review_loop(
        source_video_path=vid_path,
        initial_spec=harsh_spec,
        style_label="French 35mm Nocturne",
        mood_note="French cinematography nocturnal filmic look",
        contact_sheet_out=sheet_out,
        gemini=None,  # Deterministic scope-only mode (no cloud call in unit tests)
        max_passes=3,
    )

    assert len(result.passes) >= 2
    assert result.contact_sheet_path is not None and result.contact_sheet_path.exists()
    assert (
        result.winning_spec.black_floor > harsh_spec.black_floor
        or result.winning_spec.shadow_lift > harsh_spec.shadow_lift
        or result.winning_spec.exposure_ev > harsh_spec.exposure_ev
    )
    assert result.score >= result.passes[0].score


def test_transcribe_voice_endpoint_validation(tmp_path: Path) -> None:
    cfg = OCCSettings(storage_mode="local", workspace_dir=tmp_path / "ws")
    app = create_app(cfg)
    client = TestClient(app)

    resp_empty = client.post(
        "/api/transcribe-voice",
        files={"audio": ("empty.webm", b"", "audio/webm")},
    )
    assert resp_empty.status_code == 400

    wav_path = tmp_path / "tiny.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 320)

    resp_short = client.post(
        "/api/transcribe-voice",
        files={"audio": ("tiny.wav", wav_path.read_bytes(), "audio/wav")},
    )
    assert resp_short.status_code == 200
    assert resp_short.json()["text"] == ""
