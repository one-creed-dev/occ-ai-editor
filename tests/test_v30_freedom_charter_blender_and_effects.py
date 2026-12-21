"""v3.0 Test Suite: Freedom Charter .ttf Foundry, Blender 3D Relighting, Effects Library, Async Job Queue, & Visual Annotator API."""

from __future__ import annotations

import base64
import io
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from core.blender_sets import (
    CURATED_BLENDER_3D_SETS,
    BlenderSetSpec,
    relight_foreground_from_3d_scene,
)
from core.config import OCCSettings
from core.font_foundry import (
    FREEDOM_CHARTER_FILENAME,
    ensure_occ_freedom_charter_font,
    render_font_specimen,
)
from core.job_queue import StudioJobQueue
from core.schemas import CaptionEvent, CaptionStyleSpec, WordTimestamp
from core.storage import build_storage
from effects.registry import (
    BUILT_IN_EFFECTS,
    EffectsLibraryService,
    build_effect_ffmpeg_vf,
)
from nodes.captions.captions_qc import run_caption_visual_fiend_audit
from nodes.set_matte.blender_qc import translate_prompt_to_blender_set
from pipeline.stage6_captions_audio import (
    CAPTION_STYLES,
    detect_emphasis_words,
    render_caption_overlay_pngs,
)


def test_freedom_charter_ttf_builds_and_renders_all_glyphs(tmp_path: Path) -> None:
    """Verify OCC_FreedomCharter.ttf exists, loads via Pillow, and draws crisp non-empty glyphs."""
    ttf = ensure_occ_freedom_charter_font()
    assert ttf.exists() and ttf.stat().st_size > 4000
    assert ttf.name == FREEDOM_CHARTER_FILENAME

    specimen = tmp_path / "specimen.png"
    out = render_font_specimen(ttf, specimen)
    assert out.exists()
    img = np.asarray(Image.open(out).convert("RGB"))
    assert img.shape[0] >= 800 and img.shape[1] >= 1200
    bright_ratio = float((img.max(axis=2) > 150).mean())
    assert 0.02 < bright_ratio < 0.45


def test_freedom_charter_caption_style_and_visual_qc_fiend(tmp_path: Path) -> None:
    """Verify occ_freedom_charter is registered #1, emphasis detects punchlines, and Visual Caption QC runs cleanly."""
    assert list(CAPTION_STYLES.keys())[0] == "occ_freedom_charter"
    style = CaptionStyleSpec(style_name="occ_freedom_charter", **CAPTION_STYLES["occ_freedom_charter"])

    events = [
        CaptionEvent(
            start_ms=0,
            end_ms=1600,
            text="HOW CAN I REASON WITH RACISTS?",
            words=[
                WordTimestamp(text="HOW", start_ms=0, end_ms=250),
                WordTimestamp(text="CAN", start_ms=250, end_ms=500),
                WordTimestamp(text="I", start_ms=500, end_ms=650),
                WordTimestamp(text="REASON", start_ms=650, end_ms=1000),
                WordTimestamp(text="WITH", start_ms=1000, end_ms=1250),
                WordTimestamp(text="RACISTS?", start_ms=1250, end_ms=1600),
            ],
        )
    ]
    emphasis = detect_emphasis_words(events)
    assert "RACISTS" in emphasis

    overlays = render_caption_overlay_pngs(
        events=events,
        style=style,
        width=360,
        height=640,
        output_dir=tmp_path / "caps",
        emphasis_words=emphasis,
    )
    assert len(overlays) >= 1
    assert overlays[0][0].exists()

    # Write a real 2-second dark MP4 so Visual Caption QC Fiend audits real frames + WCAG contrast
    vid_path = tmp_path / "graded.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (360, 640))
    frame = np.full((640, 360, 3), 20, dtype=np.uint8)
    for _ in range(20):
        writer.write(frame)
    writer.release()

    settings = OCCSettings(
        storage_mode="local",
        workspace_dir=tmp_path / "ws",
        offline_no_llm=True,
    )
    audit = run_caption_visual_fiend_audit(
        graded_video_path=vid_path,
        events=events,
        initial_style=style,
        contact_sheet_out=tmp_path / "cap_sheet.jpg",
        settings=settings,
    )
    assert audit.passed is True
    assert audit.score >= 8.0
    assert audit.local_contrast_ratio >= 4.5
    assert (tmp_path / "cap_sheet.jpg").exists()


def test_blender_3d_sets_zero_halo_relighting_and_prompt_translation() -> None:
    """Verify curated 3D sets, zero-halo inward-eroded relighting, and deterministic prompt translation."""
    assert len(CURATED_BLENDER_3D_SETS) >= 4
    spec = next(iter(CURATED_BLENDER_3D_SETS.values()))
    assert isinstance(spec, BlenderSetSpec)

    # Synthetic circular subject on black surround to test zero halo on transparent border pixels
    h, w = 240, 135
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.sqrt((xx - w * 0.5) ** 2 + (yy - h * 0.5) ** 2)
    alpha = np.clip((45.0 - dist) / 8.0, 0.0, 1.0).astype(np.float32)
    fg = np.full((h, w, 3), 0.35, dtype=np.float32)
    fg[alpha < 0.05] = 0.0

    relit = relight_foreground_from_3d_scene(fg, alpha, spec)
    assert relit.shape == fg.shape
    # Outer transparent zone must remain pure black (zero white halo leakage!)
    assert float(relit[alpha < 0.05].max()) < 1e-4
    # Rim edge pixels (0.05..0.50 alpha) must not blow out brighter than interior
    assert float(relit[(alpha >= 0.05) & (alpha < 0.50)].mean()) <= 0.48

    translated = translate_prompt_to_blender_set(
        set_id="blender_custom_rainy_vault",
        label="Rainy Brutalist Vault",
        prompt="Moody rain-soaked Parisian brutalist concrete tunnel with warm amber rim lights",
        settings=OCCSettings(offline_no_llm=True),
    )
    assert translated.set_id.startswith("blender_custom_")
    assert translated.world_type in {
        "gothic_cathedral",
        "brutalist_skylight",
        "parisian_sodium_tunnel",
        "venetian_editorial_loft",
        "obsidian_volumetric_void",
    }


def test_effects_library_and_ffmpeg_filters(tmp_path: Path) -> None:
    """Verify built-in effects, single-take default, FFmpeg filter expressions, and Brain persistence."""
    assert "none" in BUILT_IN_EFFECTS
    assert BUILT_IN_EFFECTS["none"].opt_in_only is False

    assert build_effect_ffmpeg_vf("none", width=720, height=1280, duration_s=28.0) is None
    for fx_id in ("dolly_push_35mm", "handheld_breath", "punchline_zoom_hits", "film_gate_weave"):
        vf = build_effect_ffmpeg_vf(
            fx_id, width=720, height=1280, duration_s=25.0, beat_times_s=[2.0, 6.0, 12.0]
        )
        assert vf and ("crop=" in vf or "zoompan=" in vf)

    settings = OCCSettings(storage_mode="local", workspace_dir=tmp_path / "ws", offline_no_llm=True)
    storage = build_storage(settings)
    svc = EffectsLibraryService(settings=settings, storage=storage)
    all_fx = svc.list_effects()
    assert len(all_fx) >= 6

    custom = svc.register_custom_effect(
        label="Strobe Flash Hit",
        description="Brief 2-frame warm white flash on major chorus drops.",
        source_ref_id="ref_test_01",
    )
    assert custom.effect_id.startswith("fx_")
    assert any(e.effect_id == custom.effect_id for e in svc.list_effects())


def test_studio_job_queue_and_annotated_frame_decode() -> None:
    """Verify non-blocking StudioJobQueue tracks progress -> completed cleanly."""
    q = StudioJobQueue(max_workers=2)

    def _work(progress_cb):
        progress_cb(30, "Step A")
        time.sleep(0.05)
        progress_cb(85, "Step B")
        return {"ok": True, "version": 4}

    job = q.submit(kind="compose_dag", project_id="test_proj", label="Test Compose", fn=_work)
    deadline = time.time() + 5.0
    while time.time() < deadline:
        cur = q.get(job.job_id)
        if cur and cur.status in {"completed", "failed"}:
            break
        time.sleep(0.03)

    final = q.get(job.job_id)
    assert final is not None
    assert final.status == "completed"
    assert final.progress_pct == 100
    assert final.result == {"ok": True, "version": 4}

    # Verify base64 PNG round-trip matching frontend canvas dataURL format
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (255, 59, 48)).save(buf, format="PNG")
    data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    raw = base64.b64decode(data_url.split(",", 1)[1])
    img = Image.open(io.BytesIO(raw))
    assert img.size == (64, 64)
