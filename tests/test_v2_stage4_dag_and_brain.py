"""Unit & integration tests for v2.0 features:
- Stage 4 matting refinement (olive-jacket interior protection + green despill + light-wrap)
- Instagram DM JSON & plain-text chat-dump reference parser
- Saved OCC House Color Looks + 33x33x33 Rec.709 & Sony S-Log3 monitor `.cube` LUT baking
- 4-Node Composable DAG (`Base Take -> Set -> Color Grade -> Captions`) + caching + API endpoints
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from core.config import OCCSettings
from core.matting_engine import (
    composite_frame_with_light_wrap,
    refine_greenscreen_alpha,
    suppress_green_spill,
)
from core.occ_brain import OCCBrain
from core.reference_engine import (
    bake_dual_monitor_cube_luts,
    extract_palette_and_color_stats,
    parse_chat_dump,
)
from core.schemas import ColorGradeSpec
from pipeline.api import create_app


def test_alpha_hole_fill_despill_and_light_wrap() -> None:
    h, w = 120, 80
    # Subject occupies center/bottom torso; simulate a dark olive jacket hole inside bottom-right
    alpha = np.zeros((h, w), dtype=np.float32)
    alpha[20:h, 15:w - 15] = 1.0
    alpha[80:98, 45:58] = 0.25  # simulated dark-jacket pinhole inside torso

    rgb = np.full((h, w, 3), 0.15, dtype=np.float32)
    # Give outer top border bright green-screen spill
    rgb[18:22, 15:w - 15, 1] = 0.70

    refined = refine_greenscreen_alpha(alpha, rgb, is_green_screen=True)
    # Interior torso hole MUST be filled solid (>= 0.99)
    assert float(refined[88, 50]) >= 0.99
    # True outer sky background stays 0.0
    assert float(refined[5, 5]) == 0.0

    # Despill must pull excess green down cleanly without NaNs
    spilled = np.array([[[0.25, 0.72, 0.22]]], dtype=np.float32)
    despilled = suppress_green_spill(spilled, np.array([[0.5]], dtype=np.float32))
    assert despilled[0, 0, 1] < 0.45

    bg = np.full((h, w, 3), 0.35, dtype=np.float32)
    comp = composite_frame_with_light_wrap(rgb, refined, bg, light_wrap_strength=0.22)
    assert comp.shape == (h, w, 3)
    assert 0.0 <= float(comp.min()) <= float(comp.max()) <= 1.0


def test_instagram_json_and_plaintext_chat_dump_parser() -> None:
    ig_export = {
        "messages": [
            {"sender_name": "Tex", "content": "bro this lighting and color is insane"},
            {
                "sender_name": "Alex",
                "content": "look at this transition tutorial https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                "share": {"link": "https://www.instagram.com/reel/ABC123/", "share_text": "High fashion studio lighting"},
            },
            {"sender_name": "Alex", "content": "saving this for Little history"},
        ]
    }
    parsed = parse_chat_dump(json.dumps(ig_export))
    urls = {item["url"] for item in parsed}
    assert "https://www.youtube.com/watch?v=dQw4w9WgXcQ" in urls
    assert "https://www.instagram.com/reel/ABC123/" in urls
    assert any("lighting and color is insane" in item["context"] for item in parsed)

    plain = """
    Moody London rain shot we liked
    https://vimeo.com/123456789
    Love the slow zoom and desaturated shadows
    """
    parsed_plain = parse_chat_dump(plain)
    assert len(parsed_plain) == 1
    assert parsed_plain[0]["url"] == "https://vimeo.com/123456789"
    assert "desaturated shadows" in parsed_plain[0]["context"]


def test_saved_look_dual_33pt_monitor_cube_luts_and_ref_matching(
    tmp_path: Path,
    local_settings: OCCSettings,
) -> None:
    # Create a moody warm editorial test image
    img = np.zeros((160, 90, 3), dtype=np.uint8)
    img[:, :] = [28, 42, 74]  # warm dark espresso BGR
    ref_png = tmp_path / "warm_ref.png"
    cv2.imwrite(str(ref_png), img)

    stats = extract_palette_and_color_stats(ref_png)
    assert len(stats["palette_hex"]) == 5
    assert "temperature_shift" in stats["color_targets"]

    # Monochrome / B&W reference MUST produce saturation == 0.0 (never clamped up to 0.65!)
    bw_img = np.full((120, 80, 3), 110, dtype=np.uint8)
    bw_img[:60, :, :] = 35
    bw_png = tmp_path / "bw_ref.png"
    cv2.imwrite(str(bw_png), bw_img)
    bw_stats = extract_palette_and_color_stats(bw_png)
    assert bw_stats["color_targets"]["saturation"] == 0.0

    brain = OCCBrain(local_settings)
    ref = brain.add_universal_reference(
        title="Warm Editorial Film Frame",
        why_occ_likes_it="Deep espresso shadows with understated warm skin tone",
        category="color_grade",
        asset_path=ref_png,
        source_type="image",
    )
    assert ref.category == "color_grade"
    assert ref.structured_signals.get("palette_hex")

    look = brain.create_look_from_reference(ref_id=ref.ref_id, look_name="Espresso Editorial")
    assert look.rec709_cube_uri and look.slog3_cube_uri

    # Verify baked 33x33x33 .cube format integrity
    rec_cube, slog_cube = bake_dual_monitor_cube_luts(
        spec=ColorGradeSpec(preset_name="test_look"),
        output_dir=tmp_path / "luts",
        look_id="test_look",
        size=33,
    )
    rec_lines = [ln for ln in rec_cube.read_text().splitlines() if ln and not ln.startswith(("TITLE", "LUT_3D", "DOMAIN"))]
    slog_lines = [ln for ln in slog_cube.read_text().splitlines() if ln and not ln.startswith(("TITLE", "LUT_3D", "DOMAIN"))]
    assert len(rec_lines) == 33**3
    assert len(slog_lines) == 33**3

    # Verify API endpoints for reference chat-import, look download, and sets list
    client = TestClient(create_app(local_settings))
    resp_dl = client.get(f"/api/brain/luts/{look.look_id}/download?format=slog3")
    assert resp_dl.status_code == 200
    assert "LUT_3D_SIZE 33" in resp_dl.text

    resp_imp = client.post(
        "/api/brain/references/chat-import",
        json={"raw_text": "Sick moody London reference https://example.com/reel1"},
    )
    assert resp_imp.status_code == 200
    assert resp_imp.json()["imported_count"] == 1


def test_caption_overlays_strictly_non_overlapping(tmp_path: Path) -> None:
    """Adjacent caption chunks and word slices must never overlap on any frame."""
    from core.schemas import CaptionEvent, CaptionStyleSpec, WordTimestamp
    from pipeline.stage6_captions_audio import render_caption_overlay_pngs

    events = [
        CaptionEvent(
            start_ms=16000,
            end_ms=16880,
            text="EXPOSURE LIKE MOZART THE",
            words=[
                WordTimestamp(text="Exposure", start_ms=16000, end_ms=16250),
                WordTimestamp(text="like", start_ms=16250, end_ms=16420),
                WordTimestamp(text="Mozart", start_ms=16420, end_ms=16650),
                WordTimestamp(text="the", start_ms=16650, end_ms=16880),
            ],
        ),
        CaptionEvent(
            start_ms=16880,
            end_ms=17800,
            text="DEGREES OR THE YOLO,",
            words=[
                WordTimestamp(text="degrees", start_ms=16880, end_ms=17120),
                WordTimestamp(text="or", start_ms=17120, end_ms=17260),
                WordTimestamp(text="the", start_ms=17260, end_ms=17420),
                WordTimestamp(text="YOLO,", start_ms=17420, end_ms=17800),
            ],
        ),
    ]
    overlays = render_caption_overlay_pngs(
        events,
        CaptionStyleSpec(),
        width=540,
        height=960,
        output_dir=tmp_path / "caps",
    )
    assert len(overlays) == 8
    for i in range(len(overlays) - 1):
        _, s_cur, e_cur = overlays[i]
        _, s_next, _ = overlays[i + 1]
        assert e_cur > s_cur
        assert e_cur < s_next, f"Caption overlap between #{i} ({s_cur}..{e_cur}) and #{i+1} (starts {s_next})"


def test_refine_greenscreen_alpha_locks_dark_bottom_left_sleeve() -> None:
    """Pitch-black lower-left jacket sleeve must stay opaque even if RVM predicts 0.0, while green screen clears."""
    from core.matting_engine import refine_greenscreen_alpha

    h, w = 120, 80
    # Lit green screen background (R=0.26, G=0.35, B=0.15 -> gdom=+0.09)
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    rgb[..., 0] = 0.26
    rgb[..., 1] = 0.35
    rgb[..., 2] = 0.15

    # Torso + bottom-left dark shadow sleeve (R=0.07, G=0.045, B=0.025 -> gdom=-0.025)
    rgb[40:, 20:65] = [0.12, 0.10, 0.06]
    rgb[85:, 0:25] = [0.07, 0.045, 0.025]

    rvm_alpha = np.zeros((h, w), dtype=np.float32)
    rvm_alpha[40:, 20:65] = 0.98
    # Simulate RVM falsely dropping the pitch-black bottom-left sleeve corner to 0.0
    rvm_alpha[85:, 0:25] = 0.0

    refined = refine_greenscreen_alpha(rvm_alpha, rgb, is_green_screen=True)
    # Top-left pure green screen must stay transparent
    assert float(refined[5:25, 0:15].mean()) < 0.05
    # Bottom-left pitch-black jacket sleeve must be fully restored to opaque foreground
    assert float(refined[90:115, 0:18].mean()) > 0.95


def test_slog3_to_rec709_does_not_crush_dark_jackets_and_protects_upper_hood() -> None:
    """Filmic S-Log3 normalization must preserve shadow detail and adaptive Lab keyer must protect upper hoods."""
    from core.matting_engine import refine_greenscreen_alpha, slog3_to_neutral_rec709

    # Real Sony S-Log3 jacket shadow sits around 0.09..0.14
    slog3_shadow = np.full((16, 16, 3), 0.11, dtype=np.float32)
    rec = slog3_to_neutral_rec709(slog3_shadow)
    assert float(rec.mean()) > 0.06, "S-Log3 dark jacket shadow was crushed to black!"

    # Simulate Tex wearing a cream/beige hoodie in the UPPER half (y=25..45%) against green screen
    h, w = 120, 80
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    rgb[..., 0], rgb[..., 1], rgb[..., 2] = 0.25, 0.36, 0.15  # green screen
    rgb[20:, 24:56] = [0.22, 0.18, 0.14]  # face + torso
    rgb[35:52, 12:26] = [0.58, 0.55, 0.48]  # cream hoodie collar in UPPER half (y < 48%!)

    rvm_alpha = np.zeros((h, w), dtype=np.float32)
    rvm_alpha[20:, 24:56] = 0.98
    # Simulate RVM hesitating / dropping cream hoodie fold to 0.10
    rvm_alpha[35:52, 12:26] = 0.10

    refined = refine_greenscreen_alpha(rvm_alpha, rgb, is_green_screen=True)
    # Upper-half cream hoodie attached to subject MUST be preserved solid!
    assert float(refined[38:48, 15:24].mean()) > 0.92
    # Pure green screen stays transparent
    assert float(refined[5:20, 0:15].mean()) < 0.05


def test_qc_reviewer_detects_caption_overlap() -> None:
    """Programmatic caption timing auditor must catch any overlapping intervals."""
    from core.qc_reviewer import audit_caption_timing_integrity

    clean_issues = audit_caption_timing_integrity(
        [(Path("a.png"), 1.0, 1.495), (Path("b.png"), 1.500, 2.000)]
    )
    assert clean_issues == []

    bad_issues = audit_caption_timing_integrity(
        [(Path("a.png"), 1.0, 1.550), (Path("b.png"), 1.500, 2.000)]
    )
    assert len(bad_issues) == 1
    assert "overlap" in bad_issues[0].lower()
