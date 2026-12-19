"""Tests for v4.0 First-Principles Multi-Track OCC Timeline Engine."""

from __future__ import annotations

import numpy as np

from core.schemas import ClipTechnicalMetadata, FootageCatalogItem, RichCatalogProfile
from nodes.creative_edit.timeline import (
    apply_bw_cinema_grade,
    extract_luma_stars_layer,
    import_fcpxml_to_occ_timeline,
)


def _clip(clip_id: str, filename: str, role: str = "performance_lipsync") -> FootageCatalogItem:
    return FootageCatalogItem(
        clip_id=clip_id,
        shoot_id="archive",
        filename=filename,
        sha256=f"sha_{clip_id}",
        raw_uri=f"gs://occ-raw-footage/{filename}",
        classification="performance" if role == "performance_lipsync" else "b_roll",
        technical=ClipTechnicalMetadata(
            duration_ms=26000,
            width=1920,
            height=1080,
            fps=24.0,
            aspect_ratio="16:9",
            is_4k=False,
        ),
        catalog_profile=RichCatalogProfile(
            content_role=role,  # type: ignore[arg-type]
            time_of_day="night",
            editor_pitch="Night shot.",
            is_junk=False,
        ),
    )


def test_import_fcpxml_subtracts_asset_timecode_and_auto_detects_mattes() -> None:
    xml_text = """<?xml version="1.0" encoding="UTF-8"?>
    <fcpxml version="1.10">
      <resources>
        <format id="r0" frameDuration="1/24s" width="1920" height="1080"/>
        <asset id="r1" name="C0668.MP4" start="2166104/100s" duration="2604/100s" hasVideo="1">
          <media-rep kind="original-media" src="file:///Volumes/Untitled/TEX/C0668.MP4"/>
        </asset>
        <asset id="r2" name="Runway_Gemini_3_Pro_Duplicate_this_exact_image_but_050126.png" start="0/1s" hasVideo="1">
          <media-rep kind="original-media" src="file:///Users/tails/Downloads/Runway_Gemini_3_Pro_Duplicate_this_exact_image_but_050126.png"/>
        </asset>
        <asset id="r3" name="Runway_Gemini_3_Pro_Duplicate_the_exact_lettering_from_050126.png" start="0/1s" hasVideo="1">
          <media-rep kind="original-media" src="file:///Users/tails/Downloads/Runway_Gemini_3_Pro_Duplicate_the_exact_lettering_from_050126.png"/>
        </asset>
      </resources>
      <library><event name="E"><project name="Main edit plus">
        <sequence format="r0" tcStart="3600/1s" duration="12/1s">
          <spine>
            <gap name="Gap" offset="3600/1s" start="3600/1s" duration="12/1s">
              <video name="Runway_Gemini_3_Pro_Duplicate_this_exact_image_but_050126.png" lane="3" offset="3606/1s" start="0/1s" duration="4/1s" ref="r2"/>
              <video name="Runway_Gemini_3_Pro_Duplicate_the_exact_lettering_from_050126.png" lane="6" offset="3607/1s" start="0/1s" duration="3/1s" ref="r3"/>
              <clip name="C0668.MP4" lane="7" offset="3608/1s" start="2166104/100s" duration="2/1s">
                <video ref="r1" offset="0/1s" duration="2/1s"/>
              </clip>
              <clip name="C0668.MP4" lane="3" offset="3609/1s" start="2166204/100s" duration="3/1s">
                <video ref="r1" offset="0/1s" duration="3/1s"/>
              </clip>
              <title name="Rich" lane="13" offset="3603/1s" duration="2/1s" enabled="1">
                <text><text-style>TEX</text-style></text>
              </title>
              <title name="Rich" lane="13" offset="3607/1s" duration="2/1s" enabled="0">
                <text><text-style>Disabled Title</text-style></text>
              </title>
            </gap>
          </spine>
        </sequence>
      </project></event></library>
    </fcpxml>"""

    extra = {
        "Runway_Gemini_3_Pro_Duplicate_this_exact_image_but_050126.png": "gs://occ-raw-footage/davinci_assets/sky.png",
        "Runway_Gemini_3_Pro_Duplicate_the_exact_lettering_from_050126.png": "gs://occ-raw-footage/davinci_assets/letters.png",
    }
    tl = import_fcpxml_to_occ_timeline(
        xml_text=xml_text,
        project_id="test_proj",
        catalog_clips=[_clip("arc_c0668", "C0668.MP4")],
        extra_gcs_uris_by_filename=extra,
    )
    assert tl.total_clips == 4
    assert tl.resolved_clips == 4
    assert tl.unresolved_filenames == []

    by_lane = {c.lane: c for c in tl.clips if c.filename == "C0668.MP4"}
    # Lane 7 starts at asset origin -> source_in_ms == 0, auto-enabled rvm_person matte!
    assert by_lane[7].source_in_ms == 0
    assert by_lane[7].matte_mode == "rvm_person"
    # Lane 3 starts 1.00s after asset origin -> source_in_ms == 1000!
    assert by_lane[3].source_in_ms == 1000
    assert by_lane[3].matte_mode == "none"

    lettering = next(c for c in tl.clips if "lettering" in c.filename)
    assert lettering.matte_mode == "luma_stars"

    # Enabled hero title vs disabled XML title
    tex_title = next(t for t in tl.titles if t.text == "TEX")
    assert tex_title.style == "hero_yellow"
    assert tex_title.enabled is True
    dis_title = next(t for t in tl.titles if t.text == "Disabled Title")
    assert dis_title.enabled is False


def test_luma_stars_extractor_removes_checkerboard_and_preserves_stars() -> None:
    # Synthesize a fake checkerboard (RGB 48 & 76) with a bright white star cluster (RGB 240)
    img = np.full((64, 64, 3), 48, dtype=np.uint8)
    img[::2, ::2] = 76
    img[28:36, 28:36] = 240
    _rgb, alpha = extract_luma_stars_layer(img)
    assert float(alpha[4, 4]) < 0.02
    assert float(alpha[32, 32]) > 0.85


def test_bw_cinema_grade_outputs_clean_monochrome() -> None:
    color_img = np.zeros((32, 32, 3), dtype=np.uint8)
    color_img[:, :16] = (40, 180, 90)
    color_img[:, 16:] = (220, 140, 80)
    bw = apply_bw_cinema_grade(color_img, is_slog3=False, film_grain=0.0)
    assert np.array_equal(bw[..., 0], bw[..., 1])
    assert np.array_equal(bw[..., 1], bw[..., 2])
    assert int(bw[16, 24, 0]) > int(bw[16, 8, 0])
