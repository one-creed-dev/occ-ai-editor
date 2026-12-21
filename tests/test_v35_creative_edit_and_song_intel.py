"""Tests for v3.5: Song Intel (SongDramaMap), dynamic captions, #7/#8, DaVinci FCPXML & Creative Edit Captain."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from core.config import OCCSettings
from core.matting_engine import (
    relight_foreground_from_background_plate,
    sample_background_lighting_profile,
)
from core.schemas import (
    AudioMetadata,
    BeatDropoutSpan,
    CaptionStyleSpec,
    ClipTechnicalMetadata,
    FootageCatalogItem,
    RichCatalogProfile,
    SongManifest,
    WordTimestamp,
)
from nodes.base_take.base_take_qc import build_broll_handoff_markers
from nodes.creative_edit.agent import CreativeEditCaptain
from nodes.creative_edit.fcpxml_importer import import_davinci_fcpxml, parse_fcpxml_time_ms
from nodes.creative_edit.tools import (
    apply_archival_4x3_inset,
    apply_behind_tex_matte_frame,
    apply_film_flash_frame,
    apply_whip_pan_blur_frame,
    build_transition_contact_sheet,
    render_creative_edit_plan,
)
from nodes.sync_audio.song_intel import build_song_drama_map, segment_words_into_editorial_phrases
from pipeline.api import create_app
from pipeline.stage6_captions_audio import build_caption_events


def _sample_manifest() -> SongManifest:
    words = [
        WordTimestamp(text="Water", start_ms=1000, end_ms=1300),
        WordTimestamp(text="and", start_ms=1320, end_ms=1450),
        WordTimestamp(text="your", start_ms=1470, end_ms=1620),
        WordTimestamp(text="hand", start_ms=1640, end_ms=1900),
        WordTimestamp(text="soap,", start_ms=1920, end_ms=2250),
        # Spoken breath pause (450ms) before solo punchline word!
        WordTimestamp(text="FACTS!", start_ms=2700, end_ms=3150),
        # Another spoken pause into closing question
        WordTimestamp(text="How", start_ms=3600, end_ms=3800),
        WordTimestamp(text="can", start_ms=3820, end_ms=4000),
        WordTimestamp(text="I", start_ms=4020, end_ms=4120),
        WordTimestamp(text="reason?", start_ms=4150, end_ms=4650),
    ]
    return SongManifest(
        song_id="song_test_01",
        title="Little history",
        master_uri="local://raw/song.wav",
        sha256="abc",
        audio=AudioMetadata(duration_ms=10000, sample_rate=44100, channels=2, bpm=103.0),
        words=words,
    )


def test_song_intel_drama_map_and_dynamic_captions() -> None:
    manifest = _sample_manifest()
    dropouts = [BeatDropoutSpan(start_ms=2650, end_ms=3200, low_end_drop_ratio=0.82)]
    phrases = segment_words_into_editorial_phrases(manifest.words, beat_dropouts=dropouts)
    modes = [p.display_mode for p in phrases]
    assert "solo_impact" in modes
    assert any(p.text == "FACTS!" and p.display_mode == "solo_impact" and p.is_beat_dropout for p in phrases)

    # acoustic_only mode stays 100% local
    dmap = build_song_drama_map(manifest, privacy_mode="acoustic_only")
    assert dmap.privacy_mode == "acoustic_only"
    assert len(dmap.phrases) >= 3

    manifest_with_map = manifest.model_copy(update={"drama_map": dmap})
    events = build_caption_events(manifest_with_map, 0, 5000, CaptionStyleSpec())
    assert any(ev.display_mode == "solo_impact" and ev.text == "FACTS!" for ev in events)

    # #7 base_take B-Roll Handoff Markers separate punchline holds vs safe cutaways
    markers = build_broll_handoff_markers(manifest_with_map, window_start_ms=0, window_end_ms=5000)
    assert any(m.kind == "punchline_hold_face" for m in markers)
    assert any(m.kind == "safe_broll_cutaway" for m in markers)


def test_quick_win_8_background_aware_directional_relight() -> None:
    # Background bright amber on the right, dark cool on the left
    bg = np.zeros((120, 160, 3), dtype=np.float32)
    bg[:, 80:, 0] = 0.85
    bg[:, 80:, 1] = 0.60
    bg[:, 80:, 2] = 0.25
    bg[:, :80, 2] = 0.12

    prof = sample_background_lighting_profile(bg)
    assert prof["key_dir_x"] > 0.4
    assert prof["dominant_tint_rgb"][0] > prof["dominant_tint_rgb"][2]

    fg = np.full((120, 160, 3), 0.40, dtype=np.float32)
    alpha = np.zeros((120, 160), dtype=np.float32)
    alpha[20:100, 40:120] = 1.0
    relit = relight_foreground_from_background_plate(fg, alpha, bg, strength=0.24)
    # Right side of foreground must be brighter than left side matching the background key!
    assert float(np.mean(relit[40:80, 90:115])) > float(np.mean(relit[40:80, 45:70]))


def test_davinci_fcpxml_importer_and_polish_plan(tmp_path: Path) -> None:
    assert parse_fcpxml_time_ms("250/25s") == 10000
    assert parse_fcpxml_time_ms("1001/30000s") == 33

    sample_fcpxml = """<?xml version="1.0" encoding="UTF-8"?>
<fcpxml version="1.10">
  <resources>
    <format id="r1" frameDuration="1/25s" width="1080" height="1920"/>
    <asset id="a1" name="C0434.MP4" src="file:///Volumes/Untitled/TEX/Performance/C0434.MP4" hasVideo="1"/>
    <asset id="a2" name="C0186.MP4" src="file:///Volumes/Untitled/TEX/Walkies/C0186.MP4" hasVideo="1"/>
    <asset id="a3" name="MISSING_CLIP.MP4" src="file:///tmp/MISSING_CLIP.MP4" hasVideo="1"/>
  </resources>
  <library>
    <event name="Tex Edit">
      <project name="Little History 90pct">
        <sequence format="r1" duration="100/25s">
          <spine>
            <asset-clip name="C0434.MP4" ref="a1" offset="0s" start="50/25s" duration="100/25s">
              <asset-clip name="C0186.MP4" ref="a2" lane="1" offset="75/25s" start="0s" duration="25/25s"/>
            </asset-clip>
            <asset-clip name="MISSING_CLIP.MP4" ref="a3" offset="100/25s" start="0s" duration="25/25s"/>
          </spine>
        </sequence>
      </project>
    </event>
  </library>
</fcpxml>"""

    cat_clips = [
        FootageCatalogItem(
            clip_id="arc_c0434",
            shoot_id="tex_archive_drive",
            filename="C0434.MP4",
            raw_uri="gs://occ-raw-footage/archive/tex_drive/Performance/C0434.MP4",
            sha256="1",
            technical=ClipTechnicalMetadata(duration_ms=20000, width=1920, height=1080, fps=25.0),
            catalog_profile=RichCatalogProfile(content_role="performance_lipsync"),
        ),
        FootageCatalogItem(
            clip_id="arc_c0186",
            shoot_id="tex_archive_drive",
            filename="C0186.MP4",
            raw_uri="gs://occ-raw-footage/archive/tex_drive/Walkies/C0186.MP4",
            sha256="2",
            technical=ClipTechnicalMetadata(duration_ms=15000, width=1920, height=1080, fps=25.0),
            catalog_profile=RichCatalogProfile(content_role="walking_tracking"),
        ),
    ]

    imp = import_davinci_fcpxml(sample_fcpxml, cat_clips)
    assert imp.timeline_name == "Little History 90pct"
    assert imp.total_video_clips == 3
    assert imp.resolved_count == 2
    assert imp.unresolved_filenames == ["MISSING_CLIP.MP4"]
    assert 1.0 in imp.cut_timestamps_s  # connected clip on lane 1 at (75-50)/25 = 1.0s

    settings = OCCSettings(storage_mode="local", workspace_dir=tmp_path / "ws", offline_no_llm=True)
    cap = CreativeEditCaptain(settings=settings)
    plan, _ = cap.plan_davinci_polish(
        project_id="proj_dv",
        fcpxml_text=sample_fcpxml,
        fcpxml_filename="lh_90.fcpxml",
        manifest=_sample_manifest(),
        catalog_clips=cat_clips,
    )
    assert plan.mode == "davinci_polish"
    assert any(ev.tool == "film_flash_cut" for ev in plan.events)


def test_creative_edit_tools_and_render_pipeline(tmp_path: Path) -> None:
    # Verify all visual frame tools cleanly
    base_f = np.full((180, 120, 3), 80, dtype=np.uint8)
    broll_f = np.full((180, 120, 3), 200, dtype=np.uint8)
    assert apply_film_flash_frame(base_f, 0.8).mean() > base_f.mean()
    assert apply_whip_pan_blur_frame(base_f, 0.7).shape == base_f.shape
    assert apply_archival_4x3_inset(base_f, broll_f).shape == base_f.shape
    assert apply_behind_tex_matte_frame(base_f, broll_f, alpha_01=np.ones((180, 120), dtype=np.float32) * 0.5).shape == base_f.shape

    # Tiny synthetic 2s base + 2s B-roll render end-to-end
    def _make_vid(path: Path, color: tuple[int, int, int]) -> None:
        w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (120, 180))
        for _ in range(20):
            fr = np.zeros((180, 120, 3), dtype=np.uint8)
            fr[:, :] = color
            w.write(fr)
        w.release()

    base_mp4 = tmp_path / "base.mp4"
    broll_mp4 = tmp_path / "broll.mp4"
    _make_vid(base_mp4, (40, 40, 80))
    _make_vid(broll_mp4, (180, 120, 60))

    settings = OCCSettings(storage_mode="local", workspace_dir=tmp_path / "ws", offline_no_llm=True)
    cap = CreativeEditCaptain(settings=settings)
    clip = FootageCatalogItem(
        clip_id="arc_b1",
        shoot_id="tex_archive_drive",
        filename="C0186.MP4",
        raw_uri=str(broll_mp4),
        sha256="b1",
        technical=ClipTechnicalMetadata(duration_ms=2000, width=120, height=180, fps=10.0),
        catalog_profile=RichCatalogProfile(content_role="walking_tracking", time_of_day="night"),
    )
    plan = cap.plan_from_brief(
        project_id="proj_ce",
        manifest=_sample_manifest(),
        window_start_ms=0,
        window_end_ms=2000,
        catalog_clips=[clip],
        style_name="archival_wire_flicker",
    )
    out_mp4 = tmp_path / "edited.mp4"
    render_creative_edit_plan(
        base_video_path=base_mp4,
        plan=plan,
        clip_paths_by_id={"arc_b1": broll_mp4},
        output_mp4=out_mp4,
    )
    assert out_mp4.exists() and out_mp4.stat().st_size > 500
    sheet = build_transition_contact_sheet(out_mp4, plan.cut_timestamps_s, tmp_path / "sheet.jpg")
    assert sheet is not None and sheet.exists()

    # Verify API endpoints cleanly
    client = TestClient(create_app(settings))
    assert client.get("/api/creative-edit/styles").status_code == 200
    assert client.get("/api/preprod/brief-stub").status_code == 200
