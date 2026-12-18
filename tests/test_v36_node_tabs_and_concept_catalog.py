"""Tests for v3.6: Creative Edit Concept Catalog, isolated single-tool demos, and Song Intel GET route."""

from __future__ import annotations

from pathlib import Path

from core.config import OCCSettings
from core.schemas import ClipTechnicalMetadata, FootageCatalogItem, RichCatalogProfile
from nodes.creative_edit.agent import CreativeEditCaptain
from nodes.creative_edit.tools import STARTER_TOOL_CATALOG


def _make_broll_clip(clip_id: str, filename: str, role: str = "b_roll_environment") -> FootageCatalogItem:
    return FootageCatalogItem(
        clip_id=clip_id,
        shoot_id="london_archive",
        filename=filename,
        sha256=f"sha_{clip_id}",
        raw_uri=f"local://occ-raw-footage/{filename}",
        classification="b_roll",
        technical=ClipTechnicalMetadata(
            duration_ms=8000,
            width=1920,
            height=1080,
            fps=25.0,
            aspect_ratio="16:9",
            is_4k=False,
        ),
        catalog_profile=RichCatalogProfile(
            content_role=role,  # type: ignore[arg-type]
            time_of_day="night",
            editor_pitch="Gritty London night street texture.",
            is_junk=False,
        ),
    )


def test_starter_tool_catalog_has_rich_metadata() -> None:
    assert len(STARTER_TOOL_CATALOG) == 8
    by_tool = {c["tool"]: c for c in STARTER_TOOL_CATALOG}
    for tid, entry in by_tool.items():
        assert entry.get("label"), f"Missing label for {tid}"
        assert entry.get("category"), f"Missing category for {tid}"
        assert entry.get("best_used_for"), f"Missing best_used_for for {tid}"
        assert "supports_demo" in entry
    assert by_tool["archival_4x3_inset"]["default_params"]["y_center_frac"] == 0.66
    assert by_tool["veo_atmospheric_broll_flash"]["supports_demo"] is False


def test_plan_single_tool_demo_all_programmatic_tools(tmp_path: Path) -> None:
    settings = OCCSettings(
        storage_mode="local",
        workspace_dir=tmp_path / "ws",
        offline_no_llm=True,
    )
    cap = CreativeEditCaptain(settings=settings)
    clips = [
        _make_broll_clip("clip_a", "C0101.MP4"),
        _make_broll_clip("clip_b", "C0102.MP4"),
        _make_broll_clip("clip_c", "C0103.MP4"),
    ]
    programmatic = [
        "broll_cutaway",
        "rapid_flicker_burst",
        "behind_tex_matte_broll",
        "film_flash_cut",
        "whip_pan_blur",
        "archival_4x3_inset",
    ]
    for tool in programmatic:
        plan = cap.plan_single_tool_demo(
            project_id="test_reel",
            tool=tool,  # type: ignore[arg-type]
            window_start_ms=0,
            window_end_ms=15000,
            catalog_clips=clips,
        )
        assert plan.style_name == f"demo:{tool}"
        assert plan.window_end_ms - plan.window_start_ms <= 4500
        assert len(plan.events) >= 1
        tools_used = {ev.tool for ev in plan.events}
        assert tool in tools_used
        # Ensure persisted and loadable
        reloaded = cap.load_plan("test_reel", plan.plan_id)
        assert reloaded.plan_id == plan.plan_id


def test_davinci_fcpxml_tcstart_and_secondary_spine_parsing() -> None:
    from nodes.creative_edit.fcpxml_importer import import_davinci_fcpxml

    xml_text = """<?xml version="1.0" encoding="UTF-8"?>
    <fcpxml version="1.10">
      <resources>
        <format id="r0" frameDuration="1/24s" width="1920" height="1080"/>
        <asset id="r1" name="C0186.MP4" hasVideo="1">
          <media-rep kind="original-media" src="file:///Volumes/Untitled/TEX/C0186.MP4"/>
        </asset>
        <asset id="r2" name="C0668.MP4" hasVideo="1">
          <media-rep kind="original-media" src="file:///Volumes/Untitled/TEX/C0668.MP4"/>
        </asset>
      </resources>
      <library><event name="E"><project name="Main edit plus">
        <sequence format="r0" tcStart="3600/1s" duration="190/1s">
          <spine>
            <gap name="Gap" offset="3600/1s" start="3600/1s" duration="190/1s">
              <clip name="C0186.MP4" lane="3" offset="3600/1s" start="0/1s" duration="5/1s">
                <video ref="r1" offset="0/1s" duration="5/1s"/>
              </clip>
              <spine lane="4" offset="3606/1s">
                <transition name="Cross Dissolve" offset="0/1s" duration="1/1s"/>
                <clip name="C0668.MP4" offset="0/1s" start="0/1s" duration="3/1s">
                  <video ref="r2" offset="0/1s" duration="3/1s"/>
                </clip>
              </spine>
            </gap>
          </spine>
        </sequence>
      </project></event></library>
    </fcpxml>"""

    clips = [_make_broll_clip("arc_c0186", "C0186.MP4"), _make_broll_clip("arc_c0668", "C0668.MP4")]
    res = import_davinci_fcpxml(xml_text, clips)
    assert res.fps == 24.0
    assert res.duration_ms == 190000
    assert res.total_video_clips == 2
    assert res.resolved_count == 2
    assert res.clips[0].timeline_start_ms == 0
    assert res.clips[1].timeline_start_ms == 6000
    assert len(res.transitions) == 1
    assert res.transitions[0].name == "Cross Dissolve"
    assert res.transitions[0].timeline_start_ms == 6000
