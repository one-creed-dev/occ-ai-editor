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
        assert len(plan.events) >= 2
        tools_used = {ev.tool for ev in plan.events}
        assert tool in tools_used
        # Ensure persisted and loadable
        reloaded = cap.load_plan("test_reel", plan.plan_id)
        assert reloaded.plan_id == plan.plan_id
