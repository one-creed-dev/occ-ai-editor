"""Unit & smoke tests for v4.2 Differentiation Ladder, DaVinci Scale+Crop Geometry, L1/L3 Transforms & Blender L4."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from core.config import OCCSettings
from core.schemas import DifferentiationLadderState, VFXCandidateResult, VFXSetPieceShowdown
from core.storage import LocalStorageBackend
from nodes.creative_edit.showdown import (
    MAIN_EDIT_CHAPTERS,
    LadderService,
    build_l1_cinema_polish_timeline,
    build_l3_kinetic_rhythm_timeline,
)
from nodes.creative_edit.timeline import (
    OCCTimeline,
    TimelineClip,
    TimelineTitle,
    TimelineTransition,
    _apply_crop_and_transform,
    _draw_title_overlay,
)
from nodes.world_3d.gothic_suite import GOTHIC_L4_WORLDS


def test_fcpxml_height_referenced_crop_over_100_pct_and_scale() -> None:
    """Verify FCPXML trim-rect crop_right_pct=102 on 16:9 stays visible (57.4% of width, NOT clipped out!)."""
    frame = np.full((720, 1280, 3), 200, dtype=np.uint8)
    clip = TimelineClip(
        clip_uid="tl_052",
        name="Mirror Split",
        filename="C0571.MP4",
        lane=5,
        timeline_start_ms=43920,
        timeline_end_ms=44750,
        crop_right_pct=102.0,
        scale_x=2.0,
        scale_y=2.0,
        pos_x=25.0,
        pos_y=0.0,
        border_px=2,
        crop_feather_px=6.0,
    )
    rgb, mask = _apply_crop_and_transform(frame, clip, 1280, 720, clip_progress_01=0.5)
    assert rgb.shape == (720, 1280, 3)
    assert mask.shape == (720, 1280)
    assert float(mask.max()) > 0.85, "Height-referenced 102% crop on 16:9 must remain visible!"
    assert float(mask.mean()) < 0.80, "Cropped & scaled panel must not cover entire frame!"


def test_editorial_title_and_exit_card_rendering() -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    hero = TimelineTitle(
        title_uid="tt_hero",
        timeline_start_ms=2000,
        timeline_end_ms=4000,
        text="TEX",
        style="hero_yellow",
    )
    out_hero = _draw_title_overlay(frame, hero, t_ms=3000, style_tier="cinema_editorial")
    assert out_hero.shape == frame.shape
    assert int(out_hero[..., 0].max()) > 200  # Vibrant gold-yellow rendered cleanly

    exit_tt = TimelineTitle(
        title_uid="tt_exit",
        timeline_start_ms=170000,
        timeline_end_ms=179000,
        text="@onlyonetex",
        style="subtitle_yellow",
    )
    out_exit = _draw_title_overlay(frame, exit_tt, t_ms=175000, style_tier="cinema_editorial")
    assert int(out_exit.max()) > 200


def test_l1_and_l3_timeline_builders_upgrade_transitions_and_titles() -> None:
    tl = OCCTimeline(
        timeline_id="tl_1",
        project_id="p1",
        duration_ms=180000,
        clips=[
            TimelineClip(
                clip_uid="tl_040",
                name="Sky",
                filename="sky.png",
                lane=4,
                timeline_start_ms=6210,
                timeline_end_ms=9420,
                replaced_by_set_uri="gs://b/seamless.png",
                raw_uri="gs://b/seamless.png",
            ),
            TimelineClip(
                clip_uid="tl_071",
                name="Outro Sky",
                filename="sky.png",
                lane=7,
                timeline_start_ms=161960,
                timeline_end_ms=177420,
                crop_bottom_pct=40.0,
            ),
            TimelineClip(
                clip_uid="tl_061",
                name="Bullet",
                filename="Runway_Kling 3_0 Pro_050826.mp4",
                lane=6,
                timeline_start_ms=70540,
                timeline_end_ms=71210,
            ),
            TimelineClip(
                clip_uid="tl_042",
                name="PiP",
                filename="C0404.MP4",
                lane=4,
                timeline_start_ms=21880,
                timeline_end_ms=22580,
            ),
        ],
        transitions=[
            TimelineTransition(transition_uid="tr_000", original_name="Cross Dissolve", lane=4, timeline_start_ms=6210),
            TimelineTransition(transition_uid="tr_002", original_name="Push", lane=7, timeline_start_ms=161960),
        ],
    )
    l1 = build_l1_cinema_polish_timeline(tl)
    assert l1.title_style_tier == "cinema_editorial"
    assert l1.transitions[0].upgrade_style == "luma_bleed_dissolve"
    assert l1.transitions[1].upgrade_style == "eased_cinema_push"
    outro_sky = next(c for c in l1.clips if c.clip_uid == "tl_071")
    assert outro_sky.replaced_by_set_uri == "gs://b/seamless.png"
    assert outro_sky.crop_bottom_pct == 0.0
    bullet = next(c for c in l1.clips if c.clip_uid == "tl_061")
    assert bullet.matte_mode == "luma_key_screen"

    l3 = build_l3_kinetic_rhythm_timeline(tl)
    assert l3.title_style_tier == "kinetic_glow"
    pip = next(c for c in l3.clips if c.clip_uid == "tl_042")
    # OCC Brain hard rule: borderless PiP only (zero artificial border lines!)
    assert pip.border_px == 0
    assert pip.zoom_end_scale > 1.0


def test_ladder_service_spend_ledger_and_showdown_persistence(tmp_path: Path) -> None:
    settings = OCCSettings(storage_mode="local", offline_no_llm=True, workspace_dir=tmp_path / "ws")
    storage = LocalStorageBackend(tmp_path / "local_gcs")
    svc = LadderService(settings, storage)
    st = svc.load("p1")
    assert st.budget_cap_gbp == 20.0
    st = svc.record_spend(st, model="veo-3.1-fast-generate-001", purpose="Bullet glass", estimated_gbp=0.60)
    st = svc.upsert_showdown(
        st,
        VFXSetPieceShowdown(
            set_piece_id="bullet_shatter_110",
            title="Bullet Shatter",
            window_start_s=69.5,
            window_end_s=72.5,
            total_internal_candidates=4,
            top3=[
                VFXCandidateResult(
                    candidate_id="c1",
                    set_piece_id="bullet_shatter_110",
                    title="Veo 3.1 Glass + Recoil",
                    technique="Veo screen + recoil",
                    engine_used="veo-3.1-fast",
                    critic_score=9.4,
                    selected_for_top3=True,
                    is_winner=True,
                )
            ],
            winner_candidate_id="c1",
        ),
    )
    reloaded = svc.load("p1")
    assert isinstance(reloaded, DifferentiationLadderState)
    assert reloaded.total_spent_gbp == 0.60
    assert len(reloaded.vfx_showdowns) == 1
    assert len(MAIN_EDIT_CHAPTERS) == 7
    assert len(GOTHIC_L4_WORLDS) == 3
