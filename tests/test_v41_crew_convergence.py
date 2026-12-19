"""Unit & smoke tests for v4.1 Cross-Node Crew Convergence, Set Sky-Inpaint & Nocturnal Matte Captain."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from core.config import OCCSettings
from core.schemas import CrewCaptainSignOff, DefectGate, GapToTenItem, SegmentCrewConvergenceReport
from core.set_generator import SetLibraryService
from core.storage import LocalStorageBackend
from nodes.creative_edit.crew_orchestrator import (
    compute_dense_inspection_timestamps,
    detect_split_cropped_background_seams,
)
from nodes.creative_edit.timeline import OCCTimeline, TimelineClip
from nodes.set_matte.nocturnal import _solidify_and_stabilize_alphas, build_nocturnal_magenta_sheet


def _make_intro_timeline() -> OCCTimeline:
    return OCCTimeline(
        timeline_id="tl_test",
        project_id="test_proj",
        name="Test Main Edit",
        fps=24.0,
        width=1080,
        height=1920,
        duration_ms=11000,
        clips=[
            TimelineClip(
                clip_uid="tl_040",
                name="Sky Top",
                filename="sky.png",
                lane=4,
                timeline_start_ms=6210,
                timeline_end_ms=9420,
                is_still=True,
                crop_bottom_pct=39.7,
            ),
            TimelineClip(
                clip_uid="tl_005",
                name="City Bottom",
                filename="sky.png",
                lane=3,
                timeline_start_ms=6880,
                timeline_end_ms=9420,
                is_still=True,
                crop_top_pct=66.4,
            ),
            TimelineClip(
                clip_uid="tl_067",
                name="Tex Over Stars",
                filename="C0668.MP4",
                lane=7,
                timeline_start_ms=8375,
                timeline_end_ms=9875,
                matte_mode="rvm_person",
            ),
        ],
    )


def test_detect_split_cropped_background_seams() -> None:
    tl = _make_intro_timeline()
    seams = detect_split_cropped_background_seams(tl, 0, 11000)
    assert len(seams) == 1
    top, bot, gap_pct = seams[0]
    assert top.clip_uid == "tl_040"
    assert bot.clip_uid == "tl_005"
    assert 5.5 < gap_pct < 6.8


def test_dense_inspection_timestamps_never_skip_background_or_matte() -> None:
    tl = _make_intro_timeline()
    pts = compute_dense_inspection_timestamps(tl, 0, 11000, max_samples=12)
    assert len(pts) >= 7
    # Must inspect the 6.8-8.2s sky-horizon band AND the 8.4-9.6s matte entrance band!
    assert any(6.8 <= t <= 8.2 for t in pts), f"Missed 7s sky band in {pts}"
    assert sum(1 for t in pts if 8.38 <= t <= 9.85) >= 3, f"Too few matte samples in {pts}"


def test_set_captain_horizon_preserve_bottom_pixel_lock(tmp_path: Path) -> None:
    settings = OCCSettings(
        storage_mode="local",
        offline_no_llm=True,
        workspace_dir=tmp_path / "ws",
    )
    storage = LocalStorageBackend(tmp_path / "local_gcs")
    svc = SetLibraryService(settings, storage=storage)

    h, w = 320, 180
    top_img = np.full((h, w, 3), 24, dtype=np.uint8)
    bot_img = np.zeros((h, w, 3), dtype=np.uint8)
    # Distinctive real city-lights band starting cleanly at the bottom horizon (65%+)
    bot_img[int(h * 0.65) :, :, :] = 180
    top_p = tmp_path / "top.png"
    bot_p = tmp_path / "bot.png"
    cv2.imwrite(str(top_p), top_img)
    cv2.imwrite(str(bot_p), bot_img)

    uri, out_p, meta = svc.repair_split_background_preserve_bottom(
        project_id="test_proj",
        top_image_path=top_p,
        bottom_image_path=bot_p,
        top_crop_bottom_pct=39.7,
        bottom_crop_top_pct=66.4,
        out_width=w,
        out_height=h,
    )
    assert uri.endswith(".png")
    assert out_p.exists()
    out_bgr = cv2.imread(str(out_p))
    assert out_bgr is not None
    # Bottom skyline region (>75% height) must stay pixel-locked to original 180!
    assert abs(float(out_bgr[int(h * 0.80) :].mean()) - 180.0) < 1.5
    assert meta["zero_black_rows_in_gap"] == 0


def test_nocturnal_matte_solidifier_and_magenta_sheet(tmp_path: Path) -> None:
    # Create a silhouette with an interior dark-shadow hole touching the bottom border
    a = np.zeros((240, 135), dtype=np.float32)
    cv2.circle(a, (68, 90), 34, 1.0, -1)
    cv2.rectangle(a, (30, 115), (106, 240), 1.0, -1)
    # Punch an interior shadow hole inside the torso
    cv2.circle(a, (68, 165), 14, 0.0, -1)

    cleaned = _solidify_and_stabilize_alphas([a, a.copy(), a.copy()])
    assert len(cleaned) == 3
    # Interior shadow hole must be filled solidly (>0.90)
    assert float(cleaned[1][165, 68]) > 0.90

    frames = [np.full((240, 135, 3), 120, dtype=np.uint8) for _ in range(3)]
    sheet = build_nocturnal_magenta_sheet(
        frames_rgb=frames,
        alphas=cleaned,
        out_jpg=tmp_path / "magenta.jpg",
        bg_composite_rgb=np.full((240, 135, 3), 10, dtype=np.uint8),
    )
    assert sheet is not None and sheet.exists() and sheet.stat().st_size > 2000


def test_gap_to_ten_crew_report_roundtrip() -> None:
    rep = SegmentCrewConvergenceReport(
        report_id="crew_test",
        passes_run=2,
        converged=True,
        stop_reason="all_gates_passed_converged",
        final_score=9.6,
        watched_full_video=True,
        score_trajectory=[7.2, 9.6],
        binary_gates=[DefectGate(gate_id="g1", label="Zero Black Strip", passed=True, measured="0 rows", threshold="0")],
        gaps_to_ten=[
            GapToTenItem(
                gap_id="gap1",
                classification="TASTE_LOCKED",
                target_node="color_grade",
                description="Subtle film grain preference",
            )
        ],
        captain_signoffs=[
            CrewCaptainSignOff(
                node_id="set_matte",
                captain_title="Matte Captain",
                status="converged",
                score=9.8,
                engine_used="tier2_isnet_fused_rvm_resnet50",
            )
        ],
    )
    restored = SegmentCrewConvergenceReport.model_validate(rep.model_dump(mode="json"))
    assert restored.converged is True
    assert restored.score_trajectory == [7.2, 9.6]
    assert restored.gaps_to_ten[0].classification == "TASTE_LOCKED"
