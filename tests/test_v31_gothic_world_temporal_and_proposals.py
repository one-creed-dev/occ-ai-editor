"""v3.1 Test Suite: Freedom Charter v2 Multi-Variant Uniform Pen, 3D Gothic Cathedral, Temporal Loop-Seam Scanner & Agent Proposals."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from core.blender_sets import CURATED_BLENDER_3D_SETS
from core.config import OCCSettings
from core.font_foundry import (
    _estimate_stroke_radius_px,
    _normalize_single_pen_stroke,
    apply_freedom_charter_variants,
)
from core.occ_brain import OCCBrain
from core.schemas import CritiqueResult, ProcessImprovementProposal, StageSnapshot
from core.storage import build_storage
from nodes.set_matte.blender_qc import translate_prompt_to_blender_set
from nodes.world_3d.world_3d_qc import scan_video_temporal_continuity
from nodes.world_3d.runner import build_world_3d_receipt


def test_freedom_charter_v2_multivariant_and_uniform_pen() -> None:
    """Verify repeated letters map to distinct PUA alternates and thick strokes equalize to target pen radius."""
    mapped = apply_freedom_charter_variants("EEEE OOOO AAAA")
    e_chars = mapped.split()[0]
    o_chars = mapped.split()[1]
    assert len(set(e_chars)) >= 3, "Repeated E's must use at least 3 distinct handwritten glyphs!"
    assert len(set(o_chars)) >= 3, "Repeated O's must use at least 3 distinct handwritten glyphs!"

    # Thick donut O (radius ~14px) vs skinny ring O (radius ~3.5px) must equalize close to ~6.4px
    thick = np.zeros((180, 140), dtype=np.uint8)
    cv2.circle(thick, (70, 90), 55, 255, 28)
    thin = np.zeros((180, 140), dtype=np.uint8)
    cv2.circle(thin, (70, 90), 55, 255, 6)

    r_thick_after = _estimate_stroke_radius_px(_normalize_single_pen_stroke(thick, target_radius_px=6.4))
    r_thin_after = _estimate_stroke_radius_px(_normalize_single_pen_stroke(thin, target_radius_px=6.4))
    assert r_thick_after < 10.5
    assert r_thin_after > 4.5


def test_temporal_continuity_catches_loop_reset_and_passes_smooth_motion(tmp_path: Path) -> None:
    """Verify scan_video_temporal_continuity passes smooth continuous light and HARD FAILS 2s loop resets."""
    w, h = 180, 320
    # 1. Smooth continuous 6-second video (gradual brightening + slow pan — zero jumps!)
    smooth_mp4 = tmp_path / "smooth.mp4"
    wr = cv2.VideoWriter(str(smooth_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (w, h))
    for i in range(90):
        val = int(40 + i * 0.9)
        frame = np.full((h, w, 3), val, dtype=np.uint8)
        cv2.circle(frame, (30 + i, 160), 28, (220, 170, 90), -1)
        wr.write(frame)
    wr.release()

    rep_ok = scan_video_temporal_continuity(smooth_mp4)
    assert rep_ok.passed is True
    assert rep_ok.loop_seam_detected is False
    assert len(rep_ok.jump_timestamps_s) == 0

    # 2. Broken looped video: jumps violently back to frame 0 every 30 frames (2.0s & 4.0s)!
    looped_mp4 = tmp_path / "looped.mp4"
    wr2 = cv2.VideoWriter(str(looped_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (w, h))
    for i in range(90):
        cyc = i % 30
        val = int(20 + cyc * 6.5)  # ramps from 20 -> 208 then SNAPS back to 20!
        frame = np.full((h, w, 3), val, dtype=np.uint8)
        wr2.write(frame)
    wr2.release()

    rep_bad = scan_video_temporal_continuity(looped_mp4)
    assert rep_bad.passed is False
    assert rep_bad.loop_seam_detected is True
    assert len(rep_bad.jump_timestamps_s) >= 2


def test_gothic_cathedral_spec_and_optional_world_3d_node(tmp_path: Path) -> None:
    """Verify Gothic Cathedral is curated #1, prompt translation routes churches, and optional node skips 2D."""
    assert list(CURATED_BLENDER_3D_SETS.keys())[0] == "blender_gothic_cathedral"
    gothic = CURATED_BLENDER_3D_SETS["blender_gothic_cathedral"]
    assert gothic.world_type == "gothic_cathedral"
    assert gothic.dof_fstop >= 3.0

    tr = translate_prompt_to_blender_set(
        set_id="blender_custom_church",
        label="Dark Gothic Church",
        prompt="Put him inside an atmospheric Gothic stone church with stained glass windows",
        settings=OCCSettings(offline_no_llm=True),
    )
    assert tr.world_type == "gothic_cathedral"

    # Optional 3d_set_world skips cleanly on a 2D still snapshot
    snap_2d = StageSnapshot(
        project_id="p1",
        stage="stage4_fine",
        version=1,
        timeline_uri="gs://b/tl.json",
        sha256="abc",
        params={"render_mode": "2d_still", "set_id": "elusive_mist_void"},
        critique=CritiqueResult(passed=True, score=9.0, model_used="test", summary="ok"),
    )
    rcpt_skip = build_world_3d_receipt(project_id="p1", stage4_snapshot=snap_2d)
    assert rcpt_skip.status == "skipped"
    assert rcpt_skip.node_id == "3d_set_world"


def test_agent_process_proposals_persistence_and_dedup(tmp_path: Path) -> None:
    """Verify Agent Process Improvement Proposals persist, deduplicate, and update status in OCC Brain."""
    settings = OCCSettings(storage_mode="local", workspace_dir=tmp_path / "ws", offline_no_llm=True)
    storage = build_storage(settings)
    brain = OCCBrain(settings, storage=storage)

    p1 = ProcessImprovementProposal(
        proposal_id="prop_1",
        from_node="3d_set_world",
        target_scope="engineering_backlog",
        severity="high",
        project_id="little_history_reel_3",
        observation="Stone arches need deeper carved Gothic moulding.",
        proposed_upgrade="Add bevelled Gothic cusped tracery sub-arches inside stained glass lancets.",
    )
    p2 = p1.model_copy(update={"proposal_id": "prop_2", "observation": "Updated observation on pass 2."})
    brain.record_process_proposal(p1)
    brain.record_process_proposal(p2)

    all_open = brain.list_process_proposals(status="open")
    assert len(all_open) == 1
    assert "pass 2" in all_open[0].observation

    updated = brain.update_proposal_status(all_open[0].proposal_id, status="applied")
    assert updated is not None and updated.status == "applied"
    assert len(brain.list_process_proposals(status="open")) == 0
