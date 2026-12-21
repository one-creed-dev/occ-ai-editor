"""Optional Node 3 Runner (`3d_set_world`): Builds dedicated `NodeQCReceipt` for 3D Blender world generation."""

from __future__ import annotations

import uuid

from core.occ_brain import OCCBrain
from core.schemas import (
    NodeAttemptRecord,
    NodeQCReceipt,
    ProcessImprovementProposal,
    StageSnapshot,
    ToolSwitchRecord,
)
from nodes.world_3d.world_3d_qc import WORLD3D_TIER1_TOOL, WORLD3D_TIER2_TOOL


def build_world_3d_receipt(
    *,
    project_id: str,
    stage4_snapshot: StageSnapshot | None,
    brain: OCCBrain | None = None,
) -> NodeQCReceipt:
    """Construct the dedicated optional Node 3 (`3d_set_world`) QC receipt from Stage 4's 3D world telemetry.

    When the active reel uses a 2D still or unkeyed green-screen bypass, returns a clean `skipped`
    receipt so Alex sees immediately that 3D World Generation is optional and wasn't needed here.
    """
    p = dict(stage4_snapshot.params) if stage4_snapshot is not None else {}
    render_mode = str(p.get("render_mode") or "2d_still")
    version = stage4_snapshot.version if stage4_snapshot is not None else 1

    if render_mode != "blender_3d":
        return NodeQCReceipt(
            receipt_id=f"rcpt_3d_set_world_v{version}_{uuid.uuid4().hex[:6]}",
            project_id=project_id,
            node_id="3d_set_world",
            node_version=version,
            node_kind="taste",
            status="skipped",
            active_tool="optional_bypass_2d",
            retry_count=0,
            escalated=False,
            score=9.0,
            plain_english_summary=(
                "Optional 3D World node skipped — this reel uses a 2D set or original studio footage "
                "(no Blender 3D scene generation required)."
            ),
            params_used={"render_mode": render_mode, "set_id": p.get("set_id")},
            metrics={"optional_skipped": True},
        )

    w_info = dict(p.get("world_3d_audit") or {})
    bspec = dict(p.get("blender_spec") or {})
    temp_info = dict(p.get("world_3d_temporal") or {})
    set_label = str(p.get("set_label") or bspec.get("label") or p.get("set_id") or "3D Blender World")
    engine = str(bspec.get("render_engine") or "BLENDER_EEVEE")
    active_tool = WORLD3D_TIER2_TOOL if engine == "CYCLES" else WORLD3D_TIER1_TOOL

    raw_passes = list(w_info.get("passes") or [])
    attempts: list[NodeAttemptRecord] = []
    for idx, pr in enumerate(raw_passes, start=1):
        attempts.append(
            NodeAttemptRecord(
                attempt=int(pr.get("pass_num", idx)),
                tool_name=WORLD3D_TIER2_TOOL if pr.get("engine") == "CYCLES" else WORLD3D_TIER1_TOOL,
                params={"engine": pr.get("engine"), "plausibility": pr.get("plausibility_score")},
                passed=bool(pr.get("passed", True)),
                score=float(pr.get("score", 8.8)),
                metrics={"plausibility_score": pr.get("plausibility_score", 8.8)},
                failure_reason="; ".join(pr.get("issues") or []),
                adjustment_made=str(pr.get("adjustment") or ""),
            )
        )

    tool_switches = [
        ToolSwitchRecord.model_validate(sw) for sw in (w_info.get("tool_switches") or []) if isinstance(sw, dict)
    ]
    escalated = bool(tool_switches)
    world_score = float(w_info.get("score", 8.9))
    temp_passed = bool(temp_info.get("passed", True))
    temp_jumps = len(temp_info.get("jump_timestamps_s") or [])
    final_score = round(min(world_score, float(temp_info.get("score", 9.5))) if not temp_passed else world_score, 2)
    passed = bool(w_info.get("passed", True)) and temp_passed

    status = (
        "failed"
        if not passed
        else ("escalated_passed" if escalated else ("auto_fixed" if len(attempts) > 1 else "passed"))
    )

    evidence: dict[str, str] = {}
    if p.get("world_3d_qc_sheet_uri"):
        evidence["world_3d_qc_sheet"] = str(p["world_3d_qc_sheet_uri"])
    elif p.get("blender_3d_qc_sheet_uri"):
        evidence["world_3d_qc_sheet"] = str(p["blender_3d_qc_sheet_uri"])

    proposals: list[ProcessImprovementProposal] = []
    for raw_prop in (w_info.get("proposals") or []):
        try:
            prop = ProcessImprovementProposal.model_validate(raw_prop)
            proposals.append(prop)
            if brain is not None:
                brain.record_process_proposal(prop)
        except Exception:
            pass

    # If temporal continuity ever caught a loop jump, auto-file a high-priority proposal too!
    if not temp_passed:
        prop = ProcessImprovementProposal(
            proposal_id=f"prop_w3d_temp_{uuid.uuid4().hex[:8]}",
            from_node="3d_set_world",
            target_scope="self",
            severity="architectural",
            project_id=project_id,
            observation=str(temp_info.get("summary") or "Temporal discontinuity detected in 3D backdrop."),
            proposed_upgrade="Ensure Blender 3D backdrop spans 100% of reel duration without looped linear camera moves.",
            rationale="Caught deterministically by full-timeline temporal continuity scanner.",
        )
        proposals.append(prop)
        if brain is not None:
            try:
                brain.record_process_proposal(prop)
            except Exception:
                pass

    summary = str(w_info.get("summary") or f"Built & audited 3D world '{set_label}' via {active_tool} ({final_score:.1f}/10).")
    if temp_info.get("summary"):
        summary = f"{summary} | Motion QC: {temp_info['summary']}"

    return NodeQCReceipt(
        receipt_id=f"rcpt_3d_set_world_v{version}_{uuid.uuid4().hex[:6]}",
        project_id=project_id,
        node_id="3d_set_world",
        node_version=version,
        node_kind="taste",
        status=status,  # type: ignore[arg-type]
        active_tool=active_tool,
        retry_count=max(0, len(attempts) - 1),
        escalated=escalated,
        score=final_score,
        plain_english_summary=summary,
        params_used={
            "set_id": p.get("set_id"),
            "set_label": set_label,
            "world_type": bspec.get("world_type"),
            "render_engine": engine,
            "focal_length_mm": bspec.get("focal_length_mm"),
            "dof_fstop": bspec.get("dof_fstop"),
            "fog_density": bspec.get("fog_density"),
            "stained_glass_emission": bspec.get("stained_glass_emission"),
        },
        metrics={
            "world_passes_run": len(attempts),
            "render_engine": engine,
            "temporal_frames_scanned": temp_info.get("frames_scanned", 0),
            "temporal_jump_count": temp_jumps,
            "loop_seam_detected": bool(temp_info.get("loop_seam_detected", False)),
            "backdrop_duration_s": temp_info.get("duration_s", 0.0),
        },
        attempts=attempts,
        tool_switches=tool_switches,
        translation_lessons=list(w_info.get("lessons") or p.get("blender_3d_lessons") or []),
        evidence_uris=evidence,
        issues=[] if temp_passed else [str(temp_info.get("summary") or "Temporal loop jump detected")],
        improvement_proposals=proposals,
    )
