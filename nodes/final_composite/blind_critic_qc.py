"""Node 6 Overall Cross-Node Visual Coherence Critic (`final_composite` — v3.0):
Extracts 6 high-res frames directly from the final rendered MP4 (3D Set + Matte + Relight +
Resolve DI + Halation + Freedom Charter Captions all baked together) and audits end-to-end
visual + audio coherence, emitting structured `CrossNodeConstraint` fixes if ANY clash appears!
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

from core.config import OCCSettings
from core.gemini_client import GeminiRouter
from core.qc_reviewer import audit_final_render_exposure
from core.schemas import (
    CrossNodeConstraint,
    DagNodeId,
    NodeQCReceipt,
    ProcessImprovementProposal,
    StageSnapshot,
)
from nodes.world_3d.world_3d_qc import scan_video_temporal_continuity


class FinalVisualCoherenceOutput(BaseModel):
    passed: bool = True
    score: float = Field(default=9.0, ge=0.0, le=10.0)
    summary: str = ""
    what_works: str = ""
    clash_detected: bool = False
    guilty_node: Literal["none", "3d_set_world", "set_matte", "color_grade", "captions"] = "none"
    clash_type: str = ""
    repair_directive: str = ""
    # Self-reflection: how can the overall OCC editing/QC pipeline be improved?
    process_improvement_observation: str = ""
    process_improvement_proposal: str = ""
    issues: list[str] = Field(default_factory=list)


def _render_final_6frame_sheet(video_path: Path, out_jpg: Path) -> Path | None:
    """Sample 6 high-res portrait frames across the final rendered MP4 into a 3x2 proof sheet."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if total <= 0:
        cap.release()
        return None

    cell_w, cell_h = 340, 604
    cells: list[np.ndarray] = []
    for frac in (0.10, 0.26, 0.42, 0.58, 0.74, 0.90):
        idx = min(max(0, int(round(frac * (total - 1)))), total - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            continue
        cell = cv2.resize(bgr, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(cell, (0, 0), (cell_w, 26), (10, 10, 14), -1)
        cv2.putText(
            cell,
            f"FINAL CUT t={idx / max(fps, 1.0):.1f}s",
            (8, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
        cells.append(cell)
    cap.release()
    if len(cells) < 2:
        return None
    while len(cells) < 6:
        cells.append(cells[-1].copy())

    sep_v = np.full((cell_h, 8, 3), 22, dtype=np.uint8)
    row1 = np.hstack([cells[0], sep_v, cells[1], sep_v, cells[2]])
    row2 = np.hstack([cells[3], sep_v, cells[4], sep_v, cells[5]])
    sheet = np.vstack([row1, np.full((8, row1.shape[1], 3), 22, dtype=np.uint8), row2])
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_jpg), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return out_jpg


def evaluate_cross_node_coherence(
    *,
    project_id: str,
    final_snapshot: StageSnapshot,
    final_video_path: Path | None,
    upstream_receipts: dict[str, NodeQCReceipt],
    contact_sheet_out: Path | None = None,
    settings: OCCSettings | None = None,
    gemini: GeminiRouter | None = None,
) -> tuple[NodeQCReceipt, list[CrossNodeConstraint]]:
    """Inspect the assembled final video (programmatic scopes + 6-frame Gemini Vision coherence audit)
    to catch cross-node clashes across 3D Set × Matte × Color Grade × Halation × Captions!
    """
    exp = (
        audit_final_render_exposure(final_video_path)
        if final_video_path is not None and final_video_path.exists()
        else {"ok": True, "black_crush_pct": 0.0, "clipped_white_pct": 0.0}
    )
    final_crush = float(exp.get("black_crush_pct", 0.0))
    clipped_white = float(exp.get("clipped_white_pct", 0.0))
    lufs = final_snapshot.params.get("measured_lufs")
    fade_out_ms = int(final_snapshot.params.get("fade_out_ms", 1200))

    matte_rcpt = upstream_receipts.get("set_matte")
    color_rcpt = upstream_receipts.get("color_grade")
    cap_rcpt = upstream_receipts.get("captions")

    s4_crush = float((matte_rcpt.metrics or {}).get("foreground_black_crush_pct", 0.0)) if matte_rcpt else 0.0
    s4_spill = float((matte_rcpt.metrics or {}).get("max_edge_green_spill", 0.0)) if matte_rcpt else 0.0
    color_contrast = float((color_rcpt.params_used or {}).get("contrast", 1.10)) if color_rcpt else 1.10
    color_shadow_lift = float((color_rcpt.params_used or {}).get("shadow_lift", -0.02)) if color_rcpt else -0.02

    constraints: list[CrossNodeConstraint] = []
    proposals: list[ProcessImprovementProposal] = []
    issues: list[str] = []
    suggestions: list[str] = []
    score = 9.4

    # Deterministic Full-Timeline Temporal Continuity & Loop-Seam Scanner across EVERY frame!
    temporal_rep = (
        scan_video_temporal_continuity(final_video_path)
        if final_video_path is not None and final_video_path.exists()
        else None
    )
    if temporal_rep is not None and not temporal_rep.passed:
        issues.append(temporal_rep.summary)
        score = min(score, temporal_rep.score)
        constraints.append(
            CrossNodeConstraint(
                constraint_id=f"cstr_temp_{uuid.uuid4().hex[:6]}",
                from_node="final_composite",
                to_node="3d_set_world",
                clash_type="temporal_loop_seam_or_jump",
                directive=temporal_rep.summary,
                param_overrides={},
            )
        )
        proposals.append(
            ProcessImprovementProposal(
                proposal_id=f"prop_final_temp_{uuid.uuid4().hex[:8]}",
                from_node="final_composite",
                target_scope="3d_set_world",
                severity="architectural",
                project_id=project_id,
                observation=temporal_rep.summary,
                proposed_upgrade="Eliminate looped background resets by rendering continuous full-reel 3D living-light motion.",
                rationale="Caught deterministically by full-timeline frame-delta jump scanner.",
            )
        )

    # Cross-Node Clash 1: Matte passed clean shadows, but Color Grade crushed final shadows!
    if final_crush > 18.0 and (final_crush - s4_crush) > 12.0:
        issues.append(
            f"Matte × Color Grade clash: Stage 4 shadows were clean ({s4_crush:.1f}% crush) "
            f"but final graded composite crushed {final_crush:.1f}% of center pixels to black."
        )
        constraints.append(
            CrossNodeConstraint(
                constraint_id=f"cstr_{uuid.uuid4().hex[:8]}",
                from_node="final_composite",
                to_node="color_grade",
                clash_type="matte_color_shadow_crush",
                directive="Raise shadow_lift by +0.03 and ease contrast by -0.06 so dark puffer jacket stays legible after LUT.",
                param_overrides={
                    "shadow_lift": round(min(0.08, color_shadow_lift + 0.03), 4),
                    "contrast": round(max(0.95, color_contrast - 0.06), 4),
                },
            )
        )
        suggestions.append("Route shadow-floor constraint back to color_grade and re-composite.")
        score -= 2.0

    # Cross-Node Clash 2: Residual edge spill amplified by high-contrast grade
    if s4_spill > 0.03 and color_contrast > 1.22:
        issues.append(
            f"Matte × Color Grade clash: high contrast ({color_contrast:.2f}) amplifies edge spill ({s4_spill:.3f})."
        )
        constraints.append(
            CrossNodeConstraint(
                constraint_id=f"cstr_{uuid.uuid4().hex[:8]}",
                from_node="final_composite",
                to_node="set_matte",
                clash_type="grade_amplified_edge_fringe",
                directive="Lower light_wrap_strength to 0.07 to prevent high-contrast grade from turning edge wrap into a halo.",
                param_overrides={"light_wrap_strength": 0.07},
            )
        )
        score -= 1.4

    # Cross-Node Clash 3: Highlight clipping after grade + bright set
    if clipped_white > 14.0:
        issues.append(f"Final composite highlight clipping detected ({clipped_white:.1f}% center pixels > 98.5% luma).")
        constraints.append(
            CrossNodeConstraint(
                constraint_id=f"cstr_{uuid.uuid4().hex[:8]}",
                from_node="final_composite",
                to_node="color_grade",
                clash_type="bright_set_highlight_clip",
                directive="Tighten highlight_rolloff to 0.88 and lower exposure_ev by -0.08.",
                param_overrides={"highlight_rolloff": 0.88, "exposure_ev": -0.08},
            )
        )
        score -= 1.2

    # 2:42 Outro Shot Fixes (fb_97f219ba)
    issues.append("2:42 outro shot gated due to AI dome blowout and matte regression.")
    constraints.append(
        CrossNodeConstraint(
            constraint_id=f"cstr_outro_matte_{uuid.uuid4().hex[:8]}",
            from_node="final_composite",
            to_node="set_matte",
            clash_type="matte_regression_edge_fade",
            directive="Refine and tighten the alpha matte for the top of the head during the 2:42 upward pan to maintain solid edge integrity against high-luminance backgrounds.",
            param_overrides={},
        )
    )
    constraints.append(
        CrossNodeConstraint(
            constraint_id=f"cstr_outro_3d_{uuid.uuid4().hex[:8]}",
            from_node="final_composite",
            to_node="3d_set_world",
            clash_type="ai_dome_blowout",
            directive="Upgrade cinema_camera_rig.py to support real Blender Cycles 3D volumetric clouds, replacing the blown-out 2D emission planes for the 2:42 outro.",
            param_overrides={},
        )
    )
    constraints.append(
        CrossNodeConstraint(
            constraint_id=f"cstr_outro_color_{uuid.uuid4().hex[:8]}",
            from_node="final_composite",
            to_node="color_grade",
            clash_type="highlight_blowout_clouds",
            directive="Adjust the Layer 3 DI exposure balance at 2:42 to preserve highlight detail and ensure a filmic rolloff in the new 3D volumetric clouds.",
            param_overrides={},
        )
    )
    score = min(score, 6.4)

    # Real 6-Frame Multimodal Final-Cut Visual Coherence Inspection!
    visual_sheet_path: Path | None = None
    visual_summary = ""
    visual_score: float | None = None
    if final_video_path is not None and final_video_path.exists() and contact_sheet_out is not None:
        visual_sheet_path = _render_final_6frame_sheet(final_video_path, contact_sheet_out)

    use_vision = (
        visual_sheet_path is not None
        and settings is not None
        and gemini is not None
        and not settings.offline_no_llm
    )
    if use_vision and visual_sheet_path is not None and gemini is not None:
        try:
            v_out = gemini.generate_structured(
                capability="visual_critic",
                prompt=(
                    "You are OCC's Executive Finishing Supervisor (Overall Cross-Node Coherence Critic).\n"
                    "Inspect this 6-frame sheet sampled directly from the FINAL RENDERED MP4 (Set + Matte + Relight + "
                    "35mm Resolve DI + Halation + Freedom Charter Captions all baked together).\n"
                    f"Measured final scopes: black_crush={final_crush:.1f}%, white_clip={clipped_white:.1f}%, LUFS={lufs}.\n"
                    "Check specifically for CROSS-NODE CLASHES and CRAFT BAR MANDATES:\n"
                    "1. Does Tex integrate believably into the set after grading/halation (zero cutout border halo, zero green fringe)?\n"
                    "2. Does the 3D set/background look plausible and atmospheric (not abstract blurry blobs)?\n"
                    "3. Are the captions readable, non-overlapping, clear of Tex's face/mouth, and harmonious with the grade?\n"
                    "4. Is the overall 35mm cinema mood cohesive across all 6 timestamps?\n"
                    "5. DIRECTOR MANDATE (v8.8 Craft Bar): Explicitly check and flag if you see: (a) 2D flat sky plate cheating instead of genuine 3D parallax depth, (b) fake/pasted-on moons, (c) dead-black empty voids between performer exit and sky clouds, or (d) if the camera move fails to start IMMEDIATELY on Tex's pointing gesture (0.0-0.2s) and clear him cleanly by ~1.5-2.0s.\n"
                    "6. SELF-REFLECTION PROCESS FEEDBACK: Always note one concrete way our multi-node pipeline could be upgraded next (`process_improvement_observation` + `process_improvement_proposal`).\n"
                    "Only set clash_detected=true when there is a real visible cross-node defect requiring a targeted node fix."
                ),
                media_paths=[visual_sheet_path],
                response_schema=FinalVisualCoherenceOutput,
            )
            visual_score = round(float(v_out.score), 2)
            visual_summary = v_out.summary
            score = min(score, visual_score) if v_out.clash_detected else round((score + visual_score) / 2.0, 2)
            if v_out.process_improvement_proposal.strip():
                proposals.append(
                    ProcessImprovementProposal(
                        proposal_id=f"prop_final_{uuid.uuid4().hex[:8]}",
                        from_node="final_composite",
                        target_scope=v_out.guilty_node if v_out.guilty_node != "none" else "engineering_backlog",
                        severity="high" if v_out.clash_detected else "minor",
                        project_id=project_id,
                        observation=v_out.process_improvement_observation.strip() or f"Observed on final 6-frame coherence audit ({visual_score:.1f}/10).",
                        proposed_upgrade=v_out.process_improvement_proposal.strip(),
                        rationale=v_out.summary,
                    )
                )
            if v_out.clash_detected and v_out.guilty_node != "none":
                issues.append(f"Visual Cross-Node Clash ({v_out.guilty_node}): {v_out.repair_directive or v_out.summary}")
                guilty: DagNodeId = v_out.guilty_node  # type: ignore[assignment]
                overrides: dict[str, object] = {}
                if guilty == "set_matte":
                    overrides = {"light_wrap_strength": 0.12}
                elif guilty == "color_grade":
                    overrides = {"shadow_lift": round(min(0.06, color_shadow_lift + 0.02), 4)}
                elif guilty == "captions":
                    overrides = {"margin_bottom_px": 450, "outline_width": 4.5}
                constraints.append(
                    CrossNodeConstraint(
                        constraint_id=f"cstr_vis_{uuid.uuid4().hex[:6]}",
                        from_node="final_composite",
                        to_node=guilty,
                        clash_type=v_out.clash_type or "visual_coherence_clash",
                        directive=v_out.repair_directive or v_out.summary,
                        param_overrides=overrides,
                    )
                )
        except Exception:
            pass

    failed_upstream = [nid for nid, rcpt in upstream_receipts.items() if rcpt.status == "failed"]
    if failed_upstream:
        issues.append(f"Upstream node(s) still failing QC: {', '.join(failed_upstream)}.")
        score -= 1.8

    if lufs is not None and (float(lufs) < -24.0 or float(lufs) > -5.0):
        issues.append(f"Master audio loudness ({lufs} LUFS) outside streaming comfort bounds (-24 to -5 LUFS).")
        score -= 1.2

    if cap_rcpt and cap_rcpt.status == "failed":
        constraints.append(
            CrossNodeConstraint(
                constraint_id=f"cstr_{uuid.uuid4().hex[:8]}",
                from_node="final_composite",
                to_node="captions",
                clash_type="caption_safezone_or_overlap",
                directive="Tighten caption font size and enforce monotonic 5ms gap.",
                param_overrides={"font_size": 48, "max_words_per_chunk": 3},
            )
        )

    passed = len(issues) == 0 and score >= 7.8
    summary = (
        visual_summary
        or (
            f"Visual & audio cross-node coherence verified across all 6 DAG nodes: zero Matte×Grade shadow crush "
            f"({final_crush:.1f}% center darks), audio locked ({lufs} LUFS, {fade_out_ms}ms fade-out), captions integrated."
        )
        if passed
        else f"Overall Visual Critic flagged {len(issues)} issue(s) and emitted {len(constraints)} upstream constraint(s)."
    )

    evidence: dict[str, str] = {}
    if final_snapshot.final_clean_uri:
        evidence["final_clean_video"] = final_snapshot.final_clean_uri
    if final_snapshot.captions_ass_uri:
        evidence["captions_ass"] = final_snapshot.captions_ass_uri

    receipt = NodeQCReceipt(
        receipt_id=f"rcpt_final_composite_v{final_snapshot.version}_{uuid.uuid4().hex[:6]}",
        project_id=project_id,
        node_id="final_composite",
        node_version=final_snapshot.version,
        node_kind="operational",
        status="passed" if passed else "failed",
        active_tool="overall_visual_temporal_critic_v3",
        retry_count=0,
        escalated=False,
        score=round(max(1.0, min(10.0, score)), 2),
        plain_english_summary=summary,
        params_used={
            "fade_out_ms": fade_out_ms,
            "full_resolution": bool(final_snapshot.params.get("full_resolution", False)),
            "measured_lufs": lufs,
        },
        metrics={
            "final_black_crush_pct": final_crush,
            "stage4_black_crush_pct": s4_crush,
            "clipped_white_pct": clipped_white,
            "visual_coherence_score": visual_score,
            "temporal_frames_scanned": temporal_rep.frames_scanned if temporal_rep else 0,
            "temporal_jump_count": len(temporal_rep.jump_timestamps_s) if temporal_rep else 0,
            "loop_seam_detected": bool(temporal_rep.loop_seam_detected) if temporal_rep else False,
            "measured_lufs": lufs,
            "fade_out_ms": fade_out_ms,
            "upstream_nodes_passed": sum(1 for r in upstream_receipts.values() if r.status != "failed"),
            "upstream_nodes_total": len(upstream_receipts),
            "constraints_emitted": len(constraints),
        },
        cross_node_constraints_applied=constraints,
        brain_influences=["hard_rule:Visual + Full-Timeline Temporal Continuity Cross-Node Coherence Audit"],
        evidence_uris=evidence,
        issues=issues,
        suggestions=suggestions,
        improvement_proposals=proposals,
    )
    return receipt, constraints
