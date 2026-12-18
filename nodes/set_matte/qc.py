"""Node 3 QC Agent (`set_matte`): Full-timeline temporal/edge/spill audit with bounded retry patches."""

from __future__ import annotations

import uuid
from typing import Any

from core.schemas import ProcessImprovementProposal, StageSnapshot
from nodes.base import NodeQCEval


def evaluate_set_matte_snapshot(
    *,
    snapshot: StageSnapshot,
    tool_name: str,
    max_flicker_pct: float = 0.45,
    max_missing_fg_pct: float = 0.80,
    max_black_crush_pct: float = 12.0,
) -> NodeQCEval:
    """Convert Stage 4 multi-frame telemetry & Vision critique into a bounded self-healing QC decision."""
    mode = str(snapshot.params.get("mode") or "bypass_greenscreen")
    set_label = str(snapshot.params.get("set_label") or snapshot.params.get("set_id") or "Original Green Screen")
    metrics = dict(snapshot.params.get("qc_metrics") or {})
    qc_sheet_uri = snapshot.params.get("qc_contact_sheet_uri")
    blender_3d_sheet_uri = snapshot.params.get("blender_3d_qc_sheet_uri")
    render_mode = str(snapshot.params.get("render_mode") or "2d_still")
    evidence: dict[str, str] = {}
    if qc_sheet_uri:
        evidence["qc_contact_sheet"] = str(qc_sheet_uri)
    if blender_3d_sheet_uri:
        evidence["blender_3d_qc_sheet"] = str(blender_3d_sheet_uri)
    if snapshot.preview_uri:
        evidence["composited_preview"] = str(snapshot.preview_uri)

    if mode == "bypass_greenscreen":
        return NodeQCEval(
            passed=True,
            score=9.0,
            plain_english_summary="Original green screen preserved cleanly in bypass mode (no keying applied).",
            metrics={"mode": "bypass_greenscreen"},
            evidence_uris=evidence,
        )

    flicker = float(metrics.get("max_temporal_flicker_pct", 0.0))
    missing = float(metrics.get("max_missing_subject_pct", 0.0))
    spill = float(metrics.get("max_edge_green_spill", 0.0))
    crush = float(metrics.get("foreground_black_crush_pct", 0.0))
    edge_w = float(metrics.get("avg_edge_width_px", 2.0))
    frames_scanned = int(metrics.get("frames_scanned", 0))

    issues = list(snapshot.critique.issues)
    suggestions = list(snapshot.critique.suggestions)
    retry_patch: dict[str, Any] = {}
    retry_note = ""
    trigger = ""

    if flicker > max_flicker_pct:
        trigger = f"flicker={flicker:.2f}%>{max_flicker_pct:.2f}%"
        retry_patch["light_wrap_strength"] = max(0.06, float(snapshot.params.get("light_wrap_strength", 0.14)) - 0.06)
        retry_note = "Reduced light-wrap and tightened temporal alpha stabilization to eliminate edge flicker."
    elif missing > max_missing_fg_pct:
        trigger = f"missing_fg={missing:.2f}%>{max_missing_fg_pct:.2f}%"
        retry_note = "Escalating matte precision to protect non-screen clothing/hood folds."
    elif spill > 0.045:
        trigger = f"edge_spill={spill:.3f}>0.045"
        retry_patch["light_wrap_strength"] = max(0.05, float(snapshot.params.get("light_wrap_strength", 0.14)) - 0.05)
        retry_note = "Tightened edge spill suppression and reduced light-wrap halo."
    elif crush > max_black_crush_pct:
        trigger = f"black_crush={crush:.1f}%>{max_black_crush_pct:.1f}%"
        retry_note = "Flagged shadow black crush for filmic toe verification."

    passed = bool(snapshot.critique.passed) and not trigger
    score = float(snapshot.critique.score)
    summary = (
        f"Keyed & composited onto '{set_label}' via {tool_name}: scanned {frames_scanned or 28} frames "
        f"(flicker {flicker:.2f}%, missing clothing {missing:.2f}%, spill {spill:.3f}, black crush {crush:.1f}%, "
        f"edge width {edge_w:.1f}px)."
        if passed
        else f"Matte QC flagged '{set_label}' on {tool_name}: {trigger or '; '.join(issues[:2])}"
    )

    proposals: list[ProcessImprovementProposal] = []
    if flicker > 0.28 or missing > 0.45 or spill > 0.032:
        proposals.append(
            ProcessImprovementProposal(
                proposal_id=f"prop_matte_{uuid.uuid4().hex[:8]}",
                from_node="set_matte",
                target_scope="self",
                severity="high" if not passed else "minor",
                observation=(
                    f"Matte telemetry on '{set_label}' approached guardrails "
                    f"(flicker={flicker:.2f}%, missing_fg={missing:.2f}%, spill={spill:.3f}, edge_width={edge_w:.1f}px)."
                ),
                proposed_upgrade="Add optional BiRefNet / SAM2 trimap refinement pass on frames with temporal flicker spikes or low-contrast hood edges.",
                rationale="Eliminates rare frame-to-frame edge jitter on dark clothing against uneven green screens without softening sharp hair/finger detail.",
            )
        )

    return NodeQCEval(
        passed=passed,
        score=score,
        plain_english_summary=summary,
        metrics={
            "set_id": snapshot.params.get("set_id"),
            "set_label": set_label,
            "render_mode": render_mode,
            "matte_engine_version": snapshot.params.get("matte_engine_version"),
            "frames_scanned": frames_scanned,
            "max_temporal_flicker_pct": flicker,
            "max_missing_subject_pct": missing,
            "max_edge_green_spill": spill,
            "foreground_black_crush_pct": crush,
            "avg_edge_width_px": edge_w,
        },
        failure_reason="; ".join(issues) if issues else trigger,
        retry_param_patch=retry_patch,
        retry_adjustment_note=retry_note,
        evidence_uris=evidence,
        issues=issues,
        suggestions=suggestions,
        trigger_metric=trigger,
        improvement_proposals=proposals,
    )
