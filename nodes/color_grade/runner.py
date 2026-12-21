"""Node 4 Runner (`color_grade` — Taste Node): Unchained Resolve DI Colorist Fiend & NodeQCReceipt."""

from __future__ import annotations

import uuid
from typing import Any

from core.occ_brain import OCCBrain
from core.schemas import (
    ColorGradeSpec,
    CrossNodeConstraint,
    NodeAttemptRecord,
    NodeLearningEntry,
    NodeQCReceipt,
    ProcessImprovementProposal,
    StageSnapshot,
    ToolSwitchRecord,
)
from nodes.color_grade.color_di_qc import TIER1_TOOL, critique_color_candidates
from pipeline.stage5_color_grade import Stage5ColorGradeService


def build_color_grade_receipt(
    *,
    project_id: str,
    snapshot: StageSnapshot,
    brain: OCCBrain | None = None,
    constraints: list[CrossNodeConstraint] | None = None,
) -> NodeQCReceipt:
    """Build Node 4's Taste QC Receipt surfacing every DI pass, Tier-2 tool switches, learnings & proof sheet."""
    p = snapshot.params
    style_label = str(p.get("style_label") or p.get("preset_name") or "French Nocturne 35mm")
    fiend_passes = list(p.get("colorist_fiend_passes") or [])
    fiend_lessons = list(p.get("colorist_fiend_lessons") or [])
    raw_switches = list(p.get("colorist_fiend_tool_switches") or [])
    missing_tools = list(p.get("colorist_fiend_missing_tools") or [])
    scene_stats = dict(p.get("scene_stats") or {})
    qc_sheet_uri = p.get("color_qc_contact_sheet_uri")
    active_tool = str(p.get("colorist_active_tool") or TIER1_TOOL)
    escalated = bool(p.get("colorist_escalated", False))

    tool_switches: list[ToolSwitchRecord] = []
    for sw in raw_switches:
        try:
            tool_switches.append(ToolSwitchRecord.model_validate(sw))
        except Exception:
            continue

    refs = brain.list_references(category="color_grade") if brain else []
    rules = brain.list_node_rules(node_id="color_grade", project_id=project_id) if brain else []
    influences = [f"{r.scope}:{r.title}" for r in rules]
    for ref in refs[:3]:
        influences.append(f"reference:{ref.title}")
    for c in constraints or []:
        influences.append(f"cross_node_constraint:{c.clash_type}->{c.directive}")

    evidence: dict[str, str] = {}
    if qc_sheet_uri:
        evidence["color_qc_contact_sheet"] = str(qc_sheet_uri)
    if snapshot.lut_uri:
        evidence["baked_cube_lut"] = snapshot.lut_uri
    if snapshot.preview_uri:
        evidence["graded_preview"] = snapshot.preview_uri

    if fiend_passes:
        attempts = [
            NodeAttemptRecord(
                attempt=int(fp.get("pass_num", i + 1)),
                tool_name=str(fp.get("tool_name") or active_tool),
                params={
                    "contrast": fp.get("contrast"),
                    "saturation": fp.get("saturation"),
                    "shadow_lift": fp.get("shadow_lift"),
                    "skin_hue_shift": fp.get("skin_hue_shift"),
                    "shadow_clarity": fp.get("shadow_clarity"),
                    "matte_split": fp.get("use_matte_split"),
                },
                passed=bool(fp.get("passed", True)),
                score=float(fp.get("score", snapshot.critique.score)),
                metrics=dict(fp.get("scopes") or {}),
                failure_reason=str(fp.get("what_needs_fix") or ""),
                adjustment_made=str(fp.get("adjustment_applied") or ""),
            )
            for i, fp in enumerate(fiend_passes)
        ]
        retry_count = max(0, len(fiend_passes) - 1)
        if snapshot.critique.passed and escalated:
            status = "escalated_passed"
        elif snapshot.critique.passed and retry_count > 0:
            status = "auto_fixed"
        elif snapshot.critique.passed:
            status = "passed"
        else:
            status = "failed"
        score = float(snapshot.critique.score)
        issues = list(snapshot.critique.issues)
        lessons = list(fiend_lessons or [snapshot.critique.summary])
        for mt in missing_tools:
            lessons.append(f"[Capability Gap Requested] {mt}")
        summary = snapshot.critique.summary or (
            f"Colorist Fiend graded '{style_label}' across {len(fiend_passes)} DI pass(es) ({score:.1f}/10)."
        )
    else:
        base_spec = ColorGradeSpec(
            preset_name=str(p.get("preset_name") or "french_nocturne_35mm"),
            apply_slog3_to_rec709=bool(p.get("apply_slog3_to_rec709", False)),
            exposure_ev=float(p.get("exposure_ev", 0.0)),
            contrast=float(p.get("contrast", 1.12)),
            saturation=float(p.get("saturation", 0.86)),
            temperature_shift=float(p.get("temperature_shift", 0.0)),
            tint_shift=float(p.get("tint_shift", 0.0)),
            shadow_lift=float(p.get("shadow_lift", 0.0)),
            highlight_rolloff=float(p.get("highlight_rolloff", 0.90)),
            grain_strength=float(p.get("grain_strength", 5.0)),
            vignette=float(p.get("vignette", 0.18)),
        )
        candidates = [("active_look", base_spec)]
        _, _, scored_cands, lessons, issues, score = critique_color_candidates(
            candidates=candidates,
            mood_note=str(p.get("mood_note") or ""),
            references=refs,
            constraints=constraints,
        )
        attempts = [
            NodeAttemptRecord(
                attempt=1,
                tool_name=TIER1_TOOL,
                params={"preset": base_spec.preset_name, "contrast": base_spec.contrast},
                passed=not issues,
                score=score,
                metrics={"notes": "; ".join(scored_cands[0]["notes"])},
            )
        ]
        retry_count = 0
        status = "passed" if not issues else "failed"
        summary = f"Applied '{style_label}' Resolve Cinema DI 33x33x33 LUT ({score:.1f}/10)."

    proposals: list[ProcessImprovementProposal] = []
    for req in (p.get("missing_tool_requests") or []):
        req_s = str(req).strip()
        if req_s:
            prop = ProcessImprovementProposal(
                proposal_id=f"prop_color_{uuid.uuid4().hex[:8]}",
                from_node="color_grade",
                target_scope="engineering_backlog",
                severity="high",
                project_id=project_id,
                observation=f"Colorist Fiend hit a tool limitation while grading '{style_label}' (score {score:.1f}/10).",
                proposed_upgrade=req_s,
                rationale="Requested directly by the unchained Colorist Fiend after reviewing 1:1 Resolve DI plates.",
            )
            proposals.append(prop)
            if brain is not None:
                try:
                    brain.record_process_proposal(prop)
                except Exception:
                    pass
    for gl in (p.get("general_process_learnings") or [])[:2]:
        gl_s = str(gl).strip()
        if gl_s:
            prop = ProcessImprovementProposal(
                proposal_id=f"prop_color_proc_{uuid.uuid4().hex[:8]}",
                from_node="color_grade",
                target_scope="self",
                severity="minor",
                project_id=project_id,
                observation=f"General DI process note from '{style_label}' ({len(attempts)} pass(es)).",
                proposed_upgrade=gl_s,
                rationale="Generalized process improvement distilled during multi-pass Resolve DI.",
            )
            proposals.append(prop)
            if brain is not None:
                try:
                    brain.record_process_proposal(prop)
                except Exception:
                    pass

    return NodeQCReceipt(
        receipt_id=f"rcpt_color_grade_v{snapshot.version}_{uuid.uuid4().hex[:6]}",
        project_id=project_id,
        node_id="color_grade",
        node_version=snapshot.version,
        node_kind="taste",
        status=status,  # type: ignore[arg-type]
        active_tool=active_tool,
        retry_count=retry_count,
        escalated=escalated,
        score=round(score, 2),
        plain_english_summary=summary,
        params_used={
            "style_label": style_label,
            "preset_name": p.get("preset_name"),
            "exposure_ev": p.get("exposure_ev"),
            "contrast": p.get("contrast"),
            "saturation": p.get("saturation"),
            "shadow_lift": p.get("shadow_lift"),
            "skin_hue_shift": p.get("skin_hue_shift", 0.0),
            "shadow_clarity": p.get("shadow_clarity", 0.0),
            "subtractive_density": p.get("subtractive_density"),
            "halation_strength": p.get("halation_strength"),
            "use_matte_split": p.get("use_matte_split", False),
            "fg_exposure_ev": p.get("fg_exposure_ev", 0.0),
            "bg_exposure_ev": p.get("bg_exposure_ev", 0.0),
            "bg_sat_scale": p.get("bg_sat_scale", 1.0),
            "bw_mode": p.get("bw_mode", False),
            "black_floor": p.get("black_floor", 0.0),
        },
        metrics={
            "di_passes_run": len(attempts),
            "color_engine": p.get("color_engine_version", "v4_resolve_di"),
            "matte_split_active": bool(p.get("use_matte_split", False)),
            **scene_stats,
        },
        attempts=attempts,
        tool_switches=tool_switches,
        cross_node_constraints_applied=[c.model_copy(update={"resolved": not issues}) for c in (constraints or [])],
        brain_influences=influences,
        translation_lessons=lessons,
        evidence_uris=evidence,
        issues=issues,
        improvement_proposals=proposals,
    )


def run_color_grade_node(
    *,
    stage5: Stage5ColorGradeService,
    project_id: str,
    stage4_version: int,
    preset_name: str,
    mood_note: str,
    brain: OCCBrain | None = None,
    constraints: list[CrossNodeConstraint] | None = None,
    param_overrides: dict[str, Any] | None = None,
    render_preview: bool = False,
) -> tuple[StageSnapshot, NodeQCReceipt]:
    """Run Node 4 (`color_grade`), applying any cross-node constraints, and emit a Taste NodeQCReceipt."""
    merged_note = mood_note
    applied = list(constraints or [])
    extra_directives: list[str] = []
    for c in applied:
        extra_directives.append(c.directive)
    if param_overrides:
        if float(param_overrides.get("shadow_lift", 0.0)) > 0:
            extra_directives.append("lift shadows slightly cleaner")
        if float(param_overrides.get("temperature_shift", 0.0)) < 0:
            extra_directives.append("colder")
        elif float(param_overrides.get("temperature_shift", 0.0)) > 0:
            extra_directives.append("warmer")
            
    mood_lower = mood_note.lower()
    if "volumetric" in mood_lower or "cloud" in mood_lower or "night sky" in mood_lower:
        extra_directives.append("v8.8 3D Volumetric Night Sky DI: preserve cloud depth p98 0.20-0.28, cap highlights at 0.36, match Frame-0 continuity within 3%")
    if "2:42" in mood_lower or "outro" in mood_lower or "sky pan" in mood_lower or "upward pan" in mood_lower:
        extra_directives.append("apply soft highlight rolloff curve to preserve 3D volumetric cloud detail and caption legibility")
        extra_directives.append("balance exposure and adjust DI curve to preserve top-edge alpha of performer matte")

    if extra_directives:
        merged_note = f"{mood_note} | {'; '.join(extra_directives)}".strip(" |")

    snap = stage5.run(
        project_id=project_id,
        preset_name=preset_name,
        mood_note=merged_note,
        variant_b_preset=None,
        stage4_version=stage4_version,
        render_preview=render_preview,
    )
    receipt = build_color_grade_receipt(
        project_id=project_id,
        snapshot=snap,
        brain=brain,
        constraints=applied,
    )
    stage5.storage.put_json(
        receipt.model_dump(mode="json"),
        stage5.settings.bucket_proxies,
        f"{stage5.versioning.stage_prefix(project_id, 'stage5_color', snap.version)}/qc_receipt.json",
    )
    if brain is not None:
        # Persist general reusable process learnings into OCC Brain (separate from this-edit notes!)
        for gl in list(snap.params.get("colorist_fiend_general_learnings") or [])[:3]:
            brain.append_node_learning(
                NodeLearningEntry(
                    learning_id=f"lrn_color_{uuid.uuid4().hex[:8]}",
                    node_id="color_grade",
                    project_id=project_id,
                    category="general_process_learning",
                    summary=str(gl),
                    what_worked=receipt.plain_english_summary,
                    what_clashed="; ".join(receipt.issues),
                    metrics=receipt.metrics,
                )
            )
    return snap, receipt
