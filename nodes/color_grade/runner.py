"""Node 4 Runner (`color_grade` — Taste Node): Reference-guided candidate critique & NodeQCReceipt."""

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
    StageSnapshot,
)
from nodes.color_grade.qc import critique_color_candidates
from pipeline.stage5_color_grade import Stage5ColorGradeService


def build_color_grade_receipt(
    *,
    project_id: str,
    snapshot: StageSnapshot,
    brain: OCCBrain | None = None,
    constraints: list[CrossNodeConstraint] | None = None,
) -> NodeQCReceipt:
    """Evaluate a Stage 5 color snapshot as a Taste Node with candidate critique & Brain influences."""
    p = snapshot.params
    base_spec = ColorGradeSpec(
        preset_name=str(p.get("preset_name") or "occ_high_fashion_elusive"),
        apply_slog3_to_rec709=bool(p.get("apply_slog3_to_rec709", False)),
        exposure_ev=float(p.get("exposure_ev", 0.0)),
        contrast=float(p.get("contrast", 1.12)),
        saturation=float(p.get("saturation", 0.85)),
        temperature_shift=float(p.get("temperature_shift", 0.0)),
        tint_shift=float(p.get("tint_shift", 0.0)),
        shadow_lift=float(p.get("shadow_lift", -0.02)),
        highlight_rolloff=float(p.get("highlight_rolloff", 0.92)),
        grain_strength=float(p.get("grain_strength", 4.0)),
        vignette=float(p.get("vignette", 0.20)),
    )
    # Build comparison candidates to record explicit taste evaluation & translation lessons
    candidates: list[tuple[str, ColorGradeSpec]] = [
        ("active_look", base_spec),
        (
            "softer_shadow_editorial",
            base_spec.model_copy(
                update={
                    "shadow_lift": round(min(0.10, base_spec.shadow_lift + 0.025), 4),
                    "contrast": round(max(0.85, base_spec.contrast - 0.05), 4),
                }
            ),
        ),
    ]
    refs = brain.list_references(category="color_grade") if brain else []
    rules = brain.list_node_rules(node_id="color_grade", project_id=project_id) if brain else []
    influences = [f"{r.scope}:{r.title}" for r in rules]
    for ref in refs[:3]:
        influences.append(f"reference:{ref.title}")
    for c in constraints or []:
        influences.append(f"cross_node_constraint:{c.clash_type}->{c.directive}")

    mood = str(p.get("mood_note") or "")
    win_label, _win_spec, scored_cands, lessons, issues, score = critique_color_candidates(
        candidates=candidates,
        mood_note=mood,
        references=refs,
        constraints=constraints,
    )
    evidence: dict[str, str] = {}
    if snapshot.lut_uri:
        evidence["baked_cube_lut"] = snapshot.lut_uri
    if snapshot.preview_uri:
        evidence["graded_preview"] = snapshot.preview_uri

    attempts = [
        NodeAttemptRecord(
            attempt=i + 1,
            tool_name="ocio_filmic_3dlut_synthesizer",
            params={
                "candidate": c["label"],
                "contrast": c["contrast"],
                "saturation": c["saturation"],
                "shadow_lift": c["shadow_lift"],
            },
            passed=len(c["issues"]) == 0,
            score=float(c["score"]),
            metrics={"notes": "; ".join(c["notes"])},
            failure_reason="; ".join(c["issues"]),
        )
        for i, c in enumerate(scored_cands)
    ]

    summary = (
        f"Synthesized '{base_spec.preset_name}' 3D LUT with filmic black toe "
        f"(contrast {base_spec.contrast:.2f}, sat {base_spec.saturation:.2f}, shadow_lift {base_spec.shadow_lift:+.3f}); "
        f"evaluated {len(candidates)} candidates against {len(rules)} Brain rules & {len(refs)} reference(s)."
    )

    return NodeQCReceipt(
        receipt_id=f"rcpt_color_grade_v{snapshot.version}_{uuid.uuid4().hex[:6]}",
        project_id=project_id,
        node_id="color_grade",
        node_version=snapshot.version,
        node_kind="taste",
        status="passed" if not issues else "failed",
        active_tool="ocio_filmic_3dlut_synthesizer",
        retry_count=0,
        escalated=False,
        score=score,
        plain_english_summary=summary,
        params_used={
            "preset_name": base_spec.preset_name,
            "exposure_ev": base_spec.exposure_ev,
            "contrast": base_spec.contrast,
            "saturation": base_spec.saturation,
            "temperature_shift": base_spec.temperature_shift,
            "shadow_lift": base_spec.shadow_lift,
            "grain_strength": base_spec.grain_strength,
            "vignette": base_spec.vignette,
            "winning_candidate": win_label,
        },
        metrics={
            "candidates_evaluated": len(candidates),
            "references_checked": len(refs),
            "filmic_black_toe": True,
            "monochrome": base_spec.saturation <= 0.01,
        },
        attempts=attempts,
        cross_node_constraints_applied=[c.model_copy(update={"resolved": not issues}) for c in (constraints or [])],
        brain_influences=influences,
        translation_lessons=lessons,
        evidence_uris=evidence,
        issues=issues,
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
    if brain is not None and receipt.translation_lessons:
        brain.append_node_learning(
            NodeLearningEntry(
                learning_id=f"lrn_color_{uuid.uuid4().hex[:8]}",
                node_id="color_grade",
                project_id=project_id,
                category="translation_lesson",
                summary=receipt.translation_lessons[0],
                what_worked=receipt.plain_english_summary,
                what_clashed="; ".join(receipt.issues),
                metrics=receipt.metrics,
            )
        )
    return snap, receipt
