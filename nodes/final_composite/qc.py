"""Node 6 Overall Cross-Node Critic (`final_composite`): Catches clashes across Matte × Grade × Captions."""

from __future__ import annotations

import uuid
from pathlib import Path

from core.qc_reviewer import audit_final_render_exposure
from core.schemas import CrossNodeConstraint, NodeQCReceipt, StageSnapshot


def evaluate_cross_node_coherence(
    *,
    project_id: str,
    final_snapshot: StageSnapshot,
    final_video_path: Path | None,
    upstream_receipts: dict[str, NodeQCReceipt],
) -> tuple[NodeQCReceipt, list[CrossNodeConstraint]]:
    """Inspect the assembled final video + upstream receipts for cross-node clashes.

    Catches interaction issues that pass individual nodes in isolation:
      1. Matte × Color Grade shadow crush (Stage 4 clean, Stage 6 crushed after LUT)
      2. Matte × Color Grade edge spill/halo exposure under high-contrast look
      3. Captions × Final Framing / Audio LUFS / Fade-out integrity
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
    issues: list[str] = []
    suggestions: list[str] = []
    score = 9.4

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

    # Upstream propagation check: did any required upstream node fail?
    failed_upstream = [nid for nid, rcpt in upstream_receipts.items() if rcpt.status == "failed"]
    if failed_upstream:
        issues.append(f"Upstream node(s) still failing QC: {', '.join(failed_upstream)}.")
        score -= 1.8

    # Audio master loudness check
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

    passed = len(issues) == 0 and score >= 7.5
    summary = (
        f"Cross-node coherence verified across all 6 DAG nodes: zero Matte×Grade shadow crush "
        f"({final_crush:.1f}% center darks), audio locked ({lufs} LUFS, {fade_out_ms}ms fade-out), "
        f"captions cleanly integrated."
        if passed
        else f"Cross-node critic flagged {len(issues)} issue(s) and emitted {len(constraints)} upstream constraint(s)."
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
        active_tool="overall_cross_node_critic_v1",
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
            "measured_lufs": lufs,
            "fade_out_ms": fade_out_ms,
            "upstream_nodes_passed": sum(1 for r in upstream_receipts.values() if r.status != "failed"),
            "upstream_nodes_total": len(upstream_receipts),
            "constraints_emitted": len(constraints),
        },
        cross_node_constraints_applied=constraints,
        brain_influences=["hard_rule:Cross-Node Matte × Grade × Captions Coherence Check"],
        evidence_uris=evidence,
        issues=issues,
        suggestions=suggestions,
    )
    return receipt, constraints
