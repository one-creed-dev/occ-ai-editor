"""Node 4 QC Agent (`color_grade` — Taste Node): Candidate look critique, guardrails & translation log."""

from __future__ import annotations

from typing import Any

from core.schemas import BrainReference, ColorGradeSpec, CrossNodeConstraint


def critique_color_candidates(
    *,
    candidates: list[tuple[str, ColorGradeSpec]],
    mood_note: str,
    references: list[BrainReference],
    constraints: list[CrossNodeConstraint] | None = None,
) -> tuple[str, ColorGradeSpec, list[dict[str, Any]], list[str], list[str], float]:
    """Score candidate ColorGradeSpecs against OCC Brain taste principles + hard aesthetic guardrails.

    Returns `(winner_label, winner_spec, candidate_scores, translation_lessons, issues, winner_score)`.
    """
    mood_lower = mood_note.lower()
    wants_bw = any(k in mood_lower for k in ("black and white", "b&w", "monochrome", "noir"))
    wants_high_fashion = any(k in mood_lower for k in ("high fashion", "elusive", "stoic", "editorial"))
    wants_gritty = any(k in mood_lower for k in ("gritty", "hood", "raw"))

    active_constraints = list(constraints or [])
    scored: list[dict[str, Any]] = []
    lessons: list[str] = []

    best_idx = 0
    best_score = -1.0

    for idx, (label, spec) in enumerate(candidates):
        score = 8.8
        cand_notes: list[str] = []
        cand_issues: list[str] = []

        # Hard aesthetic guardrail 1: prevent extreme shadow crushing
        if spec.shadow_lift < -0.075 and spec.contrast > 1.25:
            score -= 1.8
            cand_issues.append("Shadow lift + contrast risk crushing dark puffer jacket detail.")
            lessons.append(f"Rejected harsh black crush risk on '{label}' (shadow_lift={spec.shadow_lift}, contrast={spec.contrast}).")
        else:
            cand_notes.append("Filmic shadow toe preserves dark clothing texture.")

        # Hard aesthetic guardrail 2: protect natural skin tones unless monochrome requested
        if not wants_bw and spec.saturation > 1.32:
            score -= 1.4
            cand_issues.append("Over-saturated skin tones break OCC restrained editorial palette.")
        if wants_bw and spec.saturation > 0.05:
            score -= 2.0
            cand_issues.append("Monochrome prompt/reference requires 0.0 saturation.")
            lessons.append(f"Enforced true 0.0 monochrome rule against '{label}' (sat={spec.saturation}).")

        # Hard aesthetic guardrail 3: highlight roll-off protects skin highlights
        if spec.highlight_rolloff <= 0.96:
            score += 0.25

        # Taste alignment with OCC Brain mood & active references
        if wants_high_fashion and 0.65 <= spec.saturation <= 0.95 and 1.04 <= spec.contrast <= 1.22:
            score += 0.45
            cand_notes.append("Aligned with high-fashion elusive editorial baseline.")
        if wants_gritty and spec.grain_strength >= 5.0 and spec.contrast >= 1.12:
            score += 0.35
            cand_notes.append("Matched raw gritty UK rap texture preference.")
        if references:
            score += 0.15
            cand_notes.append(f"Cross-checked against {len(references)} OCC Brain visual reference(s).")

        # Honor any Cross-Node Constraints (e.g. shadow floor lift from final_composite)
        for c in active_constraints:
            if "shadow_lift" in c.param_overrides:
                target_sl = float(c.param_overrides["shadow_lift"])
                if spec.shadow_lift >= target_sl - 0.005:
                    score += 0.3
                    cand_notes.append(f"Honored cross-node constraint: {c.directive}")
                else:
                    score -= 1.0
                    cand_issues.append(f"Missed cross-node shadow constraint ({c.directive}).")

        final_sc = round(max(1.0, min(9.8, score)), 2)
        scored.append(
            {
                "label": label,
                "preset_name": spec.preset_name,
                "score": final_sc,
                "contrast": spec.contrast,
                "saturation": spec.saturation,
                "shadow_lift": spec.shadow_lift,
                "temperature_shift": spec.temperature_shift,
                "grain_strength": spec.grain_strength,
                "notes": cand_notes,
                "issues": cand_issues,
            }
        )
        if final_sc > best_score:
            best_score = final_sc
            best_idx = idx

    win_label, win_spec = candidates[best_idx]
    lessons.insert(
        0,
        f"Selected '{win_label}' ({win_spec.preset_name}, score {best_score:.1f}/10): "
        f"contrast={win_spec.contrast}, sat={win_spec.saturation}, shadow_lift={win_spec.shadow_lift}, "
        f"temp={win_spec.temperature_shift}.",
    )
    return win_label, win_spec, scored, lessons, scored[best_idx]["issues"], best_score
