"""1-Step Broad Human Feedback Distiller & Multi-Node Routing Engine.

Decomposes plain-English feedback on a finished video into concrete, node-scoped directives:
  - Routes each directive to the responsible DAG node (`base_take`, `set_matte`, `color_grade`,
    `captions`, `final_composite`)
  - Persists explicit `BrainRule` records (`one_off` | `brain_preference` | `hard_rule`) in
    that node's mirrored OCC Brain folder (`nodes/{node_id}/rules.json`)
  - Logs an immutable `FeedbackDistillationEvent` in the Feedback & Rule Audit Trail
  - Triggers targeted re-runs of ONLY the affected node(s) and downstream assembly.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from core.config import OCCSettings
from core.gemini_client import GeminiRouter
from core.occ_brain import OCCBrain
from core.schemas import (
    BrainRule,
    DistilledFeedbackDirective,
    FeedbackDistillationEvent,
    RuleScope,
)


class LLMFeedbackDistillation(BaseModel):
    overall_rationale: str = ""
    directives: list[DistilledFeedbackDirective] = Field(default_factory=list)


class FeedbackDistiller:
    """Distills broad human feedback into targeted node-level updates & scoped OCC Brain rules."""

    def __init__(
        self,
        *,
        settings: OCCSettings,
        brain: OCCBrain,
        gemini: GeminiRouter | None = None,
    ) -> None:
        self.settings = settings
        self.brain = brain
        self.gemini = gemini or GeminiRouter(settings)

    def _infer_default_scope(self, text: str) -> RuleScope:
        low = text.lower()
        if any(k in low for k in ("just for this", "only this reel", "one-off", "one off", "this video only")):
            return "one_off"
        if any(k in low for k in ("always ", "never ", "must ", "hard rule", "stop doing", "ban ")):
            return "hard_rule"
        return "brain_preference"

    def _deterministic_distill(
        self,
        human_feedback: str,
        default_scope: RuleScope,
    ) -> tuple[str, list[DistilledFeedbackDirective]]:
        """Fast deterministic multi-node fallback router (works offline & guarantees clean unit tests)."""
        low = human_feedback.lower()
        directives: list[DistilledFeedbackDirective] = []

        # Color Grade signals
        color_updates: dict[str, Any] = {}
        color_notes: list[str] = []
        if any(k in low for k in ("colder", "cooler", "bluer", "cold")):
            color_updates["temperature_shift"] = -0.14
            color_notes.append("shift color temperature colder (-0.14)")
        elif any(k in low for k in ("warmer", "golden", "warm")):
            color_updates["temperature_shift"] = 0.14
            color_notes.append("shift color temperature warmer (+0.14)")
        if any(k in low for k in ("too dark", "black is clipping", "blacks clipping", "lift shadow", "jacket too dark", "crushed")):
            color_updates["shadow_lift"] = 0.03
            color_updates["contrast"] = -0.05
            color_notes.append("lift shadow floor (+0.03) and ease contrast to protect dark jacket detail")
        if any(k in low for k in ("grittier", "more gritty", "gritty", "more hood")):
            color_updates["contrast"] = 0.08
            color_updates["grain_strength"] = 4.0
            color_notes.append("add gritty contrast and subtle film grain")
        if any(k in low for k in ("black and white", "b&w", "monochrome")):
            color_updates["saturation"] = 0.0
            color_notes.append("switch to true 0.0 saturation monochrome")

        if color_updates:
            directives.append(
                DistilledFeedbackDirective(
                    node_id="color_grade",
                    action_summary="; ".join(color_notes).capitalize(),
                    param_updates=color_updates,
                    rule_title=f"Color feedback: {color_notes[0][:48]}",
                    rule_directive=f"Apply color adjustment: {'; '.join(color_notes)} (from feedback: '{human_feedback[:120]}').",
                    scope=default_scope,
                )
            )

        # Set / Matte signals
        matte_updates: dict[str, Any] = {}
        matte_notes: list[str] = []
        if any(k in low for k in ("green screen", "greenscreen", "hood", "halo", "glow", "fuzzy", "fringe", "rotoscop", "mask")):
            matte_updates["light_wrap_strength"] = 0.08
            matte_notes.append("tighten edge light-wrap (0.08) and enforce strict ResNet50 adaptive matting")
            directives.append(
                DistilledFeedbackDirective(
                    node_id="set_matte",
                    action_summary="; ".join(matte_notes).capitalize(),
                    param_updates=matte_updates,
                    rule_title="Strict matte edge & silhouette protection",
                    rule_directive=f"Enforce tight edge wrap & ResNet50 matte verification (from feedback: '{human_feedback[:120]}').",
                    scope="hard_rule" if "always" in low or "never" in low else default_scope,
                )
            )

        # Captions signals
        cap_updates: dict[str, Any] = {}
        cap_notes: list[str] = []
        if any(k in low for k in ("caption", "subtitle", "text", "overlap", "highlighting")):
            if any(k in low for k in ("no caption", "remove caption", "hide caption", "turn off caption")):
                cap_updates["burn_captions"] = False
                cap_notes.append("disable burned-in captions")
            elif any(k in low for k in ("smaller", "tighter", "compact")):
                cap_updates["font_size"] = 48
                cap_updates["max_words_per_chunk"] = 3
                cap_notes.append("use tighter compact caption sizing (48px, 3 words/chunk)")
            elif any(k in low for k in ("punchline", "impact", "bigger", "bolder")):
                cap_updates["caption_style"] = "occ_punchline_impact"
                cap_notes.append("switch to high-impact punchline caption typography")
            else:
                cap_updates["caption_style"] = "occ_bold_clean"
                cap_notes.append("re-verify caption timing & safe-zone typography")
            directives.append(
                DistilledFeedbackDirective(
                    node_id="captions",
                    action_summary="; ".join(cap_notes).capitalize(),
                    param_updates=cap_updates,
                    rule_title=f"Captions: {cap_notes[0][:48]}",
                    rule_directive=f"{cap_notes[0].capitalize()} (from feedback: '{human_feedback[:120]}').",
                    scope=default_scope,
                )
            )

        # Base Take signals
        if any(k in low for k in ("single take", "no cut", "stop cutting", "stoic", "energy")):
            base_updates: dict[str, Any] = {"cut_style": "single_take"}
            directives.append(
                DistilledFeedbackDirective(
                    node_id="base_take",
                    action_summary="Enforce clean continuous single-take selection matching requested performance vibe.",
                    param_updates=base_updates,
                    rule_title="Base take performance preference",
                    rule_directive=f"Honor take selection note: '{human_feedback[:120]}'.",
                    scope=default_scope,
                )
            )

        # Final Composite / Audio Fade signals
        if any(k in low for k in ("fade out", "fade-out", "fade", "audio", "linger")):
            fade_ms = 1800 if any(k in low for k in ("longer", "slower", "more fade")) else 600 if "shorter" in low else 1200
            directives.append(
                DistilledFeedbackDirective(
                    node_id="final_composite",
                    action_summary=f"Set end-of-reel master audio fade-out to {fade_ms}ms.",
                    param_updates={"fade_out_ms": fade_ms},
                    rule_title=f"Audio fade-out {fade_ms}ms",
                    rule_directive=f"Apply {fade_ms}ms smooth end fade-out on final master.",
                    scope=default_scope,
                )
            )

        # Catch-all creative note routes to color_grade taste node
        if not directives:
            directives.append(
                DistilledFeedbackDirective(
                    node_id="color_grade",
                    action_summary=f"Incorporate creative mood note into color grade: '{human_feedback[:100]}'",
                    param_updates={"color_mood_note": human_feedback},
                    rule_title=f"Creative direction: {human_feedback[:42]}",
                    rule_directive=human_feedback,
                    scope=default_scope,
                )
            )

        rationale = f"Distilled feedback into {len(directives)} targeted node directive(s) ({', '.join(d.node_id for d in directives)})."
        return rationale, directives

    def distill(
        self,
        *,
        project_id: str,
        human_feedback: str,
        default_scope: RuleScope | None = None,
        annotated_frame_path: Path | None = None,
    ) -> tuple[str, list[DistilledFeedbackDirective]]:
        """Decompose broad human feedback (+ optional circled frame PNG) into structured per-node directives."""
        scope = default_scope or self._infer_default_scope(human_feedback)
        det_rationale, det_directives = self._deterministic_distill(human_feedback, scope)
        if self.settings.offline_no_llm:
            return det_rationale, det_directives

        try:
            spatial_hint = (
                "\nANNOTATED FRAME ATTACHED: Alex paused the video and drew a bright red/amber circle/box directly "
                "on the exact region of the frame to fix! Inspect the circled region carefully to decide which DAG node "
                "(set_matte / blender 3D lighting, color_grade, or captions) owns the circled issue.\n"
                if annotated_frame_path is not None and annotated_frame_path.exists()
                else ""
            )
            prompt = f"""You are the Overall Feedback Orchestrator for One Creed Collective's 6-node AI Video Editor DAG.
Nodes:
- sync_audio: audio alignment & word timing
- base_take: single-take selection & lip-sync trim
- set_matte: green-screen matting, edge decontamination, light-wrap, 2D & Blender 3D background sets, relighting
- color_grade: French 35mm Cinema DI (3-way wheels, skin qualifier, shadow clarity, matte-split FG/BG, halation, grain, monochrome)
- captions: OCC Freedom Charter custom font & kinetic typography, font size, safe zones, burn_captions on/off
- final_composite: master audio fade_out_ms, cross-node coherence
{spatial_hint}
Alex's broad feedback on project '{project_id}':
"{human_feedback}"

Default scope inferred: "{scope}" (use "hard_rule" for strict never/always rules, "one_off" for this-reel-only tweaks, otherwise "brain_preference").
Baseline deterministic routing: {json.dumps([d.model_dump(mode="json") for d in det_directives])}

Return strict JSON matching LLMFeedbackDistillation:
- overall_rationale: concise 1-sentence summary of how the feedback splits across nodes.
- directives: 1-3 concrete DistilledFeedbackDirective items ONLY for the nodes actually affected. Keep param_updates conservative and valid.
"""
            media = [annotated_frame_path] if (annotated_frame_path and annotated_frame_path.exists()) else None
            out = self.gemini.generate_structured(
                tier="pro" if media is None else "flash",
                prompt=prompt,
                media_paths=media,
                response_schema=LLMFeedbackDistillation,
                temperature=0.2,
            )
            if out.directives:
                return out.overall_rationale or det_rationale, out.directives
        except Exception:
            pass
        return det_rationale, det_directives

    def apply_broad_feedback(
        self,
        *,
        project_id: str,
        human_feedback: str,
        orchestrator: Any,
        default_scope: RuleScope | None = None,
        auto_rerun: bool = True,
        annotated_frame_path: Path | None = None,
    ) -> tuple[FeedbackDistillationEvent, list[BrainRule], dict[str, Any] | None]:
        """1-step broad feedback: distill (+ optional circled frame PNG) -> persist scoped Brain rules -> trigger targeted DAG re-runs."""
        rationale, directives = self.distill(
            project_id=project_id,
            human_feedback=human_feedback,
            default_scope=default_scope,
            annotated_frame_path=annotated_frame_path,
        )

        created_rules: list[BrainRule] = []
        for d in directives:
            rule = BrainRule(
                rule_id=f"rule_{d.node_id}_{uuid.uuid4().hex[:8]}",
                node_id=d.node_id,
                scope=d.scope,
                title=d.rule_title or d.action_summary[:56],
                directive=d.rule_directive or d.action_summary,
                param_overrides=d.param_updates,
                source="human_feedback",
                project_id=project_id if d.scope == "one_off" else None,
                active=True,
            )
            created_rules.append(self.brain.upsert_node_rule(rule))

        # Also bump OCC Brain version cleanly for non-one-off taste preferences
        prof = self.brain.load_profile()
        if any(r.scope != "one_off" for r in created_rules):
            prof = self.brain.save_profile(prof)

        rerun_result: dict[str, Any] | None = None
        reran_nodes: list[str] = []
        resulting_comp_v: int | None = None

        if auto_rerun and orchestrator is not None:
            color_mood = ""
            caption_style: str | None = None
            burn_captions: bool | None = None
            fade_out_ms: int | None = None
            for d in directives:
                reran_nodes.append(d.node_id)
                p = d.param_updates
                if d.node_id == "color_grade":
                    color_mood = f"{color_mood} {d.action_summary} {human_feedback}".strip()
                elif d.node_id == "captions":
                    if "caption_style" in p:
                        caption_style = str(p["caption_style"])
                    if "burn_captions" in p:
                        burn_captions = bool(p["burn_captions"])
                elif d.node_id == "final_composite" and "fade_out_ms" in p:
                    fade_out_ms = int(p["fade_out_ms"])

            if color_mood or caption_style is not None or burn_captions is not None or fade_out_ms is not None:
                rerun_result = orchestrator.compose_dag(
                    project_id=project_id,
                    color_mood_note=color_mood,
                    caption_style=caption_style,
                    burn_captions=burn_captions,
                    fade_out_ms=fade_out_ms,
                )
                comp_m = orchestrator.dag_runner.audit_active_dag(
                    project_id=project_id,
                    auto_repair_clashes=True,
                    save_manifest=True,
                )
                resulting_comp_v = comp_m.composite_version
                rerun_result["composite_manifest"] = comp_m.model_dump(mode="json")

        event = FeedbackDistillationEvent(
            distill_id=f"dist_{uuid.uuid4().hex[:8]}",
            project_id=project_id,
            human_feedback=human_feedback,
            overall_rationale=rationale,
            directives=directives,
            rules_created=[r.rule_id for r in created_rules],
            reran_nodes=reran_nodes,
            resulting_composite_version=resulting_comp_v,
            brain_version_after=prof.version,
        )
        self.brain.record_distillation_event(event)
        return event, created_rules, rerun_result
