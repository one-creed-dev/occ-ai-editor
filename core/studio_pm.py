"""Studio Project Manager (PM) & Visible Brief System (`core/studio_pm.py`).

Eliminates hidden JSON briefs and 'Chinese whispers' embellishment forever:
  1. Director Alex gives raw, natural human direction (messy, conversational, simple).
  2. The Studio PM (`producer_pm`) distills it into ONE transparent, editable `StudioBrief`
     with a strict Anti-Embellishment Law (NEVER invent storm clouds, epic VFX, or buzzwords
     the Director didn't ask for!).
  3. The exact `StudioBrief` is displayed live at the top of `Pipeline` for Alex to inspect,
     edit, and Approve — and THAT EXACT APPROVED BRIEF is what every Captain AND the Blind Critic read!
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

from core.config import OCCSettings
from core.gemini_client import GeminiRouter
from core.storage import StorageBackend

BriefStatus = Literal["draft", "approved", "dispatched"]


class StudioBrief(BaseModel):
    brief_id: str = Field(default_factory=lambda: f"brief_{int(datetime.now(timezone.utc).timestamp())}")
    project_id: str = "little_history_reel_3"
    shot_id: str = "proof_242_outro_sky"
    title: str = "2:42 Outro · Quiet English Night Sky Tilt"
    director_raw_input: str = ""
    creative_intent: str = ""
    visual_reality: str = ""
    do_not_do: list[str] = Field(default_factory=list)
    timing_and_motion: str = ""
    department_briefs: dict[str, str] = Field(default_factory=dict)
    blind_critic_rubric: str = ""
    pm_clarifying_note: str = ""
    status: BriefStatus = "draft"
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def format_for_captains(self) -> str:
        """Render the exact Director-approved brief text handed verbatim to Captains and Blind Critic."""
        dnt = "\n".join(f"  - DO NOT: {x}" for x in self.do_not_do) or "  - (None)"
        dept_lines = "\n".join(f"  - [{k}]: {v}" for k, v in self.department_briefs.items())
        return (
            f"APPROVED STUDIO BRIEF ({self.brief_id} · {self.title})\n"
            f"DIRECTOR'S VERBATIM WORDS: \"{self.director_raw_input}\"\n\n"
            f"1. CREATIVE INTENT: {self.creative_intent}\n"
            f"2. VISUAL REALITY: {self.visual_reality}\n"
            f"3. TIMING & MOTION: {self.timing_and_motion}\n"
            f"4. STRICT DO-NOT-DO GUARDRAILS:\n{dnt}\n"
            f"5. DEPARTMENT ASSIGNMENTS:\n{dept_lines}\n"
            f"6. BLIND CRITIC GRADING RUBRIC (GRADE STRICTLY AGAINST THIS — NEVER AGAINST UNASKED DRAMA!):\n"
            f"   {self.blind_critic_rubric}"
        )


def _brief_key(project_id: str) -> str:
    return f"projects/{project_id}/active_studio_brief.json"


def load_active_studio_brief(
    project_id: str,
    settings: OCCSettings,
    storage: StorageBackend,
) -> StudioBrief | None:
    key = _brief_key(project_id)
    if not storage.exists(settings.bucket_brain, key):
        return None
    try:
        raw = storage.get_json(settings.bucket_brain, key)
        return StudioBrief.model_validate(raw)
    except Exception:
        return None


def save_studio_brief(
    brief: StudioBrief,
    settings: OCCSettings,
    storage: StorageBackend,
) -> StudioBrief:
    brief.updated_at = datetime.now(timezone.utc).isoformat()
    storage.put_json(brief.model_dump(mode="json"), settings.bucket_brain, _brief_key(brief.project_id))
    return brief


def draft_studio_brief_with_pm(
    *,
    project_id: str,
    shot_id: str,
    director_raw_input: str,
    settings: OCCSettings,
    storage: StorageBackend,
    gemini: GeminiRouter,
    existing_title: str = "",
) -> StudioBrief:
    """Have the Studio Project Manager (`producer_pm`) draft OR refine the active Studio Brief from Alex's raw words."""
    prev = load_active_studio_brief(project_id, settings, storage)
    prev_ctx = (
        f"CURRENT ACTIVE BRIEF ON SCREEN (if the Director is saying 'this looks good, just change X to Y' or refining/tweaking it, "
        f"KEEP everything they didn't ask to change and apply ONLY their requested updates! If they are clearly briefing a completely new shot, draft fresh):\n"
        f"{json.dumps(prev.model_dump(mode='json'), indent=2)}\n\n"
        if prev is not None
        else "(No prior brief yet — draft a fresh clean brief.)\n\n"
    )
    prompt = (
        "You are the **Studio Project Manager (PM / Line Producer)** at One Creed Collective Studio.\n"
        "Your #1 job is to translate Director Alex's raw, natural human direction into a crystal-clear, "
        "plain-English **Studio Brief** that all Department Captains and the Blind Critic will execute.\n\n"
        "SACRED PM ANTI-EMBELLISHMENT LAW (VIOLATING THIS IS A FIRING OFFENSE!):\n"
        "1. NEVER invent dramatic effects, 'sweeping volumetric cloudscapes', storms, or cinema buzzwords the Director did NOT ask for!\n"
        "2. If the Director asks for something simple, quiet, subtle, or realistic (like a regular English night sky), KEEP IT SIMPLE, QUIET, SUBTLE, AND REALISTIC!\n"
        "3. Preserve the Director's exact intent and vibe faithfully. Your `blind_critic_rubric` MUST tell the Blind Critic to grade STRICTLY against what the Director actually wanted (e.g., if the Director wants a calm dark night sky, explicitly FORBID the Blind Critic from penalizing dark sky as 'empty' or demanding dramatic clouds!).\n"
        "4. Only assign departments that are actually needed for this shot (`3d_set_world`, `color_grade`, `captions`, `final_composite`, etc.). Keep every line crisp, concrete, and jargon-free.\n\n"
        f"PROJECT: `{project_id}` | SHOT: `{shot_id}`\n\n"
        f"{prev_ctx}"
        f"DIRECTOR ALEX'S LATEST SPOKEN / TYPED MESSAGE:\n\"\"\"\n{director_raw_input}\n\"\"\"\n\n"
        "Return ONLY valid JSON:\n"
        "{\n"
        '  "title": "Short plain-English brief title",\n'
        '  "creative_intent": "1-2 plain sentences capturing the exact mood/feeling Alex asked for (zero embellishment)",\n'
        '  "visual_reality": "2-3 concrete sentences describing what a real camera would actually see on set",\n'
        '  "timing_and_motion": "Exact camera timing & motion cues from the Director",\n'
        '  "do_not_do": ["3-5 concrete guardrails preventing over-engineering, AI morphs, or unrequested drama"],\n'
        '  "department_briefs": {\n'
        '    "3d_set_world": "Exact plain-English assignment for 3D World & Camera Captain",\n'
        '    "color_grade": "Exact plain-English assignment for Color DI Captain",\n'
        '    "captions": "Exact plain-English assignment for Captions Captain",\n'
        '    "final_composite": "Exact grading instructions for Blind Critic"\n'
        "  },\n"
        '  "blind_critic_rubric": "2 crisp sentences defining what earns 8-10/10 vs what fails — strictly matching Alex intent!",\n'
        '  "pm_clarifying_note": "Optional 1-sentence confirmation of what you updated (or empty string)"\n'
        "}"
    )
    raw = gemini.generate_with_media(prompt=prompt, media_paths=None, tier="pro", temperature=0.15)
    m = re.search(r"\{[\s\S]*\}", raw or "")
    data: dict[str, Any] = json.loads(m.group(0)) if m else {}

    brief = StudioBrief(
        project_id=project_id,
        shot_id=shot_id,
        title=str(data.get("title") or existing_title or f"{shot_id} · Studio Brief"),
        director_raw_input=director_raw_input.strip(),
        creative_intent=str(data.get("creative_intent") or director_raw_input.strip()),
        visual_reality=str(data.get("visual_reality") or ""),
        timing_and_motion=str(data.get("timing_and_motion") or ""),
        do_not_do=[str(x).strip() for x in (data.get("do_not_do") or []) if str(x).strip()][:8],
        department_briefs={
            str(k): str(v).strip()
            for k, v in (data.get("department_briefs") or {}).items()
            if str(v).strip()
        },
        blind_critic_rubric=str(data.get("blind_critic_rubric") or ""),
        pm_clarifying_note=str(data.get("pm_clarifying_note") or "").strip(),
        status="draft",
    )
    return save_studio_brief(brief, settings, storage)
