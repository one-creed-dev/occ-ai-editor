"""Global Studio Constitution & Department Profile Registry (`core/constitution.py`).

Two-tier governance model for One Creed Collective:
  - Tier 1 (Global Studio Constitution): 5 universal principles obeyed by EVERY Captain across the studio.
  - Tier 2 (Department-Owned Profiles): Each Captain owns its own tools, capabilities manifest, techniques,
    cumulative principles/learnings, 7-day weekly tech-check stamp, plain-English 'How We Got Here' run debrief,
    and candid feedback for the Director — stored cleanly at:
        `gs://occ-brain-preferences/departments/<node_id>/profile.json`
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

from core.config import OCCSettings
from core.schemas import DagNodeId
from core.storage import StorageBackend


class ConstitutionRule(BaseModel):
    rule_id: str
    title: str
    summary: str
    directive: str


STUDIO_CONSTITUTION: list[ConstitutionRule] = [
    ConstitutionRule(
        rule_id="hollywood_2024_craft_first",
        title="1. Hollywood 2024 Craft-First",
        summary="Start by asking how Hollywood 2024 built it before generative AI.",
        directive=(
            "First plan of action on every shot or creative challenge: ask 'How did Hollywood 2024 build this "
            "BEFORE generative AI existed?' — using real 3D geometry, Cycles volumetrics, physical lighting, "
            "shaders, optical camera rigs, real compositing, tracking, and color science. Exhaust real-craft "
            "tools, techniques, methodology changes, research, and upgrades FIRST."
        ),
    ),
    ConstitutionRule(
        rule_id="genai_last_resort_justified",
        title="2. Generative AI = Last Resort (With Justification)",
        summary="Use generative AI only if explicitly asked or after exhausting real craft — and justify it.",
        directive=(
            "Generative AI (any model — Veo, Seedance, Kling, Imagen, etc.) is strictly a LAST RESORT unless "
            "the Director explicitly requests it for a specific shot. If you ever use generative AI without an "
            "explicit request, you MUST present a clear Justification Report stating every real-craft methodology, "
            "tool upgrade, and research angle you exhausted first, why real craft couldn't achieve it, and why you "
            "chose that specific model."
        ),
    ),
    ConstitutionRule(
        rule_id="zero_unrequested_ai_talent_morph",
        title="3. Zero Unrequested AI Talent Morph",
        summary="Never AI-replace or morph real camera footage of Tex unless explicitly asked.",
        directive=(
            "Never replace, regenerate, or morph real camera footage of the performer (face, hands, body) with "
            "generative AI unless the Director explicitly requests an obvious, intentional surreal effect."
        ),
    ),
    ConstitutionRule(
        rule_id="weekly_tech_check",
        title="4. Weekly Tech & Technique Check (7-Day Cadence)",
        summary="Before executing, check once a week for new models, tools, or techniques and keep your playbook current.",
        directive=(
            "Before kicking off production work, check when your department last surveyed new tools, models, "
            "and techniques. If more than 7 days have passed, run a landscape check and update your department's "
            "capabilities and techniques — replacing outdated entries cleanly rather than piling up legacy clutter."
        ),
    ),
    ConstitutionRule(
        rule_id="own_department_and_debrief",
        title="5. Own Your Department & Speak Up",
        summary="Own your tools and principles, watch your full output end-to-end, and give the Director honest feedback.",
        directive=(
            "You are the domain expert in charge of your department. Build principles, ideas, and real craft "
            "judgment rather than recycling rigid copy-paste scripts for every shot. Inspect your full output "
            "end-to-end (never just a single frame), walk the Director clearly through how we got to the winning "
            "take, and give candid feedback whenever briefs, prompts, upstream handoffs, or tools are holding you back."
        ),
    ),
]


class DepartmentToolItem(BaseModel):
    name: str
    kind: str = "tool"  # e.g. "engine", "script", "model", "cli", "technique"
    status: Literal["active", "needs_upgrade", "deprecated"] = "active"
    summary: str = ""
    file_path: str = ""


class CaptainRunDebrief(BaseModel):
    run_status: Literal["clean", "friction", "audited", "idle"] = "audited"
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    how_we_got_here: str = ""
    winning_take_summary: str = ""
    genai_justification: str = ""


class DepartmentProfile(BaseModel):
    """Captain-owned department state rendered directly in the Studio Pipeline UI."""

    node_id: DagNodeId
    captain_title: str
    layer_id: str
    layer_title: str
    is_critic: bool = False
    mission: str = ""
    last_tech_check_date: str = ""  # YYYY-MM-DD
    tech_check_summary: str = ""
    tools_and_capabilities: list[DepartmentToolItem] = Field(default_factory=list)
    techniques: list[str] = Field(default_factory=list)
    principles_and_learnings: list[str] = Field(default_factory=list)
    last_run_debrief: CaptainRunDebrief = Field(default_factory=CaptainRunDebrief)
    feedback_for_director: list[str] = Field(default_factory=list)
    audit_summary: str = ""
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


STUDIO_CAPTAIN_ROSTER: list[dict[str, Any]] = [
    {
        "node_id": "sync_audio",
        "captain_title": "Song Intel & Sync Captain",
        "layer_id": "sources",
        "layer_title": "Inputs · Audio & Footage",
        "is_critic": False,
        "dept_dirs": ["nodes/sync_audio"],
        "mission": "Master audio analysis, beat/tempo grids, accurate lyric timing, and musical phrasing intel for the whole studio.",
    },
    {
        "node_id": "catalog_manager",
        "captain_title": "Footage Catalog Captain",
        "layer_id": "sources",
        "layer_title": "Inputs · Audio & Footage",
        "is_critic": False,
        "dept_dirs": ["nodes/catalog_manager"],
        "mission": "Ingest, deduplicate, and objectively describe raw 4K performance takes and B-roll so downstream Captains find exact clips fast.",
    },
    {
        "node_id": "base_take",
        "captain_title": "Performance Take Captain",
        "layer_id": "stg_raw_assembly",
        "layer_title": "Layer 1 · Assembly",
        "is_critic": False,
        "dept_dirs": ["nodes/base_take"],
        "mission": "Select and lip-sync-verify the strongest hero performance takes and natural pacing holds for any reel or music video.",
    },
    {
        "node_id": "creative_edit",
        "captain_title": "Assembly & Timeline Captain",
        "layer_id": "stg_raw_assembly",
        "layer_title": "Layer 1 · Assembly",
        "is_critic": False,
        "dept_dirs": ["nodes/creative_edit"],
        "mission": "Assemble clean raw timelines (30s single-take reel or multi-clip music video), B-roll rhythm, and exact editorial cut timing.",
    },
    {
        "node_id": "set_matte",
        "captain_title": "Matte & Rotoscope Captain",
        "layer_id": "int_vfx_foundry",
        "layer_title": "Layer 2 · VFX & 3D World",
        "is_critic": False,
        "dept_dirs": ["nodes/set_matte"],
        "mission": "Clean performer mattes, rotoscoping, hair/hood edge integrity, and spill-free keying strictly on raw Layer 1 footage.",
    },
    {
        "node_id": "3d_set_world",
        "captain_title": "3D World & Camera Captain",
        "layer_id": "int_vfx_foundry",
        "layer_title": "Layer 2 · VFX & 3D World",
        "is_critic": False,
        "dept_dirs": ["nodes/world_3d", "nodes/vfx_foundry"],
        "mission": "Real 3D environments, atmospheric skies, volumetric lighting, and physical cinema camera rigs built to Hollywood 2024 standards.",
    },
    {
        "node_id": "vfx_foundry",
        "captain_title": "VFX Foundry Captain",
        "layer_id": "int_vfx_foundry",
        "layer_title": "Layer 2 · VFX & 3D World",
        "is_critic": False,
        "dept_dirs": ["nodes/vfx_foundry"],
        "mission": "Physical VFX set pieces (glass shatter, anatomical tracking, optical transitions, split-screen mattes) layered over untouched talent.",
    },
    {
        "node_id": "color_grade",
        "captain_title": "Color DI Captain",
        "layer_id": "int_color_di",
        "layer_title": "Layer 3 · Color DI",
        "is_critic": False,
        "dept_dirs": ["nodes/color_grade", "core/colorist_captain_l3.py"],
        "mission": "Cohesive film-wide Digital Intermediate grading, cross-cut continuity, and balanced nocturnal exposure across live footage, B-roll, and 3D VFX.",
    },
    {
        "node_id": "captions",
        "captain_title": "Captions & Typography Captain",
        "layer_id": "mart_captions_qc",
        "layer_title": "Layer 4 · Captions",
        "is_critic": False,
        "dept_dirs": ["nodes/captions"],
        "mission": "Editorial typography, custom typefaces, clean single-pass lyric burn-in, and rhythmic phrase separation.",
    },
    {
        "node_id": "final_composite",
        "captain_title": "In-Context Blind Critic",
        "layer_id": "mart_blind_critic",
        "layer_title": "Layer 5 · Blind Critic",
        "is_critic": True,
        "dept_dirs": ["nodes/final_composite", "core/layer_pipeline.py"],
        "mission": "Independent final judge watching full rendered video in context without seeing prompts — catches real flaws and routes fixes back through the full pipeline.",
    },
]


def needs_weekly_tech_check(profile: DepartmentProfile | None, max_age_days: int = 7) -> bool:
    """Return True if this Captain has not run a landscape/tech check within `max_age_days`."""
    if profile is None or not profile.last_tech_check_date:
        return True
    try:
        last_dt = datetime.fromisoformat(profile.last_tech_check_date[:10]).replace(tzinfo=timezone.utc)
        age = (datetime.now(timezone.utc) - last_dt).days
        return age >= max_age_days
    except Exception:
        return True


def format_constitution_for_prompt() -> str:
    lines = ["=== STUDIO CONSTITUTION (GLOBAL PRINCIPLES FOR EVERY CAPTAIN) ==="]
    for r in STUDIO_CONSTITUTION:
        lines.append(f"- {r.title}: {r.directive}")
    return "\n".join(lines)


def format_department_profile_for_prompt(profile: DepartmentProfile | None) -> str:
    if profile is None:
        return ""
    tools_str = "; ".join(f"{t.name} [{t.status}]" for t in profile.tools_and_capabilities[:10]) or "(none listed)"
    techs_str = "; ".join(profile.techniques[:10]) or "(none listed)"
    learn_str = "\n".join(f"  - {p}" for p in profile.principles_and_learnings[:12]) or "  (none yet)"
    return (
        f"=== YOUR DEPARTMENT PROFILE ({profile.captain_title}) ===\n"
        f"Mission: {profile.mission}\n"
        f"Last Weekly Tech Check: {profile.last_tech_check_date or 'never'}\n"
        f"Your Owned Tools & Capabilities: {tools_str}\n"
        f"Your Known Techniques: {techs_str}\n"
        f"Your Department Principles & Learnings:\n{learn_str}\n"
    )


class DepartmentProfileStore:
    """Persist and load Captain-owned `department_profile.json` records in GCS (`occ-brain-preferences`)."""

    def __init__(self, settings: OCCSettings, storage: StorageBackend) -> None:
        self.settings = settings
        self.storage = storage

    def _gcs_key(self, node_id: str) -> str:
        return f"departments/{node_id}/profile.json"

    def load(self, node_id: str) -> DepartmentProfile | None:
        key = self._gcs_key(node_id)
        try:
            if not self.storage.exists(self.settings.bucket_brain, key):
                return None
            raw = self.storage.get_json(self.settings.bucket_brain, key)
            return DepartmentProfile.model_validate(raw)
        except Exception:
            return None

    def save(self, profile: DepartmentProfile) -> str:
        profile.updated_at = datetime.now(timezone.utc).isoformat()
        return self.storage.put_json(
            profile.model_dump(mode="json"),
            self.settings.bucket_brain,
            self._gcs_key(profile.node_id),
        )

    def load_all(self) -> list[DepartmentProfile]:
        out: list[DepartmentProfile] = []
        for entry in STUDIO_CAPTAIN_ROSTER:
            prof = self.load(entry["node_id"])
            if prof is not None:
                out.append(prof)
            else:
                out.append(
                    DepartmentProfile(
                        node_id=entry["node_id"],
                        captain_title=entry["captain_title"],
                        layer_id=entry["layer_id"],
                        layer_title=entry["layer_title"],
                        is_critic=bool(entry["is_critic"]),
                        mission=entry["mission"],
                    )
                )
        return out
