"""Global Studio Constitution, Zero-Overlap Captain Roster & Two-Lane Feedback Loop (`core/constitution.py`).

Two-tier governance + Two-Lane Feedback architecture for One Creed Collective:
  - Tier 1 (Global Studio Constitution): 5 universal principles obeyed by EVERY Captain across the studio.
  - Tier 2 (Department-Owned Profiles): Strictly separated, non-overlapping departments — each Captain owns
    its exclusive files, capabilities, techniques, cumulative learnings, and run debrief:
        `gs://occ-brain-preferences/departments/<node_id>/profile.json`
  - Lane A (Peer Handoffs — Captain <-> Captain): Technical cross-department requests resolved automatically
    in a Captains' Standup into agreed Department Handoff Contracts without bothering the Director.
  - Lane B (Director Decisions & Work Orders — Captain <-> Director): Strictly Director-level calls with
    Approve -> Work Order / Park / Push Back actions + Direct Note to Captain.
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
        summary="Stay strictly in your lane, inspect your full output end-to-end, resolve peer handoffs, and give honest feedback.",
        directive=(
            "You are the domain expert in charge of your department — stay strictly inside your lane with ZERO "
            "overlap into other Captains' domains. Route technical handoff requests directly to peer Captains in "
            "Standup, reserve Director feedback for real decisions, inspect your full output end-to-end, walk the "
            "Director clearly through how we got to the winning take, and speak up honestly whenever briefs or tools "
            "are holding you back."
        ),
    ),
]


class DepartmentToolItem(BaseModel):
    name: str
    kind: str = "tool"
    status: Literal["active", "needs_upgrade", "deprecated"] = "active"
    summary: str = ""
    file_path: str = ""


class PeerHandoffRequest(BaseModel):
    """Lane A: Technical cross-department request resolved Captain <-> Captain during Standup."""

    handoff_id: str
    from_node: DagNodeId
    to_node: DagNodeId
    request: str
    status: Literal["open", "agreed", "blocked"] = "open"
    response: str = ""
    agreed_contract: str = ""
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class DirectorFeedbackItem(BaseModel):
    """Lane B: Director-level decision / upgrade proposal with interactive Approve / Park / Push-Back states."""

    item_id: str
    text: str
    category: Literal["upgrade", "architecture", "creative", "clarity"] = "upgrade"
    status: Literal["open", "approved", "parked", "pushed_back", "completed"] = "open"
    director_note: str = ""
    resolution_summary: str = ""
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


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
    out_of_scope: str = ""
    last_tech_check_date: str = ""
    tech_check_summary: str = ""
    tools_and_capabilities: list[DepartmentToolItem] = Field(default_factory=list)
    techniques: list[str] = Field(default_factory=list)
    principles_and_learnings: list[str] = Field(default_factory=list)
    last_run_debrief: CaptainRunDebrief = Field(default_factory=CaptainRunDebrief)
    peer_handoffs_sent: list[PeerHandoffRequest] = Field(default_factory=list)
    peer_handoff_contracts: list[PeerHandoffRequest] = Field(default_factory=list)
    director_feedback: list[DirectorFeedbackItem] = Field(default_factory=list)
    direct_instructions_from_director: list[str] = Field(default_factory=list)
    feedback_for_director: list[str] = Field(default_factory=list)
    audit_summary: str = ""
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class StudioStandupReport(BaseModel):
    """Summary of the latest automated Captain <-> Captain Pre-Production Standup."""

    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    total_handoffs: int = 0
    agreed_count: int = 0
    blocked_count: int = 0
    summary_lines: list[str] = Field(default_factory=list)
    handoffs: list[PeerHandoffRequest] = Field(default_factory=list)


# STRICTLY SEPARATED, ZERO-OVERLAP DEPARTMENT ROSTER (NO TWO CAPTAINS SHARE A FILE OR LANE!)
STUDIO_CAPTAIN_ROSTER: list[dict[str, Any]] = [
    {
        "node_id": "studio_pm",
        "captain_title": "Studio PM & Brief Captain",
        "layer_id": "sources",
        "layer_title": "Inputs · Brief, Audio & Footage",
        "is_critic": False,
        "dept_dirs": ["core/studio_pm.py"],
        "mission": (
            "Own the translation layer between Director Alex and the production crew: distill raw spoken/typed direction "
            "into crystal-clear, zero-embellishment Shot Briefs and Blind Critic rubrics, refine briefs cleanly from Alex's "
            "feedback, track how accurately Alex's intent lands with downstream Captains, and speak up honestly whenever a "
            "poor, vague, or under-referenced brief made a shot hard for the crew."
        ),
        "out_of_scope": "Do NOT edit video, build 3D worlds, write Blender/VFX shaders, grade color, or invent dramatic VFX/cloudscapes the Director didn't ask for.",
    },
    {
        "node_id": "sync_audio",
        "captain_title": "Song Intel & Sync Captain",
        "layer_id": "sources",
        "layer_title": "Inputs · Brief, Audio & Footage",
        "is_critic": False,
        "dept_dirs": ["nodes/sync_audio"],
        "mission": "Master audio analysis, BPM/beat grids, accurate lyric word alignment, and musical phrasing/drama maps for downstream Captains.",
        "out_of_scope": "Do NOT cut video, pick takes, render captions, or edit timelines.",
    },
    {
        "node_id": "catalog_manager",
        "captain_title": "Footage Catalog Captain",
        "layer_id": "sources",
        "layer_title": "Inputs · Brief, Audio & Footage",
        "is_critic": False,
        "dept_dirs": ["nodes/catalog_manager"],
        "mission": "Own the Main Studio Footage Catalog (deduplicating and objectively tagging reusable raw 4K footage & B-roll across projects), kept strictly separate from per-project intermediate/3D assets.",
        "out_of_scope": "Do NOT select hero performance takes, assemble timelines, or store one-off project VFX/3D renders inside the Main Studio Footage Catalog.",
    },
    {
        "node_id": "base_take",
        "captain_title": "Performance Take Captain",
        "layer_id": "stg_raw_assembly",
        "layer_title": "Layer 1 · Assembly",
        "is_critic": False,
        "dept_dirs": ["nodes/base_take"],
        "mission": "Evaluate raw performance takes strictly on lip-sync accuracy, vocal delivery, and natural performance hold windows for a target song slice.",
        "out_of_scope": "Do NOT sequence multi-clip B-roll timelines, build VFX, or color grade.",
    },
    {
        "node_id": "creative_edit",
        "captain_title": "Assembly & Timeline Captain",
        "layer_id": "stg_raw_assembly",
        "layer_title": "Layer 1 · Assembly",
        "is_critic": False,
        "dept_dirs": ["nodes/creative_edit"],
        "mission": "Organize approved performance takes and B-roll onto the clean, ungraded Layer 1 timeline with frame-accurate editorial cut rhythm and splice windows.",
        "out_of_scope": "Do NOT build 3D worlds, write Blender/VFX shaders, color grade, or review downstream VFX/DI quality (that belongs to Layer 2, Layer 3, and the Blind Critic).",
    },
    {
        "node_id": "set_matte",
        "captain_title": "Matte & Rotoscope Captain",
        "layer_id": "int_vfx_foundry",
        "layer_title": "Layer 2 · VFX & 3D World",
        "is_critic": False,
        "dept_dirs": ["nodes/set_matte"],
        "mission": "Extract clean performer alpha mattes, hair/hood edge integrity, and spill-free rotoscoping strictly from raw Layer 1 footage.",
        "out_of_scope": "Do NOT build 3D environments/skies, design VFX set pieces, or color grade.",
    },
    {
        "node_id": "3d_set_world",
        "captain_title": "3D World & Camera Captain",
        "layer_id": "int_vfx_foundry",
        "layer_title": "Layer 2 · VFX & 3D World",
        "is_critic": False,
        "dept_dirs": [
            "nodes/world_3d",
            "nodes/vfx_foundry/cinema_camera_rig.py",
            "nodes/vfx_foundry/parallax_rig.py",
            "nodes/vfx_foundry/world_captain_3d.py",
            "nodes/vfx_foundry/cloud_captain_worker.py",
        ],
        "mission": "SOLE owner of all 3D environments, atmospheric skies, volumetric clouds, lighting, and physical 3D camera rigs built in Blender Cycles.",
        "out_of_scope": "Do NOT own 2D/optical VFX overlays (glass shatter, skull reveal, matte-grid split screens — those belong to VFX Foundry) and do NOT perform final Layer 3 color grading.",
    },
    {
        "node_id": "vfx_foundry",
        "captain_title": "VFX Foundry Captain",
        "layer_id": "int_vfx_foundry",
        "layer_title": "Layer 2 · VFX & 3D World",
        "is_critic": False,
        "dept_dirs": [
            "nodes/vfx_foundry/lens_shatter.py",
            "nodes/vfx_foundry/face_wipe_skull.py",
            "nodes/vfx_foundry/matte_grid.py",
        ],
        "mission": "SOLE owner of physical VFX set pieces and optical effects (ballistic glass shatter, face-tracked anatomical skull reveal, borderless matte-grid split screens) layered over untouched talent.",
        "out_of_scope": "Do NOT own 3D environments, skies, or `cinema_camera_rig.py` / `parallax_rig.py` (those belong exclusively to 3D World & Camera Captain), and do NOT color grade.",
    },
    {
        "node_id": "color_grade",
        "captain_title": "Color DI Captain",
        "layer_id": "int_color_di",
        "layer_title": "Layer 3 · Color DI",
        "is_critic": False,
        "dept_dirs": ["nodes/color_grade", "core/colorist_captain_l3.py"],
        "mission": "Cohesive film-wide Digital Intermediate grading, cross-cut continuity, shadow rolloff, and balanced full-shot exposure across live footage, B-roll, and 3D/VFX passes.",
        "out_of_scope": "Do NOT alter 3D geometry/camera motion, rotoscope mattes, timeline cuts, or typography.",
    },
    {
        "node_id": "captions",
        "captain_title": "Captions & Typography Captain",
        "layer_id": "mart_captions_qc",
        "layer_title": "Layer 4 · Captions",
        "is_critic": False,
        "dept_dirs": ["nodes/captions"],
        "mission": "Editorial typography, custom typefaces, clean single-pass lyric burn-in, and rhythmic phrasing on graded Layer 3 video.",
        "out_of_scope": "Do NOT edit video cuts, grade footage, or alter audio sync.",
    },
    {
        "node_id": "final_composite",
        "captain_title": "In-Context Blind Critic",
        "layer_id": "mart_blind_critic",
        "layer_title": "Layer 5 · Blind Critic",
        "is_critic": True,
        "dept_dirs": ["nodes/final_composite"],
        "mission": "Independent final judge watching full rendered video in context without seeing prompts — catches real flaws and routes fixes back to the responsible upstream Captain.",
        "out_of_scope": "Do NOT directly edit 3D scenes, color wheels, cuts, or VFX — strictly evaluate, gate, and route actionable critiques.",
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
    contracts = [
        f"  - [{c.from_node} -> {c.to_node}] ({c.status}): {c.agreed_contract or c.request}"
        for c in profile.peer_handoff_contracts[:8]
    ]
    contracts_str = "\n".join(contracts) if contracts else "  (none yet)"
    orders = [
        f"  - [{it.status.upper()}] {it.text}" + (f" (Director note: {it.director_note})" if it.director_note else "")
        for it in profile.director_feedback
        if it.status in ("approved", "pushed_back")
    ]
    orders_str = "\n".join(orders) if orders else "  (none)"
    direct_str = "\n".join(f"  - {d}" for d in profile.direct_instructions_from_director[-6:]) or "  (none)"
    return (
        f"=== YOUR DEPARTMENT PROFILE ({profile.captain_title}) ===\n"
        f"Mission: {profile.mission}\n"
        f"Strictly Out of Scope: {profile.out_of_scope}\n"
        f"Last Weekly Tech Check: {profile.last_tech_check_date or 'never'}\n"
        f"Your Owned Tools & Capabilities: {tools_str}\n"
        f"Your Known Techniques: {techs_str}\n"
        f"Your Department Principles & Learnings:\n{learn_str}\n"
        f"Agreed Peer Handoff Contracts:\n{contracts_str}\n"
        f"Active Director Work Orders & Clarifications:\n{orders_str}\n"
        f"Direct Instructions From Director:\n{direct_str}\n"
    )


class DepartmentProfileStore:
    """Persist and load Captain-owned profiles and studio standup reports in GCS."""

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
        profile.feedback_for_director = [f.text for f in profile.director_feedback if f.status == "open"]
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
                # Keep canonical roster metadata aligned
                prof.captain_title = entry["captain_title"]
                prof.layer_id = entry["layer_id"]
                prof.layer_title = entry["layer_title"]
                prof.mission = entry["mission"]
                prof.out_of_scope = entry.get("out_of_scope", "")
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
                        out_of_scope=entry.get("out_of_scope", ""),
                    )
                )
        return out

    def load_standup(self) -> StudioStandupReport | None:
        key = "departments/_standup.json"
        try:
            if not self.storage.exists(self.settings.bucket_brain, key):
                return None
            return StudioStandupReport.model_validate(self.storage.get_json(self.settings.bucket_brain, key))
        except Exception:
            return None

    def save_standup(self, report: StudioStandupReport) -> str:
        report.updated_at = datetime.now(timezone.utc).isoformat()
        return self.storage.put_json(report.model_dump(mode="json"), self.settings.bucket_brain, "departments/_standup.json")
