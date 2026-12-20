"""The OCC Brain — Portable Brand Taste Engine, Reference Vault & Feedback Translator.

Persists to `gs://occ-brain-preferences` (or local `.occ_workspace/buckets/occ-brain-preferences`
in local mode). NEVER deletes history:
  - profile/taste_profile.json
  - profile/history/taste_profile_v{N}.json
  - lexicon/slang_to_params.json
  - references/{category}/{ref_id}/metadata.json (+ asset)
  - feedback_log/events.jsonl (append-only)
  - feedback_log/diffs/{event_id}.json
"""

from __future__ import annotations

import json
import re
import tempfile
import uuid
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from core.catalog_store import CatalogStore, build_catalog_store
from core.config import OCCSettings
from core.gemini_client import GeminiRouter
from core.schemas import (
    BrainFeedbackEvent,
    BrainReference,
    BrainRule,
    ColorGradeSpec,
    DagNodeId,
    FeedbackDistillationEvent,
    NodeLearningEntry,
    OCCBrainProfile,
    ProcessImprovementProposal,
    RuleScope,
    SavedColorLook,
    SlangParamMapping,
    TexCharacterSheet,
    ToolPolicyEntry,
    utc_now,
)
from core.storage import StorageBackend, build_storage

BRAIN_EVENTS_COLLECTION = "brain_events"
PROFILE_KEY = "profile/taste_profile.json"
LEXICON_KEY = "lexicon/slang_to_params.json"
EVENTS_JSONL_KEY = "feedback_log/events.jsonl"
DISTILLATIONS_JSONL_KEY = "feedback_log/distillations.jsonl"
TEX_SHEET_KEY = "profile/tex_character_sheet.json"
SAVED_LOOKS_KEY = "luts/saved_looks.json"
PROCESS_PROPOSALS_KEY = "ops/process_proposals.json"
ALL_DAG_NODES: tuple[DagNodeId, ...] = (
    "sync_audio",
    "base_take",
    "3d_set_world",
    "set_matte",
    "creative_edit",
    "vfx_foundry",
    "color_grade",
    "captions",
    "final_composite",
)
ALL_RULE_NODES: tuple[DagNodeId, ...] = (*ALL_DAG_NODES, "catalog_manager")

SEEDED_NODE_RULES: list[dict[str, Any]] = [
    {
        "rule_id": "seed_catalog_objective_visual_truth",
        "node_id": "catalog_manager",
        "scope": "hard_rule",
        "title": "Tag Objective Visual Truth (Subjects, Architecture, Motion, Light)",
        "directive": "Describe tangible visual elements (brick walls, council flats, wet roads, people, hands, camera motion, night vs day) rather than over-prescribing final color/effects feel. Treat source folder names as weak hints only.",
        "param_overrides": {"use_folder_as_weak_hint": True},
        "source": "human_feedback",
    },
    {
        "rule_id": "seed_catalog_dedup_first",
        "node_id": "catalog_manager",
        "scope": "hard_rule",
        "title": "Deduplicate Identical Footage Before Vision Tagging",
        "directive": "Deduplicate raw clips by GCS CRC32C hash first, merging folder hints into one canonical catalog record so the editor never sifts through duplicate takes.",
        "param_overrides": {"dedup_by_crc32c": True},
        "source": "seeded",
    },
    {
        "rule_id": "seed_edit_genai_brief_only",
        "node_id": "creative_edit",
        "scope": "hard_rule",
        "title": "GenAI B-Roll & Transitions Strictly Brief (<=1.5s, Opt-In Only)",
        "directive": "Never spam generative AI or linger on AI faces/hands. Use real archive footage by default; only slot in brief (<=1.5s) blurred/moody GenAI B-roll flashes or <=1.0s hero transitions when explicitly opted in, graded into the same 35mm stock.",
        "param_overrides": {"max_genai_broll_ms": 1500, "max_genai_bridge_ms": 1000, "genai_opt_in_only": True},
        "source": "human_feedback",
    },
    {
        "rule_id": "seed_vfx_layer_first_sacred_subject",
        "node_id": "vfx_foundry",
        "scope": "hard_rule",
        "title": "Sacred Real Artist + Layered Physical VFX Only",
        "directive": "NEVER AI-replace or regenerate real camera footage of Tex. Build every VFX shot as transparent physical RGBA + optical refraction/wipe layers (Blender 3D physics, MediaPipe face-tracked 3D passes, 2.5D parallax rigs, pixel-locked matte-grids) composited cleanly around real matted Tex.",
        "param_overrides": {"forbid_ai_subject_replacement": True, "layer_first_vfx": True},
        "source": "human_feedback",
    },
    {
        "rule_id": "seed_edit_respect_punchline_holds",
        "node_id": "creative_edit",
        "scope": "hard_rule",
        "title": "Protect Punchline & Beat-Dropout Face Holds",
        "directive": "Honor base_take B-Roll Handoff Markers: never cover punchline_hold_face or beat_dropout_hero bars with full-screen B-roll cutaways (use behind_tex_matte_broll or archival_4x3_inset if adding visual motion).",
        "param_overrides": {"respect_punchline_holds": True},
        "source": "human_feedback",
    },
    {
        "rule_id": "seed_sync_whisper_words",
        "node_id": "sync_audio",
        "scope": "hard_rule",
        "title": "Millisecond Whisper Word Alignment",
        "directive": "Align song lyrics to real audio word timestamps using faster-whisper rather than coarse line interpolation.",
        "param_overrides": {"alignment_engine": "faster_whisper_small"},
        "source": "seeded",
    },
    {
        "rule_id": "seed_sync_monotonic_words",
        "node_id": "sync_audio",
        "scope": "hard_rule",
        "title": "Strict Monotonic Non-Collapsed Word Timestamps",
        "directive": "Never allow unanchored words to stack on identical timestamps or fall out of order; interpolate unmatched spans proportionally across surrounding Whisper anchors.",
        "param_overrides": {"enforce_monotonic_words": True},
        "source": "seeded",
    },
    {
        "rule_id": "seed_base_single_take",
        "node_id": "base_take",
        "scope": "hard_rule",
        "title": "Clean Continuous Single Take Default",
        "directive": "Always select one clean continuous single take unless composite/multi-angle cuts are explicitly requested.",
        "param_overrides": {"cut_style": "single_take"},
        "source": "seeded",
    },
    {
        "rule_id": "seed_base_lipsync_rank",
        "node_id": "base_take",
        "scope": "hard_rule",
        "title": "Job-Trimmed Lip-Sync Ranking",
        "directive": "Evaluate and rank takes strictly by lip-sync accuracy over the exact target reel window, ignoring off-window chatter.",
        "param_overrides": {"rank_by": "lip_sync_accuracy"},
        "source": "seeded",
    },
    {
        "rule_id": "seed_base_linger_adlib",
        "node_id": "base_take",
        "scope": "brain_preference",
        "title": "Linger Past Final Ad-Lib",
        "directive": "Hold the end of a reel right up until the next spoken word begins rather than cutting tightly on the final syllable.",
        "param_overrides": {"cut_pacing_preference": "hold_takes"},
        "source": "seeded",
    },
    {
        "rule_id": "seed_world3d_plausible_architecture",
        "node_id": "3d_set_world",
        "scope": "hard_rule",
        "title": "Plausible Real-World 3D Architecture (No Abstract Smoke Slabs)",
        "directive": "3D Blender worlds must contain unmistakable real architectural geometry (e.g., Gothic pointed arches, ribbed vaults, leaded stained glass, columns, pews) shot at cinema f/3.2-f/4.0 so the environment reads as a real physical location — never blurry abstract boxes and fog.",
        "param_overrides": {"min_dof_fstop": 3.0, "require_plausible_architecture": True},
        "source": "human_feedback",
    },
    {
        "rule_id": "seed_world3d_no_short_loop_resets",
        "node_id": "3d_set_world",
        "scope": "hard_rule",
        "title": "Full-Duration Continuous Living Motion (Zero Loop Resets)",
        "directive": "Never loop a short 5-6s one-way camera dolly across a 30-40s reel. Keep camera steady or ultra-slow full-reel continuous, and animate living ambient light (drifting stained-glass sunbeams, candle flicker, dust motes) continuously with zero jump seams.",
        "param_overrides": {"allow_short_linear_loop": False},
        "source": "human_feedback",
    },
    {
        "rule_id": "seed_matte_raw_1080p",
        "node_id": "set_matte",
        "scope": "hard_rule",
        "title": "Source Mattes From Raw 1080p With Filmic Toe",
        "directive": "Extract green-screen mattes from raw 1080p camera footage at native 720x1280 using non-clipping filmic S-Log3 normalization.",
        "param_overrides": {"target_height": 1280, "filmic_slog3_toe": True},
        "source": "seeded",
    },
    {
        "rule_id": "seed_matte_multiframe_qc",
        "node_id": "set_matte",
        "scope": "hard_rule",
        "title": "Multi-Frame Temporal & VFX Check-Plate Gate",
        "directive": "Scan full timeline for temporal hood/sleeve flicker (<0.45%), missing non-screen clothing (<0.80%), edge spill, and black crush with 6-frame magenta VFX sheet.",
        "param_overrides": {"max_flicker_pct": 0.45, "max_missing_fg_pct": 0.80},
        "source": "seeded",
    },
    {
        "rule_id": "seed_color_no_legacy_luts",
        "node_id": "color_grade",
        "scope": "hard_rule",
        "title": "Programmatic & OCC Brain Looks Only",
        "directive": "Never pull legacy external .cube LUT files from disk; synthesize looks from OCC Brain parameters and verified references.",
        "param_overrides": {"allow_external_legacy_luts": False},
        "source": "seeded",
    },
    {
        "rule_id": "seed_color_filmic_shadow_toe",
        "node_id": "color_grade",
        "scope": "hard_rule",
        "title": "Filmic Black Toe — Preserve Dark Jacket Detail",
        "directive": "Apply soft filmic toe roll-off below 0.11 so dark puffer jackets and inside-hood folds retain texture instead of crushing to 0% black.",
        "param_overrides": {"filmic_black_toe": True, "max_black_crush_pct": 6.0},
        "source": "seeded",
    },
    {
        "rule_id": "seed_color_true_monochrome",
        "node_id": "color_grade",
        "scope": "hard_rule",
        "title": "Honor True Black & White References",
        "directive": "When a color reference is monochrome (mean HSV saturation < 0.075), output true 0.0 saturation B&W without artificial color floor.",
        "param_overrides": {"monochrome_threshold": 0.075},
        "source": "seeded",
    },
    {
        "rule_id": "seed_color_french_cinema_foundation",
        "node_id": "color_grade",
        "scope": "brain_preference",
        "title": "French Cinematography Baseline (35mm Film DI)",
        "directive": "Anchor OCC color grading in French cinematography: 3-way split toning, Kodak 2383 / Fuji 3513 subtractive film density, sculptural Red-weighted B&W channel mixing, subtle optical halation, and preserved shadow fabric detail.",
        "param_overrides": {"preset_name": "french_nocturne_35mm"},
        "source": "human_feedback",
    },
    {
        "rule_id": "seed_color_iterative_fiend_qc",
        "node_id": "color_grade",
        "scope": "hard_rule",
        "title": "Iterative Colorist Fiend Multi-Pass Visual QC",
        "directive": "Always review rendered 4-frame Before/After DI contact sheets; if quality < 8.6/10 or shadows/skin/print density miss cinema standards, adjust DI color wheels/density/halation and re-grade until verified.",
        "param_overrides": {"min_colorist_score": 8.6, "max_di_passes": 3},
        "source": "human_feedback",
    },
    {
        "rule_id": "seed_captions_zero_overlap",
        "node_id": "captions",
        "scope": "hard_rule",
        "title": "Zero Millisecond Caption Overlap",
        "directive": "Enforce strict monotonic half-open overlay intervals with >=5ms separation so two caption lines never render on the same frame.",
        "param_overrides": {"min_gap_ms": 5},
        "source": "seeded",
    },
    {
        "rule_id": "seed_captions_lead_and_safezone",
        "node_id": "captions",
        "scope": "brain_preference",
        "title": "On-Beat Anticipation Lead & 9:16 Safe Zones",
        "directive": "Highlight 1 word at a time with -80ms visual anticipation lead inside 9:16 TikTok/Reels safe-zone margins.",
        "param_overrides": {"visual_lead_ms": 80, "words_per_step": 1},
        "source": "seeded",
    },
    {
        "rule_id": "rule_captions_exclude_adlibs",
        "node_id": "captions",
        "scope": "hard_rule",
        "title": "Exclude Ad-Libs From Captions By Default",
        "directive": "Do not caption ad-libs (parentheticals, standalone vocal interjections, or trailing echo ad-libs like 'You can't') unless explicitly requested, so bar pacing stays clean.",
        "param_overrides": {"caption_adlibs": False},
        "source": "human_feedback",
    },
    {
        "rule_id": "seed_color_no_global_black_crush",
        "node_id": "color_grade",
        "scope": "hard_rule",
        "title": "Scene-Aware DI Only — Never Global Black-Crush Night Backgrounds",
        "directive": "Never subtract top-edge luminance globally across normal shots. Preserve real night-street backgrounds, bokeh lights, and intro typography; engage highlight recovery strictly on genuinely overexposed frames (p50 > 0.36 or p92 > 0.68), and lock sky-seam black floors only on verified pure-sky frames (p50 < 0.08).",
        "param_overrides": {"lock_sky_seam_floor": False, "global_vignette": 0.0},
        "source": "human_feedback",
    },
    {
        "rule_id": "seed_creative_exact_reference_windows",
        "node_id": "creative_edit",
        "scope": "hard_rule",
        "title": "Lock All VFX & Collage Timestamps Directly to Reference Timeline",
        "directive": "Always derive VFX, split-screen, and outro splice windows directly from exact timeline/reference clip [timeline_start_ms, timeline_end_ms] boundaries — never hardcode approximate seconds. Always preserve upgraded L1 set/intro/outro replacements (replaced_by_set_uri) on every full-master re-bake.",
        "param_overrides": {"derive_windows_from_timeline": True, "preserve_l1_upgrades": True},
        "source": "human_feedback",
    },
    {
        "rule_id": "seed_vfx_zero_ai_talent_morph",
        "node_id": "vfx_foundry",
        "scope": "hard_rule",
        "title": "Zero Generative AI Video Morphing on Live Talent",
        "directive": "Never pass live actor performance footage (face, hands, body) to end-to-end generative AI video models (Veo/Kling/Runway) unless explicitly requested for a surreal AI shot. Keep 100% real camera footage for talent, fingers, clothing, and background using real matting and 3D compositing.",
        "param_overrides": {"allow_ai_video_on_talent": False},
        "source": "human_feedback",
    },
    {
        "rule_id": "seed_vfx_real_engine_escalation",
        "node_id": "vfx_foundry",
        "scope": "hard_rule",
        "title": "Escalate Compositing Architecture When Critic Rejects 2D Plugins",
        "directive": "When the Blind Critic scores a VFX shot < 7.0 or flags a 2D Voronoi/sticker/AI-morph flaw, escalate to a genuinely stronger physical 3D or real rotoscope/compositing architecture (e.g. Blender Cycles 3D refractive glass with background-plate projection; foreground hand-occlusion matte + head-tracked 3D skull) rather than tweaking 2 sliders and stopping at 4.5/10.",
        "param_overrides": {"min_vfx_pass_score": 7.0, "require_engine_escalation_on_fail": True},
        "source": "human_feedback",
    },
    {
        "rule_id": "seed_composite_hard_regression_gate",
        "node_id": "final_composite",
        "scope": "hard_rule",
        "title": "Hard Master Regression Gate (Never Auto-Splice Failing VFX)",
        "directive": "Never auto-splice any VFX shot scoring below 6.5/10 into the Full Master. Keep below-gate shots inspectable in Pipeline and L2 for further iteration while protecting the master from regressions.",
        "param_overrides": {"min_master_splice_score": 6.5},
        "source": "human_feedback",
    },
    {
        "rule_id": "seed_composite_cross_node_check",
        "node_id": "final_composite",
        "scope": "hard_rule",
        "title": "Cross-Node Matte × Grade × Captions Coherence Check",
        "directive": "Audit the assembled final video after combining set matte, color grade, and captions to catch shadow crush or edge fringing that only appears downstream.",
        "param_overrides": {"max_repair_cycles": 1},
        "source": "seeded",
    },
]

SEEDED_TOOL_POLICIES: list[dict[str, Any]] = [
    {
        "policy_id": "ops_sync_whisper_small",
        "node_id": "sync_audio",
        "context_match": {"language": "en", "genre": "uk_rap"},
        "preferred_tool": "faster_whisper_small",
        "default_params": {"word_timestamps": True},
        "reason": "Aligned 489/522 words on Little history directly to millisecond audio anchors without coarse drift.",
        "win_count": 3,
    },
    {
        "policy_id": "ops_matte_slog3_resnet50",
        "node_id": "set_matte",
        "context_match": {"is_log_profile": True, "is_green_screen": True},
        "preferred_tool": "rvm_resnet50_adaptive",
        "default_params": {"target_height": 1280, "downsample_ratio": 0.30, "temporal_smooth": True},
        "reason": "Eliminated cream-hoodie flicker, bottom-left sleeve cutouts, and fuzzy borders on Sony S-Log3 green screen where MobileNetV3 failed.",
        "win_count": 4,
    },
    {
        "policy_id": "ops_captions_pillow_halfopen",
        "node_id": "captions",
        "context_match": {"aspect_ratio": "9:16"},
        "preferred_tool": "pillow_kinetic_v3_no_overlap",
        "default_params": {"visual_lead_ms": 80, "max_overlays": 190},
        "reason": "Guaranteed zero double-caption overlap frames and crisp 1-word-at-a-time beat highlighting.",
        "win_count": 3,
    },
]

DEFAULT_SLANG_MAPPINGS: list[dict[str, Any]] = [
    {
        "phrase": "more gritty",
        "target_stage": "stage5_color",
        "param_deltas": {"contrast": 0.10, "saturation": -0.10, "grain_strength": 4.0, "shadow_lift": -0.02},
        "rationale": "Higher contrast, slightly muted saturation, and stronger film grain deliver raw UK rap grit.",
    },
    {
        "phrase": "more hood",
        "target_stage": "stage5_color",
        "param_deltas": {"contrast": 0.12, "saturation": -0.12, "grain_strength": 5.0, "vignette": 0.08},
        "rationale": "Raw, high-contrast shadowy framing with tactile texture.",
    },
    {
        "phrase": "colder",
        "target_stage": "stage5_color",
        "param_deltas": {"temperature_shift": -0.18, "contrast": 0.06, "saturation": -0.05},
        "rationale": "Cool blue-steel shift for a darker, colder late-night London atmosphere.",
    },
    {
        "phrase": "warmer",
        "target_stage": "stage5_color",
        "param_deltas": {"temperature_shift": 0.18, "saturation": 0.06},
        "rationale": "Adds subtle golden warmth to skin tones and highlights.",
    },
    {
        "phrase": "cleaner",
        "target_stage": "stage5_color",
        "param_deltas": {"grain_strength": -4.0, "contrast": -0.04, "vignette": -0.08},
        "rationale": "Reduces grain and heavy vignette for a crisp, modern look.",
    },
    {
        "phrase": "high fashion",
        "target_stage": "stage5_color",
        "param_deltas": {"preset_name": "occ_high_fashion_elusive", "saturation": -0.08, "contrast": 0.08, "grain_strength": -1.5},
        "rationale": "Refined editorial contrast, restrained saturation, elusive high-fashion polish.",
    },
    {
        "phrase": "elusive",
        "target_stage": "stage3_rough",
        "param_deltas": {"cut_pacing_preference": "hold_takes"},
        "rationale": "Hold clean continuous takes with understated, stoic presence rather than frantic cuts.",
    },
    {
        "phrase": "stoic",
        "target_stage": "stage3_rough",
        "param_deltas": {"cut_pacing_preference": "hold_takes"},
        "rationale": "Prefer calm, composed stoic continuous performance takes.",
    },
    {
        "phrase": "hold that punchline",
        "target_stage": "stage3_rough",
        "param_deltas": {"cut_pacing_preference": "hold_takes"},
        "rationale": "Hold steady on Tex's face/delivery through key punchlines instead of cutting away.",
    },
    {
        "phrase": "faster cuts",
        "target_stage": "stage3_rough",
        "param_deltas": {"cut_pacing_preference": "fast_cuts"},
        "rationale": "Increase cut rate on snare/kick transients for higher kinetic energy.",
    },
]


class FeedbackTranslationOutput(BaseModel):
    """Structured output schema when Gemini Pro translates human notes + A/B diffs."""

    param_deltas: dict[str, Any] = Field(default_factory=dict)
    new_lexicon_entries: list[SlangParamMapping] = Field(default_factory=list)
    new_taste_principle: str | None = None
    summary: str = ""


def compute_param_diff(
    option_a: dict[str, Any],
    option_b: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Compute exact field-level diff between Variant A and Variant B parameter dicts."""
    diff: dict[str, dict[str, Any]] = {}
    all_keys = sorted(set(option_a.keys()) | set(option_b.keys()))
    for k in all_keys:
        va = option_a.get(k)
        vb = option_b.get(k)
        if va != vb:
            entry: dict[str, Any] = {"A": va, "B": vb}
            if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                entry["delta_B_minus_A"] = round(float(vb) - float(va), 4)
            diff[k] = entry
    return diff


class OCCBrain:
    """Persistent OCC taste store, reference vault, and feedback-learning loop."""

    def __init__(
        self,
        settings: OCCSettings,
        storage: StorageBackend | None = None,
        catalog: CatalogStore | None = None,
        gemini_router: GeminiRouter | None = None,
    ) -> None:
        self.settings = settings
        self.storage = storage or build_storage(settings)
        self.catalog = catalog or build_catalog_store(settings)
        self.gemini = gemini_router or GeminiRouter(settings)
        self.bucket = settings.bucket_brain
        self._ensure_initialized()

    def _ensure_initialized(self) -> None:
        if not self.storage.exists(self.bucket, PROFILE_KEY):
            profile = OCCBrainProfile()
            self.storage.put_json(profile.model_dump(mode="json"), self.bucket, PROFILE_KEY)
            self.storage.put_json(
                profile.model_dump(mode="json"),
                self.bucket,
                f"profile/history/taste_profile_v{profile.version}.json",
            )
        if not self.storage.exists(self.bucket, LEXICON_KEY):
            entries = [SlangParamMapping.model_validate(item).model_dump(mode="json") for item in DEFAULT_SLANG_MAPPINGS]
            self.storage.put_json({"entries": entries}, self.bucket, LEXICON_KEY)
        self.seed_initial_node_memory()

    # =========================================================================
    # v2.2 Mirrored Per-Node Memory (Rules, Operational Tool Policies, Learnings)
    # =========================================================================

    def _node_rules_key(self, node_id: DagNodeId) -> str:
        return f"nodes/{node_id}/rules.json"

    def _node_ops_key(self, node_id: DagNodeId) -> str:
        return f"nodes/{node_id}/ops_memory.json"

    def _node_learnings_key(self, node_id: DagNodeId) -> str:
        return f"nodes/{node_id}/learnings.jsonl"

    def seed_initial_node_memory(self) -> None:
        """Idempotently seed & top-up each node's OCC Brain memory with permanent system rules."""
        for node_id in ALL_RULE_NODES:
            r_key = self._node_rules_key(node_id)
            seeded_for_node = [
                BrainRule.model_validate(item).model_dump(mode="json")
                for item in SEEDED_NODE_RULES
                if item["node_id"] == node_id
            ]
            if not self.storage.exists(self.bucket, r_key):
                self.storage.put_json({"rules": seeded_for_node}, self.bucket, r_key)
            elif seeded_for_node:
                data = self.storage.get_json(self.bucket, r_key)
                existing_rules = list(data.get("rules", []))
                existing_ids = {r.get("rule_id") for r in existing_rules}
                added = [r for r in seeded_for_node if r["rule_id"] not in existing_ids]
                if added:
                    self.storage.put_json({"rules": existing_rules + added}, self.bucket, r_key)

            o_key = self._node_ops_key(node_id)
            if not self.storage.exists(self.bucket, o_key):
                policies = [
                    ToolPolicyEntry.model_validate(item).model_dump(mode="json")
                    for item in SEEDED_TOOL_POLICIES
                    if item["node_id"] == node_id
                ]
                self.storage.put_json({"policies": policies}, self.bucket, o_key)

    def list_node_rules(
        self,
        *,
        node_id: DagNodeId | None = None,
        project_id: str | None = None,
        include_inactive: bool = False,
    ) -> list[BrainRule]:
        target_nodes: tuple[DagNodeId, ...] = (node_id,) if node_id else ALL_DAG_NODES
        out: list[BrainRule] = []
        for nid in target_nodes:
            key = self._node_rules_key(nid)
            if not self.storage.exists(self.bucket, key):
                continue
            data = self.storage.get_json(self.bucket, key)
            for item in data.get("rules", []):
                rule = BrainRule.model_validate(item)
                if not include_inactive and not rule.active:
                    continue
                if rule.scope == "one_off" and project_id and rule.project_id and rule.project_id != project_id:
                    continue
                out.append(rule)
        return out

    def upsert_node_rule(self, rule: BrainRule) -> BrainRule:
        key = self._node_rules_key(rule.node_id)
        existing = self.list_node_rules(node_id=rule.node_id, include_inactive=True)
        updated_list: list[BrainRule] = []
        replaced = False
        now_rule = rule.model_copy(update={"updated_at": utc_now()})
        for r in existing:
            if r.rule_id == now_rule.rule_id:
                updated_list.append(now_rule)
                replaced = True
            else:
                updated_list.append(r)
        if not replaced:
            updated_list.append(now_rule)
        self.storage.put_json(
            {"rules": [r.model_dump(mode="json") for r in updated_list]},
            self.bucket,
            key,
        )
        return now_rule

    def update_rule_scope(
        self,
        rule_id: str,
        *,
        scope: RuleScope | None = None,
        active: bool | None = None,
        project_id: str | None = None,
    ) -> BrainRule | None:
        for nid in ALL_RULE_NODES:
            rules = self.list_node_rules(node_id=nid, include_inactive=True)
            for r in rules:
                if r.rule_id == rule_id:
                    patch: dict[str, Any] = {"updated_at": utc_now()}
                    if scope is not None:
                        patch["scope"] = scope
                    if active is not None:
                        patch["active"] = active
                    if project_id is not None:
                        patch["project_id"] = project_id
                    return self.upsert_node_rule(r.model_copy(update=patch))
        return None

    def delete_node_rule(self, rule_id: str) -> bool:
        for nid in ALL_RULE_NODES:
            rules = self.list_node_rules(node_id=nid, include_inactive=True)
            kept = [r for r in rules if r.rule_id != rule_id]
            if len(kept) != len(rules):
                self.storage.put_json(
                    {"rules": [r.model_dump(mode="json") for r in kept]},
                    self.bucket,
                    self._node_rules_key(nid),
                )
                return True
        return False

    def get_node_ops_memory(self, node_id: DagNodeId) -> list[ToolPolicyEntry]:
        key = self._node_ops_key(node_id)
        if not self.storage.exists(self.bucket, key):
            return []
        data = self.storage.get_json(self.bucket, key)
        return [ToolPolicyEntry.model_validate(item) for item in data.get("policies", [])]

    def resolve_preferred_tool(
        self,
        node_id: DagNodeId,
        context: dict[str, Any],
    ) -> ToolPolicyEntry | None:
        """Return the highest-confidence matching operational tool policy for this footage context."""
        policies = self.get_node_ops_memory(node_id)
        best: tuple[int, ToolPolicyEntry] | None = None
        for pol in policies:
            if all(context.get(k) == v for k, v in pol.context_match.items()):
                specificity = len(pol.context_match) * 100 + pol.win_count
                if best is None or specificity > best[0]:
                    best = (specificity, pol)
        return best[1] if best else None

    def record_tool_win(
        self,
        *,
        node_id: DagNodeId,
        context_match: dict[str, Any],
        tool_name: str,
        default_params: dict[str, Any] | None = None,
        reason: str = "",
    ) -> ToolPolicyEntry:
        """Persist a winning tool/parameter configuration into operational memory."""
        policies = self.get_node_ops_memory(node_id)
        for idx, pol in enumerate(policies):
            if pol.context_match == context_match and pol.preferred_tool == tool_name:
                updated = pol.model_copy(
                    update={
                        "win_count": pol.win_count + 1,
                        "default_params": {**pol.default_params, **(default_params or {})},
                        "reason": reason or pol.reason,
                        "updated_at": utc_now(),
                    }
                )
                policies[idx] = updated
                self.storage.put_json(
                    {"policies": [p.model_dump(mode="json") for p in policies]},
                    self.bucket,
                    self._node_ops_key(node_id),
                )
                return updated

        new_pol = ToolPolicyEntry(
            policy_id=f"ops_{node_id}_{uuid.uuid4().hex[:6]}",
            node_id=node_id,
            context_match=context_match,
            preferred_tool=tool_name,
            default_params=default_params or {},
            reason=reason,
            win_count=1,
        )
        policies.append(new_pol)
        self.storage.put_json(
            {"policies": [p.model_dump(mode="json") for p in policies]},
            self.bucket,
            self._node_ops_key(node_id),
        )
        return new_pol

    def append_node_learning(self, entry: NodeLearningEntry) -> NodeLearningEntry:
        key = self._node_learnings_key(entry.node_id)
        existing = (
            self.storage.get_bytes(self.bucket, key).decode("utf-8")
            if self.storage.exists(self.bucket, key)
            else ""
        )
        new_content = existing + json.dumps(entry.model_dump(mode="json")) + "\n"
        self.storage.put_bytes(
            new_content.encode("utf-8"),
            self.bucket,
            key,
            content_type="application/x-ndjson",
        )
        return entry

    def list_node_learnings(self, node_id: DagNodeId, limit: int = 30) -> list[NodeLearningEntry]:
        key = self._node_learnings_key(node_id)
        if not self.storage.exists(self.bucket, key):
            return []
        raw = self.storage.get_bytes(self.bucket, key).decode("utf-8")
        items = [
            NodeLearningEntry.model_validate(json.loads(line))
            for line in raw.splitlines()
            if line.strip()
        ]
        items.reverse()
        return items[:limit]

    def record_distillation_event(self, event: FeedbackDistillationEvent) -> FeedbackDistillationEvent:
        existing = (
            self.storage.get_bytes(self.bucket, DISTILLATIONS_JSONL_KEY).decode("utf-8")
            if self.storage.exists(self.bucket, DISTILLATIONS_JSONL_KEY)
            else ""
        )
        new_content = existing + json.dumps(event.model_dump(mode="json")) + "\n"
        self.storage.put_bytes(
            new_content.encode("utf-8"),
            self.bucket,
            DISTILLATIONS_JSONL_KEY,
            content_type="application/x-ndjson",
        )
        return event

    def list_distillation_events(
        self,
        *,
        project_id: str | None = None,
        limit: int = 30,
    ) -> list[FeedbackDistillationEvent]:
        if not self.storage.exists(self.bucket, DISTILLATIONS_JSONL_KEY):
            return []
        raw = self.storage.get_bytes(self.bucket, DISTILLATIONS_JSONL_KEY).decode("utf-8")
        events = [
            FeedbackDistillationEvent.model_validate(json.loads(line))
            for line in raw.splitlines()
            if line.strip()
        ]
        if project_id:
            events = [e for e in events if e.project_id == project_id]
        events.reverse()
        return events[:limit]

    def get_node_memory_bundle(self, node_id: DagNodeId, project_id: str | None = None) -> dict[str, Any]:
        """Return everything a DAG node sees from OCC Brain: rules, ops policies, and learnings."""
        return {
            "node_id": node_id,
            "rules": [
                r.model_dump(mode="json")
                for r in self.list_node_rules(node_id=node_id, project_id=project_id, include_inactive=True)
            ],
            "ops_memory": [p.model_dump(mode="json") for p in self.get_node_ops_memory(node_id)],
            "learnings": [ln.model_dump(mode="json") for ln in self.list_node_learnings(node_id, limit=15)],
        }

    def load_profile(self) -> OCCBrainProfile:
        return OCCBrainProfile.model_validate(self.storage.get_json(self.bucket, PROFILE_KEY))

    def save_profile(self, profile: OCCBrainProfile) -> OCCBrainProfile:
        """Atomically snapshot previous version into profile/history/ and write updated profile."""
        current = self.load_profile()
        # Preserve immutable history snapshot of previous state
        hist_key = f"profile/history/taste_profile_v{current.version}.json"
        if not self.storage.exists(self.bucket, hist_key):
            self.storage.put_json(current.model_dump(mode="json"), self.bucket, hist_key)

        next_v = max(current.version + 1, profile.version)
        updated = profile.model_copy(update={"version": next_v, "updated_at": utc_now()})
        self.storage.put_json(updated.model_dump(mode="json"), self.bucket, PROFILE_KEY)
        self.storage.put_json(
            updated.model_dump(mode="json"),
            self.bucket,
            f"profile/history/taste_profile_v{updated.version}.json",
        )
        return updated

    def load_lexicon(self) -> list[SlangParamMapping]:
        data = self.storage.get_json(self.bucket, LEXICON_KEY)
        return [SlangParamMapping.model_validate(item) for item in data.get("entries", [])]

    def save_lexicon(self, entries: list[SlangParamMapping]) -> None:
        self.storage.put_json(
            {"entries": [e.model_dump(mode="json") for e in entries]},
            self.bucket,
            LEXICON_KEY,
        )

    def add_reference(
        self,
        *,
        category: Literal["color", "pacing", "typography", "moodboard", "lut"],
        title: str,
        asset_path: Path,
        why_occ_likes_it: str = "",
        tags: list[str] | None = None,
        extracted_descriptors: list[str] | None = None,
        copy_asset: bool = True,
    ) -> BrainReference:
        """Register a visual still, clip, or `.cube` LUT into the OCC Brain Reference Vault."""
        asset_path = Path(asset_path).expanduser().resolve()
        if not asset_path.exists():
            raise FileNotFoundError(f"Reference asset not found: {asset_path}")

        ref_id = f"{category}_{uuid.uuid4().hex[:8]}"
        if copy_asset or self.settings.storage_mode == "gcs":
            key = f"references/{category}/{ref_id}/{asset_path.name}"
            asset_uri = self.storage.upload_file(asset_path, self.bucket, key)
        else:
            asset_uri = str(asset_path)

        ref = BrainReference(
            ref_id=ref_id,
            category=category,
            title=title,
            asset_uri=asset_uri,
            why_occ_likes_it=why_occ_likes_it,
            extracted_descriptors=list(extracted_descriptors or []),
            tags=list(tags or []),
        )
        self.storage.put_json(
            ref.model_dump(mode="json"),
            self.bucket,
            f"references/{category}/{ref_id}/metadata.json",
        )
        # If it's a LUT, also index it in preferred_luts for one-click access in Stage 5 & Dashboard
        if category == "lut":
            profile = self.load_profile()
            profile.preferred_luts[title] = asset_uri
            self.save_profile(profile)
        return ref

    def list_references(self, category: str | None = None) -> list[BrainReference]:
        prefix = f"references/{category}/" if category else "references/"
        keys = [k for k in self.storage.list_keys(self.bucket, prefix=prefix) if k.endswith("/metadata.json")]
        refs = [BrainReference.model_validate(self.storage.get_json(self.bucket, k)) for k in keys]
        refs.sort(key=lambda r: r.created_at, reverse=True)
        return refs

    def add_universal_reference(
        self,
        *,
        title: str,
        why_occ_likes_it: str = "",
        category: str = "",
        asset_path: Path | None = None,
        source_url: str | None = None,
        source_type: Literal["image", "video", "url", "chat_import", "lut"] = "image",
        conversation_context: str = "",
        tags: list[str] | None = None,
    ) -> BrainReference:
        """Ingest ANY visual reference (image, video, tutorial, URL, chat import) with Gemini decomposition."""
        from core.reference_engine import decompose_visual_reference, fetch_public_url_preview

        local_asset = Path(asset_path).expanduser().resolve() if asset_path else None
        resolved_title = title.strip()
        extra_note = why_occ_likes_it.strip()

        with tempfile.TemporaryDirectory(prefix="occ_uref_") as tmp_str:
            tmp_dir = Path(tmp_str)
            if local_asset is None and source_url:
                fetched_path, fetched_title, fetch_note = fetch_public_url_preview(source_url, tmp_dir)
                if fetched_path is not None:
                    local_asset = fetched_path
                if not resolved_title or resolved_title == source_url:
                    resolved_title = fetched_title[:90]
                if fetch_note and not extra_note:
                    extra_note = fetch_note

            decomposed = decompose_visual_reference(
                settings=self.settings,
                asset_path=local_asset,
                title=resolved_title or "OCC Reference",
                why_occ_likes_it=extra_note,
                conversation_context=conversation_context,
                hint_category=category,
                gemini=self.gemini,
            )
            final_cat = decomposed["category"]
            ref_id = f"{final_cat}_{uuid.uuid4().hex[:8]}"
            asset_uri = ""
            if local_asset is not None and local_asset.exists():
                key = f"references/{final_cat}/{ref_id}/{local_asset.name}"
                asset_uri = self.storage.upload_file(local_asset, self.bucket, key)

            merged_tags = list(dict.fromkeys([*(tags or []), *decomposed.get("tags", [])]))
            ref = BrainReference(
                ref_id=ref_id,
                category=final_cat,  # type: ignore[arg-type]
                title=resolved_title or "OCC Reference",
                asset_uri=asset_uri,
                source_type=source_type,
                source_url=source_url,
                why_occ_likes_it=extra_note,
                conversation_context=conversation_context,
                extracted_descriptors=decomposed.get("extracted_descriptors", []),
                structured_signals=decomposed.get("structured_signals", {}),
                tags=merged_tags,
            )
            self.storage.put_json(
                ref.model_dump(mode="json"),
                self.bucket,
                f"references/{final_cat}/{ref_id}/metadata.json",
            )
            return ref

    def import_chat_dump(
        self,
        *,
        raw_text: str,
        max_items: int = 12,
    ) -> list[BrainReference]:
        """Parse an Instagram DM JSON export or plain-text link+notes dump into OCC Brain references."""
        from core.reference_engine import parse_chat_dump

        parsed = parse_chat_dump(raw_text)[:max_items]
        created: list[BrainReference] = []
        for item in parsed:
            ref = self.add_universal_reference(
                title=item["title"],
                why_occ_likes_it=item["context"],
                source_url=item["url"],
                source_type="chat_import",
                conversation_context=item["context"],
                tags=["chat_import"],
            )
            created.append(ref)
        return created

    # --- Tex Character & Wardrobe Consistency Sheet ---
    def load_tex_character_sheet(self) -> TexCharacterSheet | None:
        if not self.storage.exists(self.bucket, TEX_SHEET_KEY):
            return None
        return TexCharacterSheet.model_validate(self.storage.get_json(self.bucket, TEX_SHEET_KEY))

    def save_tex_character_sheet(self, sheet: TexCharacterSheet) -> TexCharacterSheet:
        updated = sheet.model_copy(update={"updated_at": utc_now()})
        self.storage.put_json(updated.model_dump(mode="json"), self.bucket, TEX_SHEET_KEY)
        return updated

    # --- Saved OCC House Color Palette & Monitor `.cube` LUTs ---
    def list_saved_looks(self) -> list[SavedColorLook]:
        if not self.storage.exists(self.bucket, SAVED_LOOKS_KEY):
            return []
        raw = self.storage.get_json(self.bucket, SAVED_LOOKS_KEY)
        looks = [SavedColorLook.model_validate(item) for item in raw.get("looks", [])]
        looks.sort(key=lambda lk: lk.created_at, reverse=True)
        return looks

    def get_saved_look(self, look_id: str) -> SavedColorLook | None:
        return next((lk for lk in self.list_saved_looks() if lk.look_id == look_id), None)

    def save_color_look(
        self,
        *,
        name: str,
        spec: ColorGradeSpec,
        description: str = "",
        source_ref_id: str | None = None,
        look_id: str | None = None,
    ) -> SavedColorLook:
        """Persist a custom OCC house color look AND bake downloadable 33x33x33 Rec.709 & S-Log3 `.cube` LUTs."""
        from core.reference_engine import bake_dual_monitor_cube_luts

        slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:32] or "custom_look"
        resolved_id = look_id or f"occ_saved_{slug}_{uuid.uuid4().hex[:5]}"
        clean_spec = spec.model_copy(update={"preset_name": resolved_id})

        with tempfile.TemporaryDirectory(prefix="occ_lut_bake_") as tmp_str:
            rec_path, slog_path = bake_dual_monitor_cube_luts(
                spec=clean_spec,
                output_dir=Path(tmp_str),
                look_id=resolved_id,
                size=33,
            )
            rec_uri = self.storage.upload_file(rec_path, self.bucket, f"luts/{resolved_id}/{rec_path.name}")
            slog_uri = self.storage.upload_file(slog_path, self.bucket, f"luts/{resolved_id}/{slog_path.name}")

        look = SavedColorLook(
            look_id=resolved_id,
            name=name.strip(),
            description=description.strip(),
            spec=clean_spec,
            source_ref_id=source_ref_id,
            rec709_cube_uri=rec_uri,
            slog3_cube_uri=slog_uri,
        )
        existing = [lk for lk in self.list_saved_looks() if lk.look_id != resolved_id]
        existing.append(look)
        self.storage.put_json(
            {"looks": [lk.model_dump(mode="json") for lk in existing]},
            self.bucket,
            SAVED_LOOKS_KEY,
        )
        return look

    def create_look_from_reference(
        self,
        *,
        ref_id: str,
        look_name: str | None = None,
    ) -> SavedColorLook:
        """Synthesize a SavedColorLook (with 33x33x33 monitor `.cube` LUTs) from an OCC Brain reference."""
        ref = next((r for r in self.list_references() if r.ref_id == ref_id), None)
        if ref is None:
            raise FileNotFoundError(f"Reference '{ref_id}' not found in OCC Brain.")

        targets = dict((ref.structured_signals or {}).get("color_targets") or {})
        if not targets:
            targets = {
                "exposure_ev": 0.0,
                "contrast": 1.14,
                "saturation": 0.88,
                "temperature_shift": -0.05,
                "tint_shift": 0.0,
                "shadow_lift": -0.025,
                "highlight_rolloff": 0.92,
                "grain_strength": 5.0,
                "vignette": 0.20,
            }
        spec = ColorGradeSpec.model_validate({"preset_name": "ref_matched", **targets})
        return self.save_color_look(
            name=look_name or f"Match: {ref.title[:36]}",
            spec=spec,
            description=ref.why_occ_likes_it or f"Color-matched from OCC Brain reference '{ref.title}'.",
            source_ref_id=ref.ref_id,
        )

    def resolve_prompt_deltas(self, prompt_or_notes: str, stage: str) -> dict[str, Any]:
        """Match casual OCC phrases in a prompt/note against the slang-to-param lexicon."""
        lower = prompt_or_notes.lower()
        merged: dict[str, Any] = {}
        for entry in self.load_lexicon():
            if entry.target_stage not in (stage, "global"):
                continue
            if entry.phrase.lower() in lower:
                for k, v in entry.param_deltas.items():
                    if isinstance(v, (int, float)) and isinstance(merged.get(k), (int, float)):
                        merged[k] = round(float(merged[k]) + float(v), 4)
                    else:
                        merged[k] = v
        return merged

    def get_stage_context(self, stage: str, prompt_or_mood: str = "") -> dict[str, Any]:
        """Return active taste weights, matched slang deltas, and references for a pipeline stage."""
        profile = self.load_profile()
        deltas = self.resolve_prompt_deltas(prompt_or_mood, stage)
        return {
            "brain_version": profile.version,
            "taste_principles": profile.taste_principles,
            "cut_pacing_preference": profile.cut_pacing_preference,
            "default_fade_out_ms": profile.default_fade_out_ms,
            "tolerate_minor_slip_ms": profile.tolerate_minor_slip_ms,
            "color_defaults": profile.color_defaults.model_dump(mode="json"),
            "caption_defaults": profile.caption_defaults.model_dump(mode="json"),
            "preferred_luts": profile.preferred_luts,
            "prompt_deltas": deltas,
        }

    def record_feedback(
        self,
        *,
        project_id: str,
        stage: str,
        human_note: str,
        winner_variant: Literal["A", "B", "single"] = "single",
        option_a_params: dict[str, Any] | None = None,
        option_b_params: dict[str, Any] | None = None,
        use_llm: bool | None = None,
    ) -> BrainFeedbackEvent:
        """Capture an A/B choice + raw human note, translate into structured preference deltas,
        append to `feedback_log/events.jsonl`, and update `taste_profile.json`."""
        opt_a = dict(option_a_params or {})
        opt_b = dict(option_b_params or {})
        diff = compute_param_diff(opt_a, opt_b) if (opt_a and opt_b) else {}

        # Translate note + A/B diff into concrete parameter deltas
        translated_deltas, new_lexicon, new_principle = self._translate_feedback(
            stage=stage,
            winner_variant=winner_variant,
            human_note=human_note,
            diff=diff,
            use_llm=(not self.settings.offline_no_llm) if use_llm is None else use_llm,
        )

        # Apply translated deltas to taste_profile.json (with automatic history snapshot)
        profile = self.load_profile()
        self._apply_deltas_to_profile(profile, stage, translated_deltas, new_principle)
        updated_profile = self.save_profile(profile)

        # Merge any newly discovered slang mappings into lexicon
        if new_lexicon:
            lexicon = self.load_lexicon()
            by_phrase = {e.phrase.lower(): e for e in lexicon}
            for item in new_lexicon:
                by_phrase[item.phrase.lower()] = item
            self.save_lexicon(list(by_phrase.values()))

        event_id = f"fb_{uuid.uuid4().hex[:10]}"
        event = BrainFeedbackEvent(
            event_id=event_id,
            project_id=project_id,
            stage=stage,
            winner_variant=winner_variant,
            human_note=human_note,
            option_a_params=opt_a,
            option_b_params=opt_b,
            computed_diff=diff,
            translated_deltas=translated_deltas,
            new_lexicon_entries=new_lexicon,
            brain_version_after=updated_profile.version,
        )

        # Persist immutable diff record & append-only JSONL feedback log
        self.storage.put_json(
            event.model_dump(mode="json"),
            self.bucket,
            f"feedback_log/diffs/{event_id}.json",
        )
        existing_log = (
            self.storage.get_bytes(self.bucket, EVENTS_JSONL_KEY).decode("utf-8")
            if self.storage.exists(self.bucket, EVENTS_JSONL_KEY)
            else ""
        )
        new_line = json.dumps(event.model_dump(mode="json"), default=str) + "\n"
        self.storage.put_bytes(
            (existing_log + new_line).encode("utf-8"),
            self.bucket,
            EVENTS_JSONL_KEY,
            content_type="application/x-ndjson",
        )
        self.catalog.upsert(BRAIN_EVENTS_COLLECTION, event_id, event.model_dump(mode="json"))
        return event

    def list_feedback_events(self, limit: int = 50) -> list[BrainFeedbackEvent]:
        if not self.storage.exists(self.bucket, EVENTS_JSONL_KEY):
            return []
        raw = self.storage.get_bytes(self.bucket, EVENTS_JSONL_KEY).decode("utf-8")
        events = [
            BrainFeedbackEvent.model_validate(json.loads(line))
            for line in raw.splitlines()
            if line.strip()
        ]
        events.reverse()
        return events[:limit]

    def get_summary(self) -> dict[str, Any]:
        sheet = self.load_tex_character_sheet()
        return {
            "profile": self.load_profile().model_dump(mode="json"),
            "lexicon": [e.model_dump(mode="json") for e in self.load_lexicon()],
            "references": [r.model_dump(mode="json") for r in self.list_references()],
            "recent_feedback": [e.model_dump(mode="json") for e in self.list_feedback_events(25)],
            "tex_character_sheet": sheet.model_dump(mode="json") if sheet else None,
            "saved_looks": [lk.model_dump(mode="json") for lk in self.list_saved_looks()],
        }

    def _translate_feedback(
        self,
        *,
        stage: str,
        winner_variant: Literal["A", "B", "single"],
        human_note: str,
        diff: dict[str, dict[str, Any]],
        use_llm: bool,
    ) -> tuple[dict[str, Any], list[SlangParamMapping], str | None]:
        # 1. Start with deterministic lexicon + A/B winner parameter delta inference
        deltas: dict[str, Any] = self.resolve_prompt_deltas(human_note, stage)

        if winner_variant in ("A", "B") and diff:
            loser = "B" if winner_variant == "A" else "A"
            for field, values in diff.items():
                w_val = values.get(winner_variant)
                l_val = values.get(loser)
                if isinstance(w_val, (int, float)) and isinstance(l_val, (int, float)):
                    # Nudge taste weight 35% toward the winning variant's delta
                    nudge = round(0.35 * (float(w_val) - float(l_val)), 4)
                    if field not in deltas:
                        deltas[field] = nudge
                elif isinstance(w_val, str) and field in ("cut_pacing_preference", "preset_name", "lut_path", "style_name"):
                    deltas.setdefault(field, w_val)

        if not use_llm:
            return deltas, [], None

        # 2. Enrich with Gemini Pro unstructured-to-structured translation when online
        try:
            prompt = f"""You are the OCC Brain Taste Translator for One Creed Collective (UK rapper Tex).
Convert Alex's casual creative feedback and the exact Option A vs Option B parameter diff into structured taste parameter updates.

Stage: {stage}
Winning Variant: {winner_variant}
Human Note: "{human_note}"
Exact Parameter Diff (Option A vs B): {json.dumps(diff, default=str)}
Baseline deterministic deltas: {json.dumps(deltas, default=str)}

Return strict JSON matching the schema:
- `param_deltas`: numeric adjustments (e.g. contrast, saturation, exposure_ev, temperature_shift, grain_strength, vignette, default_fade_out_ms) or discrete preferences (cut_pacing_preference: hold_takes|balanced|fast_cuts). Keep numeric deltas subtle and bounded.
- `new_lexicon_entries`: if the human note used a distinctive slang/mood phrase worth remembering for future shoots, extract 0-2 concise mappings.
- `new_taste_principle`: optional single concise brand taste principle if this reveals a lasting OCC preference.
"""
            out = self.gemini.generate_structured(
                capability="orchestrator",
                prompt=prompt,
                response_schema=FeedbackTranslationOutput,
                temperature=0.2,
            )
            merged = {**deltas, **out.param_deltas}
            return merged, out.new_lexicon_entries, out.new_taste_principle
        except Exception:
            return deltas, [], None

    @staticmethod
    def _apply_deltas_to_profile(
        profile: OCCBrainProfile,
        stage: str,
        deltas: dict[str, Any],
        new_principle: str | None,
    ) -> None:
        del stage
        color_bounds: dict[str, tuple[float, float]] = {
            "exposure_ev": (-1.5, 1.5),
            "contrast": (0.7, 1.6),
            "saturation": (0.3, 1.6),
            "temperature_shift": (-0.6, 0.6),
            "tint_shift": (-0.5, 0.5),
            "shadow_lift": (-0.2, 0.2),
            "highlight_rolloff": (0.6, 1.15),
            "grain_strength": (0.0, 25.0),
            "vignette": (0.0, 0.7),
        }
        for key, delta in deltas.items():
            if key in color_bounds and isinstance(delta, (int, float)):
                lo, hi = color_bounds[key]
                cur = float(getattr(profile.color_defaults, key))
                setattr(profile.color_defaults, key, round(min(max(cur + float(delta), lo), hi), 4))
            elif key == "cut_pacing_preference" and delta in ("hold_takes", "balanced", "fast_cuts"):
                profile.cut_pacing_preference = delta
            elif key == "default_fade_out_ms" and isinstance(delta, (int, float)):
                profile.default_fade_out_ms = int(min(max(profile.default_fade_out_ms + delta, 0), 5000))
            elif key == "lut_path" and isinstance(delta, str):
                profile.color_defaults.lut_path = delta
            elif key == "preset_name" and isinstance(delta, str):
                profile.color_defaults.preset_name = delta

        if new_principle and new_principle.strip() and new_principle not in profile.taste_principles:
            profile.taste_principles.append(new_principle.strip())

    # =========================================================================
    # Agent Self-Reflection / Process Improvement Proposals Inbox
    # =========================================================================
    def list_process_proposals(
        self,
        *,
        status: Literal["open", "applied", "dismissed"] | None = None,
        from_node: DagNodeId | None = None,
        limit: int = 50,
    ) -> list[ProcessImprovementProposal]:
        if not self.storage.exists(self.bucket, PROCESS_PROPOSALS_KEY):
            return []
        raw = self.storage.get_json(self.bucket, PROCESS_PROPOSALS_KEY)
        items = [ProcessImprovementProposal.model_validate(x) for x in raw.get("proposals", [])]
        if status is not None:
            items = [p for p in items if p.status == status]
        if from_node is not None:
            items = [p for p in items if p.from_node == from_node]
        items.sort(key=lambda p: p.created_at, reverse=True)
        return items[:limit]

    def record_process_proposal(
        self,
        proposal: ProcessImprovementProposal,
    ) -> ProcessImprovementProposal:
        """Persist an agent's self-improvement / pipeline-upgrade proposal (deduping identical active asks)."""
        existing = self.list_process_proposals(limit=250)
        norm_key = (proposal.from_node, proposal.target_scope, proposal.proposed_upgrade.strip().lower()[:110])
        for idx, cur in enumerate(existing):
            cur_key = (cur.from_node, cur.target_scope, cur.proposed_upgrade.strip().lower()[:110])
            if cur_key == norm_key and cur.status == "open":
                # Update observation & timestamp rather than spamming duplicates
                updated = cur.model_copy(
                    update={
                        "observation": proposal.observation,
                        "rationale": proposal.rationale or cur.rationale,
                        "project_id": proposal.project_id or cur.project_id,
                        "updated_at": utc_now(),
                    }
                )
                existing[idx] = updated
                self.storage.put_json(
                    {"proposals": [p.model_dump(mode="json") for p in existing[:150]]},
                    self.bucket,
                    PROCESS_PROPOSALS_KEY,
                )
                return updated
        existing.insert(0, proposal)
        self.storage.put_json(
            {"proposals": [p.model_dump(mode="json") for p in existing[:150]]},
            self.bucket,
            PROCESS_PROPOSALS_KEY,
        )
        return proposal

    def update_proposal_status(
        self,
        proposal_id: str,
        *,
        status: Literal["open", "applied", "dismissed"],
    ) -> ProcessImprovementProposal | None:
        existing = self.list_process_proposals(limit=250)
        found: ProcessImprovementProposal | None = None
        for idx, cur in enumerate(existing):
            if cur.proposal_id == proposal_id:
                found = cur.model_copy(update={"status": status, "updated_at": utc_now()})
                existing[idx] = found
                break
        if found is None:
            return None
        self.storage.put_json(
            {"proposals": [p.model_dump(mode="json") for p in existing[:150]]},
            self.bucket,
            PROCESS_PROPOSALS_KEY,
        )
        return found
