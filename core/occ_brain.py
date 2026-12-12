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
    ColorGradeSpec,
    OCCBrainProfile,
    SavedColorLook,
    SlangParamMapping,
    TexCharacterSheet,
    utc_now,
)
from core.storage import StorageBackend, build_storage

BRAIN_EVENTS_COLLECTION = "brain_events"
PROFILE_KEY = "profile/taste_profile.json"
LEXICON_KEY = "lexicon/slang_to_params.json"
EVENTS_JSONL_KEY = "feedback_log/events.jsonl"
TEX_SHEET_KEY = "profile/tex_character_sheet.json"
SAVED_LOOKS_KEY = "luts/saved_looks.json"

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
                tier="pro",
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
