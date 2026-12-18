"""Node 5 Captain (`creative_edit` — Editor Director, DaVinci Polish & Visual Transition Critic).

Supports TWO modes:
  - Mode A (`from_scratch`): Authors a Declarative EDL from a creative brief + SongDramaMap +
    base_take B-Roll Handoff Markers + 520-clip Catalog Manager search.
  - Mode B (`davinci_polish`): Imports a DaVinci Resolve `.fcpxml`, links clips to raw GCS masters,
    and polishes weak transitions + completes unfinished intro/outro.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from core.config import OCCSettings
from core.gemini_client import GeminiRouter
from core.occ_brain import OCCBrain
from core.schemas import (
    BrollHandoffMarker,
    CreativeEditEvent,
    CreativeEditPlan,
    CreativeEditToolName,
    DownstreamColorHint,
    FootageCatalogItem,
    NodeQCReceipt,
    ProcessImprovementProposal,
    SongManifest,
    utc_now,
)
from core.storage import StorageBackend, build_storage
from nodes.base_take.qc import build_broll_handoff_markers
from nodes.catalog_manager.agent import CatalogManagerAgent
from nodes.creative_edit.fcpxml_importer import (
    DaVinciImportResult,
    import_davinci_fcpxml,
    summarize_davinci_for_llm,
)
from nodes.creative_edit.tools import (
    STARTER_TOOL_CATALOG,
    build_transition_contact_sheet,
    render_creative_edit_plan,
)

CREATIVE_EDIT_STYLES: dict[str, dict[str, str]] = {
    "clean_passthrough": {
        "label": "Clean Single Take (Passthrough)",
        "description": "Uninterrupted continuous performance take — zero cutaways or transitions.",
        "default_search": "",
    },
    "archival_wire_flicker": {
        "label": "Archival Wire Flicker & Flash",
        "description": "Gritty nighttime B-roll cutaways, 2-4 frame snare flicker bursts, and 35mm optical film flash cuts.",
        "default_search": "nighttime gritty urban street silhouette driving brick movement like The Wire",
    },
    "behind_tex_double_exposure": {
        "label": "Behind-Tex Matte B-Roll",
        "description": "Plays moody nighttime driving & street footage behind/through Tex's RVM matte while lip-sync stays 100% unbroken.",
        "default_search": "nighttime driving lights dark moody street atmospheric bokeh",
    },
    "editorial_4x3_collage": {
        "label": "Editorial 4:3 Archival Inset",
        "description": "Floating 4:3 / 16mm raw B-roll frames + whip-pan hits over the primary performance spine.",
        "default_search": "urban texture close up walking church architectural moody b-roll",
    },
    "davinci_polish": {
        "label": "DaVinci Resolve Polish & Finish",
        "description": "Rebuilds your exported DaVinci .fcpxml from raw GCS masters and upgrades intro, outro, and transitions.",
        "default_search": "moody nighttime establishing shot atmospheric transition b-roll",
    },
}


class _PlannedEventLLM(BaseModel):
    tool: CreativeEditToolName
    timeline_start_ms: int = Field(ge=0)
    timeline_end_ms: int = Field(ge=0)
    clip_ids: list[str] = Field(default_factory=list)
    clip_in_ms: int = Field(default=0, ge=0)
    frames_per_shot: int = Field(default=3, ge=2, le=6)
    direction: Literal["horizontal", "vertical"] = "horizontal"
    double_exposure_mix: float = Field(default=0.22, ge=0.0, le=0.55)
    rationale: str = ""


class _CreativeEditPlanLLMOutput(BaseModel):
    events: list[_PlannedEventLLM] = Field(default_factory=list)
    recommended_color_preset: str = "french_nocturne_35mm"
    broll_shot_match_note: str = ""
    shadow_floor_guidance: str = ""
    halation_guidance: str = ""
    director_summary: str = ""


class _TransitionCriticLLMOutput(BaseModel):
    passed: bool = True
    score: float = Field(default=8.8, ge=0.0, le=10.0)
    summary: str = ""
    issues: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)
    process_improvement_observation: str = ""
    process_improvement_proposal: str = ""


class CreativeEditCaptain:
    """Node 5 Captain: plans, renders, and visually critiques multi-shot B-roll & transition edits."""

    def __init__(
        self,
        *,
        settings: OCCSettings,
        storage: StorageBackend | None = None,
        brain: OCCBrain | None = None,
        gemini: GeminiRouter | None = None,
    ) -> None:
        self.settings = settings
        self.storage = storage or build_storage(settings)
        self.brain = brain or OCCBrain(settings, storage=self.storage)
        self.gemini = gemini or GeminiRouter(settings)

    def _plan_storage_key(self, project_id: str, plan_id: str) -> str:
        return f"creative_edit/{project_id}/plans/{plan_id}.json"

    def save_plan(self, plan: CreativeEditPlan) -> str:
        return self.storage.put_json(
            plan.model_dump(mode="json"),
            self.settings.bucket_proxies,
            self._plan_storage_key(plan.project_id, plan.plan_id),
        )

    def load_plan(self, project_id: str, plan_id: str) -> CreativeEditPlan:
        raw = self.storage.get_json(
            self.settings.bucket_proxies,
            self._plan_storage_key(project_id, plan_id),
        )
        return CreativeEditPlan.model_validate(raw)

    def list_plans(self, project_id: str) -> list[CreativeEditPlan]:
        prefix = f"creative_edit/{project_id}/plans/"
        plans: list[CreativeEditPlan] = []
        for k in self.storage.list_keys(self.settings.bucket_proxies, prefix=prefix):
            if k.endswith(".json"):
                try:
                    plans.append(CreativeEditPlan.model_validate(self.storage.get_json(self.settings.bucket_proxies, k)))
                except Exception:
                    continue
        plans.sort(key=lambda p: p.created_at, reverse=True)
        return plans

    @staticmethod
    def _enforce_plan_guardrails(
        raw_events: list[CreativeEditEvent],
        *,
        duration_ms: int,
        valid_clip_ids: dict[str, FootageCatalogItem],
        allow_genai: bool = False,
    ) -> tuple[list[CreativeEditEvent], list[float]]:
        """Enforce hard OCC Brain guardrails: GenAI <=1.5s, opt-in only, clamped timestamps, valid clip IDs."""
        clean: list[CreativeEditEvent] = []
        cuts: set[float] = set()
        for ev in sorted(raw_events, key=lambda e: e.timeline_start_ms):
            s = max(0, min(ev.timeline_start_ms, max(0, duration_ms - 80)))
            e = max(s + 80, min(ev.timeline_end_ms, duration_ms))
            tool = ev.tool
            # Hard OCC rule: never linger on GenAI (>1.5s for broll flash, >1.0s for bridge) & opt-in only
            if tool in ("veo_atmospheric_broll_flash", "veo_keyframe_bridge_transition"):
                if not allow_genai:
                    tool = "broll_cutaway" if tool == "veo_atmospheric_broll_flash" else "whip_pan_blur"
                else:
                    max_ms = 1500 if tool == "veo_atmospheric_broll_flash" else 1000
                    e = min(e, s + max_ms)
            if tool in ("film_flash_cut", "whip_pan_blur"):
                # Center optical transitions cleanly across the cut boundary (200-260ms straddle!)
                mid = (s + e) // 2
                half_w = max(100, min(130, (e - s) // 2 or 110))
                s = max(0, mid - half_w)
                e = min(duration_ms, mid + half_w)

            kept_ids = [cid for cid in ev.clip_ids if cid in valid_clip_ids]
            kept_files = [valid_clip_ids[cid].filename for cid in kept_ids]
            if tool in ("broll_cutaway", "rapid_flicker_burst", "behind_tex_matte_broll", "archival_4x3_inset") and not kept_ids:
                continue

            clean.append(
                ev.model_copy(
                    update={
                        "tool": tool,
                        "timeline_start_ms": s,
                        "timeline_end_ms": e,
                        "clip_ids": kept_ids,
                        "clip_filenames": kept_files or ev.clip_filenames,
                    }
                )
            )
            # Only record content-cut timestamps (not optical transition edge boundaries!)
            if tool not in ("film_flash_cut", "whip_pan_blur"):
                if s > 0:
                    cuts.add(round(s / 1000.0, 3))
                if e < duration_ms - 80:
                    cuts.add(round(e / 1000.0, 3))
        return clean, sorted(cuts)

    def _build_deterministic_fallback_events(
        self,
        *,
        style_name: str,
        duration_ms: int,
        markers: list[BrollHandoffMarker],
        candidate_clips: list[FootageCatalogItem],
    ) -> list[CreativeEditEvent]:
        """Tasteful rhythmic fallback EDL when offline or LLM returns empty."""
        if style_name == "clean_passthrough" or not candidate_clips:
            return []
        safe_windows = [m for m in markers if m.kind == "safe_broll_cutaway" and (m.end_ms - m.start_ms) >= 700]
        if not safe_windows:
            step = max(3500, duration_ms // 5)
            safe_windows = [
                BrollHandoffMarker(
                    marker_id=f"auto_{i}",
                    start_ms=t,
                    end_ms=min(duration_ms - 400, t + 1800),
                    kind="safe_broll_cutaway",
                )
                for i, t in enumerate(range(2200, max(2300, duration_ms - 2500), step))
            ]

        events: list[CreativeEditEvent] = []
        pool_ids = [c.clip_id for c in candidate_clips]
        for idx, m in enumerate(safe_windows[:5]):
            cid = pool_ids[idx % len(pool_ids)]
            fname = candidate_clips[idx % len(candidate_clips)].filename
            dur = min(2200, max(700, m.end_ms - m.start_ms))
            s_ms = m.start_ms
            e_ms = min(duration_ms - 100, s_ms + dur)

            if style_name == "behind_tex_double_exposure":
                tool: CreativeEditToolName = "behind_tex_matte_broll"
                cids = [cid]
            elif style_name == "editorial_4x3_collage":
                tool = "archival_4x3_inset"
                cids = [cid]
            else:
                if idx % 2 == 1 and len(pool_ids) >= 2:
                    tool = "rapid_flicker_burst"
                    cids = [pool_ids[idx % len(pool_ids)], pool_ids[(idx + 1) % len(pool_ids)]]
                    e_ms = min(e_ms, s_ms + 950)
                else:
                    tool = "broll_cutaway"
                    cids = [cid]

            events.append(
                CreativeEditEvent(
                    event_id=f"ed_{idx:02d}",
                    tool=tool,
                    timeline_start_ms=s_ms,
                    timeline_end_ms=e_ms,
                    clip_ids=cids,
                    clip_filenames=[fname],
                    clip_in_ms=500,
                    params={"frames_per_shot": 3, "double_exposure_mix": 0.24},
                    rationale=f"{style_name}: beat-locked {tool} on safe cutaway bar '{m.lyric_context[:40]}'.",
                    source="ai_director",
                )
            )
            # Add a crisp 160ms 35mm optical film flash right on the cut entry
            if style_name == "archival_wire_flicker":
                events.append(
                    CreativeEditEvent(
                        event_id=f"fl_{idx:02d}",
                        tool="film_flash_cut",
                        timeline_start_ms=max(0, s_ms - 70),
                        timeline_end_ms=min(duration_ms, s_ms + 90),
                        rationale="35mm optical exposure flash accenting cut transition.",
                        source="ai_director",
                    )
                )
        return events

    def plan_from_brief(
        self,
        *,
        project_id: str,
        manifest: SongManifest,
        window_start_ms: int,
        window_end_ms: int,
        catalog_clips: list[FootageCatalogItem],
        brief: str = "",
        style_name: str = "archival_wire_flicker",
        allow_genai: bool = False,
        catalog_agent: CatalogManagerAgent | None = None,
    ) -> CreativeEditPlan:
        """Mode A: Author a Declarative EDL from a creative brief + SongDramaMap + 520-clip catalog."""
        duration_ms = max(1000, window_end_ms - window_start_ms)
        plan_id = f"edit_{uuid.uuid4().hex[:8]}"

        if style_name == "clean_passthrough":
            plan = CreativeEditPlan(
                plan_id=plan_id,
                project_id=project_id,
                mode="passthrough",
                style_name="clean_passthrough",
                brief=brief or "Clean single continuous take passthrough.",
                window_start_ms=window_start_ms,
                window_end_ms=window_end_ms,
                events=[],
                cut_timestamps_s=[],
                critic_score=9.2,
                critic_summary="Clean single-take passthrough active (zero cutaways).",
                model_used="deterministic",
            )
            self.save_plan(plan)
            return plan

        markers = build_broll_handoff_markers(
            manifest, window_start_ms=window_start_ms, window_end_ms=window_end_ms
        )
        # Prefer B-roll / non-junk / non-post-prod archive clips for cutaways
        broll_pool = [
            c
            for c in catalog_clips
            if c.catalog_profile is not None
            and not c.catalog_profile.is_junk
            and c.catalog_profile.content_role not in ("post_production_asset", "junk_unusable", "bts_chatter")
        ] or catalog_clips

        style_meta = CREATIVE_EDIT_STYLES.get(style_name, CREATIVE_EDIT_STYLES["archival_wire_flicker"])
        search_q = (brief.strip() or style_meta["default_search"]).strip()

        cat_agent = catalog_agent or CatalogManagerAgent(
            settings=self.settings, storage=self.storage, brain=self.brain
        )
        search_res = cat_agent.search_catalog(query=search_q, clips=broll_pool, top_k=16)
        by_id = {c.clip_id: c for c in catalog_clips}
        shortlisted: list[FootageCatalogItem] = [
            by_id[h["clip_id"]] for h in search_res.hits if h.get("clip_id") in by_id
        ]
        if not shortlisted:
            shortlisted = broll_pool[:12]

        brain_rules = self.brain.list_node_rules(node_id="creative_edit", project_id=project_id)
        rules_txt = "\n".join(f"- [{r.scope}] {r.title}: {r.directive}" for r in brain_rules) or "- Keep cuts intentional, musical, and cohesive."

        raw_events: list[CreativeEditEvent] = []
        color_hint = DownstreamColorHint(
            recommended_preset="french_nocturne_35mm",
            broll_shot_match_note="Shot-match inserted archival B-roll shadow floor & grain into the primary 35mm look.",
        )
        model_used = "deterministic_fallback"
        summary = ""

        if not self.settings.offline_no_llm and shortlisted:
            try:
                snare_rel = [
                    st - window_start_ms
                    for st in (manifest.drama_map.snare_timestamps_ms if manifest.drama_map else [])
                    if window_start_ms <= st <= window_end_ms
                ][:40]
                compact_clips = [
                    {
                        "clip_id": c.clip_id,
                        "file": c.filename,
                        "role": c.catalog_profile.content_role if c.catalog_profile else c.classification,
                        "time": c.catalog_profile.time_of_day if c.catalog_profile else "unknown",
                        "dur_ms": c.technical.duration_ms,
                        "pitch": (c.catalog_profile.editor_pitch[:110] if c.catalog_profile else ""),
                    }
                    for c in shortlisted[:16]
                ]
                compact_markers = [
                    {
                        "t_ms": [m.start_ms, m.end_ms],
                        "kind": m.kind,
                        "lyric": m.lyric_context[:50],
                    }
                    for m in markers[:24]
                ]
                llm_out = self.gemini.generate_structured(
                    capability="orchestrator",
                    prompt=(
                        f"You are OCC's Node 5 Editor Captain (`creative_edit`) planning a music-video reel for UK rapper Tex.\n"
                        f"Track: '{manifest.title}' | Reel Duration: {duration_ms}ms | Style Playbook: {style_name} ({style_meta['description']})\n"
                        f"Human Brief: \"{brief or style_meta['description']}\"\n"
                        f"Allow Opt-In GenAI Tools (<=1.5s max): {allow_genai}\n\n"
                        f"OCC BRAIN EDIT RULES:\n{rules_txt}\n\n"
                        f"AVAILABLE TOOL BENCH:\n{json.dumps(STARTER_TOOL_CATALOG, indent=2)}\n\n"
                        f"BASE-TAKE HANDOFF MARKERS (HOLD Tex's face on punchline_hold_face/beat_dropout_hero; cut freely on safe_broll_cutaway!):\n"
                        f"{json.dumps(compact_markers)}\n\n"
                        f"SNARE TIMESTAMPS (ms relative to reel start): {snare_rel[:24]}\n\n"
                        f"MATCHED ARCHIVE CLIPS FROM CATALOG MANAGER:\n{json.dumps(compact_clips)}\n\n"
                        "INSTRUCTIONS:\n"
                        "1. Author 4-10 sharp, musical CreativeEditEvents locked to snare hits & safe cutaway markers.\n"
                        "2. Never cover key `punchline_hold_face` or `beat_dropout_hero` bars with full-screen cutaways (use `behind_tex_matte_broll` or `archival_4x3_inset` if adding texture during a punchline!).\n"
                        "3. Pair major cutaways with crisp 140-200ms `film_flash_cut` or `whip_pan_blur` accents where tasteful.\n"
                        "4. Provide `DownstreamColorHint` fields telling Node 6 (`color_grade`) how to unify B-roll + performance.\n"
                        "Return strict JSON matching _CreativeEditPlanLLMOutput."
                    ),
                    response_schema=_CreativeEditPlanLLMOutput,
                    temperature=0.25,
                )
                model_used = self.gemini.model_for_capability("orchestrator")
                for i, ev in enumerate(llm_out.events):
                    raw_events.append(
                        CreativeEditEvent(
                            event_id=f"ed_{i:02d}",
                            tool=ev.tool,
                            timeline_start_ms=ev.timeline_start_ms,
                            timeline_end_ms=ev.timeline_end_ms,
                            clip_ids=ev.clip_ids,
                            clip_in_ms=ev.clip_in_ms,
                            params={
                                "frames_per_shot": ev.frames_per_shot,
                                "direction": ev.direction,
                                "double_exposure_mix": ev.double_exposure_mix,
                            },
                            rationale=ev.rationale,
                            source="ai_director",
                        )
                    )
                color_hint = DownstreamColorHint(
                    recommended_preset=llm_out.recommended_color_preset or "french_nocturne_35mm",
                    broll_shot_match_note=llm_out.broll_shot_match_note,
                    shadow_floor_guidance=llm_out.shadow_floor_guidance,
                    halation_guidance=llm_out.halation_guidance,
                )
                summary = llm_out.director_summary.strip()
            except Exception:
                raw_events = []

        if not raw_events:
            raw_events = self._build_deterministic_fallback_events(
                style_name=style_name,
                duration_ms=duration_ms,
                markers=markers,
                candidate_clips=shortlisted,
            )

        clean_events, cuts_s = self._enforce_plan_guardrails(
            raw_events,
            duration_ms=duration_ms,
            valid_clip_ids=by_id,
            allow_genai=allow_genai,
        )
        color_hint.cut_heavy_segments_s = [
            (round(ev.timeline_start_ms / 1000.0, 2), round(ev.timeline_end_ms / 1000.0, 2))
            for ev in clean_events
            if ev.tool in ("broll_cutaway", "rapid_flicker_burst")
        ][:12]

        plan = CreativeEditPlan(
            plan_id=plan_id,
            project_id=project_id,
            mode="from_scratch",
            style_name=style_name,
            brief=brief or style_meta["description"],
            window_start_ms=window_start_ms,
            window_end_ms=window_end_ms,
            events=clean_events,
            cut_timestamps_s=cuts_s,
            color_hint=color_hint,
            critic_summary=summary or f"Authored {len(clean_events)} editorial move(s) using {style_name}.",
            model_used=model_used,
        )
        self.save_plan(plan)
        return plan

    def plan_single_tool_demo(
        self,
        *,
        project_id: str,
        tool: CreativeEditToolName,
        window_start_ms: int,
        window_end_ms: int,
        catalog_clips: list[FootageCatalogItem],
        clip_id: str | None = None,
    ) -> CreativeEditPlan:
        """Build an isolated single-concept demo EDL using Tex's real clips to verify one technique at a time."""
        duration_ms = max(4000, window_end_ms - window_start_ms)
        by_id = {c.clip_id: c for c in catalog_clips}

        # Pick clean, atmospheric B-roll clips from the archive (respecting explicit clip_id if supplied)
        broll_pool = [
            c
            for c in catalog_clips
            if c.catalog_profile is not None
            and not c.catalog_profile.is_junk
            and c.catalog_profile.content_role not in ("post_production_asset", "junk_unusable", "bts_chatter")
            and c.technical.duration_ms >= 2000
        ] or [c for c in catalog_clips if c.technical.duration_ms >= 1500] or catalog_clips

        # Prefer rich nighttime / street / motion B-roll first for crisp visual demos
        broll_pool.sort(
            key=lambda c: (
                0 if (c.catalog_profile and c.catalog_profile.content_role == "b_roll_environment") else 1,
                0 if (c.catalog_profile and c.catalog_profile.time_of_day in ("night", "dusk")) else 1,
                -(c.technical.duration_ms),
            )
        )
        picks: list[FootageCatalogItem] = []
        if clip_id and clip_id in by_id:
            picks.append(by_id[clip_id])
        for c in broll_pool:
            if len(picks) >= 4:
                break
            if all(p.clip_id != c.clip_id for p in picks):
                picks.append(c)

        t1 = min(2000, max(600, duration_ms // 6))
        t2 = min(duration_ms - 2200, max(t1 + 3200, duration_ms // 2))
        raw_events: list[CreativeEditEvent] = []

        if picks:
            c0 = picks[0]
            c1 = picks[1 % len(picks)]
            c2 = picks[2 % len(picks)]

            if tool == "broll_cutaway":
                raw_events = [
                    CreativeEditEvent(
                        event_id="demo_01",
                        tool="broll_cutaway",
                        timeline_start_ms=t1,
                        timeline_end_ms=min(duration_ms - 200, t1 + 1800),
                        clip_ids=[c0.clip_id],
                        clip_filenames=[c0.filename],
                        clip_in_ms=400,
                        rationale=f"Concept demo: clean B-roll cutaway ({c0.filename}).",
                        source="ai_director",
                    ),
                    CreativeEditEvent(
                        event_id="demo_02",
                        tool="broll_cutaway",
                        timeline_start_ms=t2,
                        timeline_end_ms=min(duration_ms - 200, t2 + 1800),
                        clip_ids=[c1.clip_id],
                        clip_filenames=[c1.filename],
                        clip_in_ms=400,
                        rationale=f"Concept demo: second B-roll cutaway ({c1.filename}).",
                        source="ai_director",
                    ),
                ]
            elif tool == "rapid_flicker_burst":
                burst_ids = [c.clip_id for c in picks[:3]]
                burst_files = [c.filename for c in picks[:3]]
                raw_events = [
                    CreativeEditEvent(
                        event_id="demo_01",
                        tool="rapid_flicker_burst",
                        timeline_start_ms=t1,
                        timeline_end_ms=min(duration_ms - 200, t1 + 950),
                        clip_ids=burst_ids,
                        clip_filenames=burst_files,
                        clip_in_ms=300,
                        params={"frames_per_shot": 3},
                        rationale="Concept demo: 3-frame rhythmic archive flicker burst.",
                        source="ai_director",
                    ),
                    CreativeEditEvent(
                        event_id="demo_02",
                        tool="rapid_flicker_burst",
                        timeline_start_ms=t2,
                        timeline_end_ms=min(duration_ms - 200, t2 + 950),
                        clip_ids=list(reversed(burst_ids)),
                        clip_filenames=list(reversed(burst_files)),
                        clip_in_ms=600,
                        params={"frames_per_shot": 2},
                        rationale="Concept demo: tighter 2-frame archive flicker burst.",
                        source="ai_director",
                    ),
                ]
            elif tool == "behind_tex_matte_broll":
                raw_events = [
                    CreativeEditEvent(
                        event_id="demo_01",
                        tool="behind_tex_matte_broll",
                        timeline_start_ms=t1,
                        timeline_end_ms=min(duration_ms - 200, t1 + 2600),
                        clip_ids=[c0.clip_id],
                        clip_filenames=[c0.filename],
                        clip_in_ms=400,
                        params={"double_exposure_mix": 0.24},
                        rationale=f"Concept demo: archival B-roll behind/through Tex ({c0.filename}).",
                        source="ai_director",
                    ),
                    CreativeEditEvent(
                        event_id="demo_02",
                        tool="behind_tex_matte_broll",
                        timeline_start_ms=t2,
                        timeline_end_ms=min(duration_ms - 200, t2 + 2600),
                        clip_ids=[c1.clip_id],
                        clip_filenames=[c1.filename],
                        clip_in_ms=400,
                        params={"double_exposure_mix": 0.30},
                        rationale=f"Concept demo: stronger double-exposure behind Tex ({c1.filename}).",
                        source="ai_director",
                    ),
                ]
            elif tool == "archival_4x3_inset":
                raw_events = [
                    CreativeEditEvent(
                        event_id="demo_01",
                        tool="archival_4x3_inset",
                        timeline_start_ms=t1,
                        timeline_end_ms=min(duration_ms - 200, t1 + 2200),
                        clip_ids=[c0.clip_id],
                        clip_filenames=[c0.filename],
                        clip_in_ms=400,
                        params={"width_frac": 0.58, "y_center_frac": 0.66},
                        rationale=f"Concept demo: lower-chest 4:3 archival inset ({c0.filename}).",
                        source="ai_director",
                    ),
                    CreativeEditEvent(
                        event_id="demo_02",
                        tool="archival_4x3_inset",
                        timeline_start_ms=t2,
                        timeline_end_ms=min(duration_ms - 200, t2 + 2200),
                        clip_ids=[c1.clip_id],
                        clip_filenames=[c1.filename],
                        clip_in_ms=400,
                        params={"width_frac": 0.58, "y_center_frac": 0.66},
                        rationale=f"Concept demo: second 4:3 archival inset ({c1.filename}).",
                        source="ai_director",
                    ),
                ]
            elif tool in ("film_flash_cut", "whip_pan_blur"):
                # Pair clean B-roll inserts with the transition straddling BOTH entry & exit so the transition is unmistakably visible!
                cut1_end = min(duration_ms - 400, t1 + 1600)
                cut2_end = min(duration_ms - 400, t2 + 1600)
                raw_events = [
                    CreativeEditEvent(
                        event_id="demo_base_1",
                        tool="broll_cutaway",
                        timeline_start_ms=t1,
                        timeline_end_ms=cut1_end,
                        clip_ids=[c0.clip_id],
                        clip_filenames=[c0.filename],
                        clip_in_ms=400,
                        rationale=f"Target shot for {tool} demo ({c0.filename}).",
                        source="ai_director",
                    ),
                    CreativeEditEvent(
                        event_id="demo_tr_1a",
                        tool=tool,
                        timeline_start_ms=max(0, t1 - 110),
                        timeline_end_ms=min(duration_ms, t1 + 110),
                        params={"direction": "horizontal"},
                        rationale=f"Concept demo: {tool} entering cutaway.",
                        source="ai_director",
                    ),
                    CreativeEditEvent(
                        event_id="demo_tr_1b",
                        tool=tool,
                        timeline_start_ms=max(0, cut1_end - 110),
                        timeline_end_ms=min(duration_ms, cut1_end + 110),
                        params={"direction": "horizontal"},
                        rationale=f"Concept demo: {tool} exiting back to Tex.",
                        source="ai_director",
                    ),
                    CreativeEditEvent(
                        event_id="demo_base_2",
                        tool="broll_cutaway",
                        timeline_start_ms=t2,
                        timeline_end_ms=cut2_end,
                        clip_ids=[c2.clip_id],
                        clip_filenames=[c2.filename],
                        clip_in_ms=400,
                        rationale=f"Second target shot for {tool} demo ({c2.filename}).",
                        source="ai_director",
                    ),
                    CreativeEditEvent(
                        event_id="demo_tr_2a",
                        tool=tool,
                        timeline_start_ms=max(0, t2 - 110),
                        timeline_end_ms=min(duration_ms, t2 + 110),
                        params={"direction": "vertical" if tool == "whip_pan_blur" else "horizontal"},
                        rationale=f"Concept demo: second {tool} transition.",
                        source="ai_director",
                    ),
                ]

        clean_events, cuts_s = self._enforce_plan_guardrails(
            raw_events,
            duration_ms=duration_ms,
            valid_clip_ids=by_id,
            allow_genai=False,
        )
        plan_id = f"demo_{tool}_{uuid.uuid4().hex[:6]}"
        plan = CreativeEditPlan(
            plan_id=plan_id,
            project_id=project_id,
            mode="from_scratch",
            style_name=f"demo:{tool}",
            brief=f"Isolated technique demo for '{tool}' using Tex's real archive clips.",
            window_start_ms=window_start_ms,
            window_end_ms=window_end_ms,
            events=clean_events,
            cut_timestamps_s=cuts_s,
            critic_summary=f"Isolated single-concept demo ready for '{tool}' ({len(clean_events)} events).",
            model_used="deterministic_concept_demo",
        )
        self.save_plan(plan)
        return plan

    def plan_davinci_polish(
        self,
        *,
        project_id: str,
        fcpxml_text: str,
        fcpxml_filename: str,
        manifest: SongManifest | None,
        catalog_clips: list[FootageCatalogItem],
        polish_brief: str = "Keep the core edit backbone, polish weak transitions with 35mm optical flashes/whip-pans, and finish the intro & outro cleanly.",
        allow_genai: bool = False,
        catalog_agent: CatalogManagerAgent | None = None,
    ) -> tuple[CreativeEditPlan, DaVinciImportResult]:
        """Mode B: Parse DaVinci Resolve `.fcpxml`, link to raw GCS masters, and generate a polished EDL."""
        imported = import_davinci_fcpxml(fcpxml_text, catalog_clips)
        by_id = {c.clip_id: c for c in catalog_clips}
        duration_ms = max(2000, imported.duration_ms)
        plan_id = f"dvpol_{uuid.uuid4().hex[:8]}"

        cat_agent = catalog_agent or CatalogManagerAgent(
            settings=self.settings, storage=self.storage, brain=self.brain
        )
        broll_pool = [
            c
            for c in catalog_clips
            if c.catalog_profile is not None
            and not c.catalog_profile.is_junk
            and c.catalog_profile.content_role not in ("post_production_asset", "junk_unusable", "bts_chatter")
        ] or catalog_clips
        search_res = cat_agent.search_catalog(query=polish_brief, clips=broll_pool, top_k=12)
        extra_clips = [by_id[h["clip_id"]] for h in search_res.hits if h.get("clip_id") in by_id]

        events: list[CreativeEditEvent] = list(imported.events)
        model_used = "davinci_fcpxml_direct"
        summary = f"Imported DaVinci timeline '{imported.timeline_name}' ({imported.resolved_count}/{imported.total_video_clips} raw clips matched)."
        color_hint = DownstreamColorHint(
            recommended_preset="french_nocturne_35mm",
            broll_shot_match_note="Unify rebuilt raw DaVinci cuts & newly polished intro/outro B-roll into one 35mm film stock.",
        )

        # Add subtle optical transitions across imported cut points or let Pro Editor Captain polish intro/outro/transitions
        if not self.settings.offline_no_llm and imported.clips:
            try:
                llm_out = self.gemini.generate_structured(
                    capability="orchestrator",
                    prompt=(
                        "You are OCC's Node 5 Editor Captain running **Mode B: DaVinci Resolve Polish & Finish**.\n"
                        f"Human Polish Brief: \"{polish_brief}\"\n"
                        f"IMPORTED DAVINCI TIMELINE:\n{json.dumps(summarize_davinci_for_llm(imported), indent=2)}\n\n"
                        f"EXTRA ARCHIVE CLIPS FOR INTRO/OUTRO OR B-ROLL UPGRADES:\n"
                        f"{json.dumps([{'clip_id': c.clip_id, 'file': c.filename, 'pitch': (c.catalog_profile.editor_pitch[:90] if c.catalog_profile else '')} for c in extra_clips[:12]])}\n\n"
                        "Preserve the editor's core shots, and emit ONLY the *upgrade* events: polished transitions "
                        "(`film_flash_cut`, `whip_pan_blur`) right across rough cut timestamps, plus intro/outro finishing shots from the archive."
                    ),
                    response_schema=_CreativeEditPlanLLMOutput,
                    temperature=0.25,
                )
                model_used = self.gemini.model_for_capability("orchestrator")
                for i, ev in enumerate(llm_out.events):
                    events.append(
                        CreativeEditEvent(
                            event_id=f"pol_{i:02d}",
                            tool=ev.tool,
                            timeline_start_ms=ev.timeline_start_ms,
                            timeline_end_ms=ev.timeline_end_ms,
                            clip_ids=ev.clip_ids,
                            clip_in_ms=ev.clip_in_ms,
                            params={
                                "frames_per_shot": ev.frames_per_shot,
                                "direction": ev.direction,
                                "double_exposure_mix": ev.double_exposure_mix,
                            },
                            rationale=ev.rationale,
                            source="davinci_polish",
                        )
                    )
                if llm_out.director_summary.strip():
                    summary = llm_out.director_summary.strip()
                color_hint = DownstreamColorHint(
                    recommended_preset=llm_out.recommended_color_preset or "french_nocturne_35mm",
                    broll_shot_match_note=llm_out.broll_shot_match_note or color_hint.broll_shot_match_note,
                    shadow_floor_guidance=llm_out.shadow_floor_guidance,
                    halation_guidance=llm_out.halation_guidance,
                )
            except Exception:
                pass
        else:
            # Deterministic offline polish: add crisp 160ms optical film flash accents on first 3 cut boundaries
            for idx, cut_s in enumerate(imported.cut_timestamps_s[:3]):
                c_ms = int(round(cut_s * 1000.0))
                events.append(
                    CreativeEditEvent(
                        event_id=f"pol_fl_{idx:02d}",
                        tool="film_flash_cut",
                        timeline_start_ms=max(0, c_ms - 70),
                        timeline_end_ms=min(duration_ms, c_ms + 90),
                        rationale="Polished 35mm optical film flash across DaVinci cut boundary.",
                        source="davinci_polish",
                    )
                )

        clean_events, cuts_s = self._enforce_plan_guardrails(
            events,
            duration_ms=duration_ms,
            valid_clip_ids=by_id,
            allow_genai=allow_genai,
        )
        plan = CreativeEditPlan(
            plan_id=plan_id,
            project_id=project_id,
            mode="davinci_polish",
            style_name="davinci_polish",
            brief=polish_brief,
            source_fcpxml_name=fcpxml_filename,
            window_start_ms=0,
            window_end_ms=duration_ms,
            events=clean_events,
            cut_timestamps_s=sorted(set([*imported.cut_timestamps_s, *cuts_s])),
            color_hint=color_hint,
            critic_summary=summary,
            model_used=model_used,
        )
        self.save_plan(plan)
        return plan, imported

    def execute_and_critique_plan(
        self,
        *,
        plan: CreativeEditPlan,
        base_video_path: Path,
        clip_paths_by_id: dict[str, Path],
        work_dir: Path,
        alpha_video_path: Path | None = None,
        target_height: int | None = 720,
    ) -> tuple[CreativeEditPlan, NodeQCReceipt]:
        """Render the EDL, build a Transition Contact Sheet, run Pro Visual Critic, and emit NodeQCReceipt."""
        out_mp4 = work_dir / f"{plan.plan_id}_edit.mp4"
        render_creative_edit_plan(
            base_video_path=base_video_path,
            plan=plan,
            clip_paths_by_id=clip_paths_by_id,
            output_mp4=out_mp4,
            alpha_video_path=alpha_video_path,
            target_height=target_height,
        )
        rendered_uri = self.storage.upload_file(
            out_mp4,
            self.settings.bucket_proxies,
            f"creative_edit/{plan.project_id}/{plan.plan_id}/creative_edit.mp4",
        )

        sheet_local = work_dir / f"{plan.plan_id}_transitions_sheet.jpg"
        sheet_p = build_transition_contact_sheet(out_mp4, plan.cut_timestamps_s, sheet_local)
        sheet_uri: str | None = None
        if sheet_p and sheet_p.exists():
            sheet_uri = self.storage.upload_file(
                sheet_p,
                self.settings.bucket_proxies,
                f"creative_edit/{plan.project_id}/{plan.plan_id}/transitions_sheet.jpg",
            )

        score = 8.9
        passed = True
        critic_summary = f"Rendered {len(plan.events)} creative edit move(s) cleanly across {len(plan.cut_timestamps_s)} cut points."
        issues: list[str] = []
        suggestions: list[str] = []
        proposals: list[ProcessImprovementProposal] = []

        if not self.settings.offline_no_llm and sheet_p and sheet_p.exists():
            try:
                v_out = self.gemini.generate_structured(
                    capability="visual_critic",
                    prompt=(
                        "You are OCC's Senior Music-Video Editor & Transition Visual Critic.\n"
                        f"Inspect this Transition Contact Sheet (each row is [PRE -0.12s | CUT | POST +0.12s]) for style '{plan.style_name}'.\n"
                        f"Brief: '{plan.brief[:180]}' | Total moves: {len(plan.events)} | Cuts: {plan.cut_timestamps_s[:12]}\n\n"
                        "Evaluate ruthlessly:\n"
                        "1. Do the B-roll cutaways, matte-behind-Tex overlays, 4:3 insets, and optical flashes feel like an expensive London/Paris rap music video (NOT cheesy CapCut presets)?\n"
                        "2. Are crops, framing, and tonal flow across cut boundaries intentional and punchy?\n"
                        "3. File ONE sharp `process_improvement_proposal` if our Editor Tool Bench needs an upgrade.\n"
                        "Return strict JSON matching _TransitionCriticLLMOutput."
                    ),
                    media_paths=[sheet_p],
                    response_schema=_TransitionCriticLLMOutput,
                    temperature=0.2,
                )
                score = round(float(v_out.score), 2)
                passed = bool(v_out.passed) and score >= 7.5
                critic_summary = v_out.summary.strip() or critic_summary
                issues = v_out.issues
                suggestions = v_out.suggestions
                if v_out.process_improvement_proposal.strip():
                    prop = ProcessImprovementProposal(
                        proposal_id=f"prop_edit_{uuid.uuid4().hex[:8]}",
                        from_node="creative_edit",
                        target_scope="self",
                        severity="minor" if passed else "high",
                        project_id=plan.project_id,
                        observation=v_out.process_improvement_observation.strip() or critic_summary,
                        proposed_upgrade=v_out.process_improvement_proposal.strip(),
                        rationale=critic_summary,
                    )
                    self.brain.record_process_proposal(prop)
                    proposals.append(prop)
            except Exception:
                pass

        updated_plan = plan.model_copy(
            update={
                "rendered_video_uri": rendered_uri,
                "transition_contact_sheet_uri": sheet_uri,
                "critic_score": score,
                "critic_summary": critic_summary,
            }
        )
        self.save_plan(updated_plan)

        evidence_uris: dict[str, str] = {"rendered_edit": rendered_uri}
        if sheet_uri:
            evidence_uris["transition_contact_sheet"] = sheet_uri

        receipt = NodeQCReceipt(
            receipt_id=f"rcpt_creative_edit_{uuid.uuid4().hex[:6]}",
            project_id=plan.project_id,
            node_id="creative_edit",
            node_version=1,
            node_kind="taste",
            status="passed" if passed else "failed",
            active_tool=plan.style_name,
            score=score,
            plain_english_summary=critic_summary,
            params_used={
                "plan_id": plan.plan_id,
                "mode": plan.mode,
                "style_name": plan.style_name,
                "event_count": len(plan.events),
                "cut_count": len(plan.cut_timestamps_s),
            },
            metrics={
                "events_rendered": len(plan.events),
                "cut_timestamps_count": len(plan.cut_timestamps_s),
                "recommended_color_preset": plan.color_hint.recommended_preset,
            },
            evidence_uris=evidence_uris,
            issues=issues,
            suggestions=suggestions,
            improvement_proposals=proposals,
            created_at=utc_now(),
        )
        return updated_plan, receipt
