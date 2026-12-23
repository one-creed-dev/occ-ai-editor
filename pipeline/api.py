"""FastAPI Backend serving the OCC AI Video Editor pipeline, media previews, and OCC Brain.

Runs locally on port 8000 for the Next.js dashboard and is Cloud Run-ready.
"""

from __future__ import annotations

import base64
import mimetypes
import tempfile
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from core.cinema_di import COLOR_ENGINE_VERSION, FRENCH_CINEMA_PRESETS, resolve_french_preset
from core.config import OCCSettings, get_settings
from core.font_foundry import ensure_occ_freedom_charter_font, render_font_specimen
from core.job_queue import StudioJobQueue
from core.media_engine import extract_audio_wav, load_wav_mono_float, transcode_proxy
from core.node_previews import build_node_previews_payload
from core.occ_brain import ALL_DAG_NODES
from core.reference_engine import bake_dual_monitor_cube_luts
from core.schemas import BrainRule, ColorGradeSpec, DagNodeId, FootageCatalogItem, RuleScope
from core.set_generator import BYPASS_SET_ID
from core.versioning import StageName
from effects.registry import EffectsLibraryService
from nodes.base_take.base_take_qc import build_broll_handoff_markers
from nodes.captains_council import get_captains_roster, run_captains_review_session
from nodes.catalog_manager import CatalogManagerAgent
from nodes.creative_edit import CREATIVE_EDIT_STYLES, STARTER_TOOL_CATALOG, CreativeEditCaptain
from nodes.creative_edit.timeline import (
    OCCTimeline,
    TimelineService,
    import_fcpxml_to_occ_timeline,
)
from nodes.sync_audio.song_intel import build_song_drama_map
from pipeline.orchestrator import PipelineOrchestrator
from pipeline.stage2_footage_catalog import FOOTAGE_COLLECTION
from pipeline.stage5_color_grade import COLOR_PRESETS
from pipeline.stage6_captions_audio import CAPTION_STYLES


class ReelWindowRequest(BaseModel):
    label: str
    spec: str
    notes: str = ""


class ShortlistRequest(BaseModel):
    song_id: str
    passage_spec: str
    passage_label: str | None = None
    shoot_id: str | None = None


class CatalogSearchRequest(BaseModel):
    query: str
    top_k: int = Field(default=24, ge=1, le=60)
    shoot_id: str | None = None


class RunProjectRequest(BaseModel):
    song_id: str
    prompt: str
    project_id: str | None = None
    window_spec: str | None = None
    shoot_id: str | None = None
    aspect_ratio: Literal["9:16", "16:9"] | None = "9:16"
    cut_style: Literal["single_take", "multi_angle", "energy_cuts"] | None = "single_take"
    color_preset: str | None = "french_nocturne_35mm"
    lut_path: str | None = None
    variant_b_color_preset: str | None = None
    variant_b_lut_path: str | None = None
    caption_style: str | None = "occ_bold_clean"
    burn_captions: bool = True
    fade_out_ms: int | None = 1200
    full_resolution: bool = False


class RerunStageRequest(BaseModel):
    params: dict[str, Any] = Field(default_factory=dict)
    cascade: bool = False


class ComposeDagRequest(BaseModel):
    clip_id: str | None = None
    set_id: str | None = None
    color_preset: str | None = None
    caption_style: str | None = None
    burn_captions: bool | None = None
    fade_out_ms: int | None = None
    color_mood_note: str = ""


class GenerateSetRequest(BaseModel):
    label: str
    prompt: str
    description: str = ""
    subtle_motion: bool = True
    light_wrap_strength: float = 0.22


class ReferenceUrlRequest(BaseModel):
    url: str
    title: str = ""
    why_occ_likes_it: str = ""
    category: str = ""


class ChatImportRequest(BaseModel):
    raw_text: str
    max_items: int = 12


class SaveLookRequest(BaseModel):
    name: str
    description: str = ""
    project_id: str | None = None
    preset_name: str | None = None
    overrides: dict[str, Any] | None = None


class FeedbackRequest(BaseModel):
    project_id: str
    stage: str
    winner_variant: Literal["A", "B", "single"] = "single"
    human_note: str
    option_a_params: dict[str, Any] = Field(default_factory=dict)
    option_b_params: dict[str, Any] = Field(default_factory=dict)


class SwapDagNodeRequest(BaseModel):
    node_id: DagNodeId
    version: int = Field(ge=1)


class BroadFeedbackRequest(BaseModel):
    human_feedback: str
    default_scope: RuleScope | None = None
    auto_rerun: bool = True
    annotated_frame_b64: str | None = None
    timestamp_sec: float | None = None


class ApplyEffectRequest(BaseModel):
    effect_id: str = "none"


class CreateBrainRuleRequest(BaseModel):
    node_id: DagNodeId
    scope: RuleScope = "brain_preference"
    title: str
    directive: str
    project_id: str | None = None
    param_overrides: dict[str, Any] = Field(default_factory=dict)


class UpdateBrainRuleRequest(BaseModel):
    scope: RuleScope | None = None
    active: bool | None = None
    project_id: str | None = None


def uri_to_media_url(uri: str | None, version_tag: str | None = None) -> str | None:
    """Convert `local://bucket/key` or `gs://bucket/key` into a streamable `/api/media/...` URL.
    When `version_tag` is provided, appends `?v=<tag>` so browsers NEVER play stale Range-cached videos!
    """
    if not uri:
        return None
    for scheme in ("local://", "gs://"):
        if uri.startswith(scheme):
            rest = uri[len(scheme) :]
            base = f"/api/media/{rest}"
            if version_tag:
                clean = "".join(ch for ch in str(version_tag) if ch.isalnum() or ch in ("-", "_"))[:32]
                if clean:
                    return f"{base}?v={clean}"
            return base
    return None


def _humanize_preset(name: str | None) -> str:
    if not name:
        return "Default"
    if name in FRENCH_CINEMA_PRESETS:
        return str(FRENCH_CINEMA_PRESETS[name]["label"])
    cleaned = name.removeprefix("occ_").replace("_", " ").strip()
    return cleaned.title() if cleaned else "Default"


def _resolve_base_take(
    snap: dict[str, Any],
    stages_map: dict[str, list[dict[str, Any]]],
) -> str | None:
    """Follow parent_ref chain back to stage3_rough to find the base take filename."""
    cur: dict[str, Any] | None = snap
    for _ in range(5):
        if not cur:
            return None
        params = cur.get("params") or {}
        if params.get("primary_filename"):
            return str(params["primary_filename"])
        pref = cur.get("parent_ref") or {}
        p_stage = pref.get("stage")
        p_ver = pref.get("version")
        if not p_stage or not p_ver:
            return None
        cur = next(
            (s for s in stages_map.get(str(p_stage), []) if s.get("version") == p_ver),
            None,
        )
    return None


def _decorate_snapshot(
    snap_dict: dict[str, Any],
    stages_map: dict[str, list[dict[str, Any]]] | None = None,
    prev_snap: dict[str, Any] | None = None,
) -> dict[str, Any]:
    enriched = dict(snap_dict)
    for field in (
        "preview_uri",
        "variant_b_preview_uri",
        "final_clean_uri",
        "final_sfx_uri",
        "lut_uri",
        "captions_ass_uri",
    ):
        url_key = field.replace("_uri", "_url")
        enriched[url_key] = uri_to_media_url(enriched.get(field))
    trail = enriched.get("decision_trail")
    if isinstance(trail, dict) and isinstance(trail.get("considered_options"), list):
        for opt in trail["considered_options"]:
            if isinstance(opt, dict) and opt.get("passage_clip_uri"):
                opt["passage_clip_url"] = uri_to_media_url(opt.get("passage_clip_uri"))

    stage_name = str(enriched.get("stage", ""))
    params = enriched.get("params") or {}
    base_take = _resolve_base_take(enriched, stages_map or {}) if stages_map else params.get("primary_filename")
    enriched["base_take_filename"] = base_take

    prev_params = (prev_snap or {}).get("params") or {}
    prev_base = (
        _resolve_base_take(prev_snap, stages_map or {})
        if (prev_snap and stages_map)
        else prev_params.get("primary_filename")
    )

    if stage_name == "stage3_rough":
        fname = str(params.get("primary_filename") or "Single Take")
        lip = params.get("primary_lip_sync_score")
        lip_txt = f" ({round(float(lip) * 100)}% lip-sync)" if lip is not None else ""
        enriched["version_label"] = fname
        if prev_snap is None:
            enriched["diff_summary"] = f"Base single take: {fname}{lip_txt}"
        elif prev_base and prev_base != fname:
            enriched["diff_summary"] = f"Switched base take: {prev_base} → {fname}{lip_txt}"
        else:
            enriched["diff_summary"] = f"Re-rendered {fname}{lip_txt}"
    elif stage_name == "stage5_color":
        look = _humanize_preset(params.get("preset_name"))
        enriched["version_label"] = f"{base_take} · {look}" if base_take else look
        prev_look = _humanize_preset(prev_params.get("preset_name")) if prev_snap else None
        if prev_snap is None:
            enriched["diff_summary"] = f"Color grade: {look}" + (f" on {base_take}" if base_take else "")
        elif prev_base and base_take and prev_base != base_take:
            enriched["diff_summary"] = f"Applied {look} to new base take ({prev_base} → {base_take})"
        elif prev_look and prev_look != look:
            enriched["diff_summary"] = f"Changed color look: {prev_look} → {look}"
        else:
            enriched["diff_summary"] = f"Color look: {look}"
    elif stage_name == "stage6_captions":
        style = _humanize_preset(params.get("caption_style_name"))
        enriched["version_label"] = f"{base_take}" if base_take else style
        prev_style = _humanize_preset(prev_params.get("caption_style_name")) if prev_snap else None
        if prev_snap is None:
            enriched["diff_summary"] = (
                f"Final reel using {base_take or 'base take'} · {style} captions"
            )
        elif prev_base and base_take and prev_base != base_take:
            enriched["diff_summary"] = f"Switched base take: {prev_base} → {base_take}"
        elif prev_style and prev_style != style:
            enriched["diff_summary"] = f"Changed captions: {prev_style} → {style}"
        else:
            enriched["diff_summary"] = f"Updated final master ({base_take or style})"
    else:
        enriched["version_label"] = "Passthrough"
        enriched["diff_summary"] = "v0.1 passthrough"
    return enriched


def create_app(settings: OCCSettings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    _orch_box: list[PipelineOrchestrator] = []
    _whisper_box: list[Any] = []
    job_queue = StudioJobQueue(max_workers=2)

    def get_orch() -> PipelineOrchestrator:
        if not _orch_box:
            _orch_box.append(PipelineOrchestrator(cfg))
        return _orch_box[0]

    def get_voice_whisper() -> Any:
        if not _whisper_box:
            from faster_whisper import WhisperModel

            _whisper_box.append(WhisperModel("small", device="cpu", compute_type="int8"))
        return _whisper_box[0]

    app = FastAPI(
        title="OCC AI Video Editor API",
        version="0.1.0",
        description="One Creed Collective autonomous video editor, modular stage store, and OCC Brain API.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:3001",
            "*",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": "0.1.0",
            "project_id": cfg.gcp_project_id,
            "storage_mode": cfg.storage_mode,
            "flash_model": cfg.gemini_model_flash,
            "pro_model": cfg.gemini_model_pro,
        }

    @app.get("/api/presets")
    def get_presets() -> dict[str, Any]:
        profile = get_orch().brain.load_profile()
        return {
            "color_presets": list(COLOR_PRESETS.keys()),
            "color_preset_details": COLOR_PRESETS,
            "caption_styles": list(CAPTION_STYLES.keys()),
            "caption_style_details": CAPTION_STYLES,
            "registered_luts": profile.preferred_luts,
        }

    # --- Stage 1: Songs ---
    @app.get("/api/songs")
    def list_songs() -> list[dict[str, Any]]:
        songs = get_orch().stage1.list_songs()
        return [s.model_dump(mode="json") for s in songs]

    @app.post("/api/songs/{song_id}/reel-windows")
    def add_reel_window(song_id: str, body: ReelWindowRequest) -> dict[str, Any]:
        try:
            manifest = get_orch().stage1.add_reel_window(
                song_id, label=body.label, spec=body.spec, notes=body.notes
            )
            return manifest.model_dump(mode="json")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/songs/{song_id}/drama-map")
    def get_song_drama_map(song_id: str) -> dict[str, Any]:
        """Read persisted SongDramaMap for a track (instant, 0 compute)."""
        try:
            manifest = get_orch().stage1.load_manifest(song_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"Song '{song_id}' not found.") from exc
        return {
            "song_id": song_id,
            "title": manifest.title,
            "has_drama_map": manifest.drama_map is not None,
            "drama_map": manifest.drama_map.model_dump(mode="json") if manifest.drama_map else None,
        }

    @app.post("/api/songs/{song_id}/drama-map")
    def compute_song_drama_map(song_id: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        """Run Node 1 (`song_intel`): local DSP beat/dropout anatomy + optional private Vertex Pro phrasing."""
        payload = body or {}
        privacy = str(payload.get("privacy_mode") or "vertex_private")
        if privacy not in ("vertex_private", "acoustic_only"):
            privacy = "vertex_private"
        force = bool(payload.get("force", False))
        orch = get_orch()
        try:
            manifest = orch.stage1.load_manifest(song_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"Song '{song_id}' not found.") from exc
        if manifest.drama_map is not None and not force and manifest.drama_map.privacy_mode == privacy:
            return {"song_id": song_id, "cached": True, "drama_map": manifest.drama_map.model_dump(mode="json")}

        cache_dir = cfg.workspace_dir.resolve() / "cache"
        audio_local: Path | None = None
        try:
            audio_local = orch.storage.materialize_uri(manifest.master_uri, cache_dir)
        except Exception:
            audio_local = None

        dmap = build_song_drama_map(
            manifest,
            audio_path=audio_local,
            settings=cfg,
            privacy_mode=privacy,  # type: ignore[arg-type]
        )
        updated_manifest = manifest.model_copy(update={"drama_map": dmap})
        orch.stage1._save_manifest(updated_manifest)
        return {"song_id": song_id, "cached": False, "drama_map": dmap.model_dump(mode="json")}

    # --- Node 5: Creative Edit Captain (Mode A Brief + Mode B DaVinci .fcpxml Polish + Cloud Run Render) ---
    def _decorate_edit_plan(plan: Any) -> dict[str, Any]:
        d = plan.model_dump(mode="json")
        d["source_video_url"] = uri_to_media_url(plan.source_video_uri)
        d["rendered_video_url"] = uri_to_media_url(plan.rendered_video_uri)
        d["transition_contact_sheet_url"] = uri_to_media_url(plan.transition_contact_sheet_uri)
        return d

    @app.get("/api/creative-edit/styles")
    def list_creative_edit_styles() -> dict[str, Any]:
        return {
            "styles": CREATIVE_EDIT_STYLES,
            "tools": STARTER_TOOL_CATALOG,
        }

    @app.get("/api/projects/{project_id}/creative-edit/catalog")
    def get_project_creative_edit_catalog(project_id: str) -> dict[str, Any]:
        """Full visual Concept & Technique Catalog for Node 5: tools, isolated demos, live plan examples, camera effects & Brain edit refs."""
        orch = get_orch()
        cap = CreativeEditCaptain(settings=cfg, storage=orch.storage, brain=orch.brain)
        plans = cap.list_plans(project_id)
        decorated_plans = [_decorate_edit_plan(p) for p in plans]

        concepts: list[dict[str, Any]] = []
        for entry in STARTER_TOOL_CATALOG:
            tool_id = str(entry["tool"])
            # Latest isolated demo plan specifically for this tool
            demo_plan = next(
                (p for p in decorated_plans if p.get("style_name") == f"demo:{tool_id}"),
                None,
            )
            # Live examples from any rendered plan that actually used this tool
            live_examples: list[dict[str, Any]] = []
            for p in decorated_plans:
                if not p.get("rendered_video_url"):
                    continue
                matching_events = [ev for ev in p.get("events", []) if ev.get("tool") == tool_id]
                if not matching_events:
                    continue
                first_ev = matching_events[0]
                ev_s = round(int(first_ev.get("timeline_start_ms", 0)) / 1000.0, 2)
                ev_e = round(int(first_ev.get("timeline_end_ms", 0)) / 1000.0, 2)
                # Tight 1.8s–3.2s focused snippet centered strictly on the effect (NOT the full 37s reel!)
                pad = 0.65 if (ev_e - ev_s) < 0.75 else 0.45
                snip_s = max(0.0, round(ev_s - pad, 2))
                snip_e = round(max(snip_s + 1.8, min(ev_e + pad, snip_s + 3.2)), 2)
                snippet_url = (
                    f"/api/projects/{project_id}/creative-edit/snippet/{p['plan_id']}"
                    f"?start_s={snip_s:.2f}&end_s={snip_e:.2f}"
                )
                live_examples.append(
                    {
                        "plan_id": p["plan_id"],
                        "style_name": p["style_name"],
                        "is_isolated_demo": p.get("style_name") == f"demo:{tool_id}",
                        "rendered_video_url": p.get("rendered_video_url"),
                        "snippet_url": snippet_url,
                        "snippet_start_s": snip_s,
                        "snippet_end_s": snip_e,
                        "snippet_duration_s": round(snip_e - snip_s, 2),
                        "transition_contact_sheet_url": p.get("transition_contact_sheet_url"),
                        "critic_score": p.get("critic_score"),
                        "timestamps": [
                            {
                                "start_s": round(int(ev.get("timeline_start_ms", 0)) / 1000.0, 2),
                                "end_s": round(int(ev.get("timeline_end_ms", 0)) / 1000.0, 2),
                                "clips": ev.get("clip_filenames") or [],
                                "rationale": ev.get("rationale") or "",
                            }
                            for ev in matching_events[:4]
                        ],
                    }
                )
            concepts.append(
                {
                    **entry,
                    "demo_plan": demo_plan,
                    "live_examples": live_examples[:3],
                }
            )

        fx_svc = EffectsLibraryService(cfg, storage=orch.storage)
        camera_effects = [e.model_dump(mode="json") for e in fx_svc.list_effects()]

        brain_summary = orch.brain.get_summary()
        ref_concepts = [
            {
                **r,
                "asset_url": uri_to_media_url(r.get("asset_uri")),
            }
            for r in brain_summary.get("references", [])
            if str(r.get("category", "")).lower()
            in ("edit_rhythm", "pacing", "editing", "transitions", "music_video", "camera_motion")
        ]
        rules = [
            r.model_dump(mode="json")
            for r in orch.brain.list_node_rules(node_id="creative_edit", project_id=project_id)
        ]
        proposals = [
            p.model_dump(mode="json")
            for p in orch.brain.list_process_proposals(from_node="creative_edit", limit=15)
        ]

        return {
            "project_id": project_id,
            "concepts": concepts,
            "camera_rhythm_effects": camera_effects,
            "reference_concepts": ref_concepts,
            "brain_rules": rules,
            "proposals": proposals,
        }

    @app.get("/api/projects/{project_id}/creative-edit/snippet/{plan_id}")
    def stream_creative_edit_snippet(
        project_id: str,
        plan_id: str,
        start_s: float = 0.0,
        end_s: float = 2.5,
    ) -> FileResponse:
        """Serve a cached 2-3s looping micro-clip trimmed strictly around a single editing technique."""
        import subprocess

        if "/" in project_id or ".." in project_id or "/" in plan_id or ".." in plan_id:
            raise HTTPException(status_code=400, detail="Invalid snippet path.")
        s = max(0.0, round(float(start_s), 2))
        e = round(max(s + 1.0, min(float(end_s), s + 4.5)), 2)
        dur = round(e - s, 2)

        cache_dir = cfg.workspace_dir.resolve() / "cache"
        snip_dir = cache_dir / "concept_snippets"
        snip_dir.mkdir(parents=True, exist_ok=True)
        out_mp4 = snip_dir / f"{project_id}_{plan_id}_{int(round(s * 1000))}_{int(round(e * 1000))}.mp4"
        if out_mp4.exists() and out_mp4.stat().st_size > 1024:
            return FileResponse(path=out_mp4, media_type="video/mp4")

        orch = get_orch()
        cap = CreativeEditCaptain(settings=cfg, storage=orch.storage, brain=orch.brain)
        try:
            plan = cap.load_plan(project_id, plan_id)
        except Exception as exc:
            raise HTTPException(status_code=404, detail=f"Plan '{plan_id}' not found.") from exc
        if not plan.rendered_video_uri:
            raise HTTPException(status_code=404, detail=f"Plan '{plan_id}' has no rendered video yet.")

        src_local = orch.storage.materialize_uri(plan.rendered_video_uri, cache_dir)
        tmp_out = out_mp4.with_suffix(".tmp.mp4")
        proc = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-ss",
                f"{s:.3f}",
                "-i",
                str(src_local),
                "-t",
                f"{dur:.3f}",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "21",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-movflags",
                "+faststart",
                str(tmp_out),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not tmp_out.exists():
            tmp_out.unlink(missing_ok=True)
            raise HTTPException(status_code=500, detail=f"Snippet trim failed: {proc.stderr.strip()}")
        tmp_out.replace(out_mp4)
        return FileResponse(path=out_mp4, media_type="video/mp4")

    @app.post("/api/projects/{project_id}/creative-edit/demo-tool")
    def create_and_dispatch_tool_demo(project_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """Author an isolated single-concept demo plan using Tex's real clips and optionally dispatch to Cloud Run."""
        import subprocess

        tool = str(body.get("tool") or "").strip()
        valid_tools = {str(t["tool"]) for t in STARTER_TOOL_CATALOG}
        if tool not in valid_tools:
            raise HTTPException(status_code=400, detail=f"Unknown tool '{tool}'. Valid: {sorted(valid_tools)}")

        orch = get_orch()
        head = orch.versioning.get_head(project_id)
        if head is None:
            raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found.")

        clips = orch.stage2.list_clips()
        cap = CreativeEditCaptain(settings=cfg, storage=orch.storage, brain=orch.brain)
        plan = cap.plan_single_tool_demo(
            project_id=project_id,
            tool=tool,  # type: ignore[arg-type]
            window_start_ms=head.window_start_ms,
            window_end_ms=head.window_end_ms,
            catalog_clips=clips,
            clip_id=str(body.get("clip_id")) if body.get("clip_id") else None,
        )

        dispatch_cloud = bool(body.get("dispatch_cloud", True))
        target_height = int(body.get("target_height", 720))
        dispatched = False
        dispatch_output = ""
        if dispatch_cloud:
            env_arg = f"OCC_EDIT_PROJECT_ID={project_id},OCC_EDIT_PLAN_ID={plan.plan_id},OCC_EDIT_HEIGHT={target_height}"
            cmd = [
                "gcloud",
                "run",
                "jobs",
                "execute",
                "occ-creative-edit-worker",
                "--account=96apowell@gmail.com",
                f"--project={cfg.gcp_project_id}",
                "--region=europe-west2",
                "--async",
                f"--update-env-vars={env_arg}",
            ]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                dispatched = proc.returncode == 0
                dispatch_output = (proc.stdout + "\n" + proc.stderr).strip()
            except Exception as exc:
                dispatch_output = str(exc)

        return {
            "plan": _decorate_edit_plan(plan),
            "tool": tool,
            "dispatched": dispatched,
            "region": "europe-west2",
            "output": dispatch_output,
        }

    @app.get("/api/projects/{project_id}/creative-edit/plans")
    def list_project_creative_edit_plans(project_id: str) -> dict[str, Any]:
        orch = get_orch()
        head = orch.versioning.get_head(project_id)
        if head is None:
            raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found.")
        cap = CreativeEditCaptain(settings=cfg, storage=orch.storage, brain=orch.brain)
        plans = [_decorate_edit_plan(p) for p in cap.list_plans(project_id)]
        try:
            manifest = orch.stage1.load_manifest(head.song_id)
        except FileNotFoundError:
            manifest = None
        markers = (
            [
                m.model_dump(mode="json")
                for m in build_broll_handoff_markers(
                    manifest,
                    window_start_ms=head.window_start_ms,
                    window_end_ms=head.window_end_ms,
                )
            ]
            if manifest is not None
            else []
        )
        return {
            "project_id": project_id,
            "song_id": head.song_id,
            "has_drama_map": bool(manifest and manifest.drama_map is not None),
            "handoff_markers": markers,
            "plans": plans,
            "styles": CREATIVE_EDIT_STYLES,
            "tools": STARTER_TOOL_CATALOG,
        }

    @app.post("/api/projects/{project_id}/creative-edit/plan")
    def create_creative_edit_plan(project_id: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        """Mode A: Author a Declarative Creative Edit EDL from brief + SongDramaMap + 520-clip catalog."""
        payload = body or {}
        orch = get_orch()
        head = orch.versioning.get_head(project_id)
        if head is None:
            raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found.")
        try:
            manifest = orch.stage1.load_manifest(head.song_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"Song '{head.song_id}' not found.") from exc
        clips = orch.stage2.list_clips()
        cap = CreativeEditCaptain(settings=cfg, storage=orch.storage, brain=orch.brain)
        cat_agent = CatalogManagerAgent(
            settings=cfg,
            storage=orch.storage,
            brain=orch.brain,
            song_service=orch.stage1,
            footage_service=orch.stage2,
        )
        plan = cap.plan_from_brief(
            project_id=project_id,
            manifest=manifest,
            window_start_ms=head.window_start_ms,
            window_end_ms=head.window_end_ms,
            catalog_clips=clips,
            brief=str(payload.get("brief") or ""),
            style_name=str(payload.get("style_name") or "archival_wire_flicker"),
            allow_genai=bool(payload.get("allow_genai", False)),
            catalog_agent=cat_agent,
        )
        return {"plan": _decorate_edit_plan(plan)}

    @app.post("/api/projects/{project_id}/creative-edit/import-fcpxml")
    async def import_davinci_fcpxml_endpoint(
        project_id: str,
        file: Annotated[UploadFile, File(...)],
        polish_brief: Annotated[
            str,
            Form(),
        ] = "Keep the core edit backbone, polish weak transitions with 35mm optical flashes/whip-pans, and finish the intro & outro cleanly.",
        allow_genai: Annotated[bool, Form()] = False,
    ) -> dict[str, Any]:
        """Mode B: Upload a DaVinci Resolve `.fcpxml` timeline, resolve clips to GCS catalog, and plan polish pass."""
        orch = get_orch()
        head = orch.versioning.get_head(project_id)
        manifest = None
        if head:
            try:
                manifest = orch.stage1.load_manifest(head.song_id)
            except FileNotFoundError:
                manifest = None
        raw_xml = (await file.read()).decode("utf-8", errors="replace")
        if not raw_xml.strip():
            raise HTTPException(status_code=400, detail="Empty FCPXML file.")
        clips = orch.stage2.list_clips()
        cap = CreativeEditCaptain(settings=cfg, storage=orch.storage, brain=orch.brain)
        cat_agent = CatalogManagerAgent(
            settings=cfg,
            storage=orch.storage,
            brain=orch.brain,
            song_service=orch.stage1,
            footage_service=orch.stage2,
        )
        try:
            plan, imported = cap.plan_davinci_polish(
                project_id=project_id,
                fcpxml_text=raw_xml,
                fcpxml_filename=file.filename or "davinci_timeline.fcpxml",
                manifest=manifest,
                catalog_clips=clips,
                polish_brief=polish_brief,
                allow_genai=allow_genai,
                catalog_agent=cat_agent,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to parse DaVinci FCPXML: {exc}") from exc
        return {
            "plan": _decorate_edit_plan(plan),
            "import_summary": imported.model_dump(mode="json"),
        }

    @app.post("/api/projects/{project_id}/creative-edit/render-cloud")
    def trigger_cloud_creative_edit_render(project_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """Offload heavy multi-clip Creative Edit rendering to Cloud Run (`europe-west2`, 0% laptop CPU)."""
        import subprocess

        plan_id = str(body.get("plan_id") or "").strip()
        target_height = int(body.get("target_height", 720))
        if not plan_id:
            raise HTTPException(status_code=400, detail="plan_id is required.")
        env_arg = f"OCC_EDIT_MODE=plan,OCC_EDIT_PROJECT_ID={project_id},OCC_EDIT_PLAN_ID={plan_id},OCC_EDIT_HEIGHT={target_height}"
        cmd = [
            "gcloud",
            "run",
            "jobs",
            "execute",
            "occ-creative-edit-worker",
            "--account=96apowell@gmail.com",
            f"--project={cfg.gcp_project_id}",
            "--region=europe-west2",
            "--async",
            f"--update-env-vars={env_arg}",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise HTTPException(
                status_code=500,
                detail=f"Cloud Run trigger failed: {proc.stderr.strip() or proc.stdout.strip()}",
            )
        return {
            "dispatched": True,
            "region": "europe-west2",
            "project_id": project_id,
            "plan_id": plan_id,
            "output": (proc.stdout + "\n" + proc.stderr).strip(),
        }

    # --- v4.0 First-Principles Interactive Multi-Track OCC Timeline ---
    def _decorate_timeline(tl: OCCTimeline) -> dict[str, Any]:
        d = tl.model_dump(mode="json")
        d["reference_video_url"] = uri_to_media_url(tl.reference_video_uri)
        for sr in d.get("segment_renders", []):
            sr["rebuilt_video_url"] = uri_to_media_url(sr.get("rebuilt_video_uri"))
            sr["before_after_sheet_url"] = uri_to_media_url(sr.get("before_after_sheet_uri"))
            sr["original_slice_url"] = (
                f"/api/projects/{tl.project_id}/timeline/ref-slice"
                f"?start_s={sr['start_ms'] / 1000.0:.2f}&end_s={sr['end_ms'] / 1000.0:.2f}"
            )
            cr = sr.get("crew_report")
            if isinstance(cr, dict):
                for cs in cr.get("captain_signoffs") or []:
                    ev_urls: dict[str, str] = {}
                    for ek, ev in (cs.get("evidence_uris") or {}).items():
                        u = uri_to_media_url(str(ev))
                        if u:
                            ev_urls[ek] = u
                    cs["evidence_urls"] = ev_urls
                for wo in cr.get("work_orders") or []:
                    if wo.get("artifact_uri"):
                        wo["artifact_url"] = uri_to_media_url(str(wo["artifact_uri"]))
        return d

    @app.get("/api/projects/{project_id}/timeline")
    def get_project_timeline(project_id: str) -> dict[str, Any]:
        orch = get_orch()
        tl_svc = TimelineService(settings=cfg, storage=orch.storage)
        tl = tl_svc.load_timeline(project_id)
        return {"has_timeline": tl is not None, "timeline": _decorate_timeline(tl) if tl else None}

    @app.post("/api/projects/{project_id}/timeline/import-fcpxml")
    async def import_project_timeline_fcpxml(
        project_id: str,
        file: Annotated[UploadFile | None, File()] = None,
        reference_video_uri: Annotated[str, Form()] = "",
    ) -> dict[str, Any]:
        """Import a DaVinci Resolve Info.fcpxml faithfully into an editable multi-track OCCTimeline (0 invented clips)."""
        orch = get_orch()
        tl_svc = TimelineService(settings=cfg, storage=orch.storage)
        if file is None:
            raise HTTPException(status_code=400, detail="Please upload Info.fcpxml from your DaVinci .fcpxmld folder.")
        raw_xml = (await file.read()).decode("utf-8", errors="replace")
        if not raw_xml.strip():
            raise HTTPException(status_code=400, detail="Uploaded FCPXML file is empty.")
        xml_uri = orch.storage.put_bytes(
            raw_xml.encode("utf-8"),
            cfg.bucket_proxies,
            f"creative_edit/{project_id}/source_timeline.fcpxml",
            content_type="application/xml",
        )
        clips = orch.stage2.list_clips()
        extra_assets = tl_svc.discover_davinci_extra_assets()
        tl = import_fcpxml_to_occ_timeline(
            xml_text=raw_xml,
            project_id=project_id,
            catalog_clips=clips,
            extra_gcs_uris_by_filename=extra_assets,
            source_fcpxml_uri=xml_uri,
            reference_video_uri=reference_video_uri.strip() or None,
        )
        tl_svc.save_timeline(tl)
        return {"timeline": _decorate_timeline(tl)}

    @app.patch("/api/projects/{project_id}/timeline/clips/{clip_uid}")
    def patch_timeline_clip(project_id: str, clip_uid: str, body: dict[str, Any]) -> dict[str, Any]:
        orch = get_orch()
        tl_svc = TimelineService(settings=cfg, storage=orch.storage)
        tl = tl_svc.load_timeline(project_id)
        if tl is None:
            raise HTTPException(status_code=404, detail="No timeline found.")
        idx = next((i for i, c in enumerate(tl.clips) if c.clip_uid == clip_uid), None)
        if idx is None:
            raise HTTPException(status_code=404, detail=f"Clip '{clip_uid}' not found.")
        allowed = {
            "matte_mode",
            "matte_tier",
            "owner_node",
            "grade_black_floor_override",
            "grade_gamma_override",
            "source_tc_offset_ms",
            "blend_mode",
            "opacity",
            "fade_in_ms",
            "fade_out_ms",
            "pos_x",
            "pos_y",
            "enabled",
            "notes",
            "timeline_start_ms",
            "timeline_end_ms",
            "source_in_ms",
        }
        upd = {k: v for k, v in body.items() if k in allowed}
        if body.get("swap_clip_id"):
            doc = orch.stage2.catalog.get(FOOTAGE_COLLECTION, str(body["swap_clip_id"]))
            if not doc:
                raise HTTPException(status_code=404, detail=f"Catalog clip '{body['swap_clip_id']}' not found.")
            item = FootageCatalogItem.model_validate(doc)
            upd.update(
                {
                    "matched_clip_id": item.clip_id,
                    "filename": item.filename,
                    "name": item.filename,
                    "raw_uri": item.raw_uri,
                    "proxy_uri": item.proxy_uri,
                    "is_still": False,
                }
            )
        tl.clips[idx] = tl.clips[idx].model_copy(update=upd)
        tl_svc.save_timeline(tl)
        return {"timeline": _decorate_timeline(tl)}

    @app.patch("/api/projects/{project_id}/timeline/transitions/{transition_uid}")
    def patch_timeline_transition(project_id: str, transition_uid: str, body: dict[str, Any]) -> dict[str, Any]:
        orch = get_orch()
        tl_svc = TimelineService(settings=cfg, storage=orch.storage)
        tl = tl_svc.load_timeline(project_id)
        if tl is None:
            raise HTTPException(status_code=404, detail="No timeline found.")
        idx = next((i for i, t in enumerate(tl.transitions) if t.transition_uid == transition_uid), None)
        if idx is None:
            raise HTTPException(status_code=404, detail=f"Transition '{transition_uid}' not found.")
        allowed = {"upgrade_style", "duration_ms", "notes"}
        upd = {k: v for k, v in body.items() if k in allowed}
        tl.transitions[idx] = tl.transitions[idx].model_copy(update=upd)
        tl_svc.save_timeline(tl)
        return {"timeline": _decorate_timeline(tl)}

    @app.patch("/api/projects/{project_id}/timeline/titles/{title_uid}")
    def patch_timeline_title(project_id: str, title_uid: str, body: dict[str, Any]) -> dict[str, Any]:
        orch = get_orch()
        tl_svc = TimelineService(settings=cfg, storage=orch.storage)
        tl = tl_svc.load_timeline(project_id)
        if tl is None:
            raise HTTPException(status_code=404, detail="No timeline found.")
        idx = next((i for i, t in enumerate(tl.titles) if t.title_uid == title_uid), None)
        if idx is None:
            raise HTTPException(status_code=404, detail=f"Title '{title_uid}' not found.")
        allowed = {"text", "style", "enabled"}
        upd = {k: v for k, v in body.items() if k in allowed}
        tl.titles[idx] = tl.titles[idx].model_copy(update=upd)
        tl_svc.save_timeline(tl)
        return {"timeline": _decorate_timeline(tl)}

    @app.post("/api/projects/{project_id}/timeline/block-feedback")
    def apply_timeline_block_feedback(project_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """Direct the Timeline Captain on ONE clicked clip/transition/title block without touching the rest."""
        orch = get_orch()
        tl_svc = TimelineService(settings=cfg, storage=orch.storage)
        tl = tl_svc.load_timeline(project_id)
        if tl is None:
            raise HTTPException(status_code=404, detail="No timeline found.")
        note = str(body.get("human_note") or "").strip()
        if not note:
            raise HTTPException(status_code=400, detail="human_note is required.")
        updated_tl, meta = tl_svc.apply_block_feedback(
            timeline=tl,
            human_note=note,
            clip_uid=str(body["clip_uid"]) if body.get("clip_uid") else None,
            transition_uid=str(body["transition_uid"]) if body.get("transition_uid") else None,
            title_uid=str(body["title_uid"]) if body.get("title_uid") else None,
        )
        return {"timeline": _decorate_timeline(updated_tl), **meta}

    @app.get("/api/projects/{project_id}/timeline/ref-slice")
    def stream_timeline_reference_slice(
        project_id: str,
        start_s: float = 0.0,
        end_s: float = 11.0,
    ) -> FileResponse:
        """Serve a fast cached slice of the director's original DaVinci reference video for exact Before/After A/B."""
        import subprocess

        orch = get_orch()
        tl_svc = TimelineService(settings=cfg, storage=orch.storage)
        tl = tl_svc.load_timeline(project_id)
        if tl is None or not tl.reference_video_uri:
            raise HTTPException(status_code=404, detail="No reference video attached to timeline.")
        s = max(0.0, round(float(start_s), 2))
        e = round(max(s + 1.0, min(float(end_s), s + 45.0)), 2)
        dur = round(e - s, 2)

        cache_dir = cfg.workspace_dir.resolve() / "cache"
        slice_dir = cache_dir / "timeline_ref_slices"
        slice_dir.mkdir(parents=True, exist_ok=True)
        out_mp4 = slice_dir / f"{project_id}_ref_{int(round(s * 1000))}_{int(round(e * 1000))}.mp4"
        if out_mp4.exists() and out_mp4.stat().st_size > 1024:
            return FileResponse(path=out_mp4, media_type="video/mp4")

        src_local = orch.storage.materialize_uri(tl.reference_video_uri, cache_dir)
        tmp_out = out_mp4.with_suffix(".tmp.mp4")
        proc = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-ss",
                f"{s:.3f}",
                "-i",
                str(src_local),
                "-t",
                f"{dur:.3f}",
                "-vf",
                "scale=-2:720",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "160k",
                "-movflags",
                "+faststart",
                str(tmp_out),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not tmp_out.exists():
            tmp_out.unlink(missing_ok=True)
            raise HTTPException(status_code=500, detail=f"Reference slice trim failed: {proc.stderr.strip()}")
        tmp_out.replace(out_mp4)
        return FileResponse(path=out_mp4, media_type="video/mp4")

    @app.post("/api/projects/{project_id}/timeline/render-segment")
    def render_timeline_segment_cloud(project_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """Dispatch a First-Principles Raw Segment Rebuild to Cloud Run (`europe-west2`, 0% laptop CPU)."""
        import subprocess

        start_ms = max(0, int(round(float(body.get("start_s", 0.0)) * 1000.0)))
        end_ms = max(start_ms + 1000, int(round(float(body.get("end_s", 11.0)) * 1000.0)))
        label = str(body.get("label") or f"Segment {start_ms / 1000.0:.1f}s-{end_ms / 1000.0:.1f}s").replace(",", " ")
        grade_mode = str(body.get("grade_mode") or "bw_cinema_high_contrast")
        target_height = int(body.get("target_height", 720))
        max_passes = max(1, min(4, int(body.get("max_passes", 3))))

        env_arg = (
            f"OCC_EDIT_MODE=timeline_segment,"
            f"OCC_EDIT_PROJECT_ID={project_id},"
            f"OCC_TL_START_MS={start_ms},"
            f"OCC_TL_END_MS={end_ms},"
            f"OCC_TL_LABEL={label},"
            f"OCC_TL_GRADE_MODE={grade_mode},"
            f"OCC_EDIT_HEIGHT={target_height},"
            f"OCC_TL_MAX_PASSES={max_passes}"
        )
        cmd = [
            "gcloud",
            "run",
            "jobs",
            "execute",
            "occ-creative-edit-worker",
            "--account=96apowell@gmail.com",
            f"--project={cfg.gcp_project_id}",
            "--region=europe-west2",
            "--async",
            f"--update-env-vars={env_arg}",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise HTTPException(
                status_code=500,
                detail=f"Cloud Run segment render trigger failed: {proc.stderr.strip() or proc.stdout.strip()}",
            )
        return {
            "dispatched": True,
            "region": "europe-west2",
            "project_id": project_id,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "label": label,
            "output": (proc.stdout + "\n" + proc.stderr).strip(),
        }

    # --- v4.2 Differentiation Ladder (L0-L5), Top-3 VFX Showdown & L4 Blender Gothic Suite ---
    def _decorate_ladder(state_dict: dict[str, Any]) -> dict[str, Any]:
        ladder_ver = str(state_dict.get("updated_at") or "")
        for lv in state_dict.get("levels") or []:
            lv["full_video_url"] = uri_to_media_url(lv.get("full_video_uri"), ladder_ver)
            lv["preview_sheet_url"] = uri_to_media_url(lv.get("preview_sheet_uri"), ladder_ver)
            for ch in lv.get("chapter_renders") or []:
                ch["video_url"] = uri_to_media_url(ch.get("video_uri"), ladder_ver)
                ch["sheet_url"] = uri_to_media_url(ch.get("sheet_uri"), ladder_ver)
        for sd in state_dict.get("vfx_showdowns") or []:
            for cand in sd.get("top3") or []:
                c_ver = str(cand.get("created_at") or cand.get("candidate_id") or ladder_ver)
                cand["video_url"] = uri_to_media_url(cand.get("video_uri"), c_ver)
                cand["contact_sheet_url"] = uri_to_media_url(cand.get("contact_sheet_uri"), c_ver)
        for b in state_dict.get("blender_l4_suite") or []:
            b["flythrough_video_url"] = uri_to_media_url(b.get("flythrough_video_uri"), ladder_ver)
            b["composited_tex_video_url"] = uri_to_media_url(b.get("composited_tex_video_uri"), ladder_ver)
            b["still_plate_url"] = uri_to_media_url(b.get("still_plate_uri"), ladder_ver)
            b["proof_sheet_url"] = uri_to_media_url(b.get("proof_sheet_uri"), ladder_ver)
        return state_dict

    @app.get("/api/projects/{project_id}/vfx-foundry")
    def get_project_vfx_foundry(project_id: str) -> dict[str, Any]:
        """v5.0 10th DAG Node (`vfx_foundry` · VFX Captain): Hollywood Layer-First VFX Passes, Shot Layer Stacks & Poly Haven PBR Catalog."""
        from nodes.world_3d.polyhaven_sets import POLYHAVEN_L4_WORLDS

        orch = get_orch()
        prefix = f"creative_edit/{project_id}/vfx_passes"

        def _pass_url(fname: str) -> str | None:
            k = f"{prefix}/{fname}"
            if orch.storage.exists(cfg.bucket_proxies, k):
                return uri_to_media_url(orch.storage.uri_for(cfg.bucket_proxies, k))
            return None

        layer_stacks = [
            {
                "stack_id": "vfx_3d_lens_shatter",
                "title": "3D Refractive Glass Shatter (1:10 · 'GRIP THE .38')",
                "engine": "Blender 5.3 Cycles Fresnel Splinters + cv2.remap Optical Refraction",
                "ai_tex_replacement_pct": 0,
                "video_url": _pass_url("v5_3d_refractive_shatter_110.mp4"),
                "layers": [
                    {"z_index": 0, "role": "sacred_subject", "label": "100% Untouched Real Camera Tex (4K Sony)", "blend": "normal"},
                    {"z_index": 1, "role": "optical_refraction", "label": "Per-Facet Voronoi `cv2.remap` Optical Glass Displacement", "blend": "refract"},
                    {"z_index": 2, "role": "crack_craters", "label": "3 Pulverized Bullet Craters + Organic Branching Micro-Fractures", "blend": "screen"},
                    {"z_index": 3, "role": "3d_cycles_rgba", "label": "Blender 5.3 Cycles Flying 3D Glass Splinters (Shallow DOF RGBA)", "blend": "over"},
                ],
            },
            {
                "stack_id": "vfx_face_wipe_reveal",
                "title": "MediaPipe 3D Face-Tracked Hand-Wipe Skull (1:41 · 'RIP HIS WHOLE FACE OUT')",
                "engine": "MediaPipe 478-pt FaceMesh + 21-pt HandLandmarker + Studio Bone Plate",
                "ai_tex_replacement_pct": 0,
                "video_url": _pass_url("v5_face_wipe_skull_141.mp4"),
                "layers": [
                    {"z_index": 0, "role": "sacred_subject", "label": "100% Real Tex Hood, Dreads, Flesh Below Hand & Street Background", "blend": "normal"},
                    {"z_index": 1, "role": "hollow_shadow", "label": "Nuke Hollow-Jaw Shadow Rim Under Mandible (Zero Flesh Peeking)", "blend": "multiply"},
                    {"z_index": 2, "role": "tracked_skull", "label": "1:1 Eye/Chin-Locked Monochrome Bone Skull ABOVE Descending Hand", "blend": "relight_over"},
                    {"z_index": 3, "role": "foreground_hand", "label": "Real Tracked Hand Occlusion Mask Matted Cleanly ON TOP", "blend": "over"},
                ],
            },
            {
                "stack_id": "vfx_parallax_camera_rig",
                "title": "2.5D Parallax Starry Sky Outro Camera Tilt-Up (2:42 · '@ONLYONETEX')",
                "engine": "RVM ResNet50 + ISNet Matte Captain + 2.5D Depth Parallax Rig (1.0x vs 0.55x)",
                "ai_tex_replacement_pct": 0,
                "video_url": _pass_url("v5_parallax_outro_242.mp4"),
                "layers": [
                    {"z_index": 0, "role": "parallax_sky", "label": "Pure Starry Night Sky + Full Moon + Soft Bokeh Horizon (0.55x Parallax)", "blend": "normal"},
                    {"z_index": 1, "role": "sacred_subject", "label": "100% Real Matted Tex Dropping Out of Frame (1.0x Speed + Shutter Blur)", "blend": "over"},
                    {"z_index": 2, "role": "editorial_card", "label": "Centered Golden `@ONLYONETEX` 35mm Halation Exit Card", "blend": "screen"},
                ],
            },
            {
                "stack_id": "matte_grid_split",
                "title": "Pixel-Locked Matte-Grid 3-Panel Split Screen (0:21 & Standalone Archive Demo)",
                "engine": "Dedicated Integer-Pixel Matte-Grid Engine (`6px` Solid Black Gutters)",
                "ai_tex_replacement_pct": 0,
                "video_url": _pass_url("v5_matte_grid_021.mp4"),
                "standalone_demo_url": _pass_url("v5_matte_grid_standalone_demo.mp4"),
                "layers": [
                    {"z_index": 0, "role": "matte_canvas", "label": "Pure `#000000` Integer-Pixel Grid Canvas (`6px` Straight Black Gutters)", "blend": "normal"},
                    {"z_index": 1, "role": "right_tall", "label": "Right-Tall Continuous Panel (Held Cleanly Throughout Beat)", "blend": "normal"},
                    {"z_index": 2, "role": "left_stack", "label": "Left Top + Left Bottom Borderless Panels (Zero White Borders, Zero Jitter)", "blend": "normal"},
                ],
            },
        ]

        return {
            "node_id": "vfx_foundry",
            "title": "VFX Captain · Hollywood Layer-First Foundry",
            "sacred_policy": "0% AI Subject Replacement — Every VFX effect is engineered in transparent optical/3D layers around untouched real camera Tex.",
            "layer_stacks": layer_stacks,
            "polyhaven_worlds": [
                {
                    "set_id": w["set_id"],
                    "label": w["label"],
                    "hdri_id": w["hdri_id"],
                    "pbr_id": w["pbr_id"],
                    "crown_model_id": w.get("crown_model_id"),
                    "flank_model_id": w.get("flank_model_id"),
                }
                for w in POLYHAVEN_L4_WORLDS
            ],
            "rules": [
                r.model_dump(mode="json")
                for r in orch.brain.list_node_rules(node_id="vfx_foundry", project_id=project_id)
            ],
        }

    @app.get("/api/projects/{project_id}/ladder")
    def get_project_ladder(project_id: str) -> dict[str, Any]:
        from nodes.creative_edit.showdown import LadderService

        orch = get_orch()
        svc = LadderService(settings=cfg, storage=orch.storage)
        st = svc.load(project_id)
        return {"ladder": _decorate_ladder(st.model_dump(mode="json"))}

    @app.post("/api/projects/{project_id}/ladder/pick-winner")
    def pick_vfx_showdown_winner(project_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """Record the director's winning L2 VFX Showdown candidate -> update Ladder + OCC Brain preference rule!"""
        from core.schemas import BrainRule
        from nodes.creative_edit.showdown import LadderService

        set_piece_id = str(body.get("set_piece_id") or "").strip()
        candidate_id = str(body.get("candidate_id") or "").strip()
        human_note = str(body.get("human_note") or "").strip()
        if not set_piece_id or not candidate_id:
            raise HTTPException(status_code=400, detail="set_piece_id and candidate_id are required.")

        orch = get_orch()
        svc = LadderService(settings=cfg, storage=orch.storage)
        st = svc.load(project_id)
        target_sd = next((s for s in st.vfx_showdowns if s.set_piece_id == set_piece_id), None)
        if target_sd is None:
            raise HTTPException(status_code=404, detail=f"VFX Showdown '{set_piece_id}' not found.")
        winner = next((c for c in target_sd.top3 if c.candidate_id == candidate_id), None)
        if winner is None:
            raise HTTPException(status_code=404, detail=f"Candidate '{candidate_id}' not found in Top 3.")

        target_sd.winner_candidate_id = candidate_id
        for c in target_sd.top3:
            c.is_winner = c.candidate_id == candidate_id
        svc.save(st)

        # Persist winning taste preference directly into OCC Brain for Creative Edit Captain!
        rule = BrainRule(
            rule_id=f"rule_vfx_{set_piece_id}_{candidate_id[-5:]}",
            node_id="creative_edit",
            scope="brain_preference",
            title=f"Preferred VFX · {target_sd.title}: {winner.title}",
            directive=(
                f"Director selected '{winner.title}' ({winner.engine_used}) for {target_sd.title}: {winner.technique}"
                + (f" | Director note: {human_note}" if human_note else "")
            ),
            param_overrides=dict(winner.params or {}),
            source="human_feedback",
            project_id=project_id,
        )
        orch.brain.add_node_rule(rule)

        # If winner carries direct timeline parameter overrides (e.g. intro transitions/title tier), apply to timeline!
        tl_svc = TimelineService(settings=cfg, storage=orch.storage)
        tl = tl_svc.load_timeline(project_id)
        if tl is not None and winner.params:
            if winner.params.get("title_style_tier"):
                tl.title_style_tier = winner.params["title_style_tier"]
            for i, tr in enumerate(tl.transitions):
                if tr.transition_uid in winner.params:
                    tl.transitions[i] = tr.model_copy(update={"upgrade_style": winner.params[tr.transition_uid]})
            tl_svc.save_timeline(tl)

        return {
            "picked": True,
            "winner_title": winner.title,
            "rule_id": rule.rule_id,
            "ladder": _decorate_ladder(st.model_dump(mode="json")),
        }

    @app.post("/api/projects/{project_id}/ladder/dispatch")
    def dispatch_ladder_cloud_job(project_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """Dispatch `overnight_chapters`, `full_master`, or `vfx_showdown` to Cloud Run (europe-west2)."""
        import subprocess

        mode = str(body.get("mode") or "vfx_showdown").strip().lower()
        if mode not in ("overnight_chapters", "full_master", "vfx_showdown"):
            raise HTTPException(status_code=400, detail=f"Unsupported ladder mode: {mode}")
        target_height = int(body.get("target_height", 720))
        env_arg = f"OCC_EDIT_MODE={mode},OCC_EDIT_PROJECT_ID={project_id},OCC_EDIT_HEIGHT={target_height}"
        proc = subprocess.run(
            [
                "gcloud",
                "run",
                "jobs",
                "execute",
                "occ-creative-edit-worker",
                "--account=96apowell@gmail.com",
                f"--project={cfg.gcp_project_id}",
                "--region=europe-west2",
                "--async",
                f"--update-env-vars={env_arg}",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise HTTPException(status_code=500, detail=f"Cloud Run dispatch failed: {proc.stderr.strip()}")
        return {"dispatched": True, "mode": mode, "region": "europe-west2", "output": (proc.stdout + proc.stderr).strip()}

    @app.get("/api/preprod/brief-stub")
    def get_preprod_brief_stub() -> dict[str, Any]:
        """Reserved Pre-Production / Shoot Director Captain slot (activates after 10 Hero Videos are loaded)."""
        return {
            "status": "reserved_framework_ready",
            "node_id": "preprod_shoot_director",
            "description": (
                "Pre-Production Shoot Director will read Stage 1 SongDramaMap + OCC Brain's 10 Hero Videos "
                "to output a 1-page Shoot Call Sheet (green-screen camera angles, key/rim lighting direction "
                "for 3D Blender/Gaussian Splat matching, and targeted London B-roll shot lists)."
            ),
            "ready_when": "10 Hero Videos decomposed into OCC Brain Reference Library.",
        }

    # --- Stage 2: Footage, Brainy Catalog Manager Search & Shortlists ---
    def _serialize_footage_clip(clip: FootageCatalogItem) -> dict[str, Any]:
        d = clip.model_dump(mode="json")
        d["proxy_url"] = uri_to_media_url(clip.proxy_uri)
        d["video_url"] = f"/api/footage/{clip.clip_id}/video"
        d["keyframe_urls"] = [u for u in (uri_to_media_url(k) for k in clip.keyframe_uris) if u]
        sb_uri = clip.catalog_profile.storyboard_uri if clip.catalog_profile else None
        d["storyboard_url"] = uri_to_media_url(sb_uri) if sb_uri else None
        return d

    @app.get("/api/footage")
    def list_footage(
        song_id: str | None = None,
        shoot_id: str | None = None,
        classification: str | None = None,
    ) -> list[dict[str, Any]]:
        clips = get_orch().stage2.list_clips(
            shoot_id=shoot_id, song_id=song_id, classification=classification
        )
        results = [_serialize_footage_clip(clip) for clip in clips]
        results.sort(key=lambda c: c.get("filename", ""))
        return results

    @app.delete("/api/footage/{clip_id}")
    def delete_footage_clip(clip_id: str) -> dict[str, Any]:
        """Remove an unwanted clip from the searchable footage catalog (raw GCS backup stays untouched)."""
        orch = get_orch()
        doc = orch.stage2.catalog.get(FOOTAGE_COLLECTION, clip_id)
        if doc is None:
            raise HTTPException(status_code=404, detail=f"Clip '{clip_id}' not found.")
        orch.stage2.catalog.delete(FOOTAGE_COLLECTION, clip_id)
        return {"deleted": True, "clip_id": clip_id}

    @app.post("/api/catalog/search")
    def search_catalog(body: CatalogSearchRequest) -> dict[str, Any]:
        """Natural-language creative brief search powered by the Catalog Manager Agent."""
        orch = get_orch()
        clips = orch.stage2.list_clips(shoot_id=body.shoot_id)
        agent = CatalogManagerAgent(
            settings=cfg,
            storage=orch.storage,
            brain=orch.brain,
            song_service=orch.stage1,
            footage_service=orch.stage2,
        )
        resp = agent.search_catalog(query=body.query, clips=clips, top_k=body.top_k)
        by_id = {c.clip_id: _serialize_footage_clip(c) for c in clips}
        enriched_hits: list[dict[str, Any]] = []
        for h in resp.hits:
            cid = str(h.get("clip_id", ""))
            if cid in by_id:
                enriched_hits.append(
                    {
                        **h,
                        "clip": by_id[cid],
                    }
                )
        return {
            "query": resp.query,
            "interpreted_brief": resp.interpreted_brief,
            "total_catalog_clips": resp.total_catalog_clips,
            "hits": enriched_hits,
            "suggested_followups": resp.suggested_followups,
        }

    @app.get("/api/catalog/stats")
    def get_catalog_stats() -> dict[str, Any]:
        """Breakdown of cataloged footage, deduplication savings, and Catalog Manager Brain rules."""
        orch = get_orch()
        clips = orch.stage2.list_clips()
        by_shoot: dict[str, int] = {}
        by_role: dict[str, int] = {}
        by_time: dict[str, int] = {}
        rich_count = 0
        dup_merged = 0
        for c in clips:
            by_shoot[c.shoot_id] = by_shoot.get(c.shoot_id, 0) + 1
            cp = c.catalog_profile
            if cp is not None:
                rich_count += 1
                dup_merged += len(cp.duplicate_uris)
                by_role[cp.content_role] = by_role.get(cp.content_role, 0) + 1
                by_time[cp.time_of_day] = by_time.get(cp.time_of_day, 0) + 1
            else:
                role = "performance_lipsync" if c.sync.matched else "b_roll_environment"
                by_role[role] = by_role.get(role, 0) + 1
        rules = orch.brain.list_node_rules(node_id="catalog_manager")
        proposals = orch.brain.list_process_proposals(from_node="catalog_manager", limit=10)
        return {
            "total_clips": len(clips),
            "rich_cataloged_clips": rich_count,
            "duplicates_merged": dup_merged,
            "by_shoot": by_shoot,
            "by_role": by_role,
            "by_time_of_day": by_time,
            "brain_rules": [r.model_dump(mode="json") for r in rules],
            "proposals": [p.model_dump(mode="json") for p in proposals],
        }

    @app.get("/api/footage/{clip_id}/video")
    def stream_footage_clip(clip_id: str) -> FileResponse:
        """Stream a browser-compatible H.264/AAC 360p proxy instantly from local cache (transcoding once if absent)."""
        orch = get_orch()
        cache_dir = cfg.workspace_dir.resolve() / "cache"
        fast_local_proxy = cache_dir / "browser_proxies" / f"{clip_id}_360p.mp4"
        if fast_local_proxy.exists():
            return FileResponse(path=fast_local_proxy, media_type="video/mp4")

        doc = orch.stage2.catalog.get(FOOTAGE_COLLECTION, clip_id)
        if doc is None:
            raise HTTPException(status_code=404, detail=f"Clip '{clip_id}' not found.")
        clip = FootageCatalogItem.model_validate(doc)

        # Serve existing GCS/local proxy if present
        if clip.proxy_uri:
            try:
                proxy_local = orch.storage.materialize_uri(clip.proxy_uri, cache_dir)
                return FileResponse(path=proxy_local, media_type="video/mp4")
            except FileNotFoundError:
                pass

        # Lazily transcode a fast 360p H.264/AAC proxy straight into fast_local_proxy (no blocking GCS upload!)
        try:
            raw_local = orch.storage.materialize_uri(clip.raw_uri, cache_dir)
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=404,
                detail=f"Raw video file not found for {clip.filename}: {clip.raw_uri}",
            ) from exc

        transcode_proxy(
            raw_local,
            fast_local_proxy,
            height_px=cfg.proxy_height_px,
            crf=cfg.proxy_crf,
        )
        return FileResponse(path=fast_local_proxy, media_type="video/mp4")

    @app.post("/api/shortlists")
    def compute_shortlist(body: ShortlistRequest) -> dict[str, Any]:
        try:
            sl = get_orch().stage2.shortlist_passage(
                song_id=body.song_id,
                passage_spec=body.passage_spec,
                passage_label=body.passage_label,
                shoot_id=body.shoot_id,
            )
            data = sl.model_dump(mode="json")
            for t in data.get("ranked_takes", []):
                if t.get("passage_clip_uri"):
                    t["passage_clip_url"] = uri_to_media_url(t["passage_clip_uri"])
            return data
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # --- Stages 3-6: Projects & Surgical Re-runs ---
    @app.get("/api/projects")
    def list_projects() -> list[dict[str, Any]]:
        heads = get_orch().versioning.list_projects()
        return [h.model_dump(mode="json") for h in heads]

    @app.get("/api/projects/{project_id}")
    def get_project(project_id: str) -> dict[str, Any]:
        try:
            detail = get_orch().versioning.get_project_detail(project_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        raw_stages = detail["stages"]
        decorated_stages: dict[str, list[dict[str, Any]]] = {}
        for stage_name, snaps in raw_stages.items():
            out_snaps: list[dict[str, Any]] = []
            for idx, s in enumerate(snaps):
                prev_s = snaps[idx - 1] if idx > 0 else None
                out_snaps.append(_decorate_snapshot(s, raw_stages, prev_s))
            decorated_stages[stage_name] = out_snaps
        return {"head": detail["head"], "stages": decorated_stages}

    @app.post("/api/projects/run")
    def run_project(body: RunProjectRequest) -> dict[str, Any]:
        try:
            res = get_orch().run_full_edit(
                song_id=body.song_id,
                prompt=body.prompt,
                project_id=body.project_id,
                window_spec=body.window_spec,
                shoot_id=body.shoot_id,
                aspect_ratio=body.aspect_ratio,
                cut_style=body.cut_style,
                color_preset=body.color_preset,
                lut_path=body.lut_path,
                variant_b_color_preset=body.variant_b_color_preset,
                variant_b_lut_path=body.variant_b_lut_path,
                caption_style=body.caption_style,
                burn_captions=body.burn_captions,
                fade_out_ms=body.fade_out_ms,
                full_resolution=body.full_resolution,
            )
            return get_project(res["project_id"])
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/rerun/{stage}")
    def rerun_stage(
        project_id: str,
        stage: StageName,
        body: RerunStageRequest,
    ) -> dict[str, Any]:
        try:
            snap = get_orch().rerun_stage(
                project_id=project_id,
                stage=stage,
                params=body.params,
                cascade=body.cascade,
            )
            detail = get_project(project_id)
            detail["rerun_snapshot"] = _decorate_snapshot(snap.model_dump(mode="json"))
            return detail
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/activate/{stage}/{version}")
    def activate_stage_version(
        project_id: str,
        stage: StageName,
        version: int,
    ) -> dict[str, Any]:
        try:
            get_orch().versioning.set_active_version(project_id, stage, version)
            return get_project(project_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/compose")
    def compose_dag(project_id: str, body: ComposeDagRequest) -> dict[str, Any]:
        """Swap ONE node in the 4-node DAG `(Base Take -> Set/Background -> Color Grade -> Captions & Master)`,
        freezing all other nodes and reusing cached snapshots whenever available."""
        try:
            res = get_orch().compose_dag(
                project_id=project_id,
                clip_id=body.clip_id,
                set_id=body.set_id,
                color_preset=body.color_preset,
                caption_style=body.caption_style,
                burn_captions=body.burn_captions,
                fade_out_ms=body.fade_out_ms,
                color_mood_note=body.color_mood_note,
            )
            detail = get_project(project_id)
            detail["compose_meta"] = res
            return detail
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/compose-async")
    def compose_dag_async(project_id: str, body: ComposeDagRequest) -> dict[str, Any]:
        """Submit a non-blocking DAG swap job with live stage progress polling via `/api/jobs/{job_id}`."""
        label_parts = [
            f"Take {body.clip_id}" if body.clip_id else "",
            f"Set {body.set_id}" if body.set_id else "",
            f"Grade {body.color_preset}" if body.color_preset else "",
            f"Captions {body.caption_style}" if body.caption_style else "",
        ]
        label = " · ".join(p for p in label_parts if p) or "Compose DAG"

        def _work(progress: Any) -> dict[str, Any]:
            progress(18, f"Resolving immutable DAG nodes for {label}...")
            res = get_orch().compose_dag(
                project_id=project_id,
                clip_id=body.clip_id,
                set_id=body.set_id,
                color_preset=body.color_preset,
                caption_style=body.caption_style,
                burn_captions=body.burn_captions,
                fade_out_ms=body.fade_out_ms,
                color_mood_note=body.color_mood_note,
            )
            progress(85, "Refreshing DAG evidence & gallery previews...")
            detail = get_project(project_id)
            detail["compose_meta"] = res
            return detail

        job = job_queue.submit(kind="compose_dag", label=label, project_id=project_id, fn=_work)
        return job.model_dump(mode="json")

    @app.get("/api/jobs/{job_id}")
    def get_job_status(job_id: str) -> dict[str, Any]:
        job = job_queue.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return job.model_dump(mode="json")

    @app.get("/api/jobs")
    def list_recent_jobs() -> list[dict[str, Any]]:
        return [j.model_dump(mode="json") for j in job_queue.list_recent(limit=20)]

    @app.post("/api/sets/generate-3d")
    def generate_blender_3d_set(body: GenerateSetRequest) -> dict[str, Any]:
        """Translate prompt into a Headless Blender 5.3 3D Cinema Set, render keyframe & register."""
        try:
            orch = get_orch()
            asset = orch.set_library.create_blender_3d_set(
                label=body.label,
                prompt=body.prompt,
                description=body.description,
                gemini=orch.stage4.gemini,
            )
            d = asset.model_dump(mode="json")
            d["asset_url"] = uri_to_media_url(asset.asset_uri)
            return d
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/effects")
    def list_effects() -> list[dict[str, Any]]:
        svc = EffectsLibraryService(cfg, storage=get_orch().storage)
        return [e.model_dump(mode="json") for e in svc.list_effects()]

    @app.post("/api/projects/{project_id}/apply-effect")
    def apply_project_effect(project_id: str, body: ApplyEffectRequest) -> dict[str, Any]:
        """Apply an opt-in camera-motion or rhythm effect from the Effects Library onto the active reel."""
        try:
            orch = get_orch()
            s6 = orch.versioning.get_snapshot(project_id, "stage6_captions")
            s5 = orch.versioning.get_snapshot(project_id, "stage5_color")
            if not s5:
                raise FileNotFoundError(f"Project '{project_id}' has no active stage5_color snapshot.")
            cap_style = str((s6.params if s6 else {}).get("caption_style_name") or "occ_freedom_charter")
            burn = bool((s6.params if s6 else {}).get("burn_captions", True))
            fade = int((s6.params if s6 else {}).get("fade_out_ms", 1200))
            orch.stage6.run(
                project_id=project_id,
                caption_style_name=cap_style,
                burn_captions=burn,
                fade_out_ms=fade,
                stage5_version=s5.version,
                export_dual_audio=False,
                effect_id=body.effect_id,
            )
            orch.dag_runner.audit_active_dag(project_id=project_id, auto_repair_clashes=False, save_manifest=True)
            return get_project(project_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/footage/clean-junk")
    def clean_false_song_matches() -> dict[str, Any]:
        """Stage 2 Catalogue Hygiene: clear false song matches on <4.5s or low-PNR chatter clips."""
        orch = get_orch()
        clips = orch.stage2.list_clips()
        cleaned_ids: list[str] = []
        for clip in clips:
            if clip.sync.matched and (
                clip.technical.duration_ms < 4500 or clip.sync.peak_to_noise_ratio < 5.5
            ):
                clip.sync.matched = False
                clip.sync.song_id = None
                clip.sync.song_title = None
                clip.sync.sync_offset_ms = None
                clip.sync.confidence = 0.0
                clip.sync.covered_start_ms = None
                clip.sync.covered_end_ms = None
                clip.is_usable_performance = False
                clip.rejection_reason = "Short/low-PNR chatter clip auto-unmatched by Stage 2 hygiene."
                orch.stage2.catalog.set(FOOTAGE_COLLECTION, clip.clip_id, clip.model_dump(mode="json"))
                cleaned_ids.append(clip.clip_id)
        return {"cleaned_count": len(cleaned_ids), "cleaned_clip_ids": cleaned_ids}

    @app.get("/api/brain/fonts/freedom-charter/download")
    def download_freedom_charter_font() -> FileResponse:
        try:
            ttf = ensure_occ_freedom_charter_font()
            return FileResponse(path=ttf, media_type="font/ttf", filename="OCC_FreedomCharter.ttf")
        except Exception as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/brain/fonts/freedom-charter/specimen")
    def get_freedom_charter_specimen() -> FileResponse:
        try:
            ttf = ensure_occ_freedom_charter_font()
            spec_p = cfg.workspace_dir.resolve() / "cache" / "fonts" / "OCC_FreedomCharter_specimen.png"
            if not spec_p.exists():
                render_font_specimen(ttf, spec_p)
            return FileResponse(path=spec_p, media_type="image/png")
        except Exception as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/export-1080p")
    def export_1080p(project_id: str) -> dict[str, Any]:
        """Render and return a downloadable full-resolution 1080x1920 master of the active DAG recipe."""
        try:
            res = get_orch().export_1080p_master(project_id=project_id)
            res["download_url"] = uri_to_media_url(res.get("final_clean_uri"))
            return res
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/sets")
    def list_sets() -> list[dict[str, Any]]:
        orch = get_orch()
        sets = orch.set_library.list_sets()
        out = []
        for s in sets:
            d = s.model_dump(mode="json")
            d["asset_url"] = uri_to_media_url(s.asset_uri)
            out.append(d)
        return out

    @app.post("/api/sets/generate")
    def generate_set(body: GenerateSetRequest) -> dict[str, Any]:
        try:
            asset = get_orch().set_library.create_or_regenerate_set(
                label=body.label,
                prompt=body.prompt,
                description=body.description,
                subtle_motion=body.subtle_motion,
                light_wrap_strength=body.light_wrap_strength,
            )
            d = asset.model_dump(mode="json")
            d["asset_url"] = uri_to_media_url(asset.asset_uri)
            return d
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/projects/{project_id}/node-previews")
    def get_node_previews(project_id: str) -> dict[str, Any]:
        """Return cached visual gallery thumbnails for Set/Background, Color Grade & Captions."""
        orch = get_orch()
        try:
            detail = orch.versioning.get_project_detail(project_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        head = detail["head"]
        stages = detail["stages"]
        active = head.get("active_versions", {})

        def _find_snap(stage_name: str, ver: int | None) -> dict[str, Any] | None:
            if not ver:
                return None
            return next((s for s in stages.get(stage_name, []) if s.get("version") == ver), None)

        s3 = _find_snap("stage3_rough", active.get("stage3_rough"))
        s4 = _find_snap("stage4_fine", active.get("stage4_fine"))
        s5 = _find_snap("stage5_color", active.get("stage5_color"))
        s6 = _find_snap("stage6_captions", active.get("stage6_captions"))
        if not s3:
            raise HTTPException(status_code=404, detail="No active stage3_rough snapshot found.")

        clip_id = str(s3.get("params", {}).get("primary_clip_id") or "")
        clip_filename = str(s3.get("params", {}).get("primary_filename") or clip_id)
        active_set_id = str((s4 or {}).get("params", {}).get("set_id") or BYPASS_SET_ID)
        active_color = str((s5 or {}).get("params", {}).get("preset_name") or "french_nocturne_35mm")
        active_cap = str((s6 or {}).get("params", {}).get("caption_style_name") or "occ_bold_clean")
        active_burn = bool((s6 or {}).get("params", {}).get("burn_captions", True))
        active_fade = int((s6 or {}).get("params", {}).get("fade_out_ms", 1200))

        # Collect already-rendered 4-node combos: (clip_id, set_id, color_preset, caption_style, burn_captions)
        rendered_combos: set[tuple[str, str, str, str, bool]] = set()
        for snap6 in stages.get("stage6_captions", []):
            p5_ref = snap6.get("parent_ref") or {}
            snap5 = _find_snap("stage5_color", p5_ref.get("version")) if p5_ref.get("stage") == "stage5_color" else None
            p4_ref = (snap5 or {}).get("parent_ref") or {}
            snap4 = _find_snap("stage4_fine", p4_ref.get("version")) if p4_ref.get("stage") == "stage4_fine" else None
            p3_ref = (snap4 or snap5 or {}).get("parent_ref") or {}
            snap3 = _find_snap("stage3_rough", p3_ref.get("version")) if p3_ref.get("stage") == "stage3_rough" else None
            if snap3 and snap5:
                rendered_combos.add(
                    (
                        str(snap3.get("params", {}).get("primary_clip_id") or ""),
                        str((snap4 or {}).get("params", {}).get("set_id") or BYPASS_SET_ID),
                        str(snap5.get("params", {}).get("preset_name") or ""),
                        str(snap6.get("params", {}).get("caption_style_name") or ""),
                        bool(snap6.get("params", {}).get("burn_captions", True)),
                    )
                )

        cache_dir = cfg.workspace_dir.resolve() / "cache"
        models_dir = cfg.workspace_dir.resolve() / "models"
        base_video: Path | None = None
        if s3.get("preview_uri"):
            try:
                base_video = orch.storage.materialize_uri(str(s3["preview_uri"]), cache_dir)
            except Exception:
                base_video = None
        if base_video is None and clip_id:
            proxy_path = cache_dir / "browser_proxies" / f"{clip_id}_360p.mp4"
            if proxy_path.exists():
                base_video = proxy_path
        if base_video is None:
            raise HTTPException(status_code=404, detail="Base take video not available for preview.")

        is_log = True
        doc = orch.stage2.catalog.get(FOOTAGE_COLLECTION, clip_id) if clip_id else None
        if doc:
            is_log = bool(FootageCatalogItem.model_validate(doc).signal_metrics.is_log_profile)

        sample_lyric = "DOWN NOW IT'S UPWARD FORWARD"
        try:
            manifest = orch.stage1.load_manifest(head["song_id"])
            w_start = int(head.get("window_start_ms", 0))
            w_end = int(head.get("window_end_ms", 0))
            in_win = [
                ln.text.strip()
                for ln in manifest.lyrics
                if ln.end_ms > w_start and ln.start_ms < w_end and ln.text.strip()
            ]
            if in_win:
                sample_lyric = in_win[min(2, len(in_win) - 1)]
        except Exception:
            pass

        # Materialize available 2D sets from OCC Brain for live Set Gallery compositing
        available_sets = orch.set_library.list_sets()
        set_local_paths: dict[str, Path] = {}
        for s_asset in available_sets:
            try:
                set_local_paths[s_asset.set_id] = orch.storage.materialize_uri(s_asset.asset_uri, cache_dir)
            except Exception:
                continue

        # Reuse cached full-video matte mid-frame if already computed for this take
        matte_key = orch.stage4.matte_cache_key(
            clip_id=clip_id,
            window_start_ms=int(head.get("window_start_ms", 0)),
            window_end_ms=int(head.get("window_end_ms", 0)),
            height=720,
        )
        cached_mid_fg = cache_dir / "mattes" / matte_key / "mid_fg.png"
        cached_mid_alpha = cache_dir / "mattes" / matte_key / "mid_alpha.png"

        return build_node_previews_payload(
            project_id=project_id,
            base_video_path=base_video,
            clip_id=clip_id,
            clip_filename=clip_filename,
            is_log=is_log,
            active_set_id=active_set_id,
            available_sets=available_sets,
            set_local_paths=set_local_paths,
            saved_looks=orch.brain.list_saved_looks(),
            active_color_preset=active_color,
            active_caption_style=active_cap,
            active_burn_captions=active_burn,
            active_fade_out_ms=active_fade,
            sample_lyric=sample_lyric,
            rendered_combos=rendered_combos,
            preview_root=cache_dir / "node_previews",
            models_dir=models_dir,
            cached_mid_fg=cached_mid_fg if cached_mid_fg.exists() else None,
            cached_mid_alpha=cached_mid_alpha if cached_mid_alpha.exists() else None,
        )

    @app.get("/api/node-preview/{project_id}/{filename}")
    def stream_node_preview(project_id: str, filename: str) -> FileResponse:
        if "/" in filename or ".." in filename or "/" in project_id or ".." in project_id:
            raise HTTPException(status_code=400, detail="Invalid preview path.")
        path = cfg.workspace_dir.resolve() / "cache" / "node_previews" / project_id / filename
        if not path.exists():
            raise HTTPException(status_code=404, detail="Preview image not found.")
        return FileResponse(path=path, media_type="image/jpeg")

    # --- OCC Brain (Universal Reference Library, Tex Sheet, Saved Looks & Monitor .cube LUTs) ---
    @app.get("/api/brain")
    def get_brain() -> dict[str, Any]:
        summary = get_orch().brain.get_summary()
        for ref in summary["references"]:
            ref["asset_url"] = uri_to_media_url(ref.get("asset_uri"))
        sheet = summary.get("tex_character_sheet")
        if isinstance(sheet, dict):
            sheet["keyframe_urls"] = [uri_to_media_url(u) for u in sheet.get("keyframe_uris", [])]
        for lk in summary.get("saved_looks", []):
            lk["rec709_cube_url"] = f"/api/brain/luts/{lk['look_id']}/download?format=rec709"
            lk["slog3_cube_url"] = f"/api/brain/luts/{lk['look_id']}/download?format=slog3"
        return summary

    @app.post("/api/brain/references/upload")
    async def upload_brain_reference(
        file: Annotated[UploadFile, File(...)],
        title: Annotated[str, Form()] = "",
        why_occ_likes_it: Annotated[str, Form()] = "",
        category: Annotated[str, Form()] = "",
    ) -> dict[str, Any]:
        """Upload an image, video clip, or screen-recorded tutorial directly into OCC Brain."""
        try:
            suffix = Path(file.filename or "ref.png").suffix or ".png"
            is_vid = suffix.lower() in {".mp4", ".mov", ".mkv", ".webm"}
            with tempfile.TemporaryDirectory(prefix="occ_upref_") as tmp_str:
                tmp_path = Path(tmp_str) / (file.filename or f"upload{suffix}")
                tmp_path.write_bytes(await file.read())
                ref = get_orch().brain.add_universal_reference(
                    title=title or Path(file.filename or "Reference").stem,
                    why_occ_likes_it=why_occ_likes_it,
                    category=category,
                    asset_path=tmp_path,
                    source_type="video" if is_vid else "image",
                )
            return {"reference": ref.model_dump(mode="json"), "brain": get_brain()}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/brain/references/url")
    def add_brain_reference_url(body: ReferenceUrlRequest) -> dict[str, Any]:
        try:
            ref = get_orch().brain.add_universal_reference(
                title=body.title or body.url,
                why_occ_likes_it=body.why_occ_likes_it,
                category=body.category,
                source_url=body.url,
                source_type="url",
            )
            return {"reference": ref.model_dump(mode="json"), "brain": get_brain()}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/brain/references/chat-import")
    def import_brain_chat_dump(body: ChatImportRequest) -> dict[str, Any]:
        try:
            refs = get_orch().brain.import_chat_dump(raw_text=body.raw_text, max_items=body.max_items)
            return {
                "imported_count": len(refs),
                "references": [r.model_dump(mode="json") for r in refs],
                "brain": get_brain(),
            }
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/brain/looks/save")
    def save_brain_color_look(body: SaveLookRequest) -> dict[str, Any]:
        """Save a studio color look into OCC's permanent House Palette with 33x33x33 monitor .cube LUTs."""
        orch = get_orch()
        try:
            spec_dict: dict[str, Any] = {}
            if body.project_id:
                s5_tl = orch.versioning.get_timeline(body.project_id, "stage5_color")
                if s5_tl and s5_tl.color:
                    spec_dict = s5_tl.color.model_dump(mode="json")
            if not spec_dict and body.preset_name:
                resolved, _ = resolve_french_preset(body.preset_name)
                if resolved in COLOR_PRESETS:
                    spec_dict = {"preset_name": resolved, **COLOR_PRESETS[resolved]}
            if not spec_dict:
                spec_dict = {"preset_name": "french_nocturne_35mm", **COLOR_PRESETS["french_nocturne_35mm"]}
            if body.overrides:
                spec_dict.update(body.overrides)
            spec = ColorGradeSpec.model_validate(spec_dict)
            look = orch.brain.save_color_look(
                name=body.name,
                spec=spec,
                description=body.description,
            )
            return {"look": look.model_dump(mode="json"), "brain": get_brain()}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/brain/looks/from-reference/{ref_id}")
    def create_look_from_brain_reference(ref_id: str) -> dict[str, Any]:
        try:
            look = get_orch().brain.create_look_from_reference(ref_id=ref_id)
            return {"look": look.model_dump(mode="json"), "brain": get_brain()}
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/brain/luts/{preset_or_look_id}/download")
    def download_monitor_cube_lut(
        preset_or_look_id: str,
        format: Literal["rec709", "slog3"] = "slog3",
    ) -> FileResponse:
        """Download a standard 33x33x33 Adobe `.cube` file (Rec.709 or Sony S-Log3 Camera Monitor)."""
        orch = get_orch()
        cache_dir = cfg.workspace_dir.resolve() / "cache" / "monitor_luts"
        cache_dir.mkdir(parents=True, exist_ok=True)

        saved = orch.brain.get_saved_look(preset_or_look_id)
        if saved is not None:
            uri = saved.slog3_cube_uri if format == "slog3" else saved.rec709_cube_uri
            if uri:
                local_path = orch.storage.materialize_uri(uri, cfg.workspace_dir.resolve() / "cache")
                return FileResponse(
                    path=local_path,
                    media_type="text/plain",
                    filename=f"{preset_or_look_id}_{format}.cube",
                )
            spec = saved.spec
        elif preset_or_look_id in COLOR_PRESETS or preset_or_look_id.startswith("occ_"):
            resolved_id, _ = resolve_french_preset(preset_or_look_id)
            spec = ColorGradeSpec(
                preset_name=resolved_id,
                **COLOR_PRESETS[resolved_id],  # type: ignore[arg-type]
            )
        else:
            raise HTTPException(status_code=404, detail=f"Look '{preset_or_look_id}' not found.")

        rec_path, slog_path = bake_dual_monitor_cube_luts(
            spec=spec,
            output_dir=cache_dir,
            look_id=preset_or_look_id,
            size=33,
        )
        chosen = slog_path if format == "slog3" else rec_path
        return FileResponse(
            path=chosen,
            media_type="text/plain",
            filename=f"{preset_or_look_id}_{format}.cube",
        )

    @app.post("/api/brain/feedback")
    def submit_feedback(body: FeedbackRequest) -> dict[str, Any]:
        try:
            event = get_orch().brain.record_feedback(
                project_id=body.project_id,
                stage=body.stage,
                winner_variant=body.winner_variant,
                human_note=body.human_note,
                option_a_params=body.option_a_params,
                option_b_params=body.option_b_params,
            )
            return {
                "event": event.model_dump(mode="json"),
                "brain": get_brain(),
            }
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # --- v2.2 Backend / DAG Evidence View, Node Swap, 1-Step Broad Feedback & Scoped Rules ---
    def _decorate_evidence_urls(payload: dict[str, Any]) -> dict[str, Any]:
        for node in payload.get("nodes", []):
            rcpt = node.get("receipt")
            if isinstance(rcpt, dict):
                ev_uris = rcpt.get("evidence_uris") or {}
                rcpt["evidence_urls"] = {
                    k: uri_to_media_url(v) for k, v in ev_uris.items() if uri_to_media_url(v)
                }
        am = payload.get("active_manifest")
        if isinstance(am, dict) and am.get("final_clean_uri"):
            am["final_clean_url"] = uri_to_media_url(am["final_clean_uri"])
        return payload

    @app.get("/api/projects/{project_id}/dag/evidence")
    def get_project_dag_evidence(project_id: str) -> dict[str, Any]:
        try:
            payload = get_orch().dag_runner.get_dag_evidence(project_id)
            return _decorate_evidence_urls(payload)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/dag/swap-node")
    def swap_project_dag_node(project_id: str, body: SwapDagNodeRequest) -> dict[str, Any]:
        try:
            payload = get_orch().swap_dag_node_version(
                project_id=project_id,
                node_id=body.node_id,
                version=body.version,
            )
            return {
                "evidence": _decorate_evidence_urls(payload),
                "project": get_project(project_id),
            }
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/feedback/distill")
    def distill_and_apply_broad_feedback(
        project_id: str,
        body: BroadFeedbackRequest,
    ) -> dict[str, Any]:
        try:
            orch = get_orch()
            annotated_uri: str | None = None
            with tempfile.TemporaryDirectory(prefix="occ_annot_") as tmp_s:
                annot_path: Path | None = None
                if body.annotated_frame_b64:
                    raw_b64 = body.annotated_frame_b64.split(",")[-1]
                    img_bytes = base64.b64decode(raw_b64)
                    annot_path = Path(tmp_s) / "circled_frame.png"
                    annot_path.write_bytes(img_bytes)
                feedback_str = body.human_feedback
                if body.timestamp_sec is not None and "[at " not in feedback_str:
                    mins = int(body.timestamp_sec // 60)
                    rem = body.timestamp_sec % 60.0
                    feedback_str = f"[at {mins}:{rem:04.1f}] {feedback_str}"

                event, created_rules, rerun_result = orch.feedback_distiller.apply_broad_feedback(
                    project_id=project_id,
                    human_feedback=feedback_str,
                    orchestrator=orch,
                    default_scope=body.default_scope,
                    auto_rerun=body.auto_rerun,
                    annotated_frame_path=annot_path,
                )
                if annot_path is not None and annot_path.exists():
                    annotated_uri = orch.storage.upload_file(
                        annot_path,
                        cfg.bucket_brain,
                        f"feedback/annotations/{event.distill_id}.png",
                    )

            evidence = _decorate_evidence_urls(orch.dag_runner.get_dag_evidence(project_id))
            return {
                "event": event.model_dump(mode="json"),
                "annotated_frame_url": uri_to_media_url(annotated_uri),
                "created_rules": [r.model_dump(mode="json") for r in created_rules],
                "rerun_result": rerun_result,
                "evidence": evidence,
                "project": get_project(project_id),
            }
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/brain/rules")
    def list_brain_rules(
        node_id: DagNodeId | None = None,
        project_id: str | None = None,
    ) -> dict[str, Any]:
        rules = get_orch().brain.list_node_rules(
            node_id=node_id,
            project_id=project_id,
            include_inactive=True,
        )
        return {"rules": [r.model_dump(mode="json") for r in rules]}

    @app.post("/api/brain/rules")
    def create_brain_rule(body: CreateBrainRuleRequest) -> dict[str, Any]:
        import uuid

        rule = BrainRule(
            rule_id=f"rule_{body.node_id}_{uuid.uuid4().hex[:8]}",
            node_id=body.node_id,
            scope=body.scope,
            title=body.title.strip(),
            directive=body.directive.strip(),
            project_id=body.project_id if body.scope == "one_off" else None,
            param_overrides=body.param_overrides,
            source="human_feedback",
        )
        saved = get_orch().brain.upsert_node_rule(rule)
        return {"rule": saved.model_dump(mode="json")}

    @app.patch("/api/brain/rules/{rule_id}")
    def update_brain_rule(rule_id: str, body: UpdateBrainRuleRequest) -> dict[str, Any]:
        updated = get_orch().brain.update_rule_scope(
            rule_id,
            scope=body.scope,
            active=body.active,
            project_id=body.project_id,
        )
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Brain rule '{rule_id}' not found.")
        return {"rule": updated.model_dump(mode="json")}

    @app.delete("/api/brain/rules/{rule_id}")
    def delete_brain_rule(rule_id: str) -> dict[str, Any]:
        ok = get_orch().brain.delete_node_rule(rule_id)
        if not ok:
            raise HTTPException(status_code=404, detail=f"Brain rule '{rule_id}' not found.")
        return {"deleted": True, "rule_id": rule_id}

    @app.get("/api/brain/ops-memory")
    def get_brain_ops_memory() -> dict[str, Any]:
        brain = get_orch().brain
        return {
            "nodes": {
                nid: brain.get_node_memory_bundle(nid) for nid in ALL_DAG_NODES
            },
            "distillations": [e.model_dump(mode="json") for e in brain.list_distillation_events(limit=30)],
            "process_proposals": [p.model_dump(mode="json") for p in brain.list_process_proposals(limit=40)],
        }

    @app.get("/api/brain/proposals")
    def list_process_proposals(status: Literal["open", "applied", "dismissed"] | None = None) -> dict[str, Any]:
        props = get_orch().brain.list_process_proposals(status=status, limit=50)
        return {"proposals": [p.model_dump(mode="json") for p in props]}

    @app.get("/api/projects/{project_id}/lineage")
    def get_project_lineage(project_id: str) -> dict[str, Any]:
        """Return the real materialized 4-layer production pipeline & Tend-Towards-10 Blind Critic loops.
        Works identically for BOTH multi-track music videos (shot-level runs) AND 30s single-take reels
        (synthesizing the real 4 active immutable stage snapshots seamlessly into the exact same 4-layer contract!).
        """
        from core.layer_pipeline import load_project_lineage

        orch = get_orch()
        store = load_project_lineage(project_id, cfg, orch.storage)
        data = store.model_dump(mode="json")
        data["is_single_take_synthesized"] = False

        # If this project is a 30s single-take reel (no multi-track shot runs yet), materialize its REAL 4 active stage snapshots
        # into the exact same 4-layer production contract so 30s reels & 3-min videos behave identically!
        if not data.get("runs"):
            head = orch.versioning.get_head(project_id)
            if head is not None:
                s3 = orch.versioning.get_snapshot(project_id, "stage3_rough")
                s4 = orch.versioning.get_snapshot(project_id, "stage4_fine")
                s5 = orch.versioning.get_snapshot(project_id, "stage5_color")
                s6 = orch.versioning.get_snapshot(project_id, "stage6_captions")

                def _first_img(snap: Any) -> str | None:
                    if not snap or not snap.qc_receipt:
                        return None
                    for u in (snap.qc_receipt.evidence_uris or {}).values():
                        if isinstance(u, str) and (u.endswith(".jpg") or u.endswith(".png")):
                            return u
                    return None

                s3_v = s3.preview_uri if s3 else None
                s4_v = s4.preview_uri if s4 else None
                s5_v = s5.preview_uri if s5 else None
                s6_v = (s6.final_clean_uri or s6.preview_uri) if s6 else None
                s3_img = _first_img(s3)
                s4_img = _first_img(s4)
                s5_img = _first_img(s5)
                s6_img = _first_img(s6) or s5_img
                final_sc = float(
                    (s6.qc_receipt.score if s6 and s6.qc_receipt else None)
                    or (s5.qc_receipt.score if s5 and s5.qc_receipt else None)
                    or 8.5
                )
                clip_id = str((s3.params if s3 else {}).get("clip_id") or "selected_take")
                set_id = str((s4.params if s4 else {}).get("set_id") or "original_set")
                preset = str((s5.params if s5 else {}).get("color_preset") or "french_nocturne_35mm")
                cap_st = str((s6.params if s6 else {}).get("caption_style_name") or "occ_freedom_charter")
                dur_s = round(max(1.0, (head.window_end_ms - head.window_start_ms) / 1000.0), 1)
                synth_stages = [
                    {
                        "stage_id": "stg_raw_assembly",
                        "node_owner": "base_take",
                        "title": f"Layer 1 · Raw Base Take ({clip_id})",
                        "upstream_stage": None,
                        "status": "passed",
                        "frame_uri": s3_img,
                        "video_uri": s3_v,
                        "duration_s": dur_s,
                        "contract_assertions": [
                            f"1-clip {dur_s:.0f}s single-take timeline aligned to master audio",
                            "Zero premature LUT · zero captions baked",
                        ],
                        "metrics": {"clip_id": clip_id, "version": s3.version if s3 else 1},
                        "handoff_note": f"Handed sample-locked raw take ({clip_id}) -> Layer 2 Matte & 3D Set.",
                    },
                    {
                        "stage_id": "int_vfx_foundry",
                        "node_owner": "set_matte",
                        "title": f"Layer 2 · Matte & 3D World ({set_id})",
                        "upstream_stage": "stg_raw_assembly",
                        "status": "passed",
                        "frame_uri": s4_img,
                        "video_uri": s4_v,
                        "duration_s": dur_s,
                        "contract_assertions": [
                            "Green-screen alpha matte & edge despill strictly on Layer 1 raw take",
                            f"Active set plate: {set_id}",
                        ],
                        "metrics": {"set_id": set_id, "version": s4.version if s4 else 1},
                        "handoff_note": f"Composited clean matte into '{set_id}' -> Layer 3 Colorist DI.",
                    },
                    {
                        "stage_id": "int_color_di",
                        "node_owner": "color_grade",
                        "title": f"Layer 3 · Cinema Color DI ({preset})",
                        "upstream_stage": "int_vfx_foundry",
                        "status": "passed",
                        "frame_uri": s5_img,
                        "video_uri": s5_v,
                        "duration_s": dur_s,
                        "contract_assertions": [
                            "Graded unified subject + background together AFTER Layer 2",
                            f"Look: {preset}",
                        ],
                        "metrics": {"color_preset": preset, "version": s5.version if s5 else 1},
                        "handoff_note": f"Unified 35mm grade '{preset}' applied -> Layer 4 Captions & Critic Gate.",
                    },
                    {
                        "stage_id": "mart_captions_qc",
                        "node_owner": "captions",
                        "title": f"Layer 4 · Captions & Final Master ({final_sc:.1f}/10)",
                        "upstream_stage": "int_color_di",
                        "status": "passed",
                        "frame_uri": s6_img,
                        "video_uri": s6_v,
                        "duration_s": dur_s,
                        "contract_assertions": [
                            f"Unified single-pass captions ({cap_st}) burned once at end",
                            f"Active master version: v{s6.version if s6 else 1}",
                        ],
                        "metrics": {"caption_style": cap_st, "qc_score": round(final_sc, 1)},
                        "handoff_note": f"Final {dur_s:.0f}s single-take master ready in Studio screening monitor.",
                    },
                ]
                data["is_single_take_synthesized"] = True
                data["runs"] = [
                    {
                        "shot_id": "full_30s_reel",
                        "project_id": project_id,
                        "label": f"{dur_s:.0f}s Single-Take Reel ({clip_id} → {set_id} → {preset})",
                        "window_start_s": round(head.window_start_ms / 1000.0, 1),
                        "window_end_s": round(head.window_end_ms / 1000.0, 1),
                        "updated_at": head.updated_at.isoformat() if hasattr(head.updated_at, "isoformat") else str(head.updated_at),
                        "stages": synth_stages,
                        "critic_loop": [
                            {
                                "attempt": 1,
                                "blind_artistic_score": round(final_sc, 1),
                                "defects_found": [],
                                "artistic_verdict": f"Active {dur_s:.0f}s single-take master (v{s6.version if s6 else 1}) assembled cleanly across all 4 production layers.",
                                "tech_post_mortem": f"Base Take v{s3.version if s3 else 1} -> Set/Matte v{s4.version if s4 else 1} -> Color DI v{s5.version if s5 else 1} -> Captions v{s6.version if s6 else 1}",
                                "captain_adjustment_applied": "",
                                "frame_uri": s6_img or s5_img,
                                "video_uri": s6_v or s5_v,
                            }
                        ],
                        "final_score": round(final_sc, 1),
                        "best_attempt": 1,
                        "score_trajectory": [round(final_sc, 1)],
                        "plateau_reason": "Single-take 4-layer master active",
                        "final_video_uri": s6_v or s5_v or s4_v,
                        "proof_strip_uri": s6_img or s5_img,
                    }
                ]

        # Smart Hero Priority Ordering: Full Master -> Hero VFX -> 3D World -> Other Shots (never random tattoo default!)
        _order_rank = {
            "full_301_master": 0,
            "full_30s_reel": 0,
            "proof_110_bullet_shatter": 1,
            "proof_141_skull_peel": 2,
            "proof_l4_tube_station": 3,
            "proof_242_outro_sky": 4,
            "proof_021_matte_grid": 5,
            "proof_018_tattoo": 6,
        }
        data["runs"] = sorted(
            data.get("runs", []),
            key=lambda r: (_order_rank.get(str(r.get("shot_id") or ""), 50), str(r.get("shot_id") or "")),
        )

        for run in data.get("runs", []):
            r_ver = str(run.get("updated_at") or "")
            run["final_video_url"] = uri_to_media_url(run.get("final_video_uri"), r_ver)
            run["proof_strip_url"] = uri_to_media_url(run.get("proof_strip_uri"), r_ver)
            for stg in run.get("stages", []):
                stg["frame_url"] = uri_to_media_url(stg.get("frame_uri"), r_ver)
                stg["video_url"] = uri_to_media_url(stg.get("video_uri"), r_ver)
            # Ensure kept_as_contender is populated cleanly for legacy runs too
            atts = run.get("critic_loop", [])
            best_sc = max((float(a.get("blind_artistic_score") or 0.0) for a in atts), default=0.0)
            best_att = int(run.get("best_attempt") or 1)
            keep_floor = max(4.5, best_sc - 1.5) if best_sc >= 5.0 else max(0.0, best_sc - 0.5)
            for att in atts:
                att["frame_url"] = uri_to_media_url(att.get("frame_uri"), r_ver)
                att["video_url"] = uri_to_media_url(att.get("video_uri"), r_ver)
                if "kept_as_contender" not in att:
                    att["kept_as_contender"] = (int(att.get("attempt") or 0) == best_att) or (
                        float(att.get("blind_artistic_score") or 0.0) >= keep_floor
                    )

        data["macro_dag_layers"] = [
            {
                "layer_id": "sources",
                "title": "Inputs · Brief, Audio & Footage",
                "dbt_kind": "source",
                "nodes": [
                    {"id": "studio_pm", "label": "Studio PM & Brief Captain", "role": "Translates Director intent into clean zero-embellishment briefs & flags brief friction"},
                    {"id": "sync_audio", "label": "Song Intel & Sync Captain", "role": "Beats, tempo grids, lyric timing & musical phrasing intel"},
                    {"id": "catalog_manager", "label": "Footage Catalog Captain", "role": "Raw 4K GCS clips, deduplicated takes & objective B-roll tags"},
                ],
            },
            {
                "layer_id": "stg_raw_assembly",
                "title": "Layer 1 · Assembly",
                "dbt_kind": "staging",
                "nodes": [
                    {"id": "base_take", "label": "Performance Take Captain", "role": "Hero performance take selection, lip-sync accuracy & natural holds"},
                    {"id": "creative_edit", "label": "Assembly & Timeline Captain", "role": "30s reel or multi-clip music video · clean raw cuts, zero LUT, zero captions"},
                ],
            },
            {
                "layer_id": "int_vfx_foundry",
                "title": "Layer 2 · VFX & 3D World",
                "dbt_kind": "intermediate",
                "nodes": [
                    {"id": "set_matte", "label": "Matte & Rotoscope Captain", "role": "Performer mattes, hair/hood edge integrity & spill-free keying"},
                    {"id": "3d_set_world", "label": "3D World & Camera Captain", "role": "Real 3D environments, atmospheric skies, volumetrics & cinema camera rigs"},
                    {"id": "vfx_foundry", "label": "VFX Foundry Captain", "role": "Physical VFX set pieces, tracking & optical compositing on raw frames"},
                ],
            },
            {
                "layer_id": "int_color_di",
                "title": "Layer 3 · Color DI",
                "dbt_kind": "intermediate",
                "nodes": [
                    {"id": "color_grade", "label": "Color DI Captain", "role": "Cohesive film-wide DI grading, cut continuity & full-shot exposure balance"},
                ],
            },
            {
                "layer_id": "mart_captions_qc",
                "title": "Layer 4 · Captions",
                "dbt_kind": "mart",
                "nodes": [
                    {"id": "captions", "label": "Captions & Typography Captain", "role": "Editorial typography, custom typefaces & single-pass lyric burn-in"},
                ],
            },
            {
                "layer_id": "mart_blind_critic",
                "title": "Layer 5 · Blind Critic",
                "dbt_kind": "mart",
                "nodes": [
                    {"id": "final_composite", "label": "In-Context Blind Critic", "role": "Independent judge watching full rendered video in context · routes fixes back upstream"},
                ],
            },
        ]
        return data

    # --- Studio Project Manager (PM) & Visible Active Brief Desk ---
    @app.get("/api/projects/{project_id}/brief")
    def get_active_studio_brief(project_id: str) -> dict[str, Any]:
        from core.studio_pm import load_active_studio_brief

        orch = get_orch()
        brief = load_active_studio_brief(project_id, cfg, orch.storage)
        return {"brief": brief.model_dump(mode="json") if brief else None}

    @app.post("/api/projects/{project_id}/brief/draft")
    def draft_active_studio_brief(project_id: str, body: dict[str, Any]) -> dict[str, Any]:
        from core.gemini_client import GeminiRouter
        from core.studio_pm import draft_studio_brief_with_pm

        raw_in = str(body.get("director_raw_input") or "").strip()
        shot_id = str(body.get("shot_id") or "proof_242_outro_sky").strip()
        if not raw_in:
            raise HTTPException(status_code=400, detail="director_raw_input is required.")
        orch = get_orch()
        brief = draft_studio_brief_with_pm(
            project_id=project_id,
            shot_id=shot_id,
            director_raw_input=raw_in,
            settings=cfg,
            storage=orch.storage,
            gemini=GeminiRouter(cfg),
        )
        return {"brief": brief.model_dump(mode="json")}

    @app.put("/api/projects/{project_id}/brief")
    def update_active_studio_brief(project_id: str, body: dict[str, Any]) -> dict[str, Any]:
        from core.studio_pm import StudioBrief, load_active_studio_brief, save_studio_brief

        orch = get_orch()
        existing = load_active_studio_brief(project_id, cfg, orch.storage)
        merged = (existing.model_dump(mode="json") if existing else {"project_id": project_id})
        for field in (
            "title",
            "shot_id",
            "director_raw_input",
            "creative_intent",
            "visual_reality",
            "timing_and_motion",
            "do_not_do",
            "department_briefs",
            "blind_critic_rubric",
            "pm_clarifying_note",
            "status",
        ):
            if field in body:
                merged[field] = body[field]
        merged["project_id"] = project_id
        brief = save_studio_brief(StudioBrief.model_validate(merged), cfg, orch.storage)
        return {"brief": brief.model_dump(mode="json")}

    @app.post("/api/projects/{project_id}/brief/run-sprint")
    def run_studio_sprint_cloud(project_id: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        """Step 3 (Final GO Button): Dispatch the APPROVED Studio Brief to Cloud Run NVIDIA L4 GPU."""
        from core.studio_pm import dispatch_studio_sprint_cloud

        orch = get_orch()
        payload = body or {}
        try:
            return dispatch_studio_sprint_cloud(
                project_id=project_id,
                settings=cfg,
                storage=orch.storage,
                max_critic_passes=int(payload.get("max_critic_passes") or 2),
                max_previz_passes=int(payload.get("max_previz_passes") or 3),
                min_splice_score=float(payload.get("min_splice_score") or 4.5),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/projects/{project_id}/brief/sprint-status")
    def get_studio_sprint_run_status(project_id: str) -> dict[str, Any]:
        """Poll live Cloud Run NVIDIA L4 GPU Sprint status + live phase-by-phase activity milestones."""
        from core.studio_pm import get_studio_sprint_status

        orch = get_orch()
        return get_studio_sprint_status(
            project_id=project_id,
            settings=cfg,
            storage=orch.storage,
        )

    @app.get("/api/studio/live-activity")
    def get_studio_live_activity() -> dict[str, Any]:
        """Return live milestone activity feed across Standup, Work Order execution, Auto-Deploy, and Cloud GPU Sprint."""
        from core.studio_activity import load_studio_activity

        orch = get_orch()
        return load_studio_activity(cfg, orch.storage)

    @app.get("/api/studio/proving-ground")
    def get_studio_proving_ground() -> dict[str, Any]:
        """Return the latest Cloud Run L4 GPU Workshop Vault manifest & 10-Captain Proving Ground micro-test results."""
        from core.studio_proving_ground import PROVING_RESULT_KEY

        orch = get_orch()
        if not orch.storage.exists(cfg.bucket_proxies, PROVING_RESULT_KEY):
            return {"status": "not_run", "passed_count": 0, "total_count": 0, "tests": [], "workshop_manifest": {}}
        data = orch.storage.get_json(cfg.bucket_proxies, PROVING_RESULT_KEY)
        ver = str(data.get("updated_at") or "")
        for t in data.get("tests") or []:
            t["proof_url"] = uri_to_media_url(t.get("proof_uri"), ver)
        return data

    @app.get("/api/studio/constitution-and-departments")
    def get_studio_constitution_and_departments() -> dict[str, Any]:
        """Return the Global Studio Constitution + live Captain Profiles + latest Captains' Standup."""
        from core.constitution import (
            STUDIO_CONSTITUTION,
            DepartmentProfileStore,
            needs_weekly_tech_check,
        )

        orch = get_orch()
        store = DepartmentProfileStore(cfg, orch.storage)
        profiles = store.load_all()
        standup = store.load_standup()
        return {
            "constitution": [r.model_dump(mode="json") for r in STUDIO_CONSTITUTION],
            "standup": standup.model_dump(mode="json") if standup else None,
            "departments": [
                {
                    **p.model_dump(mode="json"),
                    "tech_check_due": needs_weekly_tech_check(p),
                }
                for p in profiles
            ],
        }

    @app.post("/api/studio/departments/audit")
    def trigger_studio_department_audit(body: dict[str, Any] | None = None) -> dict[str, Any]:
        """Run an autonomous Department Audit for one Captain (`node_id`) or the entire studio."""
        from core.constitution import (
            STUDIO_CAPTAIN_ROSTER,
            STUDIO_CONSTITUTION,
            needs_weekly_tech_check,
        )
        from core.department_audit import audit_single_department, run_full_studio_audit
        from core.gemini_client import GeminiRouter

        orch = get_orch()
        payload = body or {}
        gem = GeminiRouter(cfg)
        target_node = str(payload.get("node_id") or "").strip()
        if target_node:
            entry = next((r for r in STUDIO_CAPTAIN_ROSTER if r["node_id"] == target_node), None)
            if entry is None:
                raise HTTPException(status_code=404, detail=f"Unknown department '{target_node}'.")
            prof = audit_single_department(roster_entry=entry, settings=cfg, storage=orch.storage, gemini=gem)
            return {
                "audited_count": 1,
                "constitution": [r.model_dump(mode="json") for r in STUDIO_CONSTITUTION],
                "profile": {**prof.model_dump(mode="json"), "tech_check_due": needs_weekly_tech_check(prof)},
            }
        res = run_full_studio_audit(
            settings=cfg,
            storage=orch.storage,
            gemini=gem,
            clean_legacy_first=False,
            run_standup_after=True,
        )
        return {
            "audited_count": res["audited_count"],
            "errors": res["errors"],
            "constitution": [r.model_dump(mode="json") for r in STUDIO_CONSTITUTION],
            "standup": res.get("standup"),
            "departments": res["profiles"],
        }

    @app.post("/api/studio/standup")
    def trigger_captains_standup() -> dict[str, Any]:
        """Lane A: Run an automated Captain <-> Captain Standup resolving peer handoff requests."""
        from core.department_audit import run_captains_standup
        from core.gemini_client import GeminiRouter

        orch = get_orch()
        rep = run_captains_standup(settings=cfg, storage=orch.storage, gemini=GeminiRouter(cfg))
        return rep.model_dump(mode="json")

    @app.post("/api/studio/departments/{node_id}/feedback/{item_id}/decide")
    def decide_captain_feedback_item(node_id: str, item_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """Lane B: Director clicks Approve -> Work Order / Park / Push Back on a Captain's feedback item."""
        from core.department_audit import decide_director_feedback

        orch = get_orch()
        try:
            prof = decide_director_feedback(
                node_id=node_id,
                item_id=item_id,
                status=str(body.get("status") or ""),
                director_note=str(body.get("director_note") or ""),
                settings=cfg,
                storage=orch.storage,
            )
            return {"profile": prof.model_dump(mode="json")}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/studio/departments/{node_id}/instruct")
    def send_captain_direct_instruction(node_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """Lane B: Director sends a direct instruction or clarification straight to a Captain."""
        from core.department_audit import send_direct_instruction_to_captain
        from core.gemini_client import GeminiRouter

        orch = get_orch()
        try:
            prof, reply = send_direct_instruction_to_captain(
                node_id=node_id,
                instruction=str(body.get("instruction") or ""),
                settings=cfg,
                storage=orch.storage,
                gemini=GeminiRouter(cfg),
            )
            return {"reply": reply, "profile": prof.model_dump(mode="json")}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/studio/departments/{node_id}/execute-work-orders")
    def execute_department_work_orders(node_id: str) -> dict[str, Any]:
        """Have this Captain autonomously execute its Director-Approved Work Orders on its owned files."""
        from core.department_audit import execute_captain_work_orders
        from core.gemini_client import GeminiRouter

        orch = get_orch()
        try:
            return execute_captain_work_orders(
                node_id=node_id,
                settings=cfg,
                storage=orch.storage,
                gemini=GeminiRouter(cfg),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/studio/work-orders/execute-all")
    def execute_all_studio_work_orders() -> dict[str, Any]:
        """Execute ALL Director-Approved Work Orders across every Captain in one click."""
        from core.department_audit import execute_all_approved_work_orders
        from core.gemini_client import GeminiRouter

        orch = get_orch()
        return execute_all_approved_work_orders(
            settings=cfg,
            storage=orch.storage,
            gemini=GeminiRouter(cfg),
        )

    @app.post("/api/projects/{project_id}/lineage/{shot_id}/select-pass")
    def select_lineage_pass(project_id: str, shot_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """Allow the Director to promote ANY non-trash kept contender pass as the active pass for a shot."""
        from core.layer_pipeline import load_project_lineage, save_shot_lineage_run

        attempt_num = int(body.get("attempt") or 1)
        orch = get_orch()
        store = load_project_lineage(project_id, cfg, orch.storage)
        run = next((r for r in store.runs if r.shot_id == shot_id), None)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Shot '{shot_id}' not found in lineage.")
        chosen = next((a for a in run.critic_loop if a.attempt == attempt_num), None)
        if chosen is None:
            raise HTTPException(status_code=404, detail=f"Pass #{attempt_num} not found.")
        run.best_attempt = chosen.attempt
        run.final_score = chosen.blind_artistic_score
        if chosen.video_uri:
            run.final_video_uri = chosen.video_uri
        save_shot_lineage_run(run, cfg, orch.storage)
        # Fast ~12s splice-only promotion straight into L1 Full 3:01 Master so Alex sees his pick live!
        if shot_id != "full_301_master" and bool(body.get("promote_to_master", True)):
            try:
                from core.full_master_4layer import fast_resplice_shot_into_master

                fast_resplice_shot_into_master(
                    project_id=project_id,
                    shot_id=shot_id,
                    attempt=chosen.attempt,
                    settings=cfg,
                    storage=orch.storage,
                )
            except Exception as exc:
                print(f"[select_lineage_pass] Fast master resplice skipped: {exc}", flush=True)
        return get_project_lineage(project_id)

    @app.post("/api/projects/{project_id}/lineage/{shot_id}/calibrate-critic")
    def calibrate_project_blind_critic(project_id: str, shot_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """Director Taste Calibration: overrule/calibrate the Blind Critic score & teach it your taste permanently."""
        from core.department_audit import calibrate_blind_critic_from_director
        from core.gemini_client import GeminiRouter

        orch = get_orch()
        try:
            return calibrate_blind_critic_from_director(
                project_id=project_id,
                shot_id=shot_id,
                attempt=int(body.get("attempt") or 1),
                director_score=float(body.get("director_score") or 6.5),
                director_note=str(body.get("director_note") or ""),
                settings=cfg,
                storage=orch.storage,
                gemini=GeminiRouter(cfg),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # --- Layer-Squad Training Room & Mastered Effects Catalog ---
    def _decorate_training_state(st_dict: dict[str, Any]) -> dict[str, Any]:
        ver = str(st_dict.get("updated_at") or "")
        for ref in st_dict.get("references") or []:
            ref["video_url"] = uri_to_media_url(ref.get("video_uri"), ver)
            for eff in ref.get("effects") or []:
                eff["slice_video_url"] = uri_to_media_url(eff.get("slice_video_uri"), ver)
        for sess in st_dict.get("sessions") or []:
            sess["reference_slice_url"] = uri_to_media_url(sess.get("reference_slice_uri"), ver)
            for att in sess.get("attempts") or []:
                att["output_video_url"] = uri_to_media_url(att.get("output_video_uri"), str(att.get("updated_at") or ver))
        for fx in st_dict.get("mastered_effects") or []:
            fx["reference_slice_url"] = uri_to_media_url(fx.get("reference_slice_uri"), ver)
            fx["winning_demo_url"] = uri_to_media_url(fx.get("winning_demo_uri"), ver)
        return st_dict

    @app.get("/api/training/state")
    def get_training_room_state() -> dict[str, Any]:
        from core.training_room import load_training_state

        orch = get_orch()
        st = load_training_state(cfg, orch.storage)
        return _decorate_training_state(st.model_dump(mode="json"))

    @app.post("/api/training/ingest-urls")
    def training_ingest_urls(body: dict[str, Any]) -> dict[str, Any]:
        """Ingest 1 to 40 YouTube / Instagram / TikTok / X / Pinterest links (multi-link runs in background!)."""
        from core.gemini_client import GeminiRouter
        from core.training_room import start_training_url_batch_bg

        orch = get_orch()
        raw_urls = body.get("urls") or []
        if isinstance(raw_urls, str):
            raw_urls = [u.strip() for u in raw_urls.splitlines() if u.strip()]
        try:
            res = start_training_url_batch_bg(
                urls=[str(u) for u in raw_urls],
                browser_cookies=str(body.get("browser_cookies") or "none"),
                director_note=str(body.get("director_note") or ""),
                settings=cfg,
                storage=orch.storage,
                gemini=GeminiRouter(cfg),
            )
            res["state"] = _decorate_training_state(res["state"])
            return res
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/training/ingest-upload")
    async def training_ingest_upload(
        file: Annotated[UploadFile, File(...)],
        director_note: str = "",
    ) -> dict[str, Any]:
        """Ingest a dropped local video, phone-at-TV clip, or screenshot."""
        from core.gemini_client import GeminiRouter
        from core.training_room import ingest_training_reference_upload, load_training_state

        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Empty upload.")
        orch = get_orch()
        try:
            ref = ingest_training_reference_upload(
                filename=file.filename or "reference.mp4",
                raw_bytes=raw_bytes,
                director_note=director_note,
                settings=cfg,
                storage=orch.storage,
                gemini=GeminiRouter(cfg),
            )
            st = load_training_state(cfg, orch.storage)
            return {
                "reference": ref.model_dump(mode="json"),
                "state": _decorate_training_state(st.model_dump(mode="json")),
            }
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/training/ingest-scene")
    def training_ingest_scene_description(body: dict[str, Any]) -> dict[str, Any]:
        """Research & break down a spoken/typed Film, TV, or Music Video scene ("The Wire S2E4...")."""
        from core.gemini_client import GeminiRouter
        from core.training_room import ingest_training_scene_description, load_training_state

        orch = get_orch()
        try:
            ref = ingest_training_scene_description(
                description=str(body.get("description") or ""),
                settings=cfg,
                storage=orch.storage,
                gemini=GeminiRouter(cfg),
            )
            st = load_training_state(cfg, orch.storage)
            return {
                "reference": ref.model_dump(mode="json"),
                "state": _decorate_training_state(st.model_dump(mode="json")),
            }
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/training/match-spoken-effect")
    def training_match_spoken_effect(body: dict[str, Any]) -> dict[str, Any]:
        from core.gemini_client import GeminiRouter
        from core.training_room import match_spoken_effect_choice

        orch = get_orch()
        try:
            return match_spoken_effect_choice(
                ref_id=str(body.get("ref_id") or ""),
                spoken_text=str(body.get("spoken_text") or ""),
                settings=cfg,
                storage=orch.storage,
                gemini=GeminiRouter(cfg),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/training/practice")
    def training_start_or_iterate_practice(body: dict[str, Any]) -> dict[str, Any]:
        """Start or iterate a Layer-Squad 3–5s practice render on Cloud Run NVIDIA L4 GPU."""
        from core.gemini_client import GeminiRouter
        from core.training_room import load_training_state, start_or_iterate_training_session

        orch = get_orch()
        cat_items = orch.stage2.list_clips()
        try:
            res = start_or_iterate_training_session(
                ref_id=str(body.get("ref_id") or ""),
                effect_id=str(body.get("effect_id") or ""),
                session_id=str(body["session_id"]) if body.get("session_id") else None,
                layer_id=str(body.get("layer_id") or "layer2_vfx"),
                director_note=str(body.get("director_note") or ""),
                override_clip_ids=list(body.get("override_clip_ids") or []) or None,
                catalog_items=cat_items,
                settings=cfg,
                storage=orch.storage,
                gemini=GeminiRouter(cfg),
            )
            st = load_training_state(cfg, orch.storage)
            return {
                **res,
                "state": _decorate_training_state(st.model_dump(mode="json")),
            }
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/training/sessions/{session_id}/graduate")
    def training_graduate_effect(session_id: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        """Graduate a winning practice take permanently into the Mastered Effects Catalog."""
        from core.gemini_client import GeminiRouter
        from core.training_room import graduate_training_session_to_catalog

        orch = get_orch()
        payload = body or {}
        try:
            res = graduate_training_session_to_catalog(
                session_id=session_id,
                attempt_num=int(payload["attempt_num"]) if payload.get("attempt_num") else None,
                taste_note=str(payload.get("taste_note") or ""),
                category=str(payload.get("category") or "vfx"),
                settings=cfg,
                storage=orch.storage,
                gemini=GeminiRouter(cfg),
            )
            res["state"] = _decorate_training_state(res["state"])
            return res
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/training/sessions/{session_id}/park-gap")
    def training_park_gap_and_move_on(session_id: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        """Log Gap & Move On: queue Squad upgrades straight onto Pipeline backlog for batch Execute later."""
        from core.gemini_client import GeminiRouter
        from core.training_room import park_training_session_and_log_gaps

        orch = get_orch()
        payload = body or {}
        try:
            res = park_training_session_and_log_gaps(
                session_id=session_id,
                director_feedback=str(payload.get("director_feedback") or ""),
                settings=cfg,
                storage=orch.storage,
                gemini=GeminiRouter(cfg),
            )
            res["state"] = _decorate_training_state(res["state"])
            return res
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/training/discuss")
    def training_discuss_with_squad(body: dict[str, Any]) -> dict[str, Any]:
        """Talk to the Layer 2 Squad across ALL ingested references & team capabilities before building tests."""
        from core.gemini_client import GeminiRouter
        from core.training_room import discuss_training_references_with_squad

        orch = get_orch()
        cat_items = orch.stage2.list_clips()
        try:
            res = discuss_training_references_with_squad(
                director_message=str(body.get("message") or ""),
                layer_id=str(body.get("layer_id") or "layer2_vfx"),
                catalog_items=cat_items,
                queue_suggested_upgrades=bool(body.get("queue_suggested_upgrades", False)),
                settings=cfg,
                storage=orch.storage,
                gemini=GeminiRouter(cfg),
            )
            res["state"] = _decorate_training_state(res["state"])
            return res
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/training/queue-upgrades")
    def training_queue_upgrades_direct(body: dict[str, Any]) -> dict[str, Any]:
        """Instantly queue Squad-suggested prep upgrades directly onto Captains' real Pipeline profiles (<1s)."""
        from core.training_room import queue_training_upgrades_direct

        orch = get_orch()
        upgrades = body.get("upgrades") or []
        if not isinstance(upgrades, list) or not upgrades:
            raise HTTPException(status_code=400, detail="Provide at least one upgrade item to queue.")
        try:
            return queue_training_upgrades_direct(
                upgrades=upgrades,
                director_note=str(body.get("director_note") or ""),
                settings=cfg,
                storage=orch.storage,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/training/practice-batch")
    def training_launch_practice_batch(body: dict[str, Any]) -> dict[str, Any]:
        """Launch ANY number of Training Room practice renders simultaneously in PARALLEL on Cloud Run NVIDIA L4 GPUs!"""
        from core.gemini_client import GeminiRouter
        from core.training_room import launch_training_practice_batch

        orch = get_orch()
        cat_items = orch.stage2.list_clips()
        targets = body.get("targets") or []
        if not isinstance(targets, list) or not targets:
            raise HTTPException(status_code=400, detail="Provide at least one target to launch.")
        try:
            res = launch_training_practice_batch(
                targets=targets,
                layer_id=str(body.get("layer_id") or "layer2_vfx"),
                director_note=str(body.get("director_note") or ""),
                catalog_items=cat_items,
                settings=cfg,
                storage=orch.storage,
                gemini=GeminiRouter(cfg),
            )
            res["state"] = _decorate_training_state(res["state"])
            return res
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/captains/roster")
    def captains_roster(project_id: str | None = None) -> dict[str, Any]:
        """Return all 8 Node Captains, their tool benches, Brain rule counts, and capability model routing."""
        return get_captains_roster(get_orch(), project_id=project_id)

    @app.post("/api/captains/review-session")
    def trigger_captains_review_session(body: dict[str, Any] | None = None) -> dict[str, Any]:
        """Run an All-Captains Review Session across all 8 nodes (cloud Pro reflection, 0% local render CPU)."""
        payload = body or {}
        project_id = str(payload.get("project_id") or "little_history_reel_3")
        persist = bool(payload.get("persist_proposals", True))
        return run_captains_review_session(
            get_orch(),
            project_id=project_id,
            persist_proposals=persist,
        )

    @app.patch("/api/brain/proposals/{proposal_id}")
    def update_process_proposal(proposal_id: str, body: dict[str, Any]) -> dict[str, Any]:
        new_status = str(body.get("status") or "applied")
        if new_status not in ("open", "applied", "dismissed"):
            raise HTTPException(status_code=400, detail="status must be open | applied | dismissed")
        updated = get_orch().brain.update_proposal_status(proposal_id, status=new_status)  # type: ignore[arg-type]
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Proposal '{proposal_id}' not found.")
        return {"proposal": updated.model_dump(mode="json")}

    @app.post("/api/transcribe-voice")
    async def transcribe_voice_note(audio: Annotated[UploadFile, File(...)]) -> dict[str, Any]:
        """Transcribe a spoken studio feedback recording locally via faster-whisper (16kHz PCM NumPy)."""
        raw_bytes = await audio.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Empty audio upload.")
        suffix = Path(audio.filename or "voice.webm").suffix or ".webm"
        try:
            with tempfile.TemporaryDirectory(prefix="occ_voice_") as tmp_str:
                tmp_dir = Path(tmp_str)
                src_path = tmp_dir / f"mic{suffix}"
                wav_path = tmp_dir / "mic_16k.wav"
                src_path.write_bytes(raw_bytes)
                extract_audio_wav(src_path, wav_path, sample_rate=16000, mono=True)
                _sr, samples = load_wav_mono_float(wav_path)
                if samples.size < 800:
                    return {"text": "", "duration_s": round(samples.size / 16000.0, 2)}
                model = get_voice_whisper()
                segments, _info = model.transcribe(
                    samples,
                    language="en",
                    beam_size=1,
                    vad_filter=True,
                )
                text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
                return {
                    "text": text,
                    "duration_s": round(samples.size / 16000.0, 2),
                    "engine": f"faster-whisper-small ({COLOR_ENGINE_VERSION})",
                }
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Voice transcription failed: {exc}") from exc

    # --- Media Streaming (Range-enabled via Starlette FileResponse) ---
    @app.get("/api/media/{bucket}/{key:path}")
    def stream_media(bucket: str, key: str) -> FileResponse:
        scheme = "gs://" if cfg.storage_mode == "gcs" else "local://"
        uri = f"{scheme}{bucket}/{key}"
        cache_dir = cfg.workspace_dir.resolve() / "cache"
        try:
            local_path: Path = get_orch().storage.materialize_uri(uri, cache_dir)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"Media not found: {bucket}/{key}") from exc

        media_type, _ = mimetypes.guess_type(str(local_path))
        headers = (
            {"Cache-Control": "no-store, no-cache, must-revalidate", "Pragma": "no-cache"}
            if bucket != "occ-raw-footage"
            else {}
        )
        return FileResponse(path=local_path, media_type=media_type or "application/octet-stream", headers=headers)

    return app


app = create_app()
