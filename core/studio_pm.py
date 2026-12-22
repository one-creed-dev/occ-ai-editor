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

import hashlib
import json
import os
import re
import subprocess
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from core.config import OCCSettings
from core.gemini_client import GeminiRouter
from core.storage import StorageBackend
from core.studio_activity import load_studio_activity, record_studio_activity

BriefStatus = Literal["draft", "approved", "dispatched"]
REPO_ROOT = Path(__file__).resolve().parent.parent
GCP_ACCOUNT = os.environ.get("OCC_GCP_ACCOUNT", "96apowell@gmail.com")
GCP_PROJECT = os.environ.get("OCC_GCP_PROJECT", "occ-ai-517417")
GPU_JOB_NAME = os.environ.get("OCC_GPU_JOB_NAME", "occ-ai-gpu-worker")
GPU_JOB_REGION = os.environ.get("OCC_GPU_JOB_REGION", "europe-west4")
GPU_IMAGE_URI = "europe-west2-docker.pkg.dev/occ-ai-517417/occ-containers/occ-ai-gpu-worker:latest"
GPU_DEPLOY_STATE_KEY = "studio/gpu_image_deploy_state.json"
_SPRINT_LAUNCH_LOCK = threading.Lock()
_SPRINT_LAUNCH_ACTIVE = False


# Known shot configurations so the Studio PM can dispatch any approved brief cleanly to Cloud Run L4 GPU
SHOT_SPRINT_PRESETS: dict[str, dict[str, Any]] = {
    "proof_242_outro_sky": {
        "window_start_s": 161.958,
        "window_end_s": 180.042,
        "raw_clip_uri": "gs://occ-raw-footage/archive/tex_drive/Performance/C0666.MP4",
        "raw_source_in_s": 25.446,
        "available_sky_plate_uris": {
            "procedural_3d_volumetric_reference": "gs://occ-proxies-and-intermediates/creative_edit/little_history_reel_3/sky_catalog/moonless_soft_cloud_canopy.jpg"
        },
        "lyric_context": "But let me clear out your loft... Keep it real... Trappin wont make me a mill -> @ONLYONETEX",
        "vdb_cloud_uri": "gs://occ-proxies-and-intermediates/studio_workshop/vdb/wdas_cloud_quarter.vdb",
    }
}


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
    last_execution_name: str = ""
    last_dispatched_at: str = ""
    last_job_uri: str = ""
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
    """Have the Studio Project Manager (`studio_pm` Captain) draft OR refine the active Studio Brief from Alex's raw words,
    while reading its own cumulative translation learnings and logging honest brief-quality feedback back onto its Captain card.
    """
    prev = load_active_studio_brief(project_id, settings, storage)

    # Load Studio PM Captain's own persistent memory & Director instructions so it improves every time Alex gives feedback!
    pm_memory_ctx = ""
    pm_prof = None
    pm_store = None
    try:
        from core.constitution import DepartmentProfileStore

        pm_store = DepartmentProfileStore(settings, storage)
        pm_prof = pm_store.load("studio_pm")
        if pm_prof is not None:
            p_lines = "\n".join(f"  - {p}" for p in (pm_prof.principles_and_learnings or [])) or "  - (None yet)"
            d_lines = "\n".join(f"  - {d}" for d in (pm_prof.direct_instructions_from_director or [])) or "  - (None yet)"
            pm_memory_ctx = (
                "YOUR OWN CUMULATIVE BRIEF-TRANSLATION LEARNINGS (OBEY THESE!):\n"
                f"{p_lines}\n"
                "DIRECT INSTRUCTIONS FROM DIRECTOR ALEX:\n"
                f"{d_lines}\n\n"
            )
    except Exception:
        pass

    # Also load the Studio's Mastered Effects Catalog from Training Room so PM & Captains know every graduated effect!
    mastered_ctx = ""
    try:
        from core.training_room import load_training_state

        tr_state = load_training_state(settings, storage)
        if tr_state.mastered_effects:
            fx_lines = "\n".join(
                f"  - {fx.name} ({', '.join(fx.required_captains)}): {fx.summary}"
                + (f" | Taste: {'; '.join(fx.taste_notes[-2:])}" if fx.taste_notes else "")
                for fx in tr_state.mastered_effects[:20]
            )
            mastered_ctx = (
                "STUDIO MASTERED EFFECTS CATALOG (PROVEN EFFECTS ALEX & TEX GRADUATED IN THE TRAINING ROOM — "
                "REFERENCE THESE BY NAME WHENEVER THE DIRECTOR ASKS FOR ONE OF THEM!):\n"
                f"{fx_lines}\n\n"
            )
    except Exception:
        pass

    prev_ctx = (
        f"CURRENT ACTIVE BRIEF ON SCREEN (if the Director is saying 'this looks good, just change X to Y' or refining/tweaking it, "
        f"KEEP everything they didn't ask to change and apply ONLY their requested updates! If they are clearly briefing a completely new shot, draft fresh):\n"
        f"{json.dumps(prev.model_dump(mode='json'), indent=2)}\n\n"
        if prev is not None
        else "(No prior brief yet — draft a fresh clean brief.)\n\n"
    )
    prompt = (
        "You are the **Studio PM & Brief Captain (`studio_pm`)** at One Creed Collective Studio.\n"
        "Your #1 job is to translate Director Alex's raw, natural human direction into a crystal-clear, "
        "plain-English **Studio Brief** that all Department Captains and the Blind Critic will execute — AND "
        "reflect honestly on how well you translated Alex's words (including flagging if any part of the brief "
        "is still vague, contradictory, or missing a reference that could make the shot hard for the Captains!).\n\n"
        "SACRED PM ANTI-EMBELLISHMENT LAW (VIOLATING THIS IS A FIRING OFFENSE!):\n"
        "1. NEVER invent dramatic effects, 'sweeping volumetric cloudscapes', storms, or cinema buzzwords the Director did NOT ask for!\n"
        "2. If the Director asks for something simple, quiet, subtle, or realistic (like a regular English night sky), KEEP IT SIMPLE, QUIET, SUBTLE, AND REALISTIC!\n"
        "3. Preserve the Director's exact intent and vibe faithfully. Your `blind_critic_rubric` MUST tell the Blind Critic to grade STRICTLY against what the Director actually wanted (e.g., if the Director wants a calm dark night sky, explicitly FORBID the Blind Critic from penalizing dark sky as 'empty' or demanding dramatic clouds!).\n"
        "4. Only assign departments that are actually needed for this shot (`3d_set_world`, `color_grade`, `captions`, `final_composite`, etc.). Keep every line crisp, concrete, and jargon-free.\n\n"
        f"{pm_memory_ctx}"
        f"{mastered_ctx}"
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
        '  "pm_clarifying_note": "Optional 1-sentence confirmation of what you updated (or empty string)",\n'
        '  "translation_learning": "Optional 1-sentence general principle you learned about translating Director Alex cleanly (or empty string)",\n'
        '  "brief_risk_feedback_for_director": "ONLY if this brief still has genuine ambiguity, tension, or a missing reference that could make execution hard for the Captains, state it bluntly in 1-2 sentences; otherwise empty string"\n'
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
    saved = save_studio_brief(brief, settings, storage)

    # Persist the PM Captain's own translation learning & honest brief-risk feedback onto its DepartmentProfile!
    if pm_prof is not None and pm_store is not None:
        try:
            import hashlib
            from core.constitution import DirectorFeedbackItem

            tl = str(data.get("translation_learning") or "").strip()
            if tl and tl not in pm_prof.principles_and_learnings:
                pm_prof.principles_and_learnings = (pm_prof.principles_and_learnings + [tl])[-12:]

            risk_fb = str(data.get("brief_risk_feedback_for_director") or "").strip()
            if risk_fb:
                fid = f"pm_{hashlib.sha1(risk_fb.encode('utf-8')).hexdigest()[:8]}"
                if not any(it.item_id == fid for it in pm_prof.director_feedback):
                    pm_prof.director_feedback.append(
                        DirectorFeedbackItem(
                            item_id=fid,
                            text=risk_fb,
                            category="clarity",
                            status="open",
                        )
                    )

            pm_prof.last_run_debrief.how_we_got_here = (
                f"Translated Director Alex's latest direction for `{shot_id}` into brief `{saved.brief_id}` ({saved.title}). "
                + (saved.pm_clarifying_note or "")
            ).strip()
            pm_prof.last_run_debrief.winning_take_summary = (
                f"Active Brief `{saved.brief_id}` ({saved.status.upper()}): {saved.creative_intent}"
            )
            pm_prof.last_run_debrief.updated_at = datetime.now(timezone.utc).isoformat()
            pm_store.save(pm_prof)
        except Exception:
            pass

    return saved


def _compute_captain_code_fingerprint() -> tuple[str, list[str]]:
    """Compute a deterministic hash of all Python files shipped into the Cloud Run GPU worker image."""
    h = hashlib.sha256()
    files: list[str] = []
    for sub in ("core", "nodes", "pipeline"):
        base = REPO_ROOT / sub
        if not base.exists():
            continue
        for p in sorted(base.rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            rel = str(p.relative_to(REPO_ROOT))
            files.append(rel)
            h.update(rel.encode("utf-8"))
            h.update(b"\0")
            h.update(p.read_bytes())
            h.update(b"\0")
    return h.hexdigest()[:16], files


def _list_undeployed_captain_files(settings: OCCSettings | None = None, storage: StorageBackend | None = None) -> list[str]:
    """Return local Captain/core files edited since the last Cloud Run GPU image deploy (or git dirty)."""
    dirty: list[str] = []
    try:
        proc = subprocess.run(
            ["git", "status", "--porcelain", "nodes/", "core/", "pipeline/"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                p = line[3:].strip()
                if p.endswith(".py"):
                    dirty.append(p)
    except Exception:
        pass
    if settings is not None and storage is not None:
        cur_hash, _ = _compute_captain_code_fingerprint()
        if storage.exists(settings.bucket_proxies, GPU_DEPLOY_STATE_KEY):
            try:
                st_doc = storage.get_json(settings.bucket_proxies, GPU_DEPLOY_STATE_KEY)
                if str(st_doc.get("code_hash") or "") == cur_hash:
                    return []
                if not dirty:
                    return ["(code updated since last GPU image build)"]
            except Exception:
                pass
        else:
            return dirty or ["(initial GPU image sync)"]
    return dirty


def _run_sprint_deploy_and_execute_bg(
    *,
    project_id: str,
    job_uri: str,
    need_deploy: bool,
    changed_files: list[str],
    code_hash: str,
    settings: OCCSettings,
    storage: StorageBackend,
) -> None:
    """Background worker: auto-build/update Cloud Run GPU container if Captain code changed, then launch Sprint."""
    global _SPRINT_LAUNCH_ACTIVE
    try:
        if need_deploy:
            f_note = ", ".join(Path(x).name for x in changed_files[:4]) or "latest Captain edits"
            record_studio_activity(
                settings=settings,
                storage=storage,
                phase="Auto-Deploy · Cloud Build",
                message=f"Packaging Captain upgrades ({f_note}) into Cloud Run NVIDIA L4 GPU image (~75s cached)...",
                status="running",
                node_id="studio_pm",
            )
            cb = subprocess.run(
                [
                    "gcloud",
                    "builds",
                    "submit",
                    "--config=cloudrun/cloudbuild.gpu.yaml",
                    f"--account={GCP_ACCOUNT}",
                    f"--project={GCP_PROJECT}",
                    ".",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=900,
                check=False,
            )
            if cb.returncode != 0:
                err_tail = (cb.stderr or cb.stdout or "Cloud Build failed").strip()[-300:]
                record_studio_activity(
                    settings=settings,
                    storage=storage,
                    phase="Auto-Deploy Failed",
                    message=f"Cloud Build failed before sprint launch: {err_tail}",
                    status="failed",
                    level="error",
                )
                return

            record_studio_activity(
                settings=settings,
                storage=storage,
                phase="Auto-Deploy · Updating GPU Worker",
                message="Cloud Build succeeded! Updating Cloud Run NVIDIA L4 GPU job to the fresh Captain image...",
                status="running",
                node_id="studio_pm",
            )
            upd = subprocess.run(
                [
                    "gcloud",
                    "run",
                    "jobs",
                    "update",
                    GPU_JOB_NAME,
                    f"--image={GPU_IMAGE_URI}",
                    f"--region={GPU_JOB_REGION}",
                    f"--account={GCP_ACCOUNT}",
                    f"--project={GCP_PROJECT}",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=180,
                check=False,
            )
            if upd.returncode != 0:
                err_tail = (upd.stderr or upd.stdout or "Cloud Run job update failed").strip()[-300:]
                record_studio_activity(
                    settings=settings,
                    storage=storage,
                    phase="Auto-Deploy Failed",
                    message=f"Cloud Run job update failed: {err_tail}",
                    status="failed",
                    level="error",
                )
                return

            storage.put_json(
                {
                    "code_hash": code_hash,
                    "deployed_at": datetime.now(timezone.utc).isoformat(),
                    "image": GPU_IMAGE_URI,
                    "changed_files": changed_files,
                },
                settings.bucket_proxies,
                GPU_DEPLOY_STATE_KEY,
            )
            record_studio_activity(
                settings=settings,
                storage=storage,
                phase="Auto-Deploy Complete",
                message="Cloud Run NVIDIA L4 GPU worker updated with latest Captain code!",
                status="running",
                node_id="studio_pm",
            )

        record_studio_activity(
            settings=settings,
            storage=storage,
            phase="Launching Cloud GPU Sprint",
            message="Dispatching approved brief to NVIDIA L4 GPU (0% local laptop load)...",
            status="running",
            node_id="studio_pm",
        )
        cmd = [
            "gcloud",
            "run",
            "jobs",
            "execute",
            GPU_JOB_NAME,
            f"--region={GPU_JOB_REGION}",
            f"--account={GCP_ACCOUNT}",
            f"--project={GCP_PROJECT}",
            "--async",
            f"--update-env-vars=OCC_CAPTAIN_JOB_URI={job_uri}",
            "--format=json",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "Dispatch failed").strip()[-300:]
            record_studio_activity(
                settings=settings,
                storage=storage,
                phase="Sprint Dispatch Failed",
                message=f"Cloud Run GPU sprint dispatch failed: {err_tail}",
                status="failed",
                level="error",
            )
            return

        exec_name = ""
        try:
            meta = json.loads(proc.stdout or "{}")
            exec_name = str(meta.get("metadata", {}).get("name") or "")
        except Exception:
            pass
        if not exec_name:
            m = re.search(rf"({re.escape(GPU_JOB_NAME)}-[a-z0-9]+)", proc.stdout + " " + proc.stderr)
            if m:
                exec_name = m.group(1)

        brief = load_active_studio_brief(project_id, settings, storage)
        if brief is not None:
            brief.status = "dispatched"
            brief.last_execution_name = exec_name
            brief.last_dispatched_at = datetime.now(timezone.utc).isoformat()
            brief.last_job_uri = job_uri
            save_studio_brief(brief, settings, storage)

        record_studio_activity(
            settings=settings,
            storage=storage,
            phase="Cloud GPU Booting",
            message=f"Execution {exec_name} live on NVIDIA L4 GPU ({GPU_JOB_REGION}) — booting Blender & 5-Layer Captains...",
            status="running",
            node_id="3d_set_world",
            execution_name=exec_name,
        )
    except Exception as exc:
        record_studio_activity(
            settings=settings,
            storage=storage,
            phase="Sprint Error",
            message=f"Unexpected sprint launcher error: {exc}",
            status="failed",
            level="error",
        )
    finally:
        with _SPRINT_LAUNCH_LOCK:
            _SPRINT_LAUNCH_ACTIVE = False


def dispatch_studio_sprint_cloud(
    *,
    project_id: str,
    settings: OCCSettings,
    storage: StorageBackend,
    max_critic_passes: int = 2,
    max_previz_passes: int = 3,
    min_splice_score: float = 4.5,
) -> dict[str, Any]:
    """Dispatch the active APPROVED Studio Brief to Cloud Run NVIDIA L4 GPU (`0%` local laptop CPU/GPU).
    AUTOMATICALLY builds & deploys upgraded Captain code to Cloud Run first if any files changed!
    """
    global _SPRINT_LAUNCH_ACTIVE
    brief = load_active_studio_brief(project_id, settings, storage)
    if brief is None:
        raise ValueError(f"No active Studio Brief found for project '{project_id}'. Draft and approve a brief first.")
    if brief.status not in ("approved", "dispatched"):
        raise ValueError("Please click 'Approve Brief for Captains' before running the Sprint.")

    preset = SHOT_SPRINT_PRESETS.get(brief.shot_id)
    if preset is None:
        raise ValueError(f"Shot '{brief.shot_id}' does not yet have a Cloud Sprint shot preset configured.")

    with _SPRINT_LAUNCH_LOCK:
        if _SPRINT_LAUNCH_ACTIVE:
            raise ValueError("A Sprint deploy/launch is already in progress — watch the Live Studio Activity feed!")
        _SPRINT_LAUNCH_ACTIVE = True

    ts = int(datetime.now(timezone.utc).timestamp())
    job_key = f"jobs/sprint_{project_id}_{brief.shot_id}_{ts}.json"
    result_key = f"jobs/results/sprint_{project_id}_{brief.shot_id}_{ts}.json"
    scheme = "gs://" if settings.storage_mode == "gcs" else "local://"
    job_uri = f"{scheme}{settings.bucket_proxies}/{job_key}"

    job_spec: dict[str, Any] = {
        "project_id": project_id,
        "shot_id": brief.shot_id,
        "shot_label": brief.title or brief.shot_id,
        "window_start_s": preset["window_start_s"],
        "window_end_s": preset["window_end_s"],
        "raw_clip_uri": preset["raw_clip_uri"],
        "raw_source_in_s": preset["raw_source_in_s"],
        "available_sky_plate_uris": preset.get("available_sky_plate_uris") or {},
        "lyric_context": preset.get("lyric_context", ""),
        "director_brief": brief.format_for_captains(),
        "brief_id": brief.brief_id,
        "max_critic_passes": max(1, min(int(max_critic_passes), 4)),
        "max_previz_passes": max(1, min(int(max_previz_passes), 4)),
        "colorist_internal_passes": 5,
        "max_forged_tool_invocations": 0,
        "pass_threshold": 7.5,
        "min_splice_score": float(min_splice_score),
        "result_gcs_key": result_key,
        "vdb_cloud_uri": preset.get("vdb_cloud_uri", ""),
    }
    storage.put_json(job_spec, settings.bucket_proxies, job_key)

    code_hash, _ = _compute_captain_code_fingerprint()
    undeployed = _list_undeployed_captain_files(settings, storage)
    need_deploy = len(undeployed) > 0

    now_iso = datetime.now(timezone.utc).isoformat()
    brief.status = "dispatched"
    brief.last_dispatched_at = now_iso
    brief.last_job_uri = job_uri
    if need_deploy:
        brief.last_execution_name = ""
    save_studio_brief(brief, settings, storage)

    record_studio_activity(
        settings=settings,
        storage=storage,
        phase="Auto-Deploy · Starting" if need_deploy else "Launching Cloud GPU Sprint",
        message=(
            f"Detected {len(undeployed)} updated Captain file(s) — auto-deploying to Cloud Run GPU before launching Sprint..."
            if need_deploy
            else "Captain code already synced on Cloud Run — launching NVIDIA L4 GPU Sprint now..."
        ),
        status="running",
        node_id="studio_pm",
        execution_name="",
        reset_events=True,
    )

    t = threading.Thread(
        target=_run_sprint_deploy_and_execute_bg,
        kwargs={
            "project_id": project_id,
            "job_uri": job_uri,
            "need_deploy": need_deploy,
            "changed_files": undeployed,
            "code_hash": code_hash,
            "settings": settings,
            "storage": storage,
        },
        daemon=True,
        name=f"occ_sprint_{ts}",
    )
    t.start()

    return {
        "dispatched": True,
        "auto_deploying": need_deploy,
        "execution_name": "",
        "region": GPU_JOB_REGION,
        "job_uri": job_uri,
        "undeployed_captain_files": undeployed,
        "brief": brief.model_dump(mode="json"),
    }


def get_studio_sprint_status(
    *,
    project_id: str,
    settings: OCCSettings,
    storage: StorageBackend,
) -> dict[str, Any]:
    """Check BOTH the live Studio Activity Feed (auto-deploy + in-container layer milestones) AND Cloud Run GPU status."""
    activity = load_studio_activity(settings, storage)
    brief = load_active_studio_brief(project_id, settings, storage)
    undeployed = _list_undeployed_captain_files(settings, storage)

    # If background auto-deploy/launch thread is active, report running immediately!
    if _SPRINT_LAUNCH_ACTIVE:
        return {
            "has_execution": True,
            "execution_name": str(activity.get("execution_name") or "auto-deploying"),
            "region": GPU_JOB_REGION,
            "state": "running",
            "started_at": activity.get("started_at") or "",
            "message": activity.get("active_detail") or "Auto-deploying Captain upgrades to Cloud GPU...",
            "dispatched_at": brief.last_dispatched_at if brief else "",
            "undeployed_captain_files": undeployed,
            "activity": activity,
        }

    exec_name = (brief.last_execution_name if brief else "") or str(activity.get("execution_name") or "")
    if not exec_name:
        act_state = str(activity.get("status") or "idle")
        return {
            "has_execution": act_state in ("running", "failed"),
            "state": act_state if act_state in ("running", "failed", "succeeded") else "idle",
            "execution_name": "",
            "message": activity.get("active_detail") or "",
            "undeployed_captain_files": undeployed,
            "activity": activity,
        }

    cmd = [
        "gcloud",
        "run",
        "jobs",
        "executions",
        "describe",
        exec_name,
        f"--region={GPU_JOB_REGION}",
        f"--account={GCP_ACCOUNT}",
        f"--project={GCP_PROJECT}",
        "--format=json",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20, check=False)
    if proc.returncode != 0:
        return {
            "has_execution": True,
            "execution_name": exec_name,
            "state": "unknown",
            "message": proc.stderr.strip()[:200],
            "dispatched_at": brief.last_dispatched_at if brief else "",
            "undeployed_captain_files": undeployed,
            "activity": activity,
        }

    try:
        d = json.loads(proc.stdout or "{}")
    except Exception:
        return {"has_execution": True, "execution_name": exec_name, "state": "unknown", "activity": activity}

    st_obj = d.get("status") or {}
    conds = st_obj.get("conditions") or []
    completed_cond = next((c for c in conds if c.get("type") == "Completed"), None)
    state = "running"
    message = ""
    if completed_cond:
        cst = str(completed_cond.get("status") or "")
        message = str(completed_cond.get("message") or "")
        if cst == "True":
            state = "succeeded"
        elif cst == "False":
            state = "failed"
    elif int(st_obj.get("succeededCount") or 0) > 0:
        state = "succeeded"
    elif int(st_obj.get("failedCount") or 0) > 0:
        state = "failed"

    # Keep activity status in sync if Cloud Run finished/failed/cancelled externally
    if state in ("succeeded", "failed") and activity.get("status") == "running" and activity.get("execution_name") == exec_name:
        activity = record_studio_activity(
            settings=settings,
            storage=storage,
            phase="Sprint Complete" if state == "succeeded" else "Sprint Stopped",
            message=message or f"Cloud Run execution {exec_name} {state}.",
            status=state,
            execution_name=exec_name,
            level="info" if state == "succeeded" else "warn",
        ) or activity

    return {
        "has_execution": True,
        "execution_name": exec_name,
        "region": GPU_JOB_REGION,
        "state": state,
        "started_at": st_obj.get("startTime") or (brief.last_dispatched_at if brief else ""),
        "completed_at": st_obj.get("completionTime") or "",
        "running_count": int(st_obj.get("runningCount") or 0),
        "succeeded_count": int(st_obj.get("succeededCount") or 0),
        "failed_count": int(st_obj.get("failedCount") or 0),
        "message": activity.get("active_detail") or message,
        "dispatched_at": brief.last_dispatched_at if brief else "",
        "undeployed_captain_files": undeployed,
        "activity": activity,
    }
