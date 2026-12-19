"""Cloud Run Jobs Worker for Node 5 (`creative_edit`) — runs in `europe-west2` (0% laptop CPU, $0 GCS egress!).

Supports TWO modes via `OCC_EDIT_MODE`:
  1. `plan` (default): Renders a Declarative `CreativeEditPlan` (Mode A brief or isolated 4.2s concept demo).
  2. `timeline_segment`: First-principles multi-track segment render (`[OCC_TL_START_MS, OCC_TL_END_MS]`)
     directly from raw GCS masters + neural RVM person matting + clean star-dust alpha + unified B&W Cinema DI,
     emitting a Before-vs-After visual comparison sheet & Pro Visual Critic score.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

from core.config import OCCSettings
from core.gemini_client import GeminiRouter
from core.schemas import FootageCatalogItem
from core.storage import build_storage
from core.versioning import StageVersionManager
from nodes.creative_edit.agent import CreativeEditCaptain
from nodes.creative_edit.crew_orchestrator import run_autonomous_crew_convergence
from nodes.creative_edit.timeline import TimelineService
from pipeline.stage2_footage_catalog import FOOTAGE_COLLECTION, FootageCatalogService


def _run_timeline_segment_mode(settings: OCCSettings, t0: float) -> int:
    project_id = os.environ.get("OCC_EDIT_PROJECT_ID", "").strip()
    start_ms = int(os.environ.get("OCC_TL_START_MS", "0"))
    end_ms = int(os.environ.get("OCC_TL_END_MS", "11000"))
    label = os.environ.get("OCC_TL_LABEL", f"Segment {start_ms / 1000.0:.1f}s-{end_ms / 1000.0:.1f}s").strip()
    grade_mode = os.environ.get("OCC_TL_GRADE_MODE", "").strip() or None
    target_height = int(os.environ.get("OCC_EDIT_HEIGHT", "720"))
    max_passes = int(os.environ.get("OCC_TL_MAX_PASSES", "3"))

    if not project_id:
        print("[creative_edit_worker] ERROR: OCC_EDIT_PROJECT_ID is required.", flush=True)
        return 1

    storage = build_storage(settings)
    tl_svc = TimelineService(settings=settings, storage=storage)
    tl = tl_svc.load_timeline(project_id)
    if tl is None:
        print(f"[creative_edit_worker] ERROR: No OCC Timeline found for project '{project_id}'.", flush=True)
        return 1

    seg_clips = [
        c
        for c in tl.clips
        if c.enabled and c.timeline_start_ms < end_ms and c.timeline_end_ms > start_ms
    ]
    print(
        f"[creative_edit_worker] First-Principles Segment Render '{label}' ({start_ms}ms..{end_ms}ms, {len(seg_clips)} raw clips, {target_height}p)...",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="occ_tl_seg_") as tmp_s:
        tmp_dir = Path(tmp_s)
        cache_dir = tmp_dir / "cache"
        models_dir = tmp_dir / "models"

        # Materialize ONLY raw clips overlapping this segment (prefers raw_uri for cinema fidelity!)
        clip_local_paths: dict[str, Path] = {}
        uri_cache: dict[str, Path] = {}
        for c in seg_clips:
            # Always prefer raw_uri for stills & RVM-matted clips; for >720p always raw_uri; otherwise raw_uri too (0 egress in europe-west2!)
            src_uri = c.raw_uri or c.proxy_uri
            if not src_uri:
                continue
            if src_uri not in uri_cache:
                try:
                    print(f"  Downloading {c.filename} ({src_uri})...", flush=True)
                    uri_cache[src_uri] = storage.materialize_uri(src_uri, cache_dir)
                except Exception as exc:
                    print(f"  WARN: Could not download {c.filename}: {exc}", flush=True)
                    continue
            clip_local_paths[c.clip_uid] = uri_cache[src_uri]

        ref_local: Path | None = None
        if tl.reference_video_uri:
            try:
                print(f"  Downloading reference video for audio & Before/After comparison ({tl.reference_video_uri})...", flush=True)
                ref_local = storage.materialize_uri(tl.reference_video_uri, cache_dir)
            except Exception as exc:
                print(f"  WARN: Could not download reference video: {exc}", flush=True)

        # Ensure Freedom Charter font is cached locally if stored in GCS
        try:
            font_dest = Path("/tmp/occ_workspace/cache/fonts")
            font_dest.mkdir(parents=True, exist_ok=True)
            if storage.exists(settings.bucket_brain, "fonts/OCC_FreedomCharter.ttf"):
                storage.download_file(settings.bucket_brain, "fonts/OCC_FreedomCharter.ttf", font_dest / "OCC_FreedomCharter.ttf")
        except Exception:
            pass

        gemini = GeminiRouter(settings)
        tl, seg_record = run_autonomous_crew_convergence(
            timeline=tl,
            start_ms=start_ms,
            end_ms=end_ms,
            label=label,
            clip_local_paths=clip_local_paths,
            audio_source_path=ref_local,
            orig_ref_path=ref_local,
            work_dir=tmp_dir / "crew_runs",
            models_dir=models_dir,
            settings=settings,
            storage=storage,
            gemini=gemini,
            grade_mode=grade_mode,  # type: ignore[arg-type]
            target_height=target_height,
            max_passes=max_passes,
        )
        tl.segment_renders = tl.segment_renders[:20]
        tl_svc.save_timeline(tl)

    print(
        "[creative_edit_worker] TIMELINE_CREW_SUMMARY:",
        json.dumps(
            {
                "project_id": project_id,
                "render_id": seg_record.render_id,
                "label": label,
                "rebuilt_video_uri": seg_record.rebuilt_video_uri,
                "before_after_sheet_uri": seg_record.before_after_sheet_uri,
                "critic_score": seg_record.critic_score,
                "critic_summary": seg_record.critic_summary,
                "issues": seg_record.issues,
                "crew_report": (
                    {
                        "passes_run": seg_record.crew_report.passes_run,
                        "converged": seg_record.crew_report.converged,
                        "stop_reason": seg_record.crew_report.stop_reason,
                        "score_trajectory": seg_record.crew_report.score_trajectory,
                        "work_orders": len(seg_record.crew_report.work_orders),
                        "captains": [
                            {"node": c.node_id, "status": c.status, "score": c.score, "engine": c.engine_used}
                            for c in seg_record.crew_report.captain_signoffs
                        ],
                    }
                    if seg_record.crew_report
                    else None
                ),
                "elapsed_s": round(time.time() - t0, 1),
            }
        ),
        flush=True,
    )
    return 0


def main() -> int:
    t0 = time.time()
    settings = OCCSettings()
    mode = os.environ.get("OCC_EDIT_MODE", "plan").strip().lower()
    if mode == "timeline_segment":
        return _run_timeline_segment_mode(settings, t0)
    if mode in ("overnight_chapters", "full_master", "vfx_showdown"):
        project_id = os.environ.get("OCC_EDIT_PROJECT_ID", "little_history_reel_3").strip()
        target_height = int(os.environ.get("OCC_EDIT_HEIGHT", "720"))
        from nodes.creative_edit.overnight_runner import (
            run_all_chapters_l0_l1,
            run_full_master_l0_l1,
            run_l2_vfx_showdowns_and_l3,
        )

        if mode == "overnight_chapters":
            res = run_all_chapters_l0_l1(project_id=project_id, settings=settings, target_height=target_height)
        elif mode == "full_master":
            res = run_full_master_l0_l1(project_id=project_id, settings=settings, target_height=target_height)
        else:
            res = run_l2_vfx_showdowns_and_l3(project_id=project_id, settings=settings, target_height=target_height)
        print(f"[creative_edit_worker] {mode.upper()}_SUMMARY:", json.dumps(res), flush=True)
        return 0

    project_id = os.environ.get("OCC_EDIT_PROJECT_ID", "").strip()
    plan_id = os.environ.get("OCC_EDIT_PLAN_ID", "").strip()
    base_uri = os.environ.get("OCC_EDIT_BASE_URI", "").strip()
    alpha_uri = os.environ.get("OCC_EDIT_ALPHA_URI", "").strip()
    target_height = int(os.environ.get("OCC_EDIT_HEIGHT", "720"))

    if not project_id or not plan_id:
        print("[creative_edit_worker] ERROR: OCC_EDIT_PROJECT_ID and OCC_EDIT_PLAN_ID are required.", flush=True)
        return 1

    storage = build_storage(settings)
    captain = CreativeEditCaptain(settings=settings, storage=storage)
    plan = captain.load_plan(project_id, plan_id)
    print(
        f"[creative_edit_worker] Loaded plan {plan.plan_id} ({plan.style_name}, {len(plan.events)} events) for {project_id}",
        flush=True,
    )

    if not base_uri and plan.source_video_uri:
        base_uri = plan.source_video_uri
    if not base_uri:
        vstore = StageVersionManager(settings, storage=storage)
        detail = vstore.get_project_detail(project_id)
        head = detail["head"]
        for stg in ("stage4_fine", "stage3_rough"):
            ver = head["active_versions"].get(stg)
            snaps = detail["stages"].get(stg, [])
            for s in snaps:
                if s["version"] == ver and s.get("preview_uri"):
                    base_uri = str(s["preview_uri"])
                    break
            if base_uri:
                break
    if not base_uri:
        print(f"[creative_edit_worker] ERROR: Could not locate base video URI for project '{project_id}'.", flush=True)
        return 1

    footage_svc = FootageCatalogService(settings, storage=storage)
    needed_ids = sorted({cid for ev in plan.events for cid in ev.clip_ids})
    print(f"[creative_edit_worker] Downloading base video + {len(needed_ids)} unique B-roll clip(s) in europe-west2...", flush=True)

    with tempfile.TemporaryDirectory(prefix="occ_ce_cloud_") as tmp_s:
        tmp_dir = Path(tmp_s)
        cache_dir = tmp_dir / "cache"
        base_local = storage.materialize_uri(base_uri, cache_dir)
        alpha_local = storage.materialize_uri(alpha_uri, cache_dir) if alpha_uri else None

        clip_paths: dict[str, Path] = {}
        for cid in needed_ids:
            doc = footage_svc.catalog.get(FOOTAGE_COLLECTION, cid)
            if not doc:
                continue
            item = FootageCatalogItem.model_validate(doc)
            src_uri = item.raw_uri if (target_height >= 1080 or not item.proxy_uri) else item.proxy_uri
            try:
                clip_paths[cid] = storage.materialize_uri(src_uri, cache_dir)
            except Exception as exc:
                print(f"  WARN: Could not download {cid} ({src_uri}): {exc}", flush=True)

        updated_plan, receipt = captain.execute_and_critique_plan(
            plan=plan,
            base_video_path=base_local,
            clip_paths_by_id=clip_paths,
            work_dir=tmp_dir,
            alpha_video_path=alpha_local,
            target_height=target_height,
        )

    print(
        "[creative_edit_worker] SUMMARY:",
        json.dumps(
            {
                "project_id": project_id,
                "plan_id": updated_plan.plan_id,
                "rendered_video_uri": updated_plan.rendered_video_uri,
                "transition_contact_sheet_uri": updated_plan.transition_contact_sheet_uri,
                "critic_score": updated_plan.critic_score,
                "critic_summary": updated_plan.critic_summary,
                "receipt_id": receipt.receipt_id,
                "elapsed_s": round(time.time() - t0, 1),
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
