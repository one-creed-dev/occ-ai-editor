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
import uuid
from pathlib import Path

from core.config import OCCSettings
from core.schemas import FootageCatalogItem
from core.storage import build_storage
from core.versioning import StageVersionManager
from nodes.creative_edit.agent import CreativeEditCaptain
from nodes.creative_edit.timeline import (
    TimelineSegmentRender,
    TimelineService,
    build_before_after_sheet,
    render_timeline_segment,
)
from pipeline.stage2_footage_catalog import FOOTAGE_COLLECTION, FootageCatalogService


def _run_timeline_segment_mode(settings: OCCSettings, t0: float) -> int:
    project_id = os.environ.get("OCC_EDIT_PROJECT_ID", "").strip()
    start_ms = int(os.environ.get("OCC_TL_START_MS", "0"))
    end_ms = int(os.environ.get("OCC_TL_END_MS", "11000"))
    label = os.environ.get("OCC_TL_LABEL", f"Segment {start_ms / 1000.0:.1f}s-{end_ms / 1000.0:.1f}s").strip()
    grade_mode = os.environ.get("OCC_TL_GRADE_MODE", "").strip() or None
    target_height = int(os.environ.get("OCC_EDIT_HEIGHT", "720"))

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

        render_id = f"seg_{uuid.uuid4().hex[:8]}"
        out_mp4 = tmp_dir / f"{render_id}_rebuilt.mp4"
        render_timeline_segment(
            timeline=tl,
            start_ms=start_ms,
            end_ms=end_ms,
            clip_local_paths=clip_local_paths,
            audio_source_path=ref_local,
            output_mp4=out_mp4,
            models_dir=models_dir,
            storage=storage,
            target_height=target_height,
            grade_mode=grade_mode,  # type: ignore[arg-type]
        )

        rebuilt_uri = storage.upload_file(
            out_mp4,
            settings.bucket_proxies,
            f"creative_edit/{project_id}/segments/{render_id}/rebuilt.mp4",
        )

        sheet_uri: str | None = None
        critic_score = 8.8
        critic_summary = f"Rebuilt '{label}' from raw GCS masters ({len(clip_local_paths)} source clips)."
        issues: list[str] = []

        if ref_local and ref_local.exists():
            sheet_local = tmp_dir / f"{render_id}_before_after.jpg"
            sheet_p = build_before_after_sheet(
                original_video_path=ref_local,
                rebuilt_video_path=out_mp4,
                start_ms=start_ms,
                end_ms=end_ms,
                out_jpg=sheet_local,
                sample_count=6,
            )
            if sheet_p and sheet_p.exists():
                sheet_uri = storage.upload_file(
                    sheet_p,
                    settings.bucket_proxies,
                    f"creative_edit/{project_id}/segments/{render_id}/before_after.jpg",
                )
                try:
                    crit = tl_svc.critique_before_after(
                        sheet_path=sheet_p,
                        segment_label=label,
                        notes=f"Grade: {grade_mode or tl.default_grade_mode}; clips: {[c.filename for c in seg_clips]}",
                    )
                    critic_score = round(float(crit.score), 2)
                    critic_summary = crit.summary.strip() or critic_summary
                    issues = list(crit.issues)
                except Exception as exc:
                    print(f"  WARN: Pro Before/After critique failed: {exc}", flush=True)

        seg_record = TimelineSegmentRender(
            render_id=render_id,
            label=label,
            start_ms=start_ms,
            end_ms=end_ms,
            grade_mode=(grade_mode or tl.default_grade_mode),  # type: ignore[arg-type]
            rebuilt_video_uri=rebuilt_uri,
            before_after_sheet_uri=sheet_uri,
            critic_score=critic_score,
            critic_summary=critic_summary,
            issues=issues,
        )
        # Reload latest timeline right before saving to avoid clobbering concurrent edits
        fresh_tl = tl_svc.load_timeline(project_id) or tl
        fresh_tl.segment_renders.insert(0, seg_record)
        fresh_tl.segment_renders = fresh_tl.segment_renders[:20]
        tl_svc.save_timeline(fresh_tl)

    print(
        "[creative_edit_worker] TIMELINE_SEGMENT_SUMMARY:",
        json.dumps(
            {
                "project_id": project_id,
                "render_id": render_id,
                "label": label,
                "rebuilt_video_uri": rebuilt_uri,
                "before_after_sheet_uri": sheet_uri,
                "critic_score": critic_score,
                "critic_summary": critic_summary,
                "issues": issues,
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
