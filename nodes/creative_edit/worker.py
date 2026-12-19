"""Cloud Run Jobs Worker for Node 5 (`creative_edit`) — runs in `europe-west2` (0% laptop CPU, $0 GCS egress!).

Usage (executed automatically by Cloud Run Job `occ-creative-edit-worker`):
  python -m nodes.creative_edit.worker
Env vars:
  OCC_EDIT_PROJECT_ID   e.g. little_history_reel_3
  OCC_EDIT_PLAN_ID      saved plan_id in gs://occ-proxies-and-intermediates/creative_edit/<project_id>/plans/<plan_id>.json
  OCC_EDIT_BASE_URI     GCS URI of upstream Stage 4/Stage 3 video (auto-resolved from project head if omitted)
  OCC_EDIT_ALPHA_URI    Optional GCS URI of Stage 4 RVM alpha matte video
  OCC_EDIT_HEIGHT       Target render height (default 720 for crisp fast preview, 1280/1920 for master)
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

from core.config import OCCSettings
from core.schemas import FootageCatalogItem
from core.storage import build_storage
from core.versioning import StageVersionManager
from nodes.creative_edit.agent import CreativeEditCaptain
from pipeline.stage2_footage_catalog import FOOTAGE_COLLECTION, FootageCatalogService


def main() -> int:
    t0 = time.time()
    settings = OCCSettings()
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

    # Resolve upstream base video URI: explicit env var -> plan.source_video_uri (Mode B DaVinci!) -> Stage 4/3 head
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

    # Resolve referenced B-roll clips from Firestore (preferring fast 360p/proxy for <=720p, or raw master for HD!)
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
            # Use raw URI for high-res (>720p) or proxy URI when available for fast cloud preview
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
