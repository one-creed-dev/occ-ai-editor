"""Cloud Run Jobs Sharded Worker Entrypoint (`python -m nodes.catalog_manager.worker`).

Runs 100% inside Google Cloud Run Jobs (`europe-west2`, next to `gs://occ-raw-footage` for $0 egress
and 0% laptop CPU!). Supports:
  - 20-clip stratified pilot (`OCC_CATALOG_LIMIT=20`, `OCC_CATALOG_STRATIFIED=true`)
  - Full parallel archive fan-out via native Cloud Run task sharding (`CLOUD_RUN_TASK_INDEX` / `CLOUD_RUN_TASK_COUNT`)
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

from core.config import OCCSettings
from nodes.catalog_manager.agent import (
    CatalogManagerAgent,
    deduplicate_gcs_videos,
    select_stratified_sample,
)


def main() -> int:
    t0 = time.time()
    settings = OCCSettings()
    prefix = os.environ.get("OCC_CATALOG_PREFIX", "archive/tex_drive/").strip()
    shoot_id = os.environ.get("OCC_CATALOG_SHOOT_ID", "tex_archive_drive").strip()
    limit = int(os.environ.get("OCC_CATALOG_LIMIT", "20"))
    stratified = os.environ.get("OCC_CATALOG_STRATIFIED", "true").lower() in ("1", "true", "yes")
    skip_existing = os.environ.get("OCC_CATALOG_SKIP_EXISTING", "true").lower() in ("1", "true", "yes")
    task_idx = int(os.environ.get("CLOUD_RUN_TASK_INDEX", "0"))
    task_count = max(1, int(os.environ.get("CLOUD_RUN_TASK_COUNT", "1")))

    print(
        f"[catalog_worker] Starting task {task_idx + 1}/{task_count} | "
        f"gs://{settings.bucket_raw_footage}/{prefix} | limit={limit} stratified={stratified}",
        flush=True,
    )

    canonical, dup_count = deduplicate_gcs_videos(
        project_id=settings.gcp_project_id,
        bucket_name=settings.bucket_raw_footage,
        prefix=prefix,
        exclude_folders=("AP", "little_history_reel_3", "3d_renders", "vfx", "intermediate_renders"),
    )
    print(
        f"[catalog_worker] Discovered {len(canonical)} unique videos ({dup_count} exact CRC32C duplicates merged).",
        flush=True,
    )

    if limit > 0:
        selected = select_stratified_sample(canonical, limit=limit) if stratified else canonical[:limit]
    else:
        selected = canonical

    # Shard cleanly across parallel Cloud Run Job tasks
    my_slice = [e for idx, e in enumerate(selected) if idx % task_count == task_idx]
    print(
        f"[catalog_worker] Task {task_idx + 1}/{task_count} assigned {len(my_slice)} clip(s) "
        f"out of {len(selected)} target clip(s).",
        flush=True,
    )

    agent = CatalogManagerAgent(settings=settings)
    processed = []
    skipped = 0
    errors: list[dict[str, str]] = []

    with tempfile.TemporaryDirectory(prefix="occ_cat_shared_") as shared_s:
        shared_dir = Path(shared_s)
        for idx, entry in enumerate(my_slice, start=1):
            c_t0 = time.time()
            try:
                item, was_skipped = agent.catalog_gcs_entry(
                    entry,
                    shoot_id=shoot_id,
                    skip_existing=skip_existing,
                    shared_work_dir=shared_dir,
                )
                if was_skipped:
                    skipped += 1
                    print(f"  [{idx}/{len(my_slice)}] SKIP (cached) {entry.filename} -> {item.clip_id}", flush=True)
                else:
                    processed.append(item)
                    cp = item.catalog_profile
                    role = cp.content_role if cp else item.classification
                    pitch = (cp.editor_pitch[:72] if cp else "")
                    print(
                        f"  [{idx}/{len(my_slice)}] DONE ({time.time() - c_t0:.1f}s) {entry.filename} "
                        f"[{role}] ({entry.source_folder_hints}) -> {pitch}",
                        flush=True,
                    )
            except Exception as exc:
                errors.append({"uri": entry.canonical_uri, "error": str(exc)})
                print(f"  [{idx}/{len(my_slice)}] ERROR {entry.filename}: {exc}", flush=True)

    # Task 0 files a batch-level taxonomy/process self-reflection proposal into OCC Brain!
    proposal_id = None
    if task_idx == 0 and processed:
        prop = agent.reflect_on_batch(
            processed,
            batch_label=f"{shoot_id}_pilot_{limit}" if limit > 0 else f"{shoot_id}_full",
        )
        if prop:
            proposal_id = prop.proposal_id
            print(f"[catalog_worker] Filed OCC Brain proposal {prop.proposal_id}: {prop.proposed_upgrade}", flush=True)

    summary = {
        "task_index": task_idx,
        "task_count": task_count,
        "total_unique_in_gcs": len(canonical),
        "duplicates_merged": dup_count,
        "assigned": len(my_slice),
        "newly_cataloged": len(processed),
        "skipped_existing": skipped,
        "error_count": len(errors),
        "proposal_id": proposal_id,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print("[catalog_worker] SUMMARY:", json.dumps(summary), flush=True)
    return 0 if len(errors) < max(1, len(my_slice)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
