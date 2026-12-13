"""Cloud Run GPU Worker entrypoint (`python -m pipeline.cloud_worker`).

Executes a single full DAG composition (including Blender 3D sets, RVM matting,
Resolve DI grading, Freedom Charter captions, and Node 6 coherence critique)
using GCS/Firestore state so local machines stay completely idle.
"""

from __future__ import annotations

import json
import os
import sys

from core.config import OCCSettings
from pipeline.orchestrator import PipelineOrchestrator


def main() -> int:
    project_id = os.environ.get("OCC_JOB_PROJECT_ID", "").strip()
    if not project_id:
        print("ERROR: OCC_JOB_PROJECT_ID env var is required.", file=sys.stderr)
        return 2

    settings = OCCSettings()
    orch = PipelineOrchestrator(settings=settings)
    result = orch.compose_dag(
        project_id=project_id,
        clip_id=os.environ.get("OCC_JOB_CLIP_ID") or None,
        set_id=os.environ.get("OCC_JOB_SET_ID") or None,
        color_preset=os.environ.get("OCC_JOB_COLOR_PRESET") or None,
        caption_style=os.environ.get("OCC_JOB_CAPTION_STYLE") or "occ_freedom_charter",
        effect_id=os.environ.get("OCC_JOB_EFFECT_ID") or None,
    )
    print(json.dumps({"project_id": project_id, "active_versions": result.get("active_versions", {})}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
