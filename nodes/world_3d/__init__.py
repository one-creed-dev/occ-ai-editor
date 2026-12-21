"""Optional Node 3 (`3d_set_world`): Dedicated 3D Environment Architect, Unchained World Critic & Temporal Continuity QC."""

from nodes.world_3d.runner import build_world_3d_receipt
from nodes.world_3d.world_3d_qc import (
    TemporalContinuityReport,
    World3DCriticLoopResult,
    run_world_3d_fiend_loop,
    scan_video_temporal_continuity,
)

__all__ = [
    "TemporalContinuityReport",
    "World3DCriticLoopResult",
    "build_world_3d_receipt",
    "run_world_3d_fiend_loop",
    "scan_video_temporal_continuity",
]
