"""Node 6 Runner (`final_composite`): Assembles locked master output & executes Cross-Node Critic."""

from __future__ import annotations

from pathlib import Path

from core.schemas import CrossNodeConstraint, NodeQCReceipt, StageSnapshot
from nodes.final_composite.qc import evaluate_cross_node_coherence
from pipeline.stage6_captions_audio import Stage6CaptionsAudioService


def run_final_composite_node(
    *,
    stage6: Stage6CaptionsAudioService,
    project_id: str,
    stage5_version: int,
    caption_style_name: str,
    burn_captions: bool,
    fade_out_ms: int,
    upstream_receipts: dict[str, NodeQCReceipt],
    export_dual_audio: bool = False,
    full_resolution: bool = False,
    existing_snapshot: StageSnapshot | None = None,
) -> tuple[StageSnapshot, NodeQCReceipt, list[CrossNodeConstraint]]:
    """Run (or audit cached) Node 6 final render + Overall Cross-Node Coherence Critic."""
    snap = existing_snapshot or stage6.run(
        project_id=project_id,
        caption_style_name=caption_style_name,
        burn_captions=burn_captions,
        fade_out_ms=fade_out_ms,
        stage5_version=stage5_version,
        export_dual_audio=export_dual_audio,
        full_resolution=full_resolution,
    )

    local_mp4: Path | None = None
    if snap.final_clean_uri:
        try:
            cache_dir = stage6.settings.workspace_dir.resolve() / "cache"
            local_mp4 = stage6.storage.materialize_uri(snap.final_clean_uri, cache_dir)
        except Exception:
            local_mp4 = None

    receipt, constraints = evaluate_cross_node_coherence(
        project_id=project_id,
        final_snapshot=snap,
        final_video_path=local_mp4,
        upstream_receipts=upstream_receipts,
    )
    stage6.storage.put_json(
        receipt.model_dump(mode="json"),
        stage6.settings.bucket_final_renders,
        f"{stage6.versioning.stage_prefix(project_id, 'stage6_captions', snap.version)}/qc_receipt.json",
    )
    return snap, receipt, constraints
