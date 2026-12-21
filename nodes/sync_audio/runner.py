"""Node 1 Runner (`sync_audio`): Emits immutable sync_audio NodeQCReceipt with tool escalation support."""

from __future__ import annotations

from typing import Any

from core.occ_brain import OCCBrain
from core.schemas import CrossNodeConstraint, FootageCatalogItem, NodeQCReceipt, SongManifest
from nodes.base import NodeToolRegistry, RegisteredTool, run_operational_node_with_qc
from nodes.sync_audio.sync_audio_qc import evaluate_sync_audio


def run_sync_audio_node(
    *,
    project_id: str,
    manifest: SongManifest,
    clip: FootageCatalogItem | None,
    window_start_ms: int,
    window_end_ms: int,
    brain: OCCBrain | None = None,
    constraints: list[CrossNodeConstraint] | None = None,
    node_version: int = 1,
) -> tuple[dict[str, Any], NodeQCReceipt]:
    """Audit & register Node 1 (`sync_audio`) with bounded tool escalation metadata."""

    def _exec_align(params: dict[str, Any]) -> dict[str, Any]:
        return {
            "song_id": manifest.song_id,
            "song_title": manifest.title,
            "transcription_engine": manifest.transcription_engine,
            "clip_id": clip.clip_id if clip else None,
            "sync_offset_ms": clip.sync.sync_offset_ms if clip and clip.sync.matched else 0,
            "params": params,
        }

    registry = NodeToolRegistry[dict[str, Any]](
        "sync_audio",
        [
            RegisteredTool(
                name="faster_whisper_small",
                tier=1,
                description="Fast local faster-whisper small word-level audio alignment + waveform cross-correlation.",
                default_params={"word_timestamps": True, "model_size": "small"},
                executor=_exec_align,
            ),
            RegisteredTool(
                name="faster_whisper_medium",
                tier=2,
                description="Higher-precision faster-whisper medium alignment for dense fast rap cadences.",
                default_params={"word_timestamps": True, "model_size": "medium"},
                executor=_exec_align,
            ),
            RegisteredTool(
                name="demucs_vocal_isolation_whisper",
                tier=3,
                description="Demucs vocal stem isolation prior to faster-whisper alignment for complex mixes or specific stem timing adjustments.",
                default_params={"word_timestamps": True, "model_size": "large-v3", "isolate_vocals": True},
                executor=_exec_align,
            ),
        ],
    )

    return run_operational_node_with_qc(
        project_id=project_id,
        node_id="sync_audio",
        node_version=node_version,
        registry=registry,
        evaluator=lambda _out, _p, tool_name: evaluate_sync_audio(
            manifest=manifest,
            clip=clip,
            window_start_ms=window_start_ms,
            window_end_ms=window_end_ms,
            tool_name=tool_name,
        ),
        base_params={"window_start_ms": window_start_ms, "window_end_ms": window_end_ms},
        context={"language": "en", "genre": "uk_rap"},
        brain=brain,
        constraints=constraints,
    )
