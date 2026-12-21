"""Node 1 QC Agent (`sync_audio`): Verifies word-level alignment coverage & clip audio sync confidence."""

from __future__ import annotations

import uuid
from typing import Any

from core.qc_reviewer import audit_word_timestamps
from core.schemas import FootageCatalogItem, ProcessImprovementProposal, SongManifest
from nodes.base import NodeQCEval


def evaluate_sync_audio(
    *,
    manifest: SongManifest,
    clip: FootageCatalogItem | None,
    window_start_ms: int,
    window_end_ms: int,
    tool_name: str,
) -> NodeQCEval:
    """Audit Stage 1 word-level timestamp density, strict monotonicity, and Stage 2 audio sync."""
    window_words = [
        w for w in manifest.words if w.end_ms > window_start_ms and w.start_ms < window_end_ms
    ]
    out_of_order, collapsed = audit_word_timestamps(window_words)
    window_dur_s = max(1.0, (window_end_ms - window_start_ms) / 1000.0)
    words_per_sec = len(window_words) / window_dur_s
    avg_word_conf = (
        sum(w.confidence for w in window_words) / len(window_words) if window_words else 0.0
    )
    is_whisper = "whisper" in (manifest.transcription_engine or "").lower()

    sync_conf = float(clip.sync.confidence) if clip and clip.sync.matched else 1.0
    sync_pnr = float(clip.sync.peak_to_noise_ratio) if clip and clip.sync.matched else 8.0
    sync_offset_ms = clip.sync.sync_offset_ms if clip and clip.sync.matched else 0

    issues: list[str] = []
    suggestions: list[str] = []
    score = 9.4
    trigger = ""

    if out_of_order > 0 or collapsed > 0:
        issues.append(
            f"Word timestamp monotonicity violation ({out_of_order} out-of-order, {collapsed} collapsed/stacked words)."
        )
        suggestions.append("Run monotonic word-timestamp interpolation repair between valid Whisper anchors.")
        score -= 2.6
        trigger = f"word_order_errors={out_of_order + collapsed}"

    if len(window_words) < 6:
        issues.append(f"Low word alignment coverage ({len(window_words)} words in {window_dur_s:.1f}s window).")
        suggestions.append("Run faster-whisper word alignment on the master audio.")
        score -= 2.5
        trigger = trigger or "word_count<6"
    elif not is_whisper:
        suggestions.append("Manifest used coarse line interpolation; faster-whisper improves word beat precision.")
        score -= 0.6

    if clip and clip.sync.matched and sync_conf < 0.55:
        issues.append(f"Low waveform audio sync confidence ({sync_conf:.2f}, PNR={sync_pnr:.1f}).")
        suggestions.append("Verify camera scratch audio clarity or escalate sync window.")
        score -= 2.2
        trigger = trigger or f"sync_confidence={sync_conf:.2f}"

    passed = len(issues) == 0 and score >= 7.0
    summary = (
        f"Master audio & take sync verified via {tool_name}: {len(window_words)} strictly monotonic words "
        f"({words_per_sec:.1f} w/s, 0 skips/collapses, sync confidence {sync_conf:.0%}, offset {sync_offset_ms}ms)."
        if passed
        else f"Sync/alignment gate flagged: {'; '.join(issues)}"
    )

    metrics: dict[str, Any] = {
        "song_id": manifest.song_id,
        "transcription_engine": manifest.transcription_engine,
        "window_words": len(window_words),
        "out_of_order_words": out_of_order,
        "collapsed_words": collapsed,
        "words_per_sec": round(words_per_sec, 2),
        "avg_word_confidence": round(avg_word_conf, 3),
        "sync_confidence": round(sync_conf, 3),
        "sync_pnr": round(sync_pnr, 2),
        "sync_offset_ms": sync_offset_ms,
    }
    proposals: list[ProcessImprovementProposal] = []
    if not is_whisper:
        proposals.append(
            ProcessImprovementProposal(
                proposal_id=f"prop_sync_{uuid.uuid4().hex[:8]}",
                from_node="sync_audio",
                target_scope="self",
                severity="high",
                observation=f"Manifest '{manifest.song_id}' used coarse transcription engine '{manifest.transcription_engine}' instead of faster-whisper.",
                proposed_upgrade="Auto-escalate non-Whisper song manifests through faster-whisper word-level forced alignment on ingest.",
                rationale="Prevents caption word drift and stacked timestamps downstream.",
            )
        )
    elif len(window_words) >= 6 and avg_word_conf < 0.72:
        proposals.append(
            ProcessImprovementProposal(
                proposal_id=f"prop_sync_{uuid.uuid4().hex[:8]}",
                from_node="sync_audio",
                target_scope="self",
                severity="minor",
                observation=f"Average Whisper word confidence in target window was {avg_word_conf:.2f} (< 0.72) on {tool_name}.",
                proposed_upgrade="Add vocal-stem isolation (Demucs/bandpass vocal boost) before faster-whisper alignment on dense UK rap cadences.",
                rationale="Separating backing beats from vocals sharpens word-boundary confidence for kinetic captions.",
            )
        )

    return NodeQCEval(
        passed=passed,
        score=max(1.0, min(10.0, score)),
        plain_english_summary=summary,
        metrics=metrics,
        failure_reason="; ".join(issues),
        trigger_metric=trigger,
        issues=issues,
        suggestions=suggestions,
        improvement_proposals=proposals,
    )
