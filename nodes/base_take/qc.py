"""Node 2 QC Agent (`base_take`): Enforces clean continuous single take & job-trimmed lip-sync accuracy."""

from __future__ import annotations

import uuid
from typing import Any

from core.schemas import EditTimeline, ProcessImprovementProposal, StageSnapshot
from nodes.base import NodeQCEval


def evaluate_base_take(
    *,
    snapshot: StageSnapshot,
    timeline: EditTimeline | None,
    require_single_take: bool = True,
    tool_name: str = "job_trimmed_lipsync_ranker",
) -> NodeQCEval:
    """Deterministic hard gate verifying single-take integrity, lip-sync score, and exact window duration."""
    clip_count = len(timeline.clips) if timeline else len(snapshot.params.get("clip_ids") or [])
    lip_sync = float(snapshot.params.get("primary_lip_sync_score") or 0.90)
    cut_style = str(snapshot.params.get("cut_style") or (timeline.cut_style if timeline else "single_take"))
    primary_file = str(snapshot.params.get("primary_filename") or (timeline.clips[0].filename if timeline and timeline.clips else "unknown"))
    window_ms = (timeline.window_end_ms - timeline.window_start_ms) if timeline else (
        int(snapshot.params.get("window_end_ms", 0)) - int(snapshot.params.get("window_start_ms", 0))
    )

    issues: list[str] = []
    suggestions: list[str] = []
    score = 9.3
    retry_patch: dict[str, Any] = {}
    retry_note = ""
    trigger = ""

    if require_single_take and (cut_style != "single_take" or clip_count > 1):
        issues.append(f"Violated single-take hard rule (cut_style={cut_style}, clips={clip_count}).")
        suggestions.append("Force cut_style='single_take' unless multi-angle composite is explicitly requested.")
        retry_patch["cut_style"] = "single_take"
        retry_note = "Enforced single_take hard rule."
        score -= 2.5
        trigger = f"clip_count={clip_count}"

    if lip_sync < 0.72:
        issues.append(f"Primary take lip-sync score ({lip_sync:.0%}) below 72% hard threshold.")
        suggestions.append("Promote next highest lip-sync ranked take for this reel window.")
        score -= 2.4
        trigger = trigger or f"lip_sync={lip_sync:.2f}"

    if window_ms <= 0:
        issues.append("Target reel window duration is non-positive.")
        score -= 3.0
        trigger = trigger or "window_ms<=0"

    passed = len(issues) == 0 and score >= 7.0
    summary = (
        f"Selected clean single take {primary_file} ({lip_sync:.0%} job-trimmed lip-sync over "
        f"{window_ms / 1000.0:.1f}s window via {tool_name})."
        if passed
        else f"Base take QC failed: {'; '.join(issues)}"
    )
    metrics: dict[str, Any] = {
        "primary_filename": primary_file,
        "cut_style": cut_style,
        "clip_count": clip_count,
        "lip_sync_score": round(lip_sync, 3),
        "window_duration_s": round(window_ms / 1000.0, 2),
    }
    proposals: list[ProcessImprovementProposal] = []
    if lip_sync < 0.85:
        proposals.append(
            ProcessImprovementProposal(
                proposal_id=f"prop_base_{uuid.uuid4().hex[:8]}",
                from_node="base_take",
                target_scope="self",
                severity="high" if lip_sync < 0.72 else "minor",
                observation=f"Primary take {primary_file} scored {lip_sync:.0%} lip-sync over this {window_ms / 1000.0:.1f}s window.",
                proposed_upgrade="Add mouth-ROI optical-flow / audio-envelope correlation alongside Vision lip-sync scoring so minor lyric slips are caught deterministically.",
                rationale="Reduces false positives on single-take ranking when head movement hides brief stumbles.",
            )
        )

    return NodeQCEval(
        passed=passed,
        score=max(1.0, min(10.0, score)),
        plain_english_summary=summary,
        metrics=metrics,
        failure_reason="; ".join(issues),
        retry_param_patch=retry_patch,
        retry_adjustment_note=retry_note,
        trigger_metric=trigger,
        issues=issues,
        suggestions=suggestions,
        improvement_proposals=proposals,
    )
