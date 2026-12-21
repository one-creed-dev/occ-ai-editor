"""Node 2 Runner (`base_take`): Runs/evaluates Stage 3 single-take selection & emits NodeQCReceipt."""

from __future__ import annotations

from core.occ_brain import OCCBrain
from core.schemas import CrossNodeConstraint, EditTimeline, NodeQCReceipt, StageSnapshot
from nodes.base import NodeToolRegistry, RegisteredTool, run_operational_node_with_qc
from nodes.base_take.base_take_qc import evaluate_base_take


def build_base_take_receipt(
    *,
    project_id: str,
    snapshot: StageSnapshot,
    timeline: EditTimeline | None,
    brain: OCCBrain | None = None,
    constraints: list[CrossNodeConstraint] | None = None,
) -> NodeQCReceipt:
    """Evaluate a Stage 3 snapshot through Node 2's operational QC contract and emit its receipt."""
    require_single = True
    if brain is not None:
        rules = brain.list_node_rules(node_id="base_take", project_id=project_id)
        for r in rules:
            if r.rule_id == "seed_base_single_take" and not r.active:
                require_single = False

    registry = NodeToolRegistry[StageSnapshot](
        "base_take",
        [
            RegisteredTool(
                name="job_trimmed_lipsync_ranker",
                tier=1,
                description="Ranks takes strictly by job-trimmed lip-sync accuracy over the exact reel window.",
                default_params={"cut_style": "single_take"},
                executor=lambda _p: snapshot,
            )
        ],
    )
    _, receipt = run_operational_node_with_qc(
        project_id=project_id,
        node_id="base_take",
        node_version=snapshot.version,
        registry=registry,
        evaluator=lambda snap, _p, tname: evaluate_base_take(
            snapshot=snap,
            timeline=timeline,
            require_single_take=require_single,
            tool_name=tname,
        ),
        base_params={
            "primary_clip_id": snapshot.params.get("primary_clip_id"),
            "primary_filename": snapshot.params.get("primary_filename"),
            "cut_style": snapshot.params.get("cut_style", "single_take"),
        },
        context={"cut_style": snapshot.params.get("cut_style", "single_take")},
        brain=brain,
        constraints=constraints,
        max_param_retries=0,
        max_escalations=0,
    )
    return receipt
