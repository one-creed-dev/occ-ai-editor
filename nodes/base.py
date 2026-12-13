"""Shared node execution contracts, Tool Registry, and bounded self-healing QC runner.

Operational nodes run through `run_operational_node_with_qc`:
  1. Consult OCC Brain Operational Memory to pick the proven winning tool for this footage context
     (defaulting to Tier 1 when no prior policy exists).
  2. Execute tool -> run dedicated node QC.
  3. If hard QC fails: apply QC's parameter patch and retry (strictly capped at `max_param_retries=2`).
  4. If still failing: escalate to the next registered tool tier (capped at `max_escalations=1`),
     logging a `ToolSwitchRecord` and persisting the new winning tool into OCC Brain Operational Memory.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from core.occ_brain import OCCBrain
from core.schemas import (
    CrossNodeConstraint,
    DagNodeId,
    NodeAttemptRecord,
    NodeLearningEntry,
    NodeQCReceipt,
    ProcessImprovementProposal,
    QCReceiptStatus,
    ToolSwitchRecord,
)

TOutput = TypeVar("TOutput")


@dataclass
class NodeQCEval:
    """Result returned by a node's dedicated QC agent on a single attempt."""

    passed: bool
    score: float
    plain_english_summary: str
    metrics: dict[str, Any] = field(default_factory=dict)
    failure_reason: str = ""
    retry_param_patch: dict[str, Any] = field(default_factory=dict)
    retry_adjustment_note: str = ""
    evidence_uris: dict[str, str] = field(default_factory=dict)
    issues: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    trigger_metric: str = ""
    improvement_proposals: list[ProcessImprovementProposal] = field(default_factory=list)


@dataclass
class RegisteredTool(Generic[TOutput]):
    """Single runnable tool/model tier registered for an operational node."""

    name: str
    tier: int
    description: str
    default_params: dict[str, Any]
    executor: Callable[[dict[str, Any]], TOutput]


class NodeToolRegistry(Generic[TOutput]):
    """Ordered registry of tool tiers for a single operational DAG node."""

    def __init__(self, node_id: DagNodeId, tools: list[RegisteredTool[TOutput]]) -> None:
        self.node_id = node_id
        self.tools = sorted(tools, key=lambda t: t.tier)

    def get(self, tool_name: str) -> RegisteredTool[TOutput] | None:
        for t in self.tools:
            if t.name == tool_name:
                return t
        return None

    def next_tier(self, current_tool_name: str) -> RegisteredTool[TOutput] | None:
        for idx, t in enumerate(self.tools):
            if t.name == current_tool_name and idx + 1 < len(self.tools):
                return self.tools[idx + 1]
        return None

    def select_starting_tool(
        self,
        *,
        brain: OCCBrain | None,
        context: dict[str, Any],
        forced_tool: str | None = None,
    ) -> tuple[RegisteredTool[TOutput], dict[str, Any], list[str]]:
        """Choose the starting tool tier using explicit override -> Operational Memory -> Tier 1."""
        influences: list[str] = []
        if forced_tool:
            found = self.get(forced_tool)
            if found is not None:
                return found, dict(found.default_params), [f"explicit_tool:{forced_tool}"]

        if brain is not None:
            pol = brain.resolve_preferred_tool(self.node_id, context)
            if pol is not None:
                found = self.get(pol.preferred_tool)
                if found is not None:
                    merged = {**found.default_params, **pol.default_params}
                    influences.append(
                        f"ops_memory:{pol.policy_id} -> {pol.preferred_tool} (wins={pol.win_count})"
                    )
                    return found, merged, influences

        first = self.tools[0]
        return first, dict(first.default_params), influences


def run_operational_node_with_qc(
    *,
    project_id: str,
    node_id: DagNodeId,
    node_version: int,
    registry: NodeToolRegistry[TOutput],
    evaluator: Callable[[TOutput, dict[str, Any], str], NodeQCEval],
    base_params: dict[str, Any],
    context: dict[str, Any],
    brain: OCCBrain | None = None,
    constraints: list[CrossNodeConstraint] | None = None,
    forced_tool: str | None = None,
    max_param_retries: int = 2,
    max_escalations: int = 1,
) -> tuple[TOutput, NodeQCReceipt]:
    """Execute an operational node with bounded parameter retries + automatic tool escalation."""
    applied_constraints = list(constraints or [])
    active_tool, tool_defaults, influences = registry.select_starting_tool(
        brain=brain,
        context=context,
        forced_tool=forced_tool,
    )

    # Pull active Brain rules for this node and apply hard_rule param overrides cleanly
    if brain is not None:
        rules = brain.list_node_rules(node_id=node_id, project_id=project_id)
        for r in rules:
            influences.append(f"{r.scope}:{r.title}")
            if r.scope == "hard_rule":
                for k, v in r.param_overrides.items():
                    tool_defaults.setdefault(k, v)

    params: dict[str, Any] = {**tool_defaults, **base_params}
    for c in applied_constraints:
        params.update(c.param_overrides)
        influences.append(f"cross_node_constraint:{c.clash_type}->{c.directive}")

    attempts: list[NodeAttemptRecord] = []
    tool_switches: list[ToolSwitchRecord] = []
    escalations_used = 0
    retries_on_current_tool = 0
    attempt_num = 0

    last_output: TOutput | None = None
    last_eval: NodeQCEval | None = None

    while True:
        attempt_num += 1
        output = active_tool.executor(dict(params))
        qc_eval = evaluator(output, dict(params), active_tool.name)
        last_output = output
        last_eval = qc_eval

        attempts.append(
            NodeAttemptRecord(
                attempt=attempt_num,
                tool_name=active_tool.name,
                params=dict(params),
                passed=qc_eval.passed,
                score=round(qc_eval.score, 2),
                metrics=dict(qc_eval.metrics),
                failure_reason="" if qc_eval.passed else (qc_eval.failure_reason or "; ".join(qc_eval.issues)),
                adjustment_made=qc_eval.retry_adjustment_note if not qc_eval.passed else "",
            )
        )

        if qc_eval.passed:
            break

        # 1. Bounded parameter retry on the current tool (max 2 retries)
        if retries_on_current_tool < max_param_retries and qc_eval.retry_param_patch:
            retries_on_current_tool += 1
            params.update(qc_eval.retry_param_patch)
            continue

        # 2. Automatic tool escalation along the registry (max 1 escalation)
        if escalations_used < max_escalations:
            nxt = registry.next_tier(active_tool.name)
            if nxt is not None:
                prev_name = active_tool.name
                reason = qc_eval.failure_reason or "; ".join(qc_eval.issues) or "QC gate failed after retries"
                tool_switches.append(
                    ToolSwitchRecord(
                        from_tool=prev_name,
                        to_tool=nxt.name,
                        trigger_metric=qc_eval.trigger_metric or "qc_passed=false",
                        reason=reason,
                    )
                )
                active_tool = nxt
                params = {**nxt.default_params, **base_params}
                for c in applied_constraints:
                    params.update(c.param_overrides)
                escalations_used += 1
                retries_on_current_tool = 0
                continue

        # Exhausted bounded retries and escalations — halt cleanly and report failure
        break

    assert last_output is not None and last_eval is not None

    if last_eval.passed and tool_switches:
        status: QCReceiptStatus = "escalated_passed"
    elif last_eval.passed and len(attempts) > 1:
        status = "auto_fixed"
    elif last_eval.passed:
        status = "passed"
    else:
        status = "failed"

    # Persist winning tool / escalation lesson into OCC Brain Operational Memory
    if brain is not None and last_eval.passed and (tool_switches or len(attempts) > 1):
        win_reason = (
            f"Escalated from {tool_switches[-1].from_tool} -> {active_tool.name}: {tool_switches[-1].reason}"
            if tool_switches
            else f"Auto-fixed after {len(attempts) - 1} retry(s): {attempts[-2].adjustment_made}"
        )
        if context:
            brain.record_tool_win(
                node_id=node_id,
                context_match=context,
                tool_name=active_tool.name,
                default_params={k: v for k, v in params.items() if isinstance(v, (str, int, float, bool))},
                reason=win_reason,
            )
        brain.append_node_learning(
            NodeLearningEntry(
                learning_id=f"lrn_{node_id}_{uuid.uuid4().hex[:8]}",
                node_id=node_id,
                project_id=project_id,
                category="tool_escalation" if tool_switches else "operational_fix",
                summary=win_reason,
                what_worked=f"{active_tool.name} passed QC ({last_eval.score:.1f}/10).",
                what_clashed=attempts[0].failure_reason,
                metrics=last_eval.metrics,
            )
        )

    summary = last_eval.plain_english_summary
    if status == "escalated_passed":
        sw = tool_switches[-1]
        summary = (
            f"Auto-escalated from {sw.from_tool} to {sw.to_tool} ({sw.reason}); "
            f"passed QC at {last_eval.score:.1f}/10."
        )
    elif status == "auto_fixed":
        summary = f"Auto-fixed after {len(attempts) - 1} retry(s) on {active_tool.name}: {summary}"

    # Persist any agent self-reflection process improvement proposals to OCC Brain!
    if brain is not None and last_eval.improvement_proposals:
        for prop in last_eval.improvement_proposals:
            try:
                brain.record_process_proposal(
                    prop.model_copy(update={"project_id": prop.project_id or project_id})
                )
            except Exception:
                pass

    receipt = NodeQCReceipt(
        receipt_id=f"rcpt_{node_id}_v{node_version}_{uuid.uuid4().hex[:6]}",
        project_id=project_id,
        node_id=node_id,
        node_version=node_version,
        node_kind="operational",
        status=status,
        active_tool=active_tool.name,
        retry_count=max(0, len(attempts) - 1),
        escalated=bool(tool_switches),
        score=round(last_eval.score, 2),
        plain_english_summary=summary,
        params_used={k: v for k, v in params.items() if isinstance(v, (str, int, float, bool, list, dict))},
        metrics=last_eval.metrics,
        attempts=attempts,
        tool_switches=tool_switches,
        cross_node_constraints_applied=[c.model_copy(update={"resolved": last_eval.passed}) for c in applied_constraints],
        brain_influences=influences,
        evidence_uris=last_eval.evidence_uris,
        issues=last_eval.issues,
        suggestions=last_eval.suggestions,
        improvement_proposals=last_eval.improvement_proposals,
    )
    return last_output, receipt
