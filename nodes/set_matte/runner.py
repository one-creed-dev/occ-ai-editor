"""Node 3 Runner (`set_matte`): Tool-tiered green-screen matting & 2D set compositing with bounded escalation."""

from __future__ import annotations

from typing import Any

from core.occ_brain import OCCBrain
from core.schemas import CrossNodeConstraint, NodeQCReceipt, StageSnapshot
from nodes.base import NodeToolRegistry, RegisteredTool, run_operational_node_with_qc
from nodes.set_matte.matte_edge_qc import evaluate_set_matte_snapshot
from pipeline.stage4_fine_edit import Stage4FineEditService


def build_set_matte_registry(
    *,
    stage4: Stage4FineEditService,
    project_id: str,
    stage3_version: int,
    set_id: str,
) -> NodeToolRegistry[StageSnapshot]:
    """Build the ordered 3-tier tool registry for green-screen matting & compositing."""

    def _run_with_params(params: dict[str, Any]) -> StageSnapshot:
        return stage4.run(
            project_id=project_id,
            stage3_version=stage3_version,
            set_id=set_id,
            light_wrap_strength=params.get("light_wrap_strength"),
            subtle_motion=params.get("subtle_motion"),
            target_height=int(params.get("target_height", 1280)),
        )

    return NodeToolRegistry[StageSnapshot](
        "set_matte",
        [
            RegisteredTool(
                name="rvm_mobilenetv3_adaptive",
                tier=1,
                description="Fast MobileNetV3 + Lab adaptive keyer for clean bright non-log footage or drafts.",
                default_params={"target_height": 960},
                executor=_run_with_params,
            ),
            RegisteredTool(
                name="rvm_resnet50_adaptive",
                tier=2,
                description="Studio ResNet50 RVM + clip-adaptive Lab chroma + filmic S-Log3 toe + temporal smoothing at 720x1280.",
                default_params={"target_height": 1280, "downsample_ratio": 0.30, "temporal_smooth": True},
                executor=_run_with_params,
            ),
            RegisteredTool(
                name="rvm_resnet50_strict_edge",
                tier=3,
                description="ResNet50 high-precision edge lock with restrained light-wrap for difficult high-contrast sets.",
                default_params={"target_height": 1280, "light_wrap_strength": 0.08, "temporal_smooth": True},
                executor=_run_with_params,
            ),
        ],
    )


def run_set_matte_node(
    *,
    stage4: Stage4FineEditService,
    project_id: str,
    stage3_version: int,
    set_id: str,
    is_log_profile: bool = True,
    is_green_screen: bool = True,
    brain: OCCBrain | None = None,
    constraints: list[CrossNodeConstraint] | None = None,
    existing_snapshot: StageSnapshot | None = None,
) -> tuple[StageSnapshot, NodeQCReceipt]:
    """Run or audit Node 3 (`set_matte`) with Operational Memory tool selection and bounded escalation."""
    if existing_snapshot is not None:
        # Fast receipt construction for already-cached v7_adaptive snapshots (zero re-matting!)
        tool_name = (
            "bypass_greenscreen"
            if existing_snapshot.params.get("mode") == "bypass_greenscreen"
            else "rvm_resnet50_adaptive"
        )
        registry = NodeToolRegistry[StageSnapshot](
            "set_matte",
            [
                RegisteredTool(
                    name=tool_name,
                    tier=1,
                    description="Cached studio matte snapshot.",
                    default_params={},
                    executor=lambda _p: existing_snapshot,
                )
            ],
        )
        return run_operational_node_with_qc(
            project_id=project_id,
            node_id="set_matte",
            node_version=existing_snapshot.version,
            registry=registry,
            evaluator=lambda snap, _p, tname: evaluate_set_matte_snapshot(
                snapshot=snap,
                tool_name=tname,
            ),
            base_params={
                "set_id": existing_snapshot.params.get("set_id"),
                "target_height": existing_snapshot.params.get("target_height", 1280),
                "light_wrap_strength": existing_snapshot.params.get("light_wrap_strength", 0.14),
            },
            context={"is_log_profile": is_log_profile, "is_green_screen": is_green_screen},
            brain=brain,
            constraints=constraints,
            forced_tool=tool_name,
            max_param_retries=0,
            max_escalations=0,
        )

    registry = build_set_matte_registry(
        stage4=stage4,
        project_id=project_id,
        stage3_version=stage3_version,
        set_id=set_id,
    )
    next_v = stage4.versioning.next_version(project_id, "stage4_fine")
    snap, receipt = run_operational_node_with_qc(
        project_id=project_id,
        node_id="set_matte",
        node_version=next_v,
        registry=registry,
        evaluator=lambda s, _p, tname: evaluate_set_matte_snapshot(snapshot=s, tool_name=tname),
        base_params={"set_id": set_id},
        context={"is_log_profile": is_log_profile, "is_green_screen": is_green_screen},
        brain=brain,
        constraints=constraints,
        max_param_retries=2,
        max_escalations=1,
    )
    # Persist final receipt alongside snapshot
    receipt = receipt.model_copy(update={"node_version": snap.version})
    stage4.storage.put_json(
        receipt.model_dump(mode="json"),
        stage4.settings.bucket_proxies,
        f"{stage4.versioning.stage_prefix(project_id, 'stage4_fine', snap.version)}/qc_receipt.json",
    )
    return snap, receipt
