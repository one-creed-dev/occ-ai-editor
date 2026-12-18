"""Unified 8-Node Captain Roster & All-Captains Review Session (`nodes/captains_council.py`).

One Captain per domain node — NO bloated conversational sub-agent teams:
  - Each Captain owns: OCC Brain rules + deterministic/ML Tool Bench + Hard QC Gates + Self-Reflection Proposals.
  - Capability-based model routing: bulk/fast vision stays on Flash; high-judgment visual critique,
    orchestration, and Captain self-reflection route to Pro (or any configured specialist model).
"""

from __future__ import annotations

import json
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Literal

from pydantic import BaseModel

from core.gemini_client import GeminiRouter, ModelCapability
from core.schemas import DagNodeId, ProcessImprovementProposal, utc_now


class CaptainSpec(BaseModel):
    node_id: DagNodeId
    order: int
    title: str
    node_kind: Literal["operational", "taste", "orchestrator"]
    owns: str
    primary_engine: str
    tool_bench: list[str]
    execution_capability: ModelCapability | None = None
    critic_capability: ModelCapability | None = None
    reflection_capability: ModelCapability = "reflection"


CAPTAIN_ROSTER: tuple[CaptainSpec, ...] = (
    CaptainSpec(
        node_id="catalog_manager",
        order=0,
        title="Content Library & Catalog Captain",
        node_kind="operational",
        owns="Cloud GCS archive deduplication, 360p proxies, 6-frame storyboards, objective visual-truth tagging, and natural-language creative brief search.",
        primary_engine="Cloud Run Jobs (europe-west2) + FFmpeg + Gemini Flash Vision",
        tool_bench=[
            "gcs_crc32c_dedup",
            "ffmpeg_360p_proxy",
            "gcc_phat_multi_song_sync",
            "gemini_flash_storyboard_vision",
            "creative_brief_semantic_search",
        ],
        execution_capability="bulk_vision",
        critic_capability="bulk_vision",
        reflection_capability="reflection",
    ),
    CaptainSpec(
        node_id="sync_audio",
        order=1,
        title="Audio & Word-Timing Sync Captain",
        node_kind="operational",
        owns="Master song word-level forced alignment, strict monotonic timestamp repair, and millisecond camera-to-master waveform sync.",
        primary_engine="faster-whisper (CTranslate2) + GCC-PHAT / Bandpass Envelope",
        tool_bench=[
            "faster_whisper_small",
            "faster_whisper_medium",
            "gcc_phat_waveform_sync",
            "monotonic_word_repair",
        ],
        execution_capability=None,
        critic_capability=None,
        reflection_capability="reflection",
    ),
    CaptainSpec(
        node_id="base_take",
        order=2,
        title="Performance Take & Lip-Sync Captain",
        node_kind="operational",
        owns="Job-trimmed single-take lip-sync ranking, ad-lib linger hold rules, and filtering out broken/chatter takes.",
        primary_engine="Job-Trimmed Lip-Sync Ranker + Gemini Flash Passage Vision",
        tool_bench=[
            "job_trimmed_lipsync_ranker",
            "passage_window_trimmer",
            "single_take_continuity_gate",
        ],
        execution_capability="bulk_vision",
        critic_capability="bulk_vision",
        reflection_capability="reflection",
    ),
    CaptainSpec(
        node_id="3d_set_world",
        order=3,
        title="3D Production Design & World Captain",
        node_kind="taste",
        owns="Parametric Blender 5.3 3D environments (Gothic Cathedral, architectural sets), full-duration living-light animation, and zero-jump temporal continuity.",
        primary_engine="Headless Blender 5.3 (EEVEE -> Cycles Metal GPU)",
        tool_bench=[
            "blender53_eevee_3d",
            "blender53_cycles_metal_3d",
            "temporal_continuity_scanner",
        ],
        execution_capability="code_architect",
        critic_capability="visual_critic",
        reflection_capability="reflection",
    ),
    CaptainSpec(
        node_id="set_matte",
        order=4,
        title="Rotoscoping, Matting & Relight Captain",
        node_kind="operational",
        owns="S-Log3 filmic-toe green-screen extraction, clip-adaptive Lab chroma + RVM ResNet50 matting, directional relight, and 6-frame magenta VFX QC.",
        primary_engine="RVM ResNet50 (ONNX) + Clip-Adaptive Lab Chroma + OpenCV",
        tool_bench=[
            "rvm_mobilenetv3_adaptive",
            "rvm_resnet50_adaptive",
            "rvm_resnet50_strict_edge",
            "magenta_vfx_checkplate_qc",
        ],
        execution_capability=None,
        critic_capability="bulk_vision",
        reflection_capability="reflection",
    ),
    CaptainSpec(
        node_id="creative_edit",
        order=5,
        title="Creative Editor & Transitions Captain",
        node_kind="taste",
        owns="Multi-shot B-roll assembly from 520-clip catalog, DaVinci .fcpxml rebuild-from-raw & polish, 6 programmatic cinema tools, opt-in <=1.5s Veo bridges, DownstreamColorHint, and Transition Contact-Sheet QC.",
        primary_engine="Cloud Run (europe-west2) + OpenCV/FFmpeg Cinema Tool Bench + Pro EDL Director",
        tool_bench=[
            "broll_cutaway",
            "rapid_flicker_burst",
            "behind_tex_matte_broll",
            "film_flash_cut",
            "whip_pan_blur",
            "archival_4x3_inset",
            "davinci_fcpxml_importer",
            "veo_opt_in_bridge",
        ],
        execution_capability="orchestrator",
        critic_capability="visual_critic",
        reflection_capability="reflection",
    ),
    CaptainSpec(
        node_id="color_grade",
        order=6,
        title="35mm DI Finishing & Colorist Captain",
        node_kind="taste",
        owns="Unchained multi-pass French 35mm DI grading (LGG, Hue-vs-Hue/Sat, skin qualifier, FG/BG matte split, halation, film grain, dual .cube LUT export).",
        primary_engine="OCC 35mm Cinema DI Engine (OpenCV + FFmpeg 3D LUT)",
        tool_bench=[
            "french_35mm_di_global",
            "french_35mm_di_matte_split",
            "dual_monitor_cube_lut_baker",
        ],
        execution_capability=None,
        critic_capability="visual_critic",
        reflection_capability="reflection",
    ),
    CaptainSpec(
        node_id="captions",
        order=7,
        title="Typography, Foundry & Captions Captain",
        node_kind="taste",
        owns="Custom OCC_FreedomCharter.ttf glyph foundry, SongDramaMap dynamic 1-word/clause phrasing, cut-aware -80ms beat-lead timing, 0ms non-overlap, and luminance-scaled visual contrast QC.",
        primary_engine="FontTools Foundry + Pillow Kinetic Renderer + Visual Caption Fiend",
        tool_bench=[
            "pillow_kinetic_v3_no_overlap",
            "freedom_charter_v2_foundry",
            "caption_visual_contrast_fiend",
        ],
        execution_capability=None,
        critic_capability="visual_critic",
        reflection_capability="reflection",
    ),
    CaptainSpec(
        node_id="final_composite",
        order=8,
        title="Executive Finishing & Cross-Node Supervisor",
        node_kind="orchestrator",
        owns="End-to-end 6-frame visual coherence, full-timeline temporal jump detection, -14 LUFS loudness mastering, cross-node clash routing, and feedback distillation.",
        primary_engine="FFmpeg Mastering + Full-Timeline Temporal Scanner + Pro Visual Supervisor",
        tool_bench=[
            "final_master_lufs_auditor",
            "full_timeline_temporal_scanner",
            "cross_node_clash_router",
            "human_feedback_distiller",
        ],
        execution_capability="orchestrator",
        critic_capability="visual_critic",
        reflection_capability="reflection",
    ),
)


class CaptainAuditLLMOutput(BaseModel):
    health_grade: Literal["A", "B+", "B", "C+", "C"] = "B+"
    what_is_working: str = ""
    biggest_bottleneck: str = ""
    proposed_upgrade: str = ""
    observation: str = ""
    rationale: str = ""
    target_scope: Literal["self", "upstream", "downstream", "engineering_backlog"] = "self"
    severity: Literal["minor", "high", "architectural"] = "minor"
    quick_win: bool = True


class CaptainReviewEntry(BaseModel):
    node_id: DagNodeId
    title: str
    node_kind: Literal["operational", "taste", "orchestrator"]
    health_grade: str
    what_is_working: str
    biggest_bottleneck: str
    proposed_upgrade: str
    target_scope: str
    severity: str
    quick_win: bool
    proposal_id: str | None = None
    model_used: str = ""


def get_captains_roster(orch: Any, *, project_id: str | None = None) -> dict[str, Any]:
    """Return all 8 Captains, their live OCC Brain rules/proposals counts, and the capability routing table."""
    gemini = GeminiRouter(orch.settings)
    routing = gemini.describe_routing_table()
    all_props = orch.brain.list_process_proposals(limit=150)

    captains_out: list[dict[str, Any]] = []
    for cap in CAPTAIN_ROSTER:
        rules = orch.brain.list_node_rules(node_id=cap.node_id, project_id=project_id)
        ops = orch.brain.get_node_ops_memory(cap.node_id)
        open_props = [p for p in all_props if p.from_node == cap.node_id and p.status == "open"]
        applied_props = [p for p in all_props if p.from_node == cap.node_id and p.status == "applied"]
        captains_out.append(
            {
                **cap.model_dump(mode="json"),
                "critic_model": routing[cap.critic_capability]["model"] if cap.critic_capability else "deterministic",
                "reflection_model": routing[cap.reflection_capability]["model"],
                "active_rules_count": len(rules),
                "ops_policies_count": len(ops),
                "open_proposals_count": len(open_props),
                "applied_proposals_count": len(applied_props),
                "rules_preview": [r.title for r in rules[:4]],
            }
        )

    return {
        "total_captains": len(captains_out),
        "routing_table": routing,
        "captains": captains_out,
    }


def _collect_node_context(
    orch: Any,
    cap: CaptainSpec,
    *,
    project_id: str,
    evidence_nodes: dict[str, Any],
    catalog_summary: dict[str, Any],
    open_proposals: list[ProcessImprovementProposal],
) -> dict[str, Any]:
    rules = orch.brain.list_node_rules(node_id=cap.node_id, project_id=project_id)
    ops = orch.brain.get_node_ops_memory(cap.node_id)
    existing_open = [p.proposed_upgrade for p in open_proposals if p.from_node == cap.node_id]

    ctx: dict[str, Any] = {
        "node_id": cap.node_id,
        "title": cap.title,
        "node_kind": cap.node_kind,
        "owns": cap.owns,
        "primary_engine": cap.primary_engine,
        "tool_bench": cap.tool_bench,
        "active_rules": [f"[{r.scope}] {r.title}: {r.directive}" for r in rules],
        "ops_memory": [f"{o.preferred_tool} (wins={o.win_count}): {o.reason}" for o in ops],
        "already_open_proposals_do_not_repeat": existing_open,
    }

    if cap.node_id == "catalog_manager":
        ctx["live_telemetry"] = catalog_summary
    elif cap.node_id in evidence_nodes:
        node_info = evidence_nodes[cap.node_id]
        rcpt = node_info.get("receipt") or node_info.get("latest_receipt") or {}
        ctx["live_telemetry"] = {
            "project_id": project_id,
            "active_version": node_info.get("active_version"),
            "available_versions": len(node_info.get("versions") or []),
            "status": rcpt.get("status"),
            "score": rcpt.get("score"),
            "active_tool": rcpt.get("active_tool"),
            "retry_count": rcpt.get("retry_count"),
            "escalated": rcpt.get("escalated"),
            "summary": rcpt.get("plain_english_summary"),
            "metrics": rcpt.get("metrics"),
            "issues": rcpt.get("issues"),
            "suggestions": rcpt.get("suggestions"),
        }
    else:
        ctx["live_telemetry"] = {"note": f"No receipt recorded yet on {project_id}."}

    return ctx


def run_captains_review_session(
    orch: Any,
    *,
    project_id: str = "little_history_reel_3",
    persist_proposals: bool = True,
) -> dict[str, Any]:
    """Run a structured All-Captains Review Session across all 8 nodes (pure cloud Pro API calls, 0% local render CPU)."""
    gemini = GeminiRouter(orch.settings)
    model_used = gemini.model_for_capability("reflection")

    # Gather lightweight live evidence once (0 video rendering!)
    evidence_nodes: dict[str, Any] = {}
    try:
        ev = orch.dag_runner.get_dag_evidence(project_id)
        for n in ev.get("nodes", []):
            evidence_nodes[str(n.get("node_id"))] = n
    except Exception:
        pass

    clips = orch.stage2.list_clips()
    by_role: dict[str, int] = {}
    rich_count = 0
    for c in clips:
        if c.catalog_profile is not None:
            rich_count += 1
            r = c.catalog_profile.content_role
            by_role[r] = by_role.get(r, 0) + 1
    catalog_summary = {
        "total_clips": len(clips),
        "cloud_rich_cataloged": rich_count,
        "by_role": by_role,
    }

    open_props = orch.brain.list_process_proposals(status="open", limit=100)

    def _audit_one(cap: CaptainSpec) -> CaptainReviewEntry:
        ctx = _collect_node_context(
            orch,
            cap,
            project_id=project_id,
            evidence_nodes=evidence_nodes,
            catalog_summary=catalog_summary,
            open_proposals=open_props,
        )
        if orch.settings.offline_no_llm:
            return CaptainReviewEntry(
                node_id=cap.node_id,
                title=cap.title,
                node_kind=cap.node_kind,
                health_grade="B+",
                what_is_working=f"{cap.primary_engine} operational with {len(ctx['active_rules'])} active OCC Brain rule(s).",
                biggest_bottleneck="Offline test mode — live Pro reflection skipped.",
                proposed_upgrade="",
                target_scope="self",
                severity="minor",
                quick_win=True,
                proposal_id=None,
                model_used="offline_mode",
            )

        out = gemini.generate_structured(
            capability="reflection",
            prompt=(
                f"You are the **{cap.title}** (`{cap.node_id}`) inside One Creed Collective's AI Video Editor.\n"
                "We are running an All-Captains Process Audit BEFORE scaling to multi-shot B-roll edits (v0.3).\n"
                "Be brutally honest, concise, and practical — zero corporate fluff, zero generic AI advice.\n\n"
                f"YOUR CURRENT SYSTEM STATE & LIVE TELEMETRY:\n{json.dumps(ctx, indent=2, default=str)}\n\n"
                "INSTRUCTIONS:\n"
                "1. Give yourself an honest `health_grade` (A, B+, B, C+, C) based on real telemetry & gaps.\n"
                "2. `what_is_working`: 1 crisp sentence on what is genuinely solid in your node right now.\n"
                "3. `biggest_bottleneck`: 1 blunt sentence on the single biggest weakness holding your node back.\n"
                "4. `proposed_upgrade`: ONE concrete, buildable process or tool upgrade (do NOT repeat anything in "
                "`already_open_proposals_do_not_repeat`!). Prefer high-leverage fixes we can actually ship cleanly.\n"
                "5. Set `quick_win=true` if this can be implemented in <1 hour inside our existing stack, or `false` if it's a bigger architectural phase.\n"
                "Return strict JSON matching CaptainAuditLLMOutput."
            ),
            response_schema=CaptainAuditLLMOutput,
            temperature=0.25,
        )

        prop_id: str | None = None
        if persist_proposals and out.proposed_upgrade.strip():
            prop = ProcessImprovementProposal(
                proposal_id=f"prop_{cap.node_id[:6]}_{uuid.uuid4().hex[:6]}",
                from_node=cap.node_id,
                target_scope=out.target_scope,
                severity=out.severity,
                project_id=project_id,
                observation=out.observation.strip() or out.biggest_bottleneck.strip(),
                proposed_upgrade=out.proposed_upgrade.strip(),
                rationale=out.rationale.strip() or out.biggest_bottleneck.strip(),
            )
            saved = orch.brain.record_process_proposal(prop)
            prop_id = saved.proposal_id

        return CaptainReviewEntry(
            node_id=cap.node_id,
            title=cap.title,
            node_kind=cap.node_kind,
            health_grade=out.health_grade,
            what_is_working=out.what_is_working.strip(),
            biggest_bottleneck=out.biggest_bottleneck.strip(),
            proposed_upgrade=out.proposed_upgrade.strip(),
            target_scope=out.target_scope,
            severity=out.severity,
            quick_win=bool(out.quick_win),
            proposal_id=prop_id,
            model_used=model_used,
        )

    results_by_id: dict[str, CaptainReviewEntry] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(_audit_one, cap): cap for cap in CAPTAIN_ROSTER}
        for fut in as_completed(futs):
            cap = futs[fut]
            try:
                results_by_id[cap.node_id] = fut.result()
            except Exception as exc:
                results_by_id[cap.node_id] = CaptainReviewEntry(
                    node_id=cap.node_id,
                    title=cap.title,
                    node_kind=cap.node_kind,
                    health_grade="C",
                    what_is_working="Node operational.",
                    biggest_bottleneck=f"Captain audit call failed: {exc}",
                    proposed_upgrade="",
                    target_scope="self",
                    severity="minor",
                    quick_win=True,
                    model_used=model_used,
                )

    ordered = [results_by_id[c.node_id].model_dump(mode="json") for c in CAPTAIN_ROSTER]
    return {
        "session_id": f"council_{uuid.uuid4().hex[:8]}",
        "project_id": project_id,
        "model_used": model_used,
        "generated_at": utc_now().isoformat(),
        "total_captains": len(ordered),
        "reviews": ordered,
    }
