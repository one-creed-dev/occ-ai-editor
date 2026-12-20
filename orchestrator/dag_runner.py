"""6-Node DAG Execution Engine, Cross-Node Constraint Repair & Backend Evidence Assembler."""

from __future__ import annotations

import uuid
from typing import Any

from core.cinema_di import COLOR_ENGINE_VERSION, FRENCH_CINEMA_PRESETS
from core.config import OCCSettings
from core.matting_engine import MATTE_ENGINE_VERSION
from core.occ_brain import ALL_DAG_NODES, OCCBrain
from core.schemas import (
    DAGCompositeManifest,
    DagNodeId,
    NodeLearningEntry,
    NodeQCReceipt,
    StageSnapshot,
)
from core.set_generator import BYPASS_SET_ID
from core.storage import StorageBackend
from core.versioning import StageVersionManager
from nodes.base_take.runner import build_base_take_receipt
from nodes.captions.runner import run_captions_node
from nodes.color_grade.runner import build_color_grade_receipt, run_color_grade_node
from nodes.final_composite.runner import run_final_composite_node
from nodes.set_matte.runner import run_set_matte_node
from nodes.sync_audio.runner import run_sync_audio_node
from nodes.world_3d.runner import build_world_3d_receipt
from pipeline.stage1_song_library import SongLibraryService
from pipeline.stage2_footage_catalog import FootageCatalogService
from pipeline.stage3_rough_cut import Stage3RoughCutService
from pipeline.stage4_fine_edit import Stage4FineEditService
from pipeline.stage5_color_grade import Stage5ColorGradeService
from pipeline.stage6_captions_audio import CAPTION_ENGINE_VERSION, Stage6CaptionsAudioService


class DAGRunner:
    """Executes, audits, swaps, and repairs the 6-node immutable OCC video DAG."""

    def __init__(
        self,
        *,
        settings: OCCSettings,
        storage: StorageBackend,
        versioning: StageVersionManager,
        brain: OCCBrain,
        stage1: SongLibraryService,
        stage2: FootageCatalogService,
        stage3: Stage3RoughCutService,
        stage4: Stage4FineEditService,
        stage5: Stage5ColorGradeService,
        stage6: Stage6CaptionsAudioService,
    ) -> None:
        self.settings = settings
        self.storage = storage
        self.versioning = versioning
        self.brain = brain
        self.stage1 = stage1
        self.stage2 = stage2
        self.stage3 = stage3
        self.stage4 = stage4
        self.stage5 = stage5
        self.stage6 = stage6

    def _load_receipt_for_stage(
        self,
        project_id: str,
        stage: str,
        version: int,
    ) -> NodeQCReceipt | None:
        bucket = self.settings.bucket_final_renders if stage == "stage6_captions" else self.settings.bucket_proxies
        key = f"projects/{project_id}/stages/{stage}/v{version}/qc_receipt.json"
        if self.storage.exists(bucket, key):
            try:
                return NodeQCReceipt.model_validate(self.storage.get_json(bucket, key))
            except Exception:
                return None
        return None

    def audit_active_dag(
        self,
        *,
        project_id: str,
        auto_repair_clashes: bool = True,
        save_manifest: bool = True,
    ) -> DAGCompositeManifest:
        """Build & audit all 6 NodeQCReceipts + Overall Cross-Node Critic for the active DAG lineage."""
        head = self.versioning.get_head(project_id)
        if head is None:
            raise FileNotFoundError(f"Project '{project_id}' not found.")

        s3 = self.versioning.get_snapshot(project_id, "stage3_rough")
        s4 = self.versioning.get_snapshot(project_id, "stage4_fine")
        s5 = self.versioning.get_snapshot(project_id, "stage5_color")
        s6 = self.versioning.get_snapshot(project_id, "stage6_captions")
        if not (s3 and s4 and s5 and s6):
            raise FileNotFoundError(f"Project '{project_id}' is missing one or more rendered stages.")

        manifest = self.stage1.load_manifest(head.song_id)
        s3_tl = self.versioning.get_timeline(project_id, "stage3_rough", s3.version, "A")
        primary_clip_id = str(s3.params.get("primary_clip_id") or (s3_tl.clips[0].clip_id if s3_tl and s3_tl.clips else ""))
        clip_item = None
        if primary_clip_id:
            try:
                clip_item = self.stage2.get_clip(primary_clip_id)
            except Exception:
                clip_item = None

        # Node 1: sync_audio
        _, rcpt_sync = run_sync_audio_node(
            project_id=project_id,
            manifest=manifest,
            clip=clip_item,
            window_start_ms=head.window_start_ms,
            window_end_ms=head.window_end_ms,
            brain=self.brain,
            node_version=1,
        )

        # Node 2: base_take
        rcpt_base = build_base_take_receipt(
            project_id=project_id,
            snapshot=s3,
            timeline=s3_tl,
            brain=self.brain,
        )
        self.storage.put_json(
            rcpt_base.model_dump(mode="json"),
            self.settings.bucket_proxies,
            f"{self.versioning.stage_prefix(project_id, 'stage3_rough', s3.version)}/qc_receipt.json",
        )

        # Optional Node 3: 3d_set_world (dedicated 3D Environment Architect & Temporal Seam Critic)
        rcpt_world3d = build_world_3d_receipt(
            project_id=project_id,
            stage4_snapshot=s4,
            brain=self.brain,
        )

        # Node 4: set_matte (green-screen keying, relighting & edge integration)
        is_log = bool(s3_tl.clips[0].is_log_profile) if s3_tl and s3_tl.clips else True
        is_gs = bool(s3_tl.clips[0].is_green_screen) if s3_tl and s3_tl.clips else True
        _, rcpt_matte = run_set_matte_node(
            stage4=self.stage4,
            project_id=project_id,
            stage3_version=s3.version,
            set_id=str(s4.params.get("set_id") or BYPASS_SET_ID),
            is_log_profile=is_log,
            is_green_screen=is_gs,
            brain=self.brain,
            existing_snapshot=s4,
        )
        self.storage.put_json(
            rcpt_matte.model_dump(mode="json"),
            self.settings.bucket_proxies,
            f"{self.versioning.stage_prefix(project_id, 'stage4_fine', s4.version)}/qc_receipt.json",
        )

        # Node 4: color_grade (Taste Node)
        rcpt_color = build_color_grade_receipt(
            project_id=project_id,
            snapshot=s5,
            brain=self.brain,
        )
        self.storage.put_json(
            rcpt_color.model_dump(mode="json"),
            self.settings.bucket_proxies,
            f"{self.versioning.stage_prefix(project_id, 'stage5_color', s5.version)}/qc_receipt.json",
        )

        # Node 5: captions (SEPARATED Node)
        _, rcpt_caps = run_captions_node(
            project_id=project_id,
            manifest=manifest,
            window_start_ms=head.window_start_ms,
            window_end_ms=head.window_end_ms,
            caption_style_name=str(s6.params.get("caption_style_name") or "occ_freedom_charter"),
            burn_captions=bool(s6.params.get("burn_captions", True)),
            width=s3_tl.width if s3_tl else 1080,
            height=s3_tl.height if s3_tl else 1920,
            node_version=s6.version,
            brain=self.brain,
        )
        # Attach Stage 6 Visual Caption QC Fiend proof sheet & contrast telemetry to Node 5 receipt
        cap_sheet_uri = s6.params.get("caption_qc_contact_sheet_uri")
        if cap_sheet_uri:
            cap_ev = dict(rcpt_caps.evidence_uris)
            cap_ev["caption_qc_contact_sheet"] = str(cap_sheet_uri)
            cap_metrics = dict(rcpt_caps.metrics)
            if s6.params.get("caption_visual_score") is not None:
                cap_metrics["visual_legibility_score"] = s6.params.get("caption_visual_score")
            if s6.params.get("caption_contrast_ratio") is not None:
                cap_metrics["wcag_contrast_ratio"] = s6.params.get("caption_contrast_ratio")
            rcpt_caps = rcpt_caps.model_copy(
                update={"evidence_uris": cap_ev, "metrics": cap_metrics}
            )

        upstream: dict[str, NodeQCReceipt] = {
            "sync_audio": rcpt_sync,
            "base_take": rcpt_base,
            "3d_set_world": rcpt_world3d,
            "set_matte": rcpt_matte,
            "color_grade": rcpt_color,
            "captions": rcpt_caps,
        }

        # Node 6: final_composite + Overall Cross-Node Critic
        # Reuse cached Node 6 visual coherence receipt when this exact stage6 version was already audited (instant ~0.4s switch!)
        loaded_r = self._load_receipt_for_stage(project_id, "stage6_captions", s6.version)
        cached_rcpt_final: NodeQCReceipt | None = (
            loaded_r
            if loaded_r is not None
            and loaded_r.status in {"passed", "escalated_passed"}
            and loaded_r.score >= 8.5
            and loaded_r.evidence_uris.get("final_coherence_sheet")
            else None
        )

        if cached_rcpt_final is not None:
            rcpt_final = cached_rcpt_final
            constraints = []
        else:
            s6, rcpt_final, constraints = run_final_composite_node(
                stage6=self.stage6,
                project_id=project_id,
                stage5_version=s5.version,
                caption_style_name=str(s6.params.get("caption_style_name") or "occ_freedom_charter"),
                burn_captions=bool(s6.params.get("burn_captions", True)),
                fade_out_ms=int(s6.params.get("fade_out_ms", 1200)),
                upstream_receipts=upstream,
                existing_snapshot=s6,
            )

        repair_cycles = 0
        # Bounded Cross-Node Repair Cycle (max 1 pass when Overall Critic detects a clash!)
        if auto_repair_clashes and constraints:
            repair_cycles = 1
            color_constraints = [c for c in constraints if c.to_node == "color_grade"]
            matte_constraints = [c for c in constraints if c.to_node == "set_matte"]
            cap_constraints = [c for c in constraints if c.to_node == "captions"]

            if matte_constraints:
                s4, rcpt_matte = run_set_matte_node(
                    stage4=self.stage4,
                    project_id=project_id,
                    stage3_version=s3.version,
                    set_id=str(s4.params.get("set_id") or BYPASS_SET_ID),
                    is_log_profile=is_log,
                    is_green_screen=is_gs,
                    brain=self.brain,
                    constraints=matte_constraints,
                )
                upstream["set_matte"] = rcpt_matte

            if color_constraints or matte_constraints:
                merged_overrides: dict[str, Any] = {}
                for c in color_constraints:
                    merged_overrides.update(c.param_overrides)
                s5, rcpt_color = run_color_grade_node(
                    stage5=self.stage5,
                    project_id=project_id,
                    stage4_version=s4.version,
                    preset_name=str(s5.params.get("preset_name") or "french_nocturne_35mm"),
                    mood_note=str(s5.params.get("mood_note") or head.prompt),
                    brain=self.brain,
                    constraints=color_constraints,
                    param_overrides=merged_overrides,
                    render_preview=False,
                )
                upstream["color_grade"] = rcpt_color

            if cap_constraints:
                cap_overrides: dict[str, Any] = {}
                for c in cap_constraints:
                    cap_overrides.update(c.param_overrides)
                _, rcpt_caps = run_captions_node(
                    project_id=project_id,
                    manifest=manifest,
                    window_start_ms=head.window_start_ms,
                    window_end_ms=head.window_end_ms,
                    caption_style_name=str(s6.params.get("caption_style_name") or "occ_bold_clean"),
                    burn_captions=bool(s6.params.get("burn_captions", True)),
                    node_version=s6.version + 1,
                    brain=self.brain,
                    constraints=cap_constraints,
                    style_overrides=cap_overrides,
                )
                upstream["captions"] = rcpt_caps

            # Re-assemble Node 6 after cross-node constraint repair
            s6, rcpt_final, remaining_constraints = run_final_composite_node(
                stage6=self.stage6,
                project_id=project_id,
                stage5_version=s5.version,
                caption_style_name=str(s6.params.get("caption_style_name") or "occ_bold_clean"),
                burn_captions=bool(s6.params.get("burn_captions", True)),
                fade_out_ms=int(s6.params.get("fade_out_ms", 1200)),
                upstream_receipts=upstream,
                existing_snapshot=None,
            )
            self.versioning.set_active_version(project_id, "stage6_captions", s6.version)
            resolved_constraints = [
                c.model_copy(update={"resolved": len(remaining_constraints) == 0}) for c in constraints
            ]
            for c in resolved_constraints:
                self.brain.append_node_learning(
                    NodeLearningEntry(
                        learning_id=f"lrn_clash_{uuid.uuid4().hex[:8]}",
                        node_id="final_composite",
                        project_id=project_id,
                        category="cross_node_clash",
                        summary=f"{c.clash_type}: routed '{c.directive}' -> {c.to_node} (resolved={c.resolved}).",
                        what_worked=rcpt_final.plain_english_summary if c.resolved else "",
                        what_clashed=c.directive,
                    )
                )
            constraints = resolved_constraints
            if rcpt_final.status == "passed":
                rcpt_final = rcpt_final.model_copy(
                    update={
                        "status": "auto_fixed",
                        "retry_count": 1,
                        "cross_node_constraints_applied": resolved_constraints,
                        "plain_english_summary": (
                            f"Cross-node critic caught {len(resolved_constraints)} clash(es) and auto-repaired "
                            f"upstream node(s): {rcpt_final.plain_english_summary}"
                        ),
                    }
                )

        if rcpt_final.improvement_proposals:
            for prop in rcpt_final.improvement_proposals:
                try:
                    self.brain.record_process_proposal(prop)
                except Exception:
                    pass

        all_receipts = {**upstream, "final_composite": rcpt_final}
        overall_passed = all(r.status != "failed" for r in all_receipts.values())
        scored_receipts = [r for r in all_receipts.values() if r.status != "skipped"]
        overall_score = round(
            sum(r.score for r in scored_receipts) / max(1, len(scored_receipts)),
            2,
        )
        passed_n = sum(1 for r in all_receipts.values() if r.status != "failed")
        auto_n = sum(1 for r in all_receipts.values() if r.status in ("auto_fixed", "escalated_passed"))

        comp_manifest = DAGCompositeManifest(
            manifest_id=f"{project_id}_comp_pending",
            project_id=project_id,
            composite_version=1,
            node_versions={
                "sync_audio": 1,
                "base_take": s3.version,
                "3d_set_world": s4.version,
                "set_matte": s4.version,
                "color_grade": s5.version,
                "captions": s6.version,
                "final_composite": s6.version,
            },
            node_receipts=all_receipts,
            cross_node_constraints=constraints,
            repair_cycles_run=repair_cycles,
            overall_passed=overall_passed,
            overall_score=overall_score,
            overall_summary=(
                f"{passed_n}/{len(all_receipts)} nodes passed QC"
                + (f" ({auto_n} auto-fixed/escalated)" if auto_n else "")
                + f" · avg score {overall_score:.1f}/10."
            ),
            final_clean_uri=s6.final_clean_uri,
        )
        if save_manifest:
            comp_manifest = self.versioning.save_composite_manifest(comp_manifest)
        return comp_manifest

    def get_dag_evidence(self, project_id: str) -> dict[str, Any]:
        """Return full 6-node DAG lineage, per-node receipts, Brain memory, and feedback audit trail."""
        head = self.versioning.get_head(project_id)
        if head is None:
            raise FileNotFoundError(f"Project '{project_id}' not found.")

        latest_manifest = self.versioning.get_composite_manifest(project_id)
        # Ensure active versions match the latest composite manifest; if missing or stale, audit once cleanly
        expected_versions = {
            "base_take": head.active_versions.get("stage3_rough", 1),
            "3d_set_world": head.active_versions.get("stage4_fine", 1),
            "set_matte": head.active_versions.get("stage4_fine", 1),
            "color_grade": head.active_versions.get("stage5_color", 1),
            "final_composite": head.active_versions.get("stage6_captions", 1),
        }
        needs_audit = latest_manifest is None or any(
            latest_manifest.node_versions.get(k) != v for k, v in expected_versions.items()
        )
        if needs_audit:
            latest_manifest = self.audit_active_dag(
                project_id=project_id,
                auto_repair_clashes=False,
                save_manifest=True,
            )

        assert latest_manifest is not None

        # Collect clickable version histories for each stage-backed node
        stage_map: dict[DagNodeId, str | None] = {
            "sync_audio": None,
            "base_take": "stage3_rough",
            "3d_set_world": "stage4_fine",
            "set_matte": "stage4_fine",
            "creative_edit": None,
            "vfx_foundry": None,
            "color_grade": "stage5_color",
            "captions": "stage6_captions",
            "final_composite": "stage6_captions",
        }
        node_labels: dict[DagNodeId, tuple[str, str]] = {
            "sync_audio": ("Song Intel & Sync", "operational"),
            "base_take": ("Base Take / Trim", "operational"),
            "3d_set_world": ("3D World (Optional)", "taste"),
            "set_matte": ("Matte & Composite", "operational"),
            "creative_edit": ("Creative Edit (Optional)", "taste"),
            "vfx_foundry": ("VFX & Comps Foundry", "taste"),
            "color_grade": ("Color Grade", "taste"),
            "captions": ("Captions", "taste"),
            "final_composite": ("Final Composite", "operational"),
        }

        nodes_payload: list[dict[str, Any]] = []
        for nid in ALL_DAG_NODES:
            label, kind = node_labels[nid]
            st_name = stage_map[nid]
            versions_info: list[dict[str, Any]] = []
            if st_name is not None:
                for v in self.versioning.list_stage_versions(project_id, st_name):  # type: ignore[arg-type]
                    snap = self.versioning.get_snapshot(project_id, st_name, v)  # type: ignore[arg-type]
                    if snap is None:
                        continue
                    v_label = self._version_pill_label(nid, snap)
                    versions_info.append(
                        {
                            "version": v,
                            "label": v_label,
                            "passed": snap.critique.passed,
                            "score": snap.critique.score,
                            "created_at": snap.created_at.isoformat(),
                            "active": latest_manifest.node_versions.get(nid) == v,
                        }
                    )
            elif nid == "creative_edit":
                from nodes.creative_edit.agent import CreativeEditCaptain

                ce_cap = CreativeEditCaptain(settings=self.settings, storage=self.storage, brain=self.brain)
                saved_plans = ce_cap.list_plans(project_id)
                if saved_plans:
                    for p_idx, pl in enumerate(saved_plans[:6], start=1):
                        versions_info.append(
                            {
                                "version": p_idx,
                                "label": f"{pl.style_name} ({len(pl.events)} moves)",
                                "passed": pl.critic_score >= 7.5,
                                "score": pl.critic_score,
                                "created_at": pl.created_at.isoformat(),
                                "active": p_idx == 1,
                            }
                        )
                else:
                    versions_info.append(
                        {
                            "version": 1,
                            "label": "Clean Single Take (Passthrough)",
                            "passed": True,
                            "score": 9.2,
                            "created_at": head.updated_at.isoformat(),
                            "active": True,
                        }
                    )
            else:
                versions_info.append(
                    {
                        "version": 1,
                        "label": "Song Intel & Whisper Sync v1",
                        "passed": True,
                        "score": latest_manifest.node_receipts.get(nid, NodeQCReceipt(receipt_id="r", project_id=project_id, node_id=nid)).score,
                        "created_at": latest_manifest.created_at.isoformat(),
                        "active": True,
                    }
                )

            rcpt = latest_manifest.node_receipts.get(nid)
            if nid == "creative_edit" and rcpt is None:
                from nodes.creative_edit.agent import CreativeEditCaptain

                ce_plans = CreativeEditCaptain(settings=self.settings, storage=self.storage, brain=self.brain).list_plans(project_id)
                if ce_plans:
                    pl0 = ce_plans[0]
                    ev_uris: dict[str, str] = {}
                    if pl0.rendered_video_uri:
                        ev_uris["rendered_edit"] = pl0.rendered_video_uri
                    if pl0.transition_contact_sheet_uri:
                        ev_uris["transition_contact_sheet"] = pl0.transition_contact_sheet_uri
                    rcpt = NodeQCReceipt(
                        receipt_id=f"rcpt_ce_{pl0.plan_id}",
                        project_id=project_id,
                        node_id="creative_edit",
                        node_version=1,
                        node_kind="taste",
                        status="passed" if pl0.critic_score >= 7.5 else "failed",
                        active_tool=pl0.style_name,
                        score=pl0.critic_score,
                        plain_english_summary=pl0.critic_summary,
                        params_used={"plan_id": pl0.plan_id, "mode": pl0.mode, "events": len(pl0.events)},
                        metrics={"events": len(pl0.events), "cuts": len(pl0.cut_timestamps_s)},
                        evidence_uris=ev_uris,
                    )
                else:
                    rcpt = NodeQCReceipt(
                        receipt_id=f"rcpt_ce_pass_{project_id}",
                        project_id=project_id,
                        node_id="creative_edit",
                        node_version=1,
                        node_kind="taste",
                        status="skipped",
                        active_tool="clean_passthrough",
                        score=9.2,
                        plain_english_summary="Optional Creative Edit in clean single-take passthrough mode (use Review Studio Workbench to author B-roll/DaVinci plans).",
                    )
            brain_mem = self.brain.get_node_memory_bundle(nid, project_id=project_id)
            nodes_payload.append(
                {
                    "node_id": nid,
                    "label": label,
                    "node_kind": kind,
                    "active_version": latest_manifest.node_versions.get(nid, 1),
                    "versions": versions_info,
                    "receipt": rcpt.model_dump(mode="json") if rcpt else None,
                    "brain_memory": brain_mem,
                }
            )

        all_manifests = self.versioning.list_composite_manifests(project_id, limit=12)
        distillations = self.brain.list_distillation_events(project_id=project_id, limit=20)
        proposals = self.brain.list_process_proposals(limit=40)
        return {
            "project_id": project_id,
            "song_title": head.song_title,
            "window_label": head.window_label,
            "active_manifest": latest_manifest.model_dump(mode="json"),
            "composite_history": [m.model_dump(mode="json") for m in all_manifests],
            "nodes": nodes_payload,
            "distillation_history": [d.model_dump(mode="json") for d in distillations],
            "process_proposals": [p.model_dump(mode="json") for p in proposals],
            "engine_versions": {
                "matte_engine": MATTE_ENGINE_VERSION,
                "color_engine": COLOR_ENGINE_VERSION,
                "caption_engine": CAPTION_ENGINE_VERSION,
            },
        }

    @staticmethod
    def _version_pill_label(node_id: DagNodeId, snap: StageSnapshot) -> str:
        p = snap.params
        if node_id == "base_take":
            return str(p.get("primary_filename") or f"v{snap.version}")
        if node_id == "set_matte":
            return str(p.get("set_label") or p.get("set_id") or f"v{snap.version}")
        if node_id == "color_grade":
            pname = str(p.get("preset_name") or f"v{snap.version}")
            if pname in FRENCH_CINEMA_PRESETS:
                return str(FRENCH_CINEMA_PRESETS[pname]["label"])
            return pname.replace("occ_", "").replace("_", " ").title()
        if node_id == "captions":
            return str(p.get("caption_style_name") or "Bold Clean").replace("occ_", "").replace("_", " ").title()
        return f"v{snap.version}"
