"""Pipeline Orchestrator coordinating full v0.1 runs (Stages 3->4->5->6) and surgical re-runs."""

from __future__ import annotations

from typing import Any, Literal

from core.cinema_di import COLOR_ENGINE_VERSION
from core.config import OCCSettings
from core.matting_engine import MATTE_ENGINE_VERSION
from core.occ_brain import OCCBrain
from core.schemas import DagNodeId, StageSnapshot
from core.set_generator import BYPASS_SET_ID, SetLibraryService
from core.storage import StorageBackend, build_storage
from core.versioning import StageName, StageVersionManager
from orchestrator.dag_runner import DAGRunner
from orchestrator.feedback_distiller import FeedbackDistiller
from pipeline.stage1_song_library import SongLibraryService
from pipeline.stage2_footage_catalog import FootageCatalogService
from pipeline.stage3_rough_cut import Stage3RoughCutService
from pipeline.stage4_fine_edit import Stage4FineEditService
from pipeline.stage5_color_grade import Stage5ColorGradeService
from pipeline.stage6_captions_audio import CAPTION_ENGINE_VERSION, Stage6CaptionsAudioService


class PipelineOrchestrator:
    """High-level coordinator for full end-to-end renders and single-stage surgical re-runs."""

    def __init__(
        self,
        settings: OCCSettings,
        storage: StorageBackend | None = None,
    ) -> None:
        self.settings = settings
        self.storage = storage or build_storage(settings)
        self.brain = OCCBrain(settings, storage=self.storage)
        self.versioning = StageVersionManager(settings, storage=self.storage)
        self.set_library = SetLibraryService(settings, storage=self.storage)
        self.stage1 = SongLibraryService(settings, storage=self.storage)
        self.stage2 = FootageCatalogService(
            settings, storage=self.storage, song_service=self.stage1
        )
        self.stage3 = Stage3RoughCutService(
            settings,
            storage=self.storage,
            song_service=self.stage1,
            footage_service=self.stage2,
            versioning=self.versioning,
            brain=self.brain,
        )
        self.stage4 = Stage4FineEditService(
            settings,
            storage=self.storage,
            versioning=self.versioning,
            brain=self.brain,
            set_library=self.set_library,
        )
        self.stage5 = Stage5ColorGradeService(
            settings,
            storage=self.storage,
            versioning=self.versioning,
            brain=self.brain,
        )
        self.stage6 = Stage6CaptionsAudioService(
            settings,
            storage=self.storage,
            song_service=self.stage1,
            versioning=self.versioning,
            brain=self.brain,
        )
        self.dag_runner = DAGRunner(
            settings=settings,
            storage=self.storage,
            versioning=self.versioning,
            brain=self.brain,
            stage1=self.stage1,
            stage2=self.stage2,
            stage3=self.stage3,
            stage4=self.stage4,
            stage5=self.stage5,
            stage6=self.stage6,
        )
        self.feedback_distiller = FeedbackDistiller(
            settings=settings,
            brain=self.brain,
        )

    def run_full_edit(
        self,
        *,
        song_id: str,
        prompt: str,
        project_id: str | None = None,
        window_spec: str | None = None,
        shoot_id: str | None = None,
        aspect_ratio: Literal["9:16", "16:9"] | None = None,
        cut_style: Literal["single_take", "multi_angle", "energy_cuts"] | None = None,
        color_preset: str | None = None,
        lut_path: str | None = None,
        variant_b_color_preset: str | None = None,
        variant_b_lut_path: str | None = None,
        caption_style: str | None = None,
        burn_captions: bool = True,
        fade_out_ms: int | None = None,
        full_resolution: bool = False,
    ) -> dict[str, Any]:
        """Execute Stages 3 -> 4 (passthrough) -> 5 (color) -> 6 (captions + master audio)."""
        s3 = self.stage3.run(
            song_id=song_id,
            prompt=prompt,
            project_id=project_id,
            window_spec=window_spec,
            shoot_id=shoot_id,
            aspect_ratio=aspect_ratio,
            cut_style=cut_style or "single_take",
            generate_variant_b=False,
            render_preview=True,
        )
        pid = s3.project_id
        s4 = self.stage4.run(project_id=pid, stage3_version=s3.version)
        s5 = self.stage5.run(
            project_id=pid,
            preset_name=color_preset,
            lut_path=lut_path,
            mood_note=prompt,
            variant_b_preset=variant_b_color_preset,
            variant_b_lut_path=variant_b_lut_path,
            stage4_version=s4.version,
            render_preview=True,
        )
        s6 = self.stage6.run(
            project_id=pid,
            caption_style_name=caption_style,
            burn_captions=burn_captions,
            fade_out_ms=fade_out_ms,
            stage5_version=s5.version,
            export_dual_audio=True,
            full_resolution=full_resolution,
        )
        return {
            "project_id": pid,
            "stage3_rough": s3.model_dump(mode="json"),
            "stage4_fine": s4.model_dump(mode="json"),
            "stage5_color": s5.model_dump(mode="json"),
            "stage6_captions": s6.model_dump(mode="json"),
        }

    def rerun_stage(
        self,
        *,
        project_id: str,
        stage: StageName,
        params: dict[str, Any] | None = None,
        cascade: bool = False,
    ) -> StageSnapshot:
        """Surgically re-run ONE stage (optionally cascading downstream so final output updates in 1 click)."""
        p = dict(params or {})
        head = self.versioning.get_head(project_id)
        if head is None:
            raise FileNotFoundError(f"Project '{project_id}' not found.")

        def _active_params(stage_name: StageName) -> dict[str, Any]:
            ver = head.active_versions.get(stage_name)
            if not ver:
                return {}
            snap = self.versioning.get_snapshot(project_id, stage_name, ver)
            return snap.params if snap is not None else {}

        if stage == "stage3_rough":
            prev_s5 = _active_params("stage5_color")
            prev_s6 = _active_params("stage6_captions")
            s3 = self.stage3.run(
                song_id=head.song_id,
                prompt=str(p.get("prompt") or head.prompt),
                project_id=project_id,
                window_spec=p.get("window_spec") or head.window_label,
                shoot_id=p.get("shoot_id"),
                aspect_ratio=p.get("aspect_ratio"),
                cut_style=p.get("cut_style") or "single_take",
                preferred_clip_id=p.get("preferred_clip_id"),
                generate_variant_b=bool(p.get("generate_variant_b", False)),
                render_preview=True,
            )
            if not cascade:
                return s3
            s4 = self.stage4.run(project_id=project_id, stage3_version=s3.version)
            s5 = self.stage5.run(
                project_id=project_id,
                preset_name=prev_s5.get("preset_name") or "french_nocturne_35mm",
                mood_note=str(prev_s5.get("mood_note") or head.prompt),
                variant_b_preset=None,
                stage4_version=s4.version,
                render_preview=True,
            )
            return self.stage6.run(
                project_id=project_id,
                caption_style_name=prev_s6.get("caption_style_name") or "occ_bold_clean",
                burn_captions=bool(prev_s6.get("burn_captions", True)),
                fade_in_ms=prev_s6.get("fade_in_ms"),
                fade_out_ms=prev_s6.get("fade_out_ms", 1200),
                stage5_version=s5.version,
                export_dual_audio=True,
                full_resolution=bool(prev_s6.get("full_resolution", False)),
            )

        if stage == "stage4_fine":
            return self.stage4.run(project_id=project_id)

        if stage == "stage5_color":
            prev_s6 = _active_params("stage6_captions")
            overrides = p.get("overrides") if isinstance(p.get("overrides"), dict) else None
            s5 = self.stage5.run(
                project_id=project_id,
                preset_name=p.get("preset_name"),
                lut_path=p.get("lut_path"),
                mood_note=str(p.get("mood_note", "")),
                overrides=overrides,
                variant_b_preset=p.get("variant_b_preset"),
                variant_b_lut_path=p.get("variant_b_lut_path"),
                render_preview=True,
            )
            if not cascade:
                return s5
            return self.stage6.run(
                project_id=project_id,
                caption_style_name=prev_s6.get("caption_style_name") or "occ_bold_clean",
                burn_captions=bool(prev_s6.get("burn_captions", True)),
                fade_in_ms=prev_s6.get("fade_in_ms"),
                fade_out_ms=prev_s6.get("fade_out_ms", 1200),
                stage5_version=s5.version,
                export_dual_audio=True,
                full_resolution=bool(prev_s6.get("full_resolution", False)),
            )

        if stage == "stage6_captions":
            return self.stage6.run(
                project_id=project_id,
                caption_style_name=p.get("caption_style_name"),
                burn_captions=bool(p.get("burn_captions", True)),
                fade_in_ms=p.get("fade_in_ms"),
                fade_out_ms=p.get("fade_out_ms"),
                export_dual_audio=bool(p.get("export_dual_audio", True)),
                full_resolution=bool(p.get("full_resolution", False)),
            )

        raise ValueError(f"Unsupported stage '{stage}'.")

    def compose_dag(
        self,
        *,
        project_id: str,
        clip_id: str | None = None,
        set_id: str | None = None,
        color_preset: str | None = None,
        caption_style: str | None = None,
        burn_captions: bool | None = None,
        fade_out_ms: int | None = None,
        color_mood_note: str = "",
    ) -> dict[str, Any]:
        """Compose a 4-node DAG `(Base Take -> Set/Background -> Color Grade -> Captions & Master)`.

        Freezes every axis that wasn't changed, reuses any already-rendered immutable
        node snapshots for instant switching, and renders only the minimal downstream
        nodes required for a new combination.
        """
        head = self.versioning.get_head(project_id)
        if head is None:
            raise FileNotFoundError(f"Project '{project_id}' not found.")

        def _all_snaps(st: StageName) -> list[StageSnapshot]:
            out: list[StageSnapshot] = []
            for v in self.versioning.list_stage_versions(project_id, st):
                s = self.versioning.get_snapshot(project_id, st, v)
                if s is not None:
                    out.append(s)
            return out

        def _active_snap(st: StageName) -> StageSnapshot | None:
            v = head.active_versions.get(st)
            return self.versioning.get_snapshot(project_id, st, v) if v else None

        cur_s3 = _active_snap("stage3_rough")
        cur_s4 = _active_snap("stage4_fine")
        cur_s5 = _active_snap("stage5_color")
        cur_s6 = _active_snap("stage6_captions")

        target_clip_id = clip_id or (cur_s3.params.get("primary_clip_id") if cur_s3 else None)
        target_set_id = set_id or (
            str(cur_s4.params.get("set_id") or BYPASS_SET_ID) if cur_s4 else BYPASS_SET_ID
        )
        target_color = color_preset or (
            cur_s5.params.get("preset_name") if cur_s5 else "french_nocturne_35mm"
        )
        target_cap_style = caption_style or (
            cur_s6.params.get("caption_style_name") if cur_s6 else "occ_bold_clean"
        )
        target_burn = (
            burn_captions
            if burn_captions is not None
            else (bool(cur_s6.params.get("burn_captions", True)) if cur_s6 else True)
        )
        target_fade = (
            fade_out_ms
            if fade_out_ms is not None
            else (int(cur_s6.params.get("fade_out_ms", 1200)) if cur_s6 else 1200)
        )

        reused_stages: list[str] = []

        # Node 1: Base Take (stage3_rough — always single_take)
        s3 = next(
            (
                s
                for s in reversed(_all_snaps("stage3_rough"))
                if s.params.get("primary_clip_id") == target_clip_id
                and s.params.get("cut_style") == "single_take"
            ),
            None,
        )
        if s3 is not None:
            reused_stages.append("stage3_rough")
        else:
            s3 = self.stage3.run(
                song_id=head.song_id,
                prompt=head.prompt,
                project_id=project_id,
                window_spec=head.window_label,
                cut_style="single_take",
                preferred_clip_id=str(target_clip_id) if target_clip_id else None,
                generate_variant_b=False,
                render_preview=True,
            )

        # Node 2: Set / Background Matting & Compositing (stage4_fine)
        s4 = next(
            (
                s
                for s in reversed(_all_snaps("stage4_fine"))
                if (s.parent_ref or {}).get("stage") == "stage3_rough"
                and (s.parent_ref or {}).get("version") == s3.version
                and str(s.params.get("set_id") or BYPASS_SET_ID) == target_set_id
                and (
                    target_set_id == BYPASS_SET_ID
                    or s.params.get("matte_engine_version") == MATTE_ENGINE_VERSION
                )
            ),
            None,
        )
        if s4 is not None:
            reused_stages.append("stage4_fine")
        else:
            s4 = self.stage4.run(
                project_id=project_id,
                stage3_version=s3.version,
                set_id=target_set_id,
            )

        # Node 3: Color Grade (stage5_color — require current Cinema DI color_engine_version!)
        s5 = (
            None
            if color_mood_note.strip()
            else next(
                (
                    s
                    for s in reversed(_all_snaps("stage5_color"))
                    if (s.parent_ref or {}).get("stage") == "stage4_fine"
                    and (s.parent_ref or {}).get("version") == s4.version
                    and s.params.get("preset_name") == target_color
                    and s.params.get("color_engine_version") == COLOR_ENGINE_VERSION
                    and not (s.params.get("mood_note") and s.params.get("mood_note") != head.prompt)
                ),
                None,
            )
        )
        if s5 is not None:
            reused_stages.append("stage5_color")
        else:
            # Skip redundant Stage 5 MP4 encode when Stage 6 immediately renders the final graded output (2x faster swaps!)
            s5 = self.stage5.run(
                project_id=project_id,
                preset_name=str(target_color),
                mood_note=color_mood_note.strip() or head.prompt,
                variant_b_preset=None,
                stage4_version=s4.version,
                render_preview=False,
            )

        # Node 4: Captions & Master (stage6_captions)
        s6 = next(
            (
                s
                for s in reversed(_all_snaps("stage6_captions"))
                if (s.parent_ref or {}).get("stage") == "stage5_color"
                and (s.parent_ref or {}).get("version") == s5.version
                and s.params.get("caption_style_name") == target_cap_style
                and bool(s.params.get("burn_captions", True)) == target_burn
                and int(s.params.get("fade_out_ms", 1200)) == target_fade
                and (
                    not target_burn
                    or s.params.get("caption_engine_version") == CAPTION_ENGINE_VERSION
                )
            ),
            None,
        )
        if s6 is not None:
            reused_stages.append("stage6_captions")
        else:
            s6 = self.stage6.run(
                project_id=project_id,
                caption_style_name=str(target_cap_style),
                burn_captions=target_burn,
                fade_out_ms=target_fade,
                stage5_version=s5.version,
                export_dual_audio=False,
                full_resolution=False,
            )

        # Activate this exact DAG path cleanly (zero stale stages) & emit 6-node QC manifest
        self.versioning.set_active_version(project_id, "stage6_captions", s6.version)
        comp_manifest = self.dag_runner.audit_active_dag(
            project_id=project_id,
            auto_repair_clashes=(len(reused_stages) < 4),
            save_manifest=True,
        )
        head_after = self.versioning.get_head(project_id)
        active_after = head_after.active_versions if head_after else {
            "stage3_rough": s3.version,
            "stage4_fine": s4.version,
            "stage5_color": s5.version,
            "stage6_captions": s6.version,
        }
        return {
            "project_id": project_id,
            "reused_stages": reused_stages,
            "instant": len(reused_stages) == 4,
            "active_versions": active_after,
            "composite_manifest": comp_manifest.model_dump(mode="json"),
        }

    def swap_dag_node_version(
        self,
        *,
        project_id: str,
        node_id: DagNodeId,
        version: int,
    ) -> dict[str, Any]:
        """Swap an individual node to a specific immutable version and re-audit the 6-node DAG."""
        stage_lookup: dict[DagNodeId, StageName | None] = {
            "sync_audio": None,
            "base_take": "stage3_rough",
            "set_matte": "stage4_fine",
            "color_grade": "stage5_color",
            "captions": "stage6_captions",
            "final_composite": "stage6_captions",
        }
        st = stage_lookup[node_id]
        if st is None:
            return self.dag_runner.get_dag_evidence(project_id)

        snap = self.versioning.get_snapshot(project_id, st, version)
        if snap is None:
            raise FileNotFoundError(f"Snapshot {project_id}/{node_id}/v{version} not found.")

        # If swapping final_composite directly, activate that immutable lineage instantaneously
        if node_id == "final_composite":
            self.versioning.set_active_version(project_id, "stage6_captions", version)
            self.dag_runner.audit_active_dag(
                project_id=project_id,
                auto_repair_clashes=False,
                save_manifest=True,
            )
            return self.dag_runner.get_dag_evidence(project_id)

        # Otherwise freeze untouched axes and compose_dag around the chosen node version's params!
        p = snap.params
        if node_id == "base_take":
            self.compose_dag(project_id=project_id, clip_id=str(p.get("primary_clip_id") or ""))
        elif node_id == "set_matte":
            self.compose_dag(project_id=project_id, set_id=str(p.get("set_id") or BYPASS_SET_ID))
        elif node_id == "color_grade":
            self.compose_dag(project_id=project_id, color_preset=str(p.get("preset_name") or "occ_high_fashion_elusive"))
        elif node_id == "captions":
            self.compose_dag(
                project_id=project_id,
                caption_style=str(p.get("caption_style_name") or "occ_bold_clean"),
                burn_captions=bool(p.get("burn_captions", True)),
                fade_out_ms=int(p.get("fade_out_ms", 1200)),
            )
        return self.dag_runner.get_dag_evidence(project_id)

    def export_1080p_master(self, *, project_id: str) -> dict[str, Any]:
        """Render a full-resolution 1080x1920 release master of the active 4-node DAG recipe."""
        head = self.versioning.get_head(project_id)
        if head is None:
            raise FileNotFoundError(f"Project '{project_id}' not found.")

        s5_ver = head.active_versions.get("stage5_color")
        s6_ver = head.active_versions.get("stage6_captions")
        s6_cur = self.versioning.get_snapshot(project_id, "stage6_captions", s6_ver) if s6_ver else None
        if s5_ver is None:
            raise FileNotFoundError(f"No active stage5_color snapshot for '{project_id}'.")

        s6_full = self.stage6.run(
            project_id=project_id,
            caption_style_name=(s6_cur.params.get("caption_style_name") if s6_cur else "occ_bold_clean"),
            burn_captions=bool(s6_cur.params.get("burn_captions", True)) if s6_cur else True,
            fade_out_ms=int(s6_cur.params.get("fade_out_ms", 1200)) if s6_cur else 1200,
            stage5_version=s5_ver,
            export_dual_audio=False,
            full_resolution=True,
        )
        return {
            "project_id": project_id,
            "stage6_version": s6_full.version,
            "final_clean_uri": s6_full.final_clean_uri,
            "resolution": "1080x1920",
        }
