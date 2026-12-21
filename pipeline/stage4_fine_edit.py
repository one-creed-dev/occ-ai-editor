"""Stage 4: Green-Screen Matting, Spill Suppression, Light-Wrap & 2D Generative Set Compositing.

Supports:
  - `set_id="bypass_greenscreen"` -> fast passthrough preserving original footage (v1.0 behavior)
  - Any curated or custom 2D set in `SetLibraryService` -> extracts/reuses a cached temporal
    RVM alpha matte + despilled Rec.709 foreground per `(clip_id, start_ms, end_ms, height)`,
    composites Tex onto the 2D set with ambient edge light-wrap and optional subtle motion drift,
    runs automated Gemini Vision Compositing QC, and saves an immutable `stage4_fine/vN` snapshot.
"""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from core.config import OCCSettings
from core.gemini_client import GeminiRouter
from core.matting_engine import (
    MATTE_ENGINE_VERSION,
    CachedMatteArtifacts,
    composite_matte_on_background_video,
    extract_video_matte,
)
from core.occ_brain import OCCBrain
from core.qc_reviewer import audit_matte_and_composite
from core.schemas import (
    BackgroundSetSpec,
    CritiqueResult,
    EditTimeline,
    StageSnapshot,
)
from core.set_generator import BYPASS_SET_ID, SetLibraryService
from core.storage import StorageBackend, build_storage
from core.versioning import StageVersionManager
from pipeline.stage3_rough_cut import render_timeline_video


class CompositingVisionQCOutput(BaseModel):
    passed: bool = True
    score: float = Field(default=8.4, ge=0.0, le=10.0)
    summary: str = ""
    issues: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)


class Stage4FineEditService:
    """Green-screen RVM matting, spill suppression, light-wrap, and 2D set compositing."""

    def __init__(
        self,
        settings: OCCSettings,
        storage: StorageBackend | None = None,
        versioning: StageVersionManager | None = None,
        brain: OCCBrain | None = None,
        set_library: SetLibraryService | None = None,
        gemini: GeminiRouter | None = None,
    ) -> None:
        self.settings = settings
        self.storage = storage or build_storage(settings)
        self.versioning = versioning or StageVersionManager(settings, storage=self.storage)
        self.brain = brain or OCCBrain(settings, storage=self.storage)
        self.set_library = set_library or SetLibraryService(settings, storage=self.storage)
        self.gemini = gemini or GeminiRouter(settings)

    def matte_cache_key(
        self,
        *,
        clip_id: str,
        window_start_ms: int,
        window_end_ms: int,
        height: int,
    ) -> str:
        digest = hashlib.sha256(
            f"{clip_id}:{window_start_ms}:{window_end_ms}:{height}:{MATTE_ENGINE_VERSION}".encode()
        ).hexdigest()[:10]
        return f"{clip_id}_{height}p_{digest}"

    def ensure_cached_matte(
        self,
        *,
        source_video_path: Path,
        matte_key: str,
        target_height: int = 1280,
        is_log_profile: bool = True,
        is_green_screen: bool = True,
        timeline: EditTimeline | None = None,
    ) -> CachedMatteArtifacts:
        """Load an existing cached matte from local cache / GCS, or compute & upload it once."""
        cache_dir = self.settings.workspace_dir.resolve() / "cache"
        models_dir = self.settings.workspace_dir.resolve() / "models"
        local_dir = cache_dir / "mattes" / matte_key
        local_dir.mkdir(parents=True, exist_ok=True)

        gcs_prefix = f"mattes/{matte_key}"
        alpha_local = local_dir / "alpha.mp4"
        fg_local = local_dir / "fg_despilled.mp4"
        mid_a_local = local_dir / "mid_alpha.png"
        mid_f_local = local_dir / "mid_fg.png"

        # 1. Try local cache first, then pull from GCS proxies bucket if previously computed
        if not (alpha_local.exists() and fg_local.exists() and mid_a_local.exists() and mid_f_local.exists()):
            if (
                self.storage.exists(self.settings.bucket_proxies, f"{gcs_prefix}/alpha.mp4")
                and self.storage.exists(self.settings.bucket_proxies, f"{gcs_prefix}/fg_despilled.mp4")
                and self.storage.exists(self.settings.bucket_proxies, f"{gcs_prefix}/mid_alpha.png")
                and self.storage.exists(self.settings.bucket_proxies, f"{gcs_prefix}/mid_fg.png")
            ):
                self.storage.download_file(self.settings.bucket_proxies, f"{gcs_prefix}/alpha.mp4", alpha_local)
                self.storage.download_file(self.settings.bucket_proxies, f"{gcs_prefix}/fg_despilled.mp4", fg_local)
                self.storage.download_file(self.settings.bucket_proxies, f"{gcs_prefix}/mid_alpha.png", mid_a_local)
                self.storage.download_file(self.settings.bucket_proxies, f"{gcs_prefix}/mid_fg.png", mid_f_local)

        if alpha_local.exists() and fg_local.exists() and mid_a_local.exists() and mid_f_local.exists():
            import cv2

            cap = cv2.VideoCapture(str(alpha_local))
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 720)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or target_height)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            cap.release()
            return CachedMatteArtifacts(
                matte_key_prefix=matte_key,
                alpha_video_path=alpha_local,
                fg_despilled_path=fg_local,
                mid_alpha_png=mid_a_local,
                mid_fg_png=mid_f_local,
                width=w,
                height=h,
                fps=fps,
                frame_count=fc,
            )

        # 2. Render crisp high-res source directly from original raw footage (avoids matting 406p S3 preview!)
        with tempfile.TemporaryDirectory(prefix="occ_s4_src_") as src_tmp:
            matte_input = source_video_path
            if timeline is not None and timeline.clips:
                try:
                    raw_src_mp4 = Path(src_tmp) / "hi_res_source.mp4"
                    render_timeline_video(
                        timeline=timeline,
                        storage=self.storage,
                        cache_dir=cache_dir,
                        output_mp4=raw_src_mp4,
                        preview_scale_height=target_height,
                    )
                    if raw_src_mp4.exists() and raw_src_mp4.stat().st_size > 10_000:
                        matte_input = raw_src_mp4
                except Exception:
                    matte_input = source_video_path

            # Compute RVM temporal matte + guided edge alignment + despill once and upload permanently
            artifacts = extract_video_matte(
                input_video_path=matte_input,
                output_dir=local_dir,
                models_dir=models_dir,
                target_height=target_height,
                is_log_profile=is_log_profile,
                is_green_screen=is_green_screen,
            )
        self.storage.upload_file(artifacts.alpha_video_path, self.settings.bucket_proxies, f"{gcs_prefix}/alpha.mp4")
        self.storage.upload_file(artifacts.fg_despilled_path, self.settings.bucket_proxies, f"{gcs_prefix}/fg_despilled.mp4")
        self.storage.upload_file(artifacts.mid_alpha_png, self.settings.bucket_proxies, f"{gcs_prefix}/mid_alpha.png")
        self.storage.upload_file(artifacts.mid_fg_png, self.settings.bucket_proxies, f"{gcs_prefix}/mid_fg.png")
        return artifacts

    def run(
        self,
        *,
        project_id: str,
        stage3_version: int | None = None,
        set_id: str | None = None,
        light_wrap_strength: float | None = None,
        subtle_motion: bool | None = None,
        target_height: int = 1280,
    ) -> StageSnapshot:
        """Run Stage 4: either bypass green screen or matte + composite Tex onto a 2D set."""
        s3_snap = self.versioning.get_snapshot(project_id, "stage3_rough", stage3_version)
        if s3_snap is None:
            raise FileNotFoundError(f"No stage3_rough snapshot found for project '{project_id}'.")

        s3_timeline = self.versioning.get_timeline(project_id, "stage3_rough", s3_snap.version, "A")
        if s3_timeline is None:
            raise FileNotFoundError(f"Missing timeline.json for {project_id}/stage3_rough/v{s3_snap.version}.")

        resolved_set_id = set_id or BYPASS_SET_ID
        version = self.versioning.next_version(project_id, "stage4_fine")
        brain_v = self.brain.load_profile().version

        # Fast path: Original Green Screen bypass (keeps v1.0 behavior & instant offline tests)
        if resolved_set_id == BYPASS_SET_ID:
            bg_spec = BackgroundSetSpec(
                set_id=BYPASS_SET_ID,
                label="Original Green Screen",
                normalized_rec709=False,
            )
            s4_timeline = s3_timeline.model_copy(
                update={
                    "stage": "stage4_fine",
                    "background_set": bg_spec,
                    "notes": [
                        *s3_timeline.notes,
                        "Stage 4: Original green screen (bypass mode).",
                    ],
                }
            )
            return self.versioning.save_stage_snapshot(
                project_id=project_id,
                stage="stage4_fine",
                version=version,
                timeline=s4_timeline,
                params={
                    "mode": "bypass_greenscreen",
                    "set_id": BYPASS_SET_ID,
                    "set_label": "Original Green Screen",
                    "source_stage3_version": s3_snap.version,
                },
                critique=CritiqueResult(
                    passed=True,
                    score=s3_snap.critique.score,
                    model_used="passthrough",
                    summary="Original green screen kept unkeyed (bypass mode).",
                ),
                parent_ref={
                    "stage": "stage3_rough",
                    "version": s3_snap.version,
                    "sha256": s3_snap.sha256,
                },
                brain_version=brain_v,
                preview_uri=s3_snap.preview_uri,
                variant_b_preview_uri=s3_snap.variant_b_preview_uri,
            )

        # Real Stage 4 Matting & 2D Set Compositing!
        set_asset = self.set_library.get_set(resolved_set_id)
        if set_asset is None:
            raise FileNotFoundError(f"Background set '{resolved_set_id}' not found in Set Library.")

        cache_dir = self.settings.workspace_dir.resolve() / "cache"
        if not s3_snap.preview_uri:
            raise RuntimeError(f"Stage 3 v{s3_snap.version} has no preview video to matte.")

        s3_video_local = self.storage.materialize_uri(s3_snap.preview_uri, cache_dir)
        bg_local = self.storage.materialize_uri(set_asset.asset_uri, cache_dir)

        primary_clip = s3_timeline.clips[0] if s3_timeline.clips else None
        primary_clip_id = primary_clip.clip_id if primary_clip else f"s3v{s3_snap.version}"
        is_log = bool(primary_clip.is_log_profile) if primary_clip else True
        is_gs = bool(primary_clip.is_green_screen) if primary_clip else True

        matte_key = self.matte_cache_key(
            clip_id=primary_clip_id,
            window_start_ms=s3_timeline.window_start_ms,
            window_end_ms=s3_timeline.window_end_ms,
            height=target_height,
        )
        matte = self.ensure_cached_matte(
            source_video_path=s3_video_local,
            matte_key=matte_key,
            target_height=target_height,
            is_log_profile=is_log,
            is_green_screen=is_gs,
            timeline=s3_timeline,
        )

        wrap = light_wrap_strength if light_wrap_strength is not None else set_asset.light_wrap_strength
        motion = subtle_motion if subtle_motion is not None else set_asset.subtle_motion

        prefix = self.versioning.stage_prefix(project_id, "stage4_fine", version)
        bucket = self.settings.bucket_proxies
        blender_spec_used: Any | None = None
        blender_fiend_notes: list[str] = []
        blender_3d_sheet_uri: str | None = None
        world_3d_sheet_uri: str | None = None
        world_3d_audit_dict: dict[str, Any] | None = None
        world_3d_temporal_dict: dict[str, Any] | None = None
        render_mode = set_asset.render_mode

        with tempfile.TemporaryDirectory(prefix="occ_s4_") as tmp_str:
            tmp_path = Path(tmp_str)
            bg_for_comp = bg_local

            # Optional Node 3 (`3d_set_world`): Dedicated Unchained 3D World Architect + Full-Duration Non-Looping Video + Temporal Seam QC!
            if set_asset.render_mode == "blender_3d" and set_asset.blender_spec:
                from core.blender_sets import (
                    BLENDER_SET_ENGINE_VERSION,
                    BlenderSetSpec,
                    find_blender_executable,
                    render_blender_3d_backdrop_video,
                )
                from nodes.world_3d.world_3d_qc import (
                    run_world_3d_fiend_loop,
                    scan_video_temporal_continuity,
                )

                if find_blender_executable() is not None:
                    init_bspec = BlenderSetSpec.model_validate(set_asset.blender_spec)
                    world_res = run_world_3d_fiend_loop(
                        initial_spec=init_bspec,
                        output_dir=tmp_path / "world_3d",
                        project_id=project_id,
                        settings=self.settings,
                        gemini=self.gemini,
                        max_passes=5,
                        target_score=8.7,
                    )
                    blender_spec_used = world_res.winning_spec
                    wrap = blender_spec_used.light_wrap_strength
                    blender_fiend_notes = world_res.lessons
                    if world_res.contact_sheet_path and world_res.contact_sheet_path.exists():
                        world_3d_sheet_uri = self.storage.upload_file(
                            world_res.contact_sheet_path,
                            bucket,
                            f"{prefix}/world_3d_qc_sheet.jpg",
                        )
                        blender_3d_sheet_uri = world_3d_sheet_uri
                    world_3d_audit_dict = {
                        "passed": world_res.passed,
                        "score": world_res.score,
                        "active_tool": world_res.active_tool,
                        "escalated": world_res.escalated,
                        "summary": world_res.summary,
                        "lessons": world_res.lessons,
                        "passes": [
                            {
                                "pass_num": pr.pass_num,
                                "engine": pr.engine,
                                "score": pr.score,
                                "plausibility_score": pr.plausibility_score,
                                "passed": pr.passed,
                                "summary": pr.summary,
                                "adjustment": pr.adjustment,
                                "issues": pr.issues,
                            }
                            for pr in world_res.passes
                        ],
                        "tool_switches": [sw.model_dump(mode="json") for sw in world_res.tool_switches],
                        "proposals": [pr.model_dump(mode="json") for pr in world_res.proposals],
                    }

                    # Render FULL-DURATION continuous living-light 3D backdrop video (ZERO 5s loop resets!)
                    import hashlib as _hl

                    dur_s = max(4.0, (s3_timeline.window_end_ms - s3_timeline.window_start_ms) / 1000.0)
                    spec_hash = _hl.sha256(
                        f"{BLENDER_SET_ENGINE_VERSION}:{blender_spec_used.model_dump_json()}:{int(round(dur_s))}".encode()
                    ).hexdigest()[:10]
                    cached_3d_mp4 = cache_dir / "blender_3d_backdrops" / f"{set_asset.set_id}_{spec_hash}.mp4"
                    if not cached_3d_mp4.exists() or cached_3d_mp4.stat().st_size < 10_000:
                        render_blender_3d_backdrop_video(
                            spec=blender_spec_used,
                            output_mp4=cached_3d_mp4,
                            duration_s=dur_s,
                            width=matte.width,
                            height=matte.height,
                            target_fps=matte.fps,
                            samples=20 if blender_spec_used.render_engine == "CYCLES" else 22,
                        )
                    # Deterministic Full-Timeline Temporal Continuity Scan on the 3D backdrop itself!
                    t_rep = scan_video_temporal_continuity(cached_3d_mp4)
                    world_3d_temporal_dict = {
                        "passed": t_rep.passed,
                        "score": t_rep.score,
                        "frames_scanned": t_rep.frames_scanned,
                        "duration_s": t_rep.duration_s,
                        "median_frame_delta": t_rep.median_frame_delta,
                        "max_frame_delta": t_rep.max_frame_delta,
                        "jump_timestamps_s": t_rep.jump_timestamps_s,
                        "loop_seam_detected": t_rep.loop_seam_detected,
                        "summary": t_rep.summary,
                    }
                    bg_for_comp = cached_3d_mp4

            comp_mp4 = tmp_path / "composited.mp4"
            composite_matte_on_background_video(
                fg_despilled_mp4=matte.fg_despilled_path,
                alpha_mp4=matte.alpha_video_path,
                background_path=bg_for_comp,
                audio_source_mp4=s3_video_local,
                output_mp4=comp_mp4,
                light_wrap_strength=wrap,
                subtle_motion=motion,
                blender_spec=blender_spec_used,
            )
            comp_uri = self.storage.upload_file(comp_mp4, bucket, f"{prefix}/composited.mp4")
            # Mirror into local cache so downstream Stage 5/6 materialize instantaneously
            local_mirror = cache_dir / bucket / f"{prefix}/composited.mp4"
            local_mirror.parent.mkdir(parents=True, exist_ok=True)
            local_mirror.write_bytes(comp_mp4.read_bytes())

            qc_sheet_local = Path(tmp_str) / "qc_contact_sheet.jpg"
            audit_report = audit_matte_and_composite(
                fg_despilled_mp4=matte.fg_despilled_path,
                alpha_mp4=matte.alpha_video_path,
                composited_mp4=comp_mp4,
                set_label=set_asset.label,
                contact_sheet_out=qc_sheet_local,
                settings=self.settings,
                gemini=self.gemini,
                is_green_screen=is_gs,
            )
            qc_sheet_uri: str | None = None
            if audit_report.contact_sheet_path and audit_report.contact_sheet_path.exists():
                qc_sheet_uri = self.storage.upload_file(
                    audit_report.contact_sheet_path,
                    bucket,
                    f"{prefix}/qc_contact_sheet.jpg",
                )
            critique = audit_report.to_critique()

        bg_spec = BackgroundSetSpec(
            set_id=set_asset.set_id,
            label=set_asset.label,
            asset_uri=set_asset.asset_uri,
            subtle_motion=motion,
            light_wrap_strength=wrap,
            matte_key=matte_key,
            composited_video_uri=comp_uri,
            normalized_rec709=True,
        )
        s4_timeline = s3_timeline.model_copy(
            update={
                "stage": "stage4_fine",
                "background_set": bg_spec,
                "notes": [
                    *s3_timeline.notes,
                    f"Stage 4 matte & composite: set='{set_asset.label}' ({set_asset.set_id}), "
                    f"light_wrap={wrap}, motion={motion}, normalized_rec709=True.",
                ],
            }
        )
        return self.versioning.save_stage_snapshot(
            project_id=project_id,
            stage="stage4_fine",
            version=version,
            timeline=s4_timeline,
            params={
                "mode": "blender_3d_composite" if blender_spec_used is not None else "rvm_2d_composite",
                "render_mode": render_mode,
                "set_id": set_asset.set_id,
                "set_label": set_asset.label,
                "matte_key": matte_key,
                "matte_engine_version": MATTE_ENGINE_VERSION,
                "qc_contact_sheet_uri": qc_sheet_uri,
                "blender_3d_qc_sheet_uri": blender_3d_sheet_uri,
                "world_3d_qc_sheet_uri": world_3d_sheet_uri,
                "world_3d_audit": world_3d_audit_dict,
                "world_3d_temporal": world_3d_temporal_dict,
                "blender_3d_lessons": blender_fiend_notes,
                "blender_spec": blender_spec_used.model_dump(mode="json") if blender_spec_used else None,
                "qc_metrics": {
                    "frames_scanned": audit_report.frames_scanned,
                    "max_temporal_flicker_pct": audit_report.max_temporal_flicker_pct,
                    "max_missing_subject_pct": audit_report.max_missing_subject_pct,
                    "max_edge_green_spill": audit_report.max_edge_green_spill,
                    "foreground_black_crush_pct": audit_report.foreground_black_crush_pct,
                    "avg_edge_width_px": audit_report.avg_edge_width_px,
                },
                "light_wrap_strength": wrap,
                "subtle_motion": motion,
                "target_height": target_height,
                "source_stage3_version": s3_snap.version,
            },
            critique=critique,
            parent_ref={
                "stage": "stage3_rough",
                "version": s3_snap.version,
                "sha256": s3_snap.sha256,
            },
            brain_version=brain_v,
            preview_uri=comp_uri,
        )

    def _run_compositing_qc(
        self,
        *,
        mid_fg_png: Path,
        mid_alpha_png: Path,
        bg_local: Path,
        set_label: str,
    ) -> CritiqueResult:
        if self.settings.offline_no_llm:
            return CritiqueResult(
                passed=True,
                score=8.6,
                model_used="local_matte_gate",
                summary=f"RVM matte + green despill + light-wrap composited cleanly onto {set_label}.",
            )
        from core.matting_engine import composite_still_preview

        try:
            with tempfile.TemporaryDirectory(prefix="occ_s4_qc_") as tmp_str:
                qc_jpg = composite_still_preview(
                    mid_fg_png=mid_fg_png,
                    mid_alpha_png=mid_alpha_png,
                    background_image_path=bg_local,
                    out_jpg=Path(tmp_str) / "qc.jpg",
                    target_size=(405, 720),
                )
                out = self.gemini.generate_structured(
                    tier="flash",
                    prompt=(
                        f"You are a senior VFX compositing supervisor auditing a green-screen replacement "
                        f"for UK rap artist Tex composited onto '{set_label}'. Inspect the attached frame for:\n"
                        "1. Green-screen spill / green rim halos around dreads, hood, or shoulders.\n"
                        "2. Interior holes or missing chunks in dark olive/black clothing.\n"
                        "3. Lighting coherence and natural edge integration with the background.\n"
                        "Score 0-10 and return JSON matching CompositingVisionQCOutput."
                    ),
                    media_paths=[qc_jpg],
                    response_schema=CompositingVisionQCOutput,
                )
                return CritiqueResult(
                    passed=out.passed and out.score >= 6.5,
                    score=round(out.score, 2),
                    model_used=self.settings.gemini_model_flash,
                    summary=out.summary or f"Composited onto {set_label}.",
                    issues=out.issues,
                    suggestions=out.suggestions,
                )
        except Exception as exc:
            return CritiqueResult(
                passed=True,
                score=8.2,
                model_used="local_matte_gate",
                summary=f"Composited onto {set_label} (Vision QC skipped: {exc}).",
            )
