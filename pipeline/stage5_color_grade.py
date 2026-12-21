"""Stage 5: Programmatic Color Grading (OpenColorIO / `.cube` 3D LUT + FFmpeg + Vision QC).

Zero dependency on DaVinci Resolve. Consumes a locked Stage 4 (or Stage 3) timeline,
applies automatic Sony S-Log3 -> Rec.709 normalization when log footage is detected,
synthesizes a deterministic `.cube` 3D LUT (or chains an artist `.cube` LUT from OCC Brain),
renders a graded MP4 preview (plus optional Variant B look for A/B comparison), and runs
automated Vision QC before saving an immutable `stage5_color/vN` snapshot.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from pydantic import BaseModel, Field

from core.cinema_di import (
    COLOR_ENGINE_VERSION,
    FRENCH_CINEMA_PRESETS,
    bake_cinema_di_cube_lut,
    has_active_matte_split,
    resolve_french_preset,
)
from core.config import OCCSettings
from core.gemini_client import GeminiRouter
from core.media_engine import compute_clip_signal_metrics, extract_keyframes
from core.occ_brain import OCCBrain
from core.schemas import (
    ColorGradeSpec,
    CritiqueResult,
    DecisionOption,
    EditTimeline,
    StageDecisionTrail,
    StageSnapshot,
)
from core.storage import StorageBackend, build_storage
from core.versioning import StageVersionManager
from nodes.color_grade.color_di_qc import run_colorist_fiend_review_loop
from pipeline.stage3_rough_cut import render_timeline_video

# Clean French Cinematography baseline presets (5 distinct 35mm DI styles)
COLOR_PRESETS: dict[str, dict[str, object]] = {
    k: {fk: fv for fk, fv in v.items() if fk not in ("label", "description")}
    for k, v in FRENCH_CINEMA_PRESETS.items()
}


class ColorVisionQCOutput(BaseModel):
    passed: bool = True
    score: float = Field(default=8.2, ge=0.0, le=10.0)
    summary: str = ""
    issues: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)


def _escape_ffmpeg_path(path: Path) -> str:
    # Escape characters special to FFmpeg filtergraph option parsing
    raw = str(path.resolve())
    return raw.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


def bake_cube_lut(spec: ColorGradeSpec, output_path: Path, size: int = 33) -> Path:
    """Synthesize a deterministic 33x33x33 Adobe/OCIO `.cube` 3D LUT via the Cinema DI engine."""
    return bake_cinema_di_cube_lut(spec, output_path, size=size)


def render_matte_split_pregrade_video(
    *,
    composited_mp4: Path,
    alpha_mp4: Path,
    spec: ColorGradeSpec,
    output_mp4: Path,
) -> Path:
    """Fast FFmpeg Tier-2 Matte-Aware Split Subject (FG) vs Background (BG) pre-grade using `maskedmerge`."""
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    # Approximate EV shift -> FFmpeg eq brightness/gamma smoothly
    fg_b = round(float(max(-0.35, min(0.35, spec.fg_exposure_ev * 0.24))), 4)
    fg_c = round(float(max(0.75, min(1.35, spec.fg_contrast_scale))), 4)
    fg_s = round(float(max(0.30, min(1.60, spec.fg_sat_scale))), 4)

    bg_b = round(float(max(-0.45, min(0.35, spec.bg_exposure_ev * 0.24))), 4)
    bg_s = round(float(max(0.0, min(1.60, spec.bg_sat_scale))), 4)
    bg_r = round(float(max(-0.35, min(0.35, spec.bg_temp_shift * 0.45))), 4)
    bg_bl = round(-bg_r, 4)

    fc = (
        f"[1:v][0:v]scale2ref[a_sc][v_ref];"
        f"[a_sc]format=gray,gblur=sigma=3[a_soft];"
        f"[v_ref]split=2[v_fg][v_bg];"
        f"[v_fg]eq=brightness={fg_b}:contrast={fg_c}:saturation={fg_s},format=yuv420p[fg_g];"
        f"[v_bg]eq=brightness={bg_b}:saturation={bg_s},"
        f"colorbalance=rs={bg_r}:rm={bg_r}:bs={bg_bl}:bm={bg_bl},format=yuv420p[bg_g];"
        f"[bg_g][fg_g][a_soft]maskedmerge,format=yuv420p[vout]"
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(composited_mp4),
        "-i",
        str(alpha_mp4),
        "-filter_complex",
        fc,
        "-map",
        "[vout]",
        "-map",
        "0:a?",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "copy",
        "-shortest",
        str(output_mp4),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return output_mp4


def build_color_filtergraph(
    *,
    baked_lut: Path,
    external_lut: Path | None,
    spec: ColorGradeSpec,
) -> str:
    """Build deterministic FFmpeg Cinema DI filtergraph:
    33x33x33 .cube LUT + optional artist LUT + subtle mid-shadow clarity + real optical 35mm halation
    (screen-blended red-orange bloom) + organic film grain + optical vignette.
    """
    pre_filters: list[str] = [f"lut3d=file='{_escape_ffmpeg_path(baked_lut)}':interp=tetrahedral"]
    if external_lut is not None and external_lut.exists():
        pre_filters.append(f"lut3d=file='{_escape_ffmpeg_path(external_lut)}':interp=tetrahedral")
    if spec.shadow_clarity > 0.08:
        # Gentle luma local micro-contrast for dark puffer jacket fold definition
        amt = round(min(max(spec.shadow_clarity * 0.45, 0.05), 0.35), 3)
        pre_filters.append(f"unsharp=lx=5:ly=5:la={amt}:cx=3:cy=3:ca=0.0")

    post_filters: list[str] = []
    if spec.grain_strength > 0.5:
        strength = int(round(min(max(spec.grain_strength, 1.0), 25.0)))
        post_filters.append(f"noise=alls={strength}:allf=t+u")
    if spec.vignette > 0.02:
        angle = round(min(max(spec.vignette, 0.05), 0.75) * 1.1, 3)
        post_filters.append(f"vignette=angle={angle}")

    # Real 35mm Optical Highlight Halation pass directly in FFmpeg!
    if spec.halation_strength > 0.05:
        opacity = round(min(max(spec.halation_strength * 0.34, 0.04), 0.24), 3)
        tint_filter = (
            "eq=saturation=0"
            if (spec.bw_mode or spec.saturation <= 0.015)
            else "colorbalance=rs=0.45:rm=0.40:gs=-0.08:gm=-0.12:bs=-0.42:bm=-0.40"
        )
        post_chain = f",{','.join(post_filters)}" if post_filters else ""
        return (
            f"{','.join(pre_filters)},format=yuv420p,split=2[di_base][di_hi];"
            f"[di_hi]lutyuv=y='clip((val-142)*2.2,0,255)':u=128:v=128,gblur=sigma=12,{tint_filter}[di_halo];"
            f"[di_base][di_halo]blend=all_mode=screen:all_opacity={opacity}{post_chain}"
        )

    return ",".join([*pre_filters, *post_filters])


class Stage5ColorGradeService:
    """Applies programmatic color grading to a locked Stage 4/Stage 3 timeline (surgical re-runs)."""

    def __init__(
        self,
        settings: OCCSettings,
        storage: StorageBackend | None = None,
        versioning: StageVersionManager | None = None,
        brain: OCCBrain | None = None,
        gemini: GeminiRouter | None = None,
    ) -> None:
        self.settings = settings
        self.storage = storage or build_storage(settings)
        self.versioning = versioning or StageVersionManager(settings, storage=self.storage)
        self.brain = brain or OCCBrain(settings, storage=self.storage)
        self.gemini = gemini or GeminiRouter(settings)

    def run(
        self,
        *,
        project_id: str,
        preset_name: str | None = None,
        lut_path: str | None = None,
        mood_note: str = "",
        overrides: dict[str, float | bool | str] | None = None,
        variant_b_preset: str | None = None,
        variant_b_lut_path: str | None = None,
        stage4_version: int | None = None,
        render_preview: bool = True,
    ) -> StageSnapshot:
        """Run Stage 5 color grade ONLY, reading the locked upstream cut without re-running Stage 3."""
        # Prefer locked stage4_fine; fall back to stage3_rough if Stage 4 wasn't run yet
        parent_stage: str = "stage4_fine"
        parent_snap = self.versioning.get_snapshot(project_id, "stage4_fine", stage4_version)
        if parent_snap is None:
            parent_stage = "stage3_rough"
            parent_snap = self.versioning.get_snapshot(project_id, "stage3_rough")
        if parent_snap is None:
            raise FileNotFoundError(
                f"No upstream stage4_fine or stage3_rough snapshot found for project '{project_id}'."
            )

        upstream_tl = self.versioning.get_timeline(
            project_id,
            parent_stage,  # type: ignore[arg-type]
            parent_snap.version,
            "A",
        )
        if upstream_tl is None:
            raise FileNotFoundError(f"Missing upstream timeline for {project_id}/{parent_stage}/v{parent_snap.version}.")

        # Pull OCC Brain color defaults + slang deltas matched from prompt + mood_note
        brain_ctx = self.brain.get_stage_context("stage5_color", f"{upstream_tl.prompt} {mood_note}")
        spec_a = self._build_grade_spec(
            upstream_tl=upstream_tl,
            brain_ctx=brain_ctx,
            preset_name=preset_name,
            lut_path=lut_path,
            overrides=overrides,
        )

        # Optional Variant B look for A/B review in the dashboard
        spec_b: ColorGradeSpec | None = None
        if variant_b_preset or variant_b_lut_path:
            spec_b = self._build_grade_spec(
                upstream_tl=upstream_tl,
                brain_ctx=brain_ctx,
                preset_name=variant_b_preset or spec_a.preset_name,
                lut_path=variant_b_lut_path,
                overrides=None,
            )

        version = self.versioning.next_version(project_id, "stage5_color")
        prefix = self.versioning.stage_prefix(project_id, "stage5_color", version)
        bucket = self.settings.bucket_proxies
        cache_dir = self.settings.workspace_dir.resolve() / "cache"

        preview_uri: str | None = None
        preview_b_uri: str | None = None
        lut_uri: str | None = None
        qc_sheet_uri: str | None = None
        fiend_passes: list[dict[str, object]] = []
        fiend_lessons: list[str] = []
        fiend_general_learnings: list[str] = []
        fiend_missing_tools: list[str] = []
        fiend_tool_switches: list[dict[str, object]] = []
        fiend_active_tool = "resolve_di_global_35mm"
        fiend_escalated = False
        scene_stats: dict[str, float] = {}
        critique = CritiqueResult(passed=True, score=8.5, model_used="technical_gate", summary="LUT synthesized.")

        # Materialize upstream composited video + Node 3 cached alpha matte for Tier-2 Subject/Set Split DI!
        src_video_uri = (
            upstream_tl.background_set.composited_video_uri
            if upstream_tl.background_set and upstream_tl.background_set.composited_video_uri
            else parent_snap.preview_uri
        )
        src_video_local: Path | None = None
        if src_video_uri:
            try:
                src_video_local = self.storage.materialize_uri(src_video_uri, cache_dir)
            except Exception:
                src_video_local = None

        alpha_video_local: Path | None = None
        matte_key = str(parent_snap.params.get("matte_key") or "")
        if matte_key:
            local_alpha = cache_dir / "mattes" / matte_key / "alpha.mp4"
            if local_alpha.exists():
                alpha_video_local = local_alpha
            else:
                gcs_alpha_key = f"mattes/{matte_key}/alpha.mp4"
                if self.storage.exists(bucket, gcs_alpha_key):
                    try:
                        scheme = "gs://" if self.settings.storage_mode == "gcs" else "local://"
                        alpha_video_local = self.storage.materialize_uri(
                            f"{scheme}{bucket}/{gcs_alpha_key}", cache_dir
                        )
                    except Exception:
                        alpha_video_local = None

        # Pull prior general color learnings from OCC Brain so future runs inherit hard-won lessons!
        prior_learnings: list[str] = []
        try:
            mem_bundle = self.brain.get_node_memory_bundle("color_grade", project_id=project_id)
            prior_learnings = [
                str(ln.get("summary") or "")
                for ln in mem_bundle.get("learnings", [])[-6:]
                if ln.get("summary")
            ]
        except Exception:
            prior_learnings = []

        style_meta = FRENCH_CINEMA_PRESETS.get(spec_a.preset_name)
        style_label = str(style_meta["label"]) if style_meta else spec_a.preset_name.replace("_", " ").title()

        with tempfile.TemporaryDirectory(prefix="occ_s5_") as tmp_str:
            tmp_dir = Path(tmp_str)

            # Unchained Senior DI Colorist Fiend multi-pass visual review, memory & Tier-2 escalation loop!
            fiend_sheet_local = tmp_dir / "color_qc_contact_sheet.jpg"
            fiend_res = run_colorist_fiend_review_loop(
                source_video_path=src_video_local,
                alpha_video_path=alpha_video_local,
                initial_spec=spec_a,
                style_label=style_label,
                mood_note=mood_note or upstream_tl.prompt,
                contact_sheet_out=fiend_sheet_local,
                settings=self.settings,
                gemini=self.gemini,
                prior_brain_learnings=prior_learnings,
                max_passes=6,
                target_score=8.6,
            )
            spec_a = fiend_res.winning_spec
            scene_stats = fiend_res.scene_stats
            fiend_lessons = fiend_res.translation_lessons
            fiend_general_learnings = fiend_res.general_learnings
            fiend_missing_tools = fiend_res.missing_tool_requests
            fiend_tool_switches = [sw.model_dump(mode="json") for sw in fiend_res.tool_switches]
            fiend_active_tool = fiend_res.active_tool
            fiend_escalated = fiend_res.escalated
            fiend_passes = [
                {
                    "pass_num": p.pass_num,
                    "tool_name": p.tool_name,
                    "passed": p.passed,
                    "score": p.score,
                    "scopes": p.scopes,
                    "critique_summary": p.critique_summary,
                    "what_works": p.what_works,
                    "what_needs_fix": p.what_needs_fix,
                    "adjustment_applied": p.adjustment_applied,
                    "this_edit_notes": p.this_edit_notes,
                    "general_process_learning": p.general_process_learning,
                    "missing_tool_request": p.missing_tool_request,
                    "contrast": p.spec.contrast,
                    "saturation": p.spec.saturation,
                    "shadow_lift": p.spec.shadow_lift,
                    "exposure_ev": p.spec.exposure_ev,
                    "skin_hue_shift": p.spec.skin_hue_shift,
                    "shadow_clarity": p.spec.shadow_clarity,
                    "use_matte_split": p.spec.use_matte_split,
                    "halation_strength": p.spec.halation_strength,
                    "subtractive_density": p.spec.subtractive_density,
                }
                for p in fiend_res.passes
            ]
            if fiend_res.contact_sheet_path and fiend_res.contact_sheet_path.exists():
                qc_sheet_uri = self.storage.upload_file(
                    fiend_res.contact_sheet_path,
                    bucket,
                    f"{prefix}/color_qc_contact_sheet.jpg",
                )
            critique = CritiqueResult(
                passed=fiend_res.passed,
                score=fiend_res.score,
                model_used=fiend_res.model_used,
                summary=(
                    f"Colorist Fiend verified '{style_label}' via {fiend_res.active_tool} in "
                    f"{len(fiend_res.passes)} DI pass(es) ({fiend_res.score:.1f}/10): "
                    f"{fiend_res.passes[-1].critique_summary}"
                ),
                issues=fiend_res.issues,
            )

            # If Tier-2 Matte-Split DI is active, pre-render the split FG(Tex)/BG(Set) intermediate MP4
            # so BOTH Stage 5 preview AND Stage 6 final/1080p master inherit exact FG/BG separation!
            timeline_for_grade = upstream_tl
            if (
                has_active_matte_split(spec_a)
                and src_video_local is not None
                and alpha_video_local is not None
                and upstream_tl.background_set is not None
            ):
                try:
                    pregrade_mp4 = render_matte_split_pregrade_video(
                        composited_mp4=src_video_local,
                        alpha_mp4=alpha_video_local,
                        spec=spec_a,
                        output_mp4=tmp_dir / "pregrade_matte_split.mp4",
                    )
                    pregrade_uri = self.storage.upload_file(
                        pregrade_mp4, bucket, f"{prefix}/pregrade_matte_split.mp4"
                    )
                    local_mirror = cache_dir / bucket / f"{prefix}/pregrade_matte_split.mp4"
                    local_mirror.parent.mkdir(parents=True, exist_ok=True)
                    local_mirror.write_bytes(pregrade_mp4.read_bytes())
                    timeline_for_grade = upstream_tl.model_copy(
                        update={
                            "background_set": upstream_tl.background_set.model_copy(
                                update={"composited_video_uri": pregrade_uri}
                            )
                        }
                    )
                except Exception:
                    timeline_for_grade = upstream_tl

            baked_a = bake_cube_lut(spec_a, tmp_dir / "look_a.cube")
            lut_uri = self.storage.upload_file(baked_a, bucket, f"{prefix}/look.cube")
            spec_a.baked_lut_uri = lut_uri

            ext_lut_a = self._resolve_external_lut(spec_a.lut_path, cache_dir)
            vf_a = build_color_filtergraph(baked_lut=baked_a, external_lut=ext_lut_a, spec=spec_a)

            graded_tl_a = timeline_for_grade.model_copy(
                update={
                    "stage": "stage5_color",
                    "color": spec_a,
                    "notes": [
                        *timeline_for_grade.notes,
                        f"Stage 5 Resolve Cinema DI ({COLOR_ENGINE_VERSION} / {fiend_active_tool}): "
                        f"preset='{spec_a.preset_name}', passes={len(fiend_res.passes)}, score={fiend_res.score:.1f}/10.",
                    ],
                }
            )

            graded_tl_b: EditTimeline | None = None
            if render_preview:
                graded_mp4_a = render_timeline_video(
                    timeline=graded_tl_a,
                    storage=self.storage,
                    cache_dir=cache_dir,
                    output_mp4=tmp_dir / "graded_vA.mp4",
                    preview_scale_height=960 if graded_tl_a.aspect_ratio == "9:16" else 720,
                    extra_vf=vf_a,
                )
                preview_uri = self.storage.upload_file(graded_mp4_a, bucket, f"{prefix}/preview.mp4")

            if spec_b is not None:
                baked_b = bake_cube_lut(spec_b, tmp_dir / "look_b.cube")
                lut_b_uri = self.storage.upload_file(baked_b, bucket, f"{prefix}/look_b.cube")
                spec_b.baked_lut_uri = lut_b_uri
                ext_lut_b = self._resolve_external_lut(spec_b.lut_path, cache_dir)
                vf_b = build_color_filtergraph(baked_lut=baked_b, external_lut=ext_lut_b, spec=spec_b)
                graded_tl_b = upstream_tl.model_copy(
                    update={
                        "variant_id": "B",
                        "stage": "stage5_color",
                        "color": spec_b,
                        "notes": [
                            *upstream_tl.notes,
                            f"Stage 5 Variant B color grade: preset='{spec_b.preset_name}', ext_lut={bool(ext_lut_b)}.",
                        ],
                    }
                )
                if render_preview:
                    graded_mp4_b = render_timeline_video(
                        timeline=graded_tl_b,
                        storage=self.storage,
                        cache_dir=cache_dir,
                        output_mp4=tmp_dir / "graded_vB.mp4",
                        preview_scale_height=960 if graded_tl_b.aspect_ratio == "9:16" else 720,
                        extra_vf=vf_b,
                    )
                    preview_b_uri = self.storage.upload_file(
                        graded_mp4_b, bucket, f"{prefix}/preview_variant_b.mp4"
                    )

        params = {
            **spec_a.model_dump(mode="json"),
            "color_engine_version": COLOR_ENGINE_VERSION,
            "style_label": style_label,
            "color_qc_contact_sheet_uri": qc_sheet_uri,
            "colorist_active_tool": fiend_active_tool,
            "colorist_escalated": fiend_escalated,
            "colorist_fiend_passes": fiend_passes,
            "colorist_fiend_tool_switches": fiend_tool_switches,
            "colorist_fiend_lessons": fiend_lessons,
            "colorist_fiend_general_learnings": fiend_general_learnings,
            "colorist_fiend_missing_tools": fiend_missing_tools,
            "scene_stats": scene_stats,
            "mood_note": mood_note,
            "variant_b_params": spec_b.model_dump(mode="json") if spec_b else None,
        }

        color_options = [
            DecisionOption(
                option_id=p_name,
                label=p_name.replace("occ_", "").replace("_", " ").title(),
                category="color_preset",
                preset_name=p_name,
                score=9.0 if p_name == spec_a.preset_name else 8.0,
                rationale=(
                    "Selected primary editorial grade."
                    if p_name == spec_a.preset_name
                    else "Considered alternative mood — click to re-grade surgically without touching cuts."
                ),
                selected=(p_name == spec_a.preset_name),
                params={"preset_name": p_name},
            )
            for p_name in COLOR_PRESETS
        ]
        decision_trail = StageDecisionTrail(
            question="Which programmatic color look fits this performance?",
            evaluated_count=len(COLOR_PRESETS),
            filtered_out_count=0,
            considered_options=color_options,
            selected_option_id=spec_a.preset_name,
            why_selected=(
                f"Applied '{spec_a.preset_name}' with automatic S-Log3 -> Rec.709 transform="
                f"{spec_a.apply_slog3_to_rec709}. Showing single primary output (click any considered look to switch)."
            ),
            has_distinct_ab=(spec_b is not None),
        )

        return self.versioning.save_stage_snapshot(
            project_id=project_id,
            stage="stage5_color",
            version=version,
            timeline=graded_tl_a,
            params=params,
            critique=critique,
            decision_trail=decision_trail,
            parent_ref={
                "stage": parent_stage,
                "version": parent_snap.version,
                "sha256": parent_snap.sha256,
            },
            brain_version=int(brain_ctx.get("brain_version", 1)),
            preview_uri=preview_uri,
            variant_b_timeline=graded_tl_b,
            variant_b_preview_uri=preview_b_uri,
            lut_uri=lut_uri,
        )

    def _build_grade_spec(
        self,
        *,
        upstream_tl: EditTimeline,
        brain_ctx: dict[str, object],
        preset_name: str | None,
        lut_path: str | None,
        overrides: dict[str, float | bool | str] | None,
    ) -> ColorGradeSpec:
        base_dict = dict(brain_ctx.get("color_defaults") or {})  # type: ignore[arg-type]
        if preset_name and preset_name in COLOR_PRESETS:
            base_dict.update(COLOR_PRESETS[preset_name])
            base_dict["preset_name"] = preset_name
        elif preset_name:
            saved_look = self.brain.get_saved_look(preset_name)
            if saved_look is not None:
                base_dict.update(saved_look.spec.model_dump(mode="json"))
                base_dict["preset_name"] = saved_look.look_id
            else:
                resolved_key, resolved_preset = resolve_french_preset(preset_name)
                base_dict.update({k: v for k, v in resolved_preset.items() if k not in ("label", "description")})
                base_dict["preset_name"] = resolved_key
        else:
            resolved_key, resolved_preset = resolve_french_preset(str(base_dict.get("preset_name") or ""))
            base_dict.update({k: v for k, v in resolved_preset.items() if k not in ("label", "description")})
            base_dict["preset_name"] = resolved_key

        # Auto-enable S-Log3 -> Rec.709 ONLY when source footage is raw log and NOT already normalized by Stage 4 matting
        already_normalized = bool(
            upstream_tl.background_set and upstream_tl.background_set.normalized_rec709
        )
        has_log = (not already_normalized) and any(c.is_log_profile for c in upstream_tl.clips)
        base_dict["apply_slog3_to_rec709"] = has_log

        # Apply matched OCC Brain slang deltas (e.g. "more gritty", "colder")
        prompt_deltas = brain_ctx.get("prompt_deltas") or {}
        if isinstance(prompt_deltas, dict):
            for k, delta in prompt_deltas.items():
                if k in base_dict and isinstance(delta, (int, float)) and isinstance(base_dict[k], (int, float)):
                    base_dict[k] = round(float(base_dict[k]) + float(delta), 4)

        if lut_path:
            # Allow passing either a file path/URI or a named LUT registered in OCC Brain
            preferred_luts = brain_ctx.get("preferred_luts") or {}
            if isinstance(preferred_luts, dict) and lut_path in preferred_luts:
                base_dict["lut_path"] = preferred_luts[lut_path]
            else:
                base_dict["lut_path"] = lut_path

        for k, v in (overrides or {}).items():
            base_dict[k] = v

        # Clamp numeric fields cleanly to schema bounds
        bounds = {
            "exposure_ev": (-2.0, 2.0),
            "contrast": (0.5, 2.0),
            "saturation": (0.0, 2.0),
            "temperature_shift": (-1.0, 1.0),
            "tint_shift": (-1.0, 1.0),
            "shadow_lift": (-0.25, 0.25),
            "highlight_rolloff": (0.5, 1.2),
            "grain_strength": (0.0, 30.0),
            "vignette": (0.0, 1.0),
        }
        for field, (lo, hi) in bounds.items():
            if field in base_dict and isinstance(base_dict[field], (int, float)):
                base_dict[field] = round(min(max(float(base_dict[field]), lo), hi), 4)

        return ColorGradeSpec.model_validate(base_dict)

    def _resolve_external_lut(self, lut_path: str | None, cache_dir: Path) -> Path | None:
        if not lut_path:
            return None
        try:
            return self.storage.materialize_uri(lut_path, cache_dir)
        except FileNotFoundError:
            return None

    def _run_vision_qc(
        self,
        graded_mp4: Path,
        spec: ColorGradeSpec,
        brain_ctx: dict[str, object],
    ) -> CritiqueResult:
        metrics = compute_clip_signal_metrics(graded_mp4, sample_count=4)
        issues: list[str] = []
        if metrics.clipped_highlights_ratio > 0.12:
            issues.append(f"Highlights clipped on {metrics.clipped_highlights_ratio:.1%} of pixels.")
        if metrics.crushed_blacks_ratio > 0.25:
            issues.append(f"Shadows crushed on {metrics.crushed_blacks_ratio:.1%} of pixels.")

        if self.settings.offline_no_llm:
            return CritiqueResult(
                passed=len(issues) == 0,
                score=8.7 if not issues else 6.8,
                model_used="signal_qc",
                summary=(
                    f"Programmatic grade '{spec.preset_name}' passed luma/clipping checks "
                    f"(avg_luma={metrics.avg_luma:.1f}, clipped={metrics.clipped_highlights_ratio:.1%})."
                ),
                issues=issues,
            )

        try:
            with tempfile.TemporaryDirectory(prefix="occ_s5_qc_") as tmp_str:
                kfs = extract_keyframes(graded_mp4, Path(tmp_str), max_frames=4, width_px=480)
                out = self.gemini.generate_structured(
                    tier="flash",
                    prompt=(
                        f"You are the Stage 5 Color Vision QC agent for One Creed Collective (UK rapper Tex).\n"
                        f"Inspect these graded frames (preset='{spec.preset_name}', slog3_to_rec709={spec.apply_slog3_to_rec709}, "
                        f"contrast={spec.contrast}, saturation={spec.saturation}, grain={spec.grain_strength}).\n"
                        f"Signal diagnostics: avg_luma={metrics.avg_luma}, clipped={metrics.clipped_highlights_ratio}, crushed={metrics.crushed_blacks_ratio}.\n"
                        f"OCC Taste Principles: {brain_ctx.get('taste_principles')}\n"
                        "Verify natural skin tones, balanced contrast, and cohesive mood. Return strict JSON."
                    ),
                    response_schema=ColorVisionQCOutput,
                    media_paths=kfs,
                    temperature=0.15,
                )
                return CritiqueResult(
                    passed=out.passed and len(issues) == 0,
                    score=out.score,
                    model_used=self.gemini.model_for("flash"),
                    summary=out.summary,
                    issues=[*issues, *out.issues],
                    suggestions=out.suggestions,
                )
        except Exception:
            return CritiqueResult(
                passed=len(issues) == 0,
                score=8.4 if not issues else 6.8,
                model_used="signal_qc",
                summary=f"Signal QC passed for '{spec.preset_name}' (LLM vision QC fallback).",
                issues=issues,
            )
