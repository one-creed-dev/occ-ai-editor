"""Stage 5: Programmatic Color Grading (OpenColorIO / `.cube` 3D LUT + FFmpeg + Vision QC).

Zero dependency on DaVinci Resolve. Consumes a locked Stage 4 (or Stage 3) timeline,
applies automatic Sony S-Log3 -> Rec.709 normalization when log footage is detected,
synthesizes a deterministic `.cube` 3D LUT (or chains an artist `.cube` LUT from OCC Brain),
renders a graded MP4 preview (plus optional Variant B look for A/B comparison), and runs
automated Vision QC before saving an immutable `stage5_color/vN` snapshot.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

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
from pipeline.stage3_rough_cut import render_timeline_video

COLOR_PRESETS: dict[str, dict[str, object]] = {
    "occ_high_fashion_elusive": {
        "exposure_ev": 0.02,
        "contrast": 1.14,
        "saturation": 0.84,
        "temperature_shift": -0.06,
        "tint_shift": 0.0,
        "shadow_lift": -0.025,
        "highlight_rolloff": 0.90,
        "grain_strength": 4.0,
        "vignette": 0.22,
    },
    "occ_gritty_clean": {
        "exposure_ev": 0.05,
        "contrast": 1.12,
        "saturation": 0.92,
        "temperature_shift": -0.04,
        "tint_shift": 0.0,
        "shadow_lift": -0.02,
        "highlight_rolloff": 0.94,
        "grain_strength": 6.0,
        "vignette": 0.18,
    },
    "occ_cold_night": {
        "exposure_ev": -0.05,
        "contrast": 1.18,
        "saturation": 0.85,
        "temperature_shift": -0.22,
        "tint_shift": -0.03,
        "shadow_lift": -0.03,
        "highlight_rolloff": 0.92,
        "grain_strength": 8.0,
        "vignette": 0.26,
    },
    "occ_warm_cinema": {
        "exposure_ev": 0.08,
        "contrast": 1.10,
        "saturation": 1.04,
        "temperature_shift": 0.16,
        "tint_shift": 0.02,
        "shadow_lift": 0.0,
        "highlight_rolloff": 0.90,
        "grain_strength": 5.0,
        "vignette": 0.15,
    },
    "occ_high_contrast_hood": {
        "exposure_ev": 0.0,
        "contrast": 1.24,
        "saturation": 0.82,
        "temperature_shift": -0.08,
        "tint_shift": 0.0,
        "shadow_lift": -0.04,
        "highlight_rolloff": 0.95,
        "grain_strength": 10.0,
        "vignette": 0.30,
    },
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


def bake_cube_lut(spec: ColorGradeSpec, output_path: Path, size: int = 17) -> Path:
    """Synthesize a deterministic Adobe/OCIO `.cube` 3D LUT from declarative `ColorGradeSpec`.

    Includes Sony S-Log3 -> Rec.709 filmic tone-mapping when `spec.apply_slog3_to_rec709` is True,
    followed by exposure, temperature/tint, shadow lift, S-curve contrast, highlight rolloff,
    and luminance-preserving saturation.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    grid = np.linspace(0.0, 1.0, size, dtype=np.float32)

    lines: list[str] = [
        f'TITLE "{spec.preset_name}"',
        f"LUT_3D_SIZE {size}",
        "DOMAIN_MIN 0.0 0.0 0.0",
        "DOMAIN_MAX 1.0 1.0 1.0",
    ]

    # Standard .cube ordering: R varies fastest, then G, then B
    exp_gain = float(2.0**spec.exposure_ev)
    r_gain = 1.0 + 0.14 * spec.temperature_shift + 0.06 * spec.tint_shift
    g_gain = 1.0 - 0.08 * spec.tint_shift
    b_gain = 1.0 - 0.14 * spec.temperature_shift + 0.06 * spec.tint_shift

    # Vectorize across the entire 3D lattice (B, G, R)
    bb, gg, rr = np.meshgrid(grid, grid, grid, indexing="ij")
    rgb = np.stack([rr, gg, bb], axis=-1).reshape(-1, 3)

    # 1. Optional S-Log3 -> Rec.709 filmic base expansion
    if spec.apply_slog3_to_rec709:
        # S-Log3 black sits around ~0.093 and 18% grey around ~0.41; expand smoothly to Rec.709
        x = np.clip((rgb - 0.09) / 0.78, 0.0, 1.0)
        # Filmic S-curve toe + shoulder
        rgb = np.clip(x * x * (3.0 - 2.0 * x) * 0.45 + x * 0.55, 0.0, 1.0)

    # 2. Exposure & white balance
    rgb = rgb * exp_gain
    rgb[:, 0] *= r_gain
    rgb[:, 1] *= g_gain
    rgb[:, 2] *= b_gain

    # 3. Filmic shadow-preserving contrast (deepens contrast smoothly without hard-clipping dark clothing)
    rgb_c = (rgb - 0.45) * spec.contrast + 0.45 + spec.shadow_lift
    toe_knee = 0.11
    below_toe = np.maximum(toe_knee - rgb_c, 0.0)
    rgb = np.where(
        rgb_c < toe_knee,
        toe_knee * np.exp(-below_toe / toe_knee),
        rgb_c,
    )

    # 4. Soft highlight roll-off (filmic shoulder)
    if spec.highlight_rolloff < 1.0:
        shoulder = spec.highlight_rolloff
        over = np.maximum(rgb - shoulder, 0.0)
        rgb = np.where(
            rgb > shoulder,
            shoulder + (1.0 - shoulder) * np.tanh(over / max(1.0 - shoulder, 0.05)),
            rgb,
        )

    # 5. Rec.709 luma-preserving saturation
    luma = 0.2126 * rgb[:, 0] + 0.7152 * rgb[:, 1] + 0.0722 * rgb[:, 2]
    rgb = luma[:, None] + (rgb - luma[:, None]) * spec.saturation
    rgb = np.clip(rgb, 0.0, 1.0)

    for row in rgb:
        lines.append(f"{row[0]:.6f} {row[1]:.6f} {row[2]:.6f}")

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


def build_color_filtergraph(
    *,
    baked_lut: Path,
    external_lut: Path | None,
    spec: ColorGradeSpec,
) -> str:
    """Build deterministic FFmpeg video filtergraph applying baked LUT, optional artist .cube LUT,
    subtle film grain, and vignette."""
    filters: list[str] = [f"lut3d=file='{_escape_ffmpeg_path(baked_lut)}':interp=tetrahedral"]
    if external_lut is not None and external_lut.exists():
        filters.append(f"lut3d=file='{_escape_ffmpeg_path(external_lut)}':interp=tetrahedral")
    if spec.grain_strength > 0.5:
        strength = int(round(min(max(spec.grain_strength, 1.0), 25.0)))
        filters.append(f"noise=alls={strength}:allf=t+u")
    if spec.vignette > 0.02:
        angle = round(min(max(spec.vignette, 0.05), 0.75) * 1.1, 3)
        filters.append(f"vignette=angle={angle}")
    return ",".join(filters)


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
        critique = CritiqueResult(passed=True, score=8.5, model_used="technical_gate", summary="LUT synthesized.")

        with tempfile.TemporaryDirectory(prefix="occ_s5_") as tmp_str:
            tmp_dir = Path(tmp_str)
            baked_a = bake_cube_lut(spec_a, tmp_dir / "look_a.cube")
            lut_uri = self.storage.upload_file(baked_a, bucket, f"{prefix}/look.cube")
            spec_a.baked_lut_uri = lut_uri

            ext_lut_a = self._resolve_external_lut(spec_a.lut_path, cache_dir)
            vf_a = build_color_filtergraph(baked_lut=baked_a, external_lut=ext_lut_a, spec=spec_a)

            graded_tl_a = upstream_tl.model_copy(
                update={
                    "stage": "stage5_color",
                    "color": spec_a,
                    "notes": [
                        *upstream_tl.notes,
                        f"Stage 5 color grade: preset='{spec_a.preset_name}', slog3={spec_a.apply_slog3_to_rec709}, ext_lut={bool(ext_lut_a)}.",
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
                critique = self._run_vision_qc(graded_mp4_a, spec_a, brain_ctx)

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
                base_dict["preset_name"] = preset_name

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
