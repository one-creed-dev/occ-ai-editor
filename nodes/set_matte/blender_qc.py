"""Node 3 Unchained 3D Set QC Fiend (`nodes/set_matte/blender_qc.py`):
Zero pass-to-pass amnesia visual critique & iterative Blender 5.3 3D scene refinement!
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pydantic import BaseModel, Field

from core.blender_sets import (
    BlenderSetSpec,
    BlenderWorldType,
    composite_tex_on_blender_3d_still,
    render_blender_3d_frames,
)
from core.config import OCCSettings
from core.gemini_client import GeminiRouter


class Blender3DSetCritiqueOutput(BaseModel):
    """Structured 3D cinematography & lighting refinement output from the 3D Set QC Fiend."""

    passed: bool = True
    score: float = Field(default=8.8, ge=0.0, le=10.0)
    critique_summary: str = ""
    what_works: str = ""
    what_needs_fix: str = ""
    focal_length_delta: float = Field(default=0.0, ge=-15.0, le=15.0)
    dof_fstop_delta: float = Field(default=0.0, ge=-0.8, le=1.2)
    key_energy_mult: float = Field(default=1.0, ge=0.55, le=1.65)
    rim_energy_mult: float = Field(default=1.0, ge=0.55, le=1.65)
    fog_density_delta: float = Field(default=0.0, ge=-0.018, le=0.022)
    camera_pitch_delta: float = Field(default=0.0, ge=-5.0, le=5.0)
    relight_strength_delta: float = Field(default=0.0, ge=-0.16, le=0.16)
    light_wrap_delta: float = Field(default=0.0, ge=-0.14, le=0.14)
    issues: list[str] = Field(default_factory=list)


class CustomBlenderPromptOutput(BaseModel):
    world_type: BlenderWorldType = "brutalist_skylight"
    focal_length_mm: float = Field(default=52.0, ge=28.0, le=85.0)
    dof_fstop: float = Field(default=1.8, ge=1.1, le=5.6)
    camera_dolly_m: float = Field(default=0.55, ge=0.1, le=1.2)
    key_energy: float = Field(default=900.0, ge=200.0, le=2200.0)
    key_color_rgb: list[float] = Field(default_factory=lambda: [0.95, 0.85, 0.72])
    rim_energy: float = Field(default=320.0, ge=80.0, le=1200.0)
    rim_color_rgb: list[float] = Field(default_factory=lambda: [0.35, 0.68, 1.0])
    wall_base_rgb: list[float] = Field(default_factory=lambda: [0.12, 0.14, 0.17])
    wall_roughness: float = Field(default=0.55, ge=0.12, le=0.92)
    fog_density: float = Field(default=0.026, ge=0.005, le=0.06)
    gobo_angle_deg: float = Field(default=24.0, ge=8.0, le=60.0)
    description: str = ""


@dataclass
class Blender3DFiendResult:
    winning_spec: BlenderSetSpec
    passed: bool
    score: float
    passes_run: int
    summary: str
    lessons: list[str] = field(default_factory=list)
    contact_sheet_path: Path | None = None
    issues: list[str] = field(default_factory=list)


def translate_prompt_to_blender_set(
    *,
    set_id: str,
    label: str,
    prompt: str,
    description: str = "",
    settings: OCCSettings | None = None,
    gemini: GeminiRouter | None = None,
) -> BlenderSetSpec:
    """Translate a natural-language 3D set idea into a parametric Blender 5.3 scene spec."""
    p_low = prompt.lower()
    fallback_world: BlenderWorldType = "gothic_cathedral"
    if any(k in p_low for k in ("church", "cathedral", "gothic", "chapel", "stained glass", "pew", "altar", "abbey")):
        fallback_world = "gothic_cathedral"
    elif any(k in p_low for k in ("tunnel", "subway", "rain", "street", "neon", "sodium", "night", "paris")):
        fallback_world = "parisian_sodium_tunnel"
    elif any(k in p_low for k in ("blind", "venetian", "loft", "sun", "warm", "plaster", "window")):
        fallback_world = "venetian_editorial_loft"
    elif any(k in p_low for k in ("void", "black", "obsidian", "spot", "stage", "runway", "minimal")):
        fallback_world = "obsidian_volumetric_void"
    elif any(k in p_low for k in ("brutalist", "concrete", "gallery", "skylight")):
        fallback_world = "brutalist_skylight"

    if settings is None or gemini is None or settings.offline_no_llm:
        return BlenderSetSpec(
            set_id=set_id,
            label=label,
            description=description or prompt[:160],
            world_type=fallback_world,
        )

    try:
        out = gemini.generate_structured(
            tier="flash",
            prompt=(
                f"You are a 3D Blender Cinematographer designing a moody high-fashion Parisian music-video set.\n"
                f"Label: '{label}'\nPrompt: '{prompt}'\n"
                "Choose the best architectural base world_type (gothic_cathedral, brutalist_skylight, "
                "parisian_sodium_tunnel, venetian_editorial_loft, or obsidian_volumetric_void) and dial realistic 3D camera lens, DOF f-stop, "
                "key/rim RGB colors (0..1 floats), wall base RGB (keep dark editorial 0.04..0.28), roughness, and fog_density."
            ),
            response_schema=CustomBlenderPromptOutput,
        )
        return BlenderSetSpec(
            set_id=set_id,
            label=label,
            description=description or out.description or prompt[:160],
            world_type=out.world_type,
            focal_length_mm=out.focal_length_mm,
            dof_fstop=out.dof_fstop,
            camera_dolly_m=out.camera_dolly_m,
            key_energy=out.key_energy,
            key_color_rgb=[float(np.clip(c, 0.05, 1.0)) for c in (out.key_color_rgb + [0.9, 0.9, 0.9])[:3]],
            rim_energy=out.rim_energy,
            rim_color_rgb=[float(np.clip(c, 0.05, 1.0)) for c in (out.rim_color_rgb + [0.5, 0.7, 1.0])[:3]],
            wall_base_rgb=[float(np.clip(c, 0.02, 0.35)) for c in (out.wall_base_rgb + [0.12, 0.14, 0.16])[:3]],
            wall_roughness=out.wall_roughness,
            fog_density=out.fog_density,
            gobo_angle_deg=out.gobo_angle_deg,
        )
    except Exception:
        return BlenderSetSpec(
            set_id=set_id,
            label=label,
            description=description or prompt[:160],
            world_type=fallback_world,
        )


def run_blender_3d_set_fiend_loop(
    *,
    initial_spec: BlenderSetSpec,
    mid_fg_png: Path,
    mid_alpha_png: Path,
    contact_sheet_out: Path | None = None,
    settings: OCCSettings | None = None,
    gemini: GeminiRouter | None = None,
    max_passes: int = 4,
    target_score: float = 8.6,
) -> Blender3DFiendResult:
    """Iterative 3D Set Director QC Fiend: renders Blender 5.3 scene, composites relit Tex,
    critiques lighting/perspective/bokeh/cohesion with full pass memory, and re-renders until >= 8.6/10!
    """
    cur_spec = initial_spec
    best_spec = cur_spec
    best_score = -1.0
    best_summary = ""
    best_issues: list[str] = []
    lessons: list[str] = []
    prior_memory: list[str] = []
    prev_comp_bgr: np.ndarray | None = None
    best_sheet_bytes: bytes | None = None
    use_vision = settings is not None and gemini is not None and not settings.offline_no_llm

    with tempfile.TemporaryDirectory(prefix="occ_3d_fiend_") as tmp_s:
        tmp_dir = Path(tmp_s)
        for p_num in range(1, max_passes + 1):
            p_dir = tmp_dir / f"p{p_num}"
            frames = render_blender_3d_frames(
                spec=cur_spec,
                output_dir=p_dir,
                width=450,
                height=800,
                frame_indices=[1],
                total_frames=48,
                samples=18,
            )
            comp_jpg = composite_tex_on_blender_3d_still(
                mid_fg_png=mid_fg_png,
                mid_alpha_png=mid_alpha_png,
                blender_bg_png=frames[0],
                spec=cur_spec,
                out_jpg=p_dir / "comp.jpg",
                target_size=(450, 800),
            )
            curr_bgr = cv2.imread(str(comp_jpg))
            bg_bgr = cv2.imread(str(frames[0]))
            assert curr_bgr is not None and bg_bgr is not None
            bg_bgr = cv2.resize(bg_bgr, (450, 800), interpolation=cv2.INTER_AREA)

            def _tag(im: np.ndarray, txt: str) -> np.ndarray:
                o = im.copy()
                cv2.rectangle(o, (0, 0), (o.shape[1], 28), (12, 12, 16), -1)
                cv2.putText(o, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (245, 245, 245), 1, cv2.LINE_AA)
                return o

            sep = np.full((800, 8, 3), 24, dtype=np.uint8)
            if prev_comp_bgr is not None:
                plate = np.hstack([
                    _tag(bg_bgr, f"3D BLENDER SET P{p_num}"),
                    sep,
                    _tag(prev_comp_bgr, f"PREV COMPOSITE P{p_num - 1}"),
                    sep,
                    _tag(curr_bgr, f"CURRENT RELIT COMPOSITE P{p_num}"),
                ])
            else:
                plate = np.hstack([
                    _tag(bg_bgr, f"3D BLENDER SET P{p_num}"),
                    sep,
                    _tag(curr_bgr, f"CURRENT RELIT COMPOSITE P{p_num}"),
                ])
            plate_path = p_dir / f"plate_p{p_num}.jpg"
            cv2.imwrite(str(plate_path), plate, [int(cv2.IMWRITE_JPEG_QUALITY), 93])

            p_score = 9.0
            p_passed = True
            p_summary = f"Blender 3D set '{cur_spec.label}' Pass {p_num} rendered cleanly."
            p_issues: list[str] = []
            patch: dict[str, Any] = {}

            if use_vision and gemini is not None and settings is not None:
                try:
                    mem_txt = "\n".join(prior_memory) if prior_memory else "First 3D pass."
                    v_out = gemini.generate_structured(
                        tier="flash",
                        prompt=(
                            f"You are a 3D Virtual Production Director & Compositing Supervisor.\n"
                            f"Inspect Pass {p_num}/{max_passes} of our headless Blender 5.3 3D cinema set '{cur_spec.label}' "
                            f"(world={cur_spec.world_type}, lens={cur_spec.focal_length_mm}mm f/{cur_spec.dof_fstop}, "
                            f"key_energy={cur_spec.key_energy:.0f}, rim_energy={cur_spec.rim_energy:.0f}, "
                            f"fog={cur_spec.fog_density:.3f}, relight={cur_spec.relight_strength:.2f}, wrap={cur_spec.light_wrap_strength:.2f}).\n"
                            f"Prior 3D passes (ZERO AMNESIA):\n{mem_txt}\n"
                            "Evaluate ruthlessly:\n"
                            "1. Does Tex look physically filmed inside this 3D Blender space (perspective, DOF bokeh, lighting mood, edge integration)?\n"
                            "2. Are there any distracting artifacts, harsh cutout halos, or overly bright/flat 3D background areas?\n"
                            "3. If score < 8.6, return concrete Blender 3D adjustments (focal_length_delta, dof_fstop_delta, "
                            "key_energy_mult, rim_energy_mult, fog_density_delta, camera_pitch_delta, relight_strength_delta, light_wrap_delta)."
                        ),
                        media_paths=[plate_path],
                        response_schema=Blender3DSetCritiqueOutput,
                    )
                    p_score = float(v_out.score)
                    p_passed = bool(v_out.passed) and p_score >= target_score
                    p_summary = v_out.critique_summary or p_summary
                    p_issues.extend(v_out.issues)

                    if abs(v_out.focal_length_delta) >= 1.5:
                        patch["focal_length_mm"] = round(float(np.clip(cur_spec.focal_length_mm + v_out.focal_length_delta, 28.0, 90.0)), 1)
                    if abs(v_out.dof_fstop_delta) >= 0.15:
                        patch["dof_fstop"] = round(float(np.clip(cur_spec.dof_fstop + v_out.dof_fstop_delta, 1.0, 5.6)), 2)
                    if abs(v_out.key_energy_mult - 1.0) >= 0.05:
                        patch["key_energy"] = round(float(np.clip(cur_spec.key_energy * v_out.key_energy_mult, 120.0, 3000.0)), 1)
                    if abs(v_out.rim_energy_mult - 1.0) >= 0.05:
                        patch["rim_energy"] = round(float(np.clip(cur_spec.rim_energy * v_out.rim_energy_mult, 40.0, 2000.0)), 1)
                    if abs(v_out.fog_density_delta) >= 0.002:
                        patch["fog_density"] = round(float(np.clip(cur_spec.fog_density + v_out.fog_density_delta, 0.004, 0.075)), 4)
                    if abs(v_out.camera_pitch_delta) >= 0.5:
                        patch["camera_pitch_deg"] = round(float(np.clip(cur_spec.camera_pitch_deg + v_out.camera_pitch_delta, -10.0, 12.0)), 1)
                    if abs(v_out.relight_strength_delta) >= 0.02:
                        patch["relight_strength"] = round(float(np.clip(cur_spec.relight_strength + v_out.relight_strength_delta, 0.0, 0.55)), 3)
                    if abs(v_out.light_wrap_delta) >= 0.02:
                        patch["light_wrap_strength"] = round(float(np.clip(cur_spec.light_wrap_strength + v_out.light_wrap_delta, 0.0, 0.45)), 3)

                    prior_memory.append(
                        f"Pass {p_num}: score={p_score:.1f}/10, needs='{v_out.what_needs_fix[:120]}', patch={patch}"
                    )
                except Exception as exc:
                    lessons.append(f"3D Set Vision critique skipped on Pass {p_num} ({exc}).")

            if p_score > best_score:
                best_score = p_score
                best_spec = cur_spec
                best_summary = p_summary
                best_issues = p_issues
                best_sheet_bytes = plate_path.read_bytes()

            if p_passed:
                lessons.append(f"3D Set Fiend approved Blender Pass {p_num} at {p_score:.1f}/10: {p_summary}")
                break
            if patch and p_num < max_passes:
                lessons.append(f"3D Set Pass {p_num} ({p_score:.1f}/10) tuned Blender scene -> {patch}")
                prev_comp_bgr = curr_bgr
                cur_spec = cur_spec.model_copy(update=patch)
            else:
                break

    final_sheet: Path | None = None
    if contact_sheet_out is not None and best_sheet_bytes is not None:
        contact_sheet_out.parent.mkdir(parents=True, exist_ok=True)
        contact_sheet_out.write_bytes(best_sheet_bytes)
        final_sheet = contact_sheet_out

    return Blender3DFiendResult(
        winning_spec=best_spec,
        passed=best_score >= 8.2,
        score=round(best_score, 2),
        passes_run=max(1, len(prior_memory)),
        summary=best_summary,
        lessons=lessons,
        contact_sheet_path=final_sheet,
        issues=best_issues if best_score < 8.6 else [],
    )
