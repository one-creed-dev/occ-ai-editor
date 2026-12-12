"""Cinema DI Film Color Grading Engine — French Cinematography Foundation (`v2_french_di`).

Replaces flat global sliders with a true Digital Intermediate (DI) film print pipeline:
  1. Scene-Adaptive Primary Balance (reads active Tex+Set histogram before styling)
  2. 3-Way Lift / Gamma / Gain RGB Color Wheels (shadows / midtones / highlights split-toning)
  3. Subtractive Film Print Density (Kodak 2383 / Fuji 3513) + I-Line Skin-Tone Protection
  4. Filmic C1 Black-Toe Roll-Off & Highlight Shoulder (zero hard-crushed dark clothing)
  5. True B&W R/G/B Channel Mixer + Silver-Gelatin / Platinum Split Toning (Kodak Double-X)
  6. Real Optical Red-Orange Halation Bloom + Luminance-Weighted 35mm Film Grain
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.schemas import ColorGradeSpec

COLOR_ENGINE_VERSION = "v3_french_di_2383"

FRENCH_CINEMA_PRESETS: dict[str, dict[str, Any]] = {
    "french_nocturne_35mm": {
        "label": "French Nocturne 35mm",
        "description": "Athena / PNL Kodak 2383 look: deep cyan-petrol shadows, velvety rose-amber skin, subtractive print density & 35mm red-orange halation.",
        "exposure_ev": 0.04,
        "contrast": 1.18,
        "saturation": 0.88,
        "temperature_shift": 0.03,
        "tint_shift": 0.09,
        "shadow_lift": 0.002,
        "highlight_rolloff": 0.88,
        "grain_strength": 5.5,
        "vignette": 0.20,
        "lift_rgb": [-0.030, 0.002, 0.032],
        "gamma_rgb": [0.016, -0.003, -0.012],
        "gain_rgb": [1.065, 1.005, 0.935],
        "subtractive_density": 0.46,
        "skin_protect": 0.84,
        "bw_mode": False,
        "bw_channel_weights": [0.52, 0.36, 0.12],
        "bw_split_tint": [0.0, 0.0, 0.0],
        "halation_strength": 0.32,
        "black_floor": 0.006,
    },
    "french_hard_silver_bw": {
        "label": "French Hard Silver B&W",
        "description": "La Haine Kodak Double-X 5222: Red-weighted sculptural channel mixer, punchy silver-gelatin contrast & crisp 35mm grain.",
        "exposure_ev": 0.06,
        "contrast": 1.26,
        "saturation": 0.0,
        "temperature_shift": 0.0,
        "tint_shift": 0.0,
        "shadow_lift": 0.0,
        "highlight_rolloff": 0.91,
        "grain_strength": 7.5,
        "vignette": 0.22,
        "lift_rgb": [0.0, 0.0, 0.0],
        "gamma_rgb": [0.0, 0.0, 0.0],
        "gain_rgb": [1.0, 1.0, 1.0],
        "subtractive_density": 0.0,
        "skin_protect": 0.0,
        "bw_mode": True,
        "bw_channel_weights": [0.56, 0.34, 0.10],
        "bw_split_tint": [-0.008, 0.0, 0.014],
        "halation_strength": 0.22,
        "black_floor": 0.006,
    },
    "french_soft_poetic_bw": {
        "label": "French Soft Poetic B&W",
        "description": "Matte silver-platinum gallery print: lifted charcoal blacks, silky rolled highlights & gentle editorial skin luminosity.",
        "exposure_ev": 0.08,
        "contrast": 1.05,
        "saturation": 0.0,
        "temperature_shift": 0.0,
        "tint_shift": 0.0,
        "shadow_lift": 0.015,
        "highlight_rolloff": 0.85,
        "grain_strength": 4.5,
        "vignette": 0.14,
        "lift_rgb": [0.0, 0.0, 0.0],
        "gamma_rgb": [0.0, 0.0, 0.0],
        "gain_rgb": [1.0, 1.0, 1.0],
        "subtractive_density": 0.0,
        "skin_protect": 0.0,
        "bw_mode": True,
        "bw_channel_weights": [0.48, 0.40, 0.12],
        "bw_split_tint": [0.014, 0.008, -0.010],
        "halation_strength": 0.24,
        "black_floor": 0.044,
    },
    "french_painterly_editorial": {
        "label": "French Painterly Editorial",
        "description": "Cannes / Fuji 3513 print: luminous warm terracotta-ivory highlights, soft muted emerald-olive shadows, sculptural rose-amber skin & velvety rolloff.",
        "exposure_ev": 0.08,
        "contrast": 1.12,
        "saturation": 0.84,
        "temperature_shift": 0.06,
        "tint_shift": 0.11,
        "shadow_lift": 0.010,
        "highlight_rolloff": 0.86,
        "grain_strength": 4.2,
        "vignette": 0.14,
        "lift_rgb": [-0.014, 0.012, 0.006],
        "gamma_rgb": [0.020, 0.002, -0.016],
        "gain_rgb": [1.075, 1.015, 0.915],
        "subtractive_density": 0.42,
        "skin_protect": 0.88,
        "bw_mode": False,
        "bw_channel_weights": [0.52, 0.36, 0.12],
        "bw_split_tint": [0.0, 0.0, 0.0],
        "halation_strength": 0.30,
        "black_floor": 0.018,
    },
    "french_bleach_bypass": {
        "label": "French Bleach-Bypass",
        "description": "Parisian high-fashion silver-retention look: steely slate desaturation, dense photochemical silver contrast, sculptural skin & crisp 35mm grit.",
        "exposure_ev": 0.04,
        "contrast": 1.28,
        "saturation": 0.36,
        "temperature_shift": -0.06,
        "tint_shift": 0.08,
        "shadow_lift": 0.006,
        "highlight_rolloff": 0.88,
        "grain_strength": 6.8,
        "vignette": 0.22,
        "lift_rgb": [-0.020, -0.004, 0.022],
        "gamma_rgb": [0.004, -0.004, 0.008],
        "gain_rgb": [0.995, 1.000, 1.045],
        "subtractive_density": 0.56,
        "skin_protect": 0.70,
        "bw_mode": False,
        "bw_channel_weights": [0.52, 0.36, 0.12],
        "bw_split_tint": [0.0, 0.0, 0.0],
        "halation_strength": 0.26,
        "black_floor": 0.010,
    },
}

# Backwards-compatible aliases if older snapshots reference v1/v2 preset names
LEGACY_PRESET_ALIASES: dict[str, str] = {
    "occ_high_fashion_elusive": "french_bleach_bypass",
    "occ_house_elusive_v1": "french_nocturne_35mm",
    "occ_gritty_clean": "french_nocturne_35mm",
    "occ_cold_night": "french_nocturne_35mm",
    "occ_warm_cinema": "french_painterly_editorial",
    "occ_high_contrast_hood": "french_hard_silver_bw",
}


def resolve_french_preset(name: str | None) -> tuple[str, dict[str, Any]]:
    """Resolve a preset name (or legacy alias) into one of the 5 French Cinematography DI styles."""
    key = (name or "french_nocturne_35mm").strip()
    if key in LEGACY_PRESET_ALIASES:
        key = LEGACY_PRESET_ALIASES[key]
    if key not in FRENCH_CINEMA_PRESETS:
        key = "french_nocturne_35mm"
    return key, dict(FRENCH_CINEMA_PRESETS[key])


def analyze_scene_and_adapt_spec(
    frame_rgb_01: np.ndarray,
    spec: ColorGradeSpec,
) -> tuple[ColorGradeSpec, dict[str, float]]:
    """Measure the active composited (Tex + Set) frame and adapt exposure/shadow toe cleanly."""
    luma = (
        0.2126 * frame_rgb_01[..., 0]
        + 0.7152 * frame_rgb_01[..., 1]
        + 0.0722 * frame_rgb_01[..., 2]
    )
    h, w = luma.shape[:2]
    # Center subject zone (Tex's face & torso) vs full scene
    center = luma[int(h * 0.18) : int(h * 0.85), int(w * 0.22) : int(w * 0.78)]
    scene_p05 = float(np.percentile(luma, 5))
    scene_p50 = float(np.percentile(luma, 50))
    scene_p95 = float(np.percentile(luma, 95))
    subject_p50 = float(np.percentile(center, 50)) if center.size else scene_p50
    subject_p10 = float(np.percentile(center, 10)) if center.size else scene_p05

    exp_delta = 0.0
    shadow_delta = 0.0
    # Dark studio background (e.g. Obsidian / Elusive Mist): gently protect subject shadows from crushing
    if subject_p10 < 0.07:
        shadow_delta += 0.015
    if subject_p50 < 0.18:
        exp_delta += 0.10
    # Bright background (e.g. Watercolor paper): gently restrain highlights so paper texture stays intact
    elif scene_p95 > 0.88 and scene_p50 > 0.50:
        exp_delta -= 0.08

    adapted = spec.model_copy(
        update={
            "exposure_ev": round(float(np.clip(spec.exposure_ev + exp_delta, -1.5, 1.5)), 4),
            "shadow_lift": round(float(np.clip(spec.shadow_lift + shadow_delta, -0.15, 0.18)), 4),
        }
    )
    stats = {
        "scene_p05": round(scene_p05, 3),
        "scene_p50": round(scene_p50, 3),
        "scene_p95": round(scene_p95, 3),
        "subject_p10": round(subject_p10, 3),
        "subject_p50": round(subject_p50, 3),
        "adapted_exp_delta": round(exp_delta, 3),
        "adapted_shadow_delta": round(shadow_delta, 3),
    }
    return adapted, stats


def apply_cinema_di_lut_math(rgb_n3: np.ndarray, spec: ColorGradeSpec) -> np.ndarray:
    """Vectorized Cinema DI color math on an (N, 3) float32 RGB array in [0..1]."""
    rgb = np.clip(rgb_n3.astype(np.float32), 0.0, 1.0)

    # 1. Optional S-Log3 -> filmic Rec.709 base expansion (non-clipping toe)
    if spec.apply_slog3_to_rec709:
        x = np.clip((rgb - 0.038) / 0.88, 0.0, 1.0)
        x = np.power(x, 0.84)
        rgb = np.clip(x + 0.045 * np.sin(2.0 * np.pi * x - np.pi), 0.0, 1.0)

    # 2. Primary Exposure & White Balance
    exp_gain = float(2.0**spec.exposure_ev)
    r_gain = 1.0 + 0.14 * spec.temperature_shift + 0.06 * spec.tint_shift
    g_gain = 1.0 - 0.08 * spec.tint_shift
    b_gain = 1.0 - 0.14 * spec.temperature_shift + 0.06 * spec.tint_shift
    rgb = rgb * exp_gain
    rgb[:, 0] *= r_gain
    rgb[:, 1] *= g_gain
    rgb[:, 2] *= b_gain
    rgb = np.clip(rgb, 0.0, 1.5)

    # 3. 3-Way Lift / Gamma / Gain RGB Color Wheels (French cinema split-toning!)
    luma_pre = np.clip(0.2126 * rgb[:, 0] + 0.7152 * rgb[:, 1] + 0.0722 * rgb[:, 2], 0.0, 1.0)
    shadow_w = np.power(1.0 - luma_pre, 2.2)[:, None]
    mid_w = (4.0 * luma_pre * (1.0 - luma_pre))[:, None]
    high_w = np.power(luma_pre, 1.8)[:, None]

    lift = np.array((spec.lift_rgb + [0.0, 0.0, 0.0])[:3], dtype=np.float32)[None, :]
    gamma_shift = np.array((spec.gamma_rgb + [0.0, 0.0, 0.0])[:3], dtype=np.float32)[None, :]
    gain = np.array((spec.gain_rgb + [1.0, 1.0, 1.0])[:3], dtype=np.float32)[None, :]

    rgb = rgb + lift * shadow_w + gamma_shift * mid_w
    rgb = rgb * (1.0 + (gain - 1.0) * high_w)

    # 4. Filmic shadow-preserving contrast + C1 black toe
    rgb_c = (rgb - 0.44) * spec.contrast + 0.44 + spec.shadow_lift
    toe_knee = 0.12
    below_toe = np.maximum(toe_knee - rgb_c, 0.0)
    rgb = np.where(rgb_c < toe_knee, toe_knee * np.exp(-below_toe / toe_knee), rgb_c)

    # 5. Soft filmic highlight shoulder
    if spec.highlight_rolloff < 1.0:
        shoulder = spec.highlight_rolloff
        over = np.maximum(rgb - shoulder, 0.0)
        rgb = np.where(
            rgb > shoulder,
            shoulder + (1.0 - shoulder) * np.tanh(over / max(1.0 - shoulder, 0.05)),
            rgb,
        )
    rgb = np.clip(rgb, 0.0, 1.0)

    # 6. True B&W Channel Mixer + Silver-Gelatin / Platinum Split Toning OR Subtractive Film Print Density
    is_bw = bool(spec.bw_mode) or spec.saturation <= 0.015
    if is_bw:
        cw = np.array((spec.bw_channel_weights + [0.52, 0.36, 0.12])[:3], dtype=np.float32)
        cw = cw / max(float(cw.sum()), 1e-4)
        mono = np.clip(rgb[:, 0] * cw[0] + rgb[:, 1] * cw[1] + rgb[:, 2] * cw[2], 0.0, 1.0)
        # Sculptural film print S-contrast on luminance channel
        mono = np.clip(mono + 0.03 * np.sin(2.0 * np.pi * mono - np.pi), 0.0, 1.0)
        out = np.stack([mono, mono, mono], axis=-1)
        # Subtle silver/selenium/platinum split tint strongest in midtones & highlights
        stint = np.array((spec.bw_split_tint + [0.0, 0.0, 0.0])[:3], dtype=np.float32)[None, :]
        tint_mask = (np.power(mono, 0.9) * (1.0 - 0.35 * mono))[:, None]
        out = np.clip(out + stint * tint_mask, 0.0, 1.0)
    else:
        # 6A. Kodak 2383 Photochemical Dye-Crosstalk Matrix:
        # Eliminates digital yellow-green skin skew by rotating warm yellows gently toward rich
        # red-orange amber while steering blues/cyans toward deep Prussian cinema teal.
        if spec.subtractive_density > 0.01:
            m_mix = float(np.clip(spec.subtractive_density * 0.72, 0.0, 0.60))
            kodak_2383 = np.array(
                [
                    [1.06, -0.04, -0.02],
                    [-0.03, 1.01, 0.02],
                    [-0.02, 0.05, 0.97],
                ],
                dtype=np.float32,
            )
            eye = np.eye(3, dtype=np.float32)
            mat = eye * (1.0 - m_mix) + kodak_2383 * m_mix
            rgb = np.clip(rgb @ mat.T, 0.0, 1.0)

        # 6B. Compute skin-tone protection mask (I-line: warm orange-tan where R > G > B)
        cmax = np.max(rgb, axis=1)
        cmin = np.min(rgb, axis=1)
        chroma = cmax - cmin
        skin_raw = (
            np.clip((rgb[:, 0] - rgb[:, 1]) * 4.5, 0.0, 1.0)
            * np.clip((rgb[:, 1] - rgb[:, 2]) * 4.5, 0.0, 1.0)
            * np.clip(1.0 - np.abs(luma_pre - 0.45) * 1.6, 0.0, 1.0)
        )
        skin_mask = (skin_raw * spec.skin_protect)[:, None]

        # 6C. Subtractive Film Print Density (Kodak 2383 / Fuji 3513):
        # Richly saturated hues deepen photochemically; skin receives velvety warm depth without mud.
        if spec.subtractive_density > 0.001:
            density_atten = 1.0 - (chroma[:, None] * spec.subtractive_density * 0.30) * (1.0 - skin_mask * 0.55)
            rgb = np.clip(rgb * density_atten, 0.0, 1.0)

        # 6D. Luminance-preserving saturation (protecting sculptural skin vibrancy on desaturated looks)
        luma = (0.2126 * rgb[:, 0] + 0.7152 * rgb[:, 1] + 0.0722 * rgb[:, 2])[:, None]
        eff_sat = spec.saturation + (1.0 - spec.saturation) * (skin_mask * 0.35)
        out = np.clip(luma + (rgb - luma) * eff_sat, 0.0, 1.0)

        # 6E. Subtle Silver-Retention / Bleach-Bypass luminance bite when saturation is low & density high
        if spec.saturation < 0.55 and spec.subtractive_density > 0.35:
            luma_bb = (0.30 * out[:, 0] + 0.58 * out[:, 1] + 0.12 * out[:, 2])[:, None]
            # Soft-light silver overlay boosts micro-contrast in puffer fabric & cheekbones
            silver_sl = np.where(
                luma_bb < 0.5,
                2.0 * out * luma_bb + out * out * (1.0 - 2.0 * luma_bb),
                2.0 * out * (1.0 - luma_bb) + np.sqrt(np.clip(out, 0.0, 1.0)) * (2.0 * luma_bb - 1.0),
            )
            bb_amt = float(np.clip((0.55 - spec.saturation) * 0.65, 0.0, 0.28))
            out = np.clip(out * (1.0 - bb_amt) + silver_sl * bb_amt, 0.0, 1.0)

    # 7. Matte Film Charcoal Black Floor (lifted poetic blacks without milky midtones)
    if spec.black_floor > 0.001:
        bf = float(spec.black_floor)
        out = np.clip(bf + out * (1.0 - bf), 0.0, 1.0)

    return out.astype(np.float32)


def bake_cinema_di_cube_lut(spec: ColorGradeSpec, output_path: Path, size: int = 33) -> Path:
    """Bake a 33x33x33 Adobe/OCIO `.cube` 3D LUT from the full Cinema DI pipeline."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    grid = np.linspace(0.0, 1.0, size, dtype=np.float32)
    bb, gg, rr = np.meshgrid(grid, grid, grid, indexing="ij")
    lattice = np.stack([rr, gg, bb], axis=-1).reshape(-1, 3)
    graded = apply_cinema_di_lut_math(lattice, spec)

    lines: list[str] = [
        f'TITLE "{spec.preset_name} ({COLOR_ENGINE_VERSION})"',
        f"LUT_3D_SIZE {size}",
        "DOMAIN_MIN 0.0 0.0 0.0",
        "DOMAIN_MAX 1.0 1.0 1.0",
    ]
    lines.extend(f"{row[0]:.6f} {row[1]:.6f} {row[2]:.6f}" for row in graded)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


def apply_cinema_di_to_frame(
    frame_rgb_01: np.ndarray,
    spec: ColorGradeSpec,
    *,
    add_grain: bool = True,
    seed: int = 42,
) -> np.ndarray:
    """Apply the EXACT Cinema DI LUT + Optical Halation + Luminance-Weighted 35mm Grain + Vignette to an RGB frame."""
    h, w = frame_rgb_01.shape[:2]
    graded = apply_cinema_di_lut_math(frame_rgb_01.reshape(-1, 3), spec).reshape(h, w, 3)

    # 1. Two-Stage Optical 35mm Red-Orange Highlight Halation (anti-halation backing scatter):
    # Calibrated down to 0.54 luma knee so nocturnal rim lights & cream hoodie edges actually breathe!
    if spec.halation_strength > 0.01:
        luma = 0.2126 * graded[..., 0] + 0.7152 * graded[..., 1] + 0.0722 * graded[..., 2]
        bright = np.clip((luma - 0.54) / 0.46, 0.0, 1.0).astype(np.float32)
        bright_pow = np.power(bright, 1.35)
        k_tight = max(7, (int(round(min(h, w) * 0.018)) | 1))
        k_wide = max(15, (int(round(min(h, w) * 0.052)) | 1))
        halo_tight = cv2.GaussianBlur(bright_pow, (k_tight, k_tight), 0)
        halo_wide = cv2.GaussianBlur(bright_pow, (k_wide, k_wide), 0)
        if spec.bw_mode or spec.saturation <= 0.015:
            halo_rgb = (halo_tight * 0.55 + halo_wide * 0.45)[..., None] * np.array(
                [0.88, 0.88, 0.88], dtype=np.float32
            )[None, None, :] * (spec.halation_strength * 0.36)
        else:
            inner_tint = np.array([1.0, 0.24, 0.08], dtype=np.float32)[None, None, :]
            outer_tint = np.array([1.0, 0.46, 0.16], dtype=np.float32)[None, None, :]
            halo_rgb = (
                halo_tight[..., None] * inner_tint * 0.60
                + halo_wide[..., None] * outer_tint * 0.40
            ) * (spec.halation_strength * 0.48)
        # Screen blend so halation blooms photochemically without clipping whites
        graded = np.clip(1.0 - (1.0 - graded) * (1.0 - halo_rgb), 0.0, 1.0)

    # 2. Luminance-Weighted 35mm Film Grain (organic midtone texture, clean blacks & highlights)
    if add_grain and spec.grain_strength > 0.2:
        rng = np.random.default_rng(seed)
        noise = rng.normal(0.0, (spec.grain_strength / 255.0) * 1.15, size=(h, w, 1)).astype(np.float32)
        luma_g = (0.2126 * graded[..., 0] + 0.7152 * graded[..., 1] + 0.0722 * graded[..., 2])[..., None]
        grain_mask = np.clip(4.0 * luma_g * (1.0 - luma_g) + 0.15, 0.0, 1.0)
        graded = np.clip(graded + noise * grain_mask, 0.0, 1.0)

    # 3. Subtle optical lens vignette
    if spec.vignette > 0.01:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx = (xx / max(w - 1, 1) - 0.5) * 2.0
        ny = (yy / max(h - 1, 1) - 0.5) * 2.0
        rad2 = nx * nx + ny * ny
        vig = np.clip(1.0 - rad2 * (spec.vignette * 0.36), 0.55, 1.0)[..., None]
        graded = np.clip(graded * vig, 0.0, 1.0)

    return graded.astype(np.float32)
