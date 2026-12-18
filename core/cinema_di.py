"""Cinema DI Film Color Grading Engine — Full DaVinci Resolve DI Console (`v4_resolve_di`).

A complete Digital Intermediate (DI) film-print finishing pipeline running 100% locally:
  1. Optional Tier-2 Matte-Aware Split FG (Tex) vs BG (Set) Pre-Grade using Node 3 alpha matte
  2. Scene-Adaptive Primary Balance (reads active Tex+Set histogram before styling)
  3. 3-Way Lift / Gamma / Gain RGB Color Wheels (shadows / midtones / highlights split-toning)
  4. Kodak 2383 Photochemical Dye-Crosstalk Matrix + Subtractive Film Print Density
  5. Dedicated Smooth Skin Qualifier (Hue-vs-Hue, Hue-vs-Sat, Hue-vs-Luma — zero global cast!)
  6. 6-Vector Hue-vs-Hue & Hue-vs-Sat (`[Red, Yellow, Green, Cyan, Blue, Magenta]`)
  7. Luma-vs-Sat Film Print Roll-Off (clean shadows & silky highlights)
  8. Filmic C1 Black-Toe Roll-Off, Highlight Shoulder & Silver-Retention Bleach-Bypass
  9. True B&W R/G/B Channel Mixer + Silver-Gelatin / Platinum Split Toning (Kodak Double-X)
 10. Spatial Mid-Shadow Micro-Contrast / Clarity (puffer jacket & fabric fold texture)
 11. Two-Stage Optical 35mm Red-Orange Halation + Luminance-Weighted 35mm Film Grain
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.schemas import ColorGradeSpec

COLOR_ENGINE_VERSION = "v4_resolve_di"

FRENCH_CINEMA_PRESETS: dict[str, dict[str, Any]] = {
    "french_nocturne_35mm": {
        "label": "French Nocturne 35mm",
        "description": "Athena / PNL Kodak 2383 look: deep petrol-cyan shadows, sculptural rose-amber skin, dense 35mm print contrast & warm red-orange halation.",
        "exposure_ev": 0.04,
        "contrast": 1.18,
        "saturation": 0.90,
        "temperature_shift": 0.01,
        "tint_shift": 0.05,
        "shadow_lift": 0.004,
        "highlight_rolloff": 0.88,
        "grain_strength": 5.2,
        "vignette": 0.20,
        "lift_rgb": [-0.032, 0.003, 0.034],
        "gamma_rgb": [0.016, -0.004, -0.010],
        "gain_rgb": [1.06, 1.005, 0.94],
        "subtractive_density": 0.48,
        "skin_protect": 0.86,
        "bw_mode": False,
        "bw_channel_weights": [0.52, 0.36, 0.12],
        "bw_split_tint": [0.0, 0.0, 0.0],
        "halation_strength": 0.34,
        "black_floor": 0.006,
        "skin_hue_shift": -6.0,
        "skin_sat_scale": 1.04,
        "skin_luma_shift": 0.015,
        "hue_vs_hue": [2.0, -7.0, -4.0, 8.0, -4.0, 0.0],
        "hue_vs_sat": [1.05, 0.88, 0.72, 1.06, 0.95, 0.90],
        "shadow_sat_scale": 0.86,
        "highlight_sat_scale": 0.84,
        "shadow_clarity": 0.26,
    },
    "french_hard_silver_bw": {
        "label": "French Hard Silver B&W",
        "description": "La Haine Kodak Double-X 5222: Red-weighted sculptural channel mixer, punchy silver-gelatin contrast, crisp fabric detail & 35mm grain.",
        "exposure_ev": 0.06,
        "contrast": 1.26,
        "saturation": 0.0,
        "temperature_shift": 0.0,
        "tint_shift": 0.0,
        "shadow_lift": 0.002,
        "highlight_rolloff": 0.90,
        "grain_strength": 7.2,
        "vignette": 0.22,
        "lift_rgb": [0.0, 0.0, 0.0],
        "gamma_rgb": [0.0, 0.0, 0.0],
        "gain_rgb": [1.0, 1.0, 1.0],
        "subtractive_density": 0.0,
        "skin_protect": 0.0,
        "bw_mode": True,
        "bw_channel_weights": [0.56, 0.34, 0.10],
        "bw_split_tint": [-0.008, 0.0, 0.014],
        "halation_strength": 0.24,
        "black_floor": 0.006,
        "shadow_clarity": 0.30,
    },
    "french_soft_poetic_bw": {
        "label": "French Soft Poetic B&W",
        "description": "Matte silver-platinum gallery print: lifted charcoal blacks, silky rolled highlights & gentle editorial skin luminosity.",
        "exposure_ev": 0.08,
        "contrast": 1.06,
        "saturation": 0.0,
        "temperature_shift": 0.0,
        "tint_shift": 0.0,
        "shadow_lift": 0.015,
        "highlight_rolloff": 0.85,
        "grain_strength": 4.4,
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
        "black_floor": 0.042,
        "shadow_clarity": 0.16,
    },
    "french_painterly_editorial": {
        "label": "French Painterly Editorial",
        "description": "Cannes / Fuji 3513 print: luminous warm terracotta-ivory highlights, soft muted emerald-olive shadows, sculptural rose-amber skin & velvety rolloff.",
        "exposure_ev": 0.06,
        "contrast": 1.14,
        "saturation": 0.86,
        "temperature_shift": 0.04,
        "tint_shift": 0.06,
        "shadow_lift": 0.008,
        "highlight_rolloff": 0.86,
        "grain_strength": 4.2,
        "vignette": 0.15,
        "lift_rgb": [-0.016, 0.014, 0.006],
        "gamma_rgb": [0.020, -0.002, -0.014],
        "gain_rgb": [1.07, 1.01, 0.92],
        "subtractive_density": 0.46,
        "skin_protect": 0.88,
        "bw_mode": False,
        "bw_channel_weights": [0.52, 0.36, 0.12],
        "bw_split_tint": [0.0, 0.0, 0.0],
        "halation_strength": 0.32,
        "black_floor": 0.015,
        "skin_hue_shift": -7.5,
        "skin_sat_scale": 1.02,
        "skin_luma_shift": 0.015,
        "hue_vs_hue": [2.0, -9.0, 6.0, 5.0, -6.0, 0.0],
        "hue_vs_sat": [1.06, 0.84, 0.78, 0.92, 0.86, 0.88],
        "shadow_sat_scale": 0.88,
        "highlight_sat_scale": 0.84,
        "shadow_clarity": 0.24,
    },
    "french_bleach_bypass": {
        "label": "French Bleach-Bypass",
        "description": "Parisian high-fashion silver-retention look: steely slate desaturation, dense photochemical silver contrast, sculptural skin & crisp 35mm grit.",
        "exposure_ev": 0.04,
        "contrast": 1.26,
        "saturation": 0.38,
        "temperature_shift": -0.04,
        "tint_shift": 0.05,
        "shadow_lift": 0.008,
        "highlight_rolloff": 0.88,
        "grain_strength": 6.4,
        "vignette": 0.22,
        "lift_rgb": [-0.022, -0.003, 0.024],
        "gamma_rgb": [0.008, -0.004, 0.004],
        "gain_rgb": [1.00, 1.00, 1.04],
        "subtractive_density": 0.56,
        "skin_protect": 0.78,
        "bw_mode": False,
        "bw_channel_weights": [0.52, 0.36, 0.12],
        "bw_split_tint": [0.0, 0.0, 0.0],
        "halation_strength": 0.28,
        "black_floor": 0.010,
        "skin_hue_shift": -6.5,
        "skin_sat_scale": 1.16,
        "skin_luma_shift": 0.02,
        "hue_vs_hue": [0.0, -8.0, -6.0, 4.0, -2.0, 0.0],
        "hue_vs_sat": [1.0, 0.76, 0.55, 0.85, 0.88, 0.75],
        "shadow_sat_scale": 0.72,
        "highlight_sat_scale": 0.80,
        "shadow_clarity": 0.32,
    },
}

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
    center = luma[int(h * 0.18) : int(h * 0.85), int(w * 0.22) : int(w * 0.78)]
    scene_p05 = float(np.percentile(luma, 5))
    scene_p50 = float(np.percentile(luma, 50))
    scene_p95 = float(np.percentile(luma, 95))
    subject_p50 = float(np.percentile(center, 50)) if center.size else scene_p50
    subject_p10 = float(np.percentile(center, 10)) if center.size else scene_p05

    exp_delta = 0.0
    shadow_delta = 0.0
    if subject_p10 < 0.07:
        shadow_delta += 0.015
    if subject_p50 < 0.18:
        exp_delta += 0.10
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


def _rgb_to_hsv_n3(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized RGB [0..1] (N,3) -> (H_deg [0..360), S [0..1], V [0..1])."""
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    nz = delta > 1e-6
    mask_r = nz & (cmax == r)
    mask_g = nz & (cmax == g) & ~mask_r
    mask_b = nz & ~mask_r & ~mask_g

    h[mask_r] = (60.0 * (((g[mask_r] - b[mask_r]) / delta[mask_r]) % 6.0))
    h[mask_g] = (60.0 * (((b[mask_g] - r[mask_g]) / delta[mask_g]) + 2.0))
    h[mask_b] = (60.0 * (((r[mask_b] - g[mask_b]) / delta[mask_b]) + 4.0))
    h = np.mod(h, 360.0)

    s = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    return h, s, cmax


def _hsv_to_rgb_n3(h_deg: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Vectorized (H_deg [0..360), S [0..1], V [0..1]) -> RGB [0..1] (N,3)."""
    h = np.mod(h_deg, 360.0) / 60.0
    c = v * s
    x = c * (1.0 - np.abs(np.mod(h, 2.0) - 1.0))
    m = v - c

    hi = np.floor(h).astype(np.int32) % 6
    r = np.zeros_like(v)
    g = np.zeros_like(v)
    b = np.zeros_like(v)

    m0 = hi == 0
    m1 = hi == 1
    m2 = hi == 2
    m3 = hi == 3
    m4 = hi == 4
    m5 = hi == 5

    r[m0], g[m0], b[m0] = c[m0], x[m0], 0.0
    r[m1], g[m1], b[m1] = x[m1], c[m1], 0.0
    r[m2], g[m2], b[m2] = 0.0, c[m2], x[m2]
    r[m3], g[m3], b[m3] = 0.0, x[m3], c[m3]
    r[m4], g[m4], b[m4] = x[m4], 0.0, c[m4]
    r[m5], g[m5], b[m5] = c[m5], 0.0, x[m5]

    return np.clip(np.stack([r + m, g + m, b + m], axis=-1), 0.0, 1.0).astype(np.float32)


def _circular_deg_dist(a: np.ndarray, b: float) -> np.ndarray:
    d = np.abs(a - b)
    return np.minimum(d, 360.0 - d)


def apply_cinema_di_lut_math(rgb_n3: np.ndarray, spec: ColorGradeSpec) -> np.ndarray:
    """Vectorized full Resolve DI 3D LUT math on an (N, 3) float32 RGB array in [0..1]."""
    rgb = np.clip(rgb_n3.astype(np.float32), 0.0, 1.0)

    # 1. Optional S-Log3 -> filmic Rec.709 base expansion (non-clipping toe)
    if spec.apply_slog3_to_rec709:
        x = np.clip((rgb - 0.038) / 0.88, 0.0, 1.0)
        x = np.power(x, 0.84)
        rgb = np.clip(x + 0.045 * np.sin(2.0 * np.pi * x - np.pi), 0.0, 1.0)

    # 2. Primary Exposure & White Balance
    exp_gain = float(2.0**spec.exposure_ev)
    r_gain = 1.0 + 0.14 * spec.temperature_shift + 0.06 * spec.tint_shift
    g_gain = 1.0 - 0.09 * spec.tint_shift
    b_gain = 1.0 - 0.14 * spec.temperature_shift + 0.06 * spec.tint_shift
    rgb = rgb * exp_gain
    rgb[:, 0] *= r_gain
    rgb[:, 1] *= g_gain
    rgb[:, 2] *= b_gain
    rgb = np.clip(rgb, 0.0, 1.5)

    # 3. 3-Way Lift / Gamma / Gain RGB Color Wheels (shadows / midtones / highlights)
    luma_pre = np.clip(0.2126 * rgb[:, 0] + 0.7152 * rgb[:, 1] + 0.0722 * rgb[:, 2], 0.0, 1.0)
    shadow_w = np.power(1.0 - luma_pre, 2.2)[:, None]
    mid_w = (4.0 * luma_pre * (1.0 - luma_pre))[:, None]
    high_w = np.power(luma_pre, 1.8)[:, None]

    lift = np.array((spec.lift_rgb + [0.0, 0.0, 0.0])[:3], dtype=np.float32)[None, :]
    gamma_shift = np.array((spec.gamma_rgb + [0.0, 0.0, 0.0])[:3], dtype=np.float32)[None, :]
    gain = np.array((spec.gain_rgb + [1.0, 1.0, 1.0])[:3], dtype=np.float32)[None, :]

    rgb = rgb + lift * shadow_w + gamma_shift * mid_w
    rgb = rgb * (1.0 + (gain - 1.0) * high_w)

    # 4. Filmic shadow-preserving contrast + C1 black toe + hard <0.11 Luma Toe Lift (protects dark fabrics!)
    rgb_c = (rgb - 0.44) * spec.contrast + 0.44 + spec.shadow_lift
    toe_knee = 0.12
    below_toe = np.maximum(toe_knee - rgb_c, 0.0)
    rgb = np.where(rgb_c < toe_knee, toe_knee * np.exp(-below_toe / toe_knee), rgb_c)
    # Hard Luma Toe Lift curve (<0.11 luminance protection per Colorist Captain Quick Win)
    luma_toe = 0.2126 * rgb[:, 0] + 0.7152 * rgb[:, 1] + 0.0722 * rgb[:, 2]
    toe_zone = np.clip((0.11 - luma_toe) / 0.11, 0.0, 1.0)
    toe_floor_lift = (0.022 * np.power(toe_zone, 1.4))[:, None]
    rgb = np.clip(rgb + toe_floor_lift, 0.0, 1.5)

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

    # 6. True B&W Channel Mixer OR Full Resolve Color DI (Kodak 2383 + 6-Vector HSL + Skin Qualifier + Luma-vs-Sat)
    is_bw = bool(spec.bw_mode) or spec.saturation <= 0.015
    if is_bw:
        cw = np.array((spec.bw_channel_weights + [0.52, 0.36, 0.12])[:3], dtype=np.float32)
        cw = cw / max(float(cw.sum()), 1e-4)
        mono = np.clip(rgb[:, 0] * cw[0] + rgb[:, 1] * cw[1] + rgb[:, 2] * cw[2], 0.0, 1.0)
        mono = np.clip(mono + 0.03 * np.sin(2.0 * np.pi * mono - np.pi), 0.0, 1.0)
        out = np.stack([mono, mono, mono], axis=-1)
        stint = np.array((spec.bw_split_tint + [0.0, 0.0, 0.0])[:3], dtype=np.float32)[None, :]
        tint_mask = (np.power(mono, 0.9) * (1.0 - 0.35 * mono))[:, None]
        out = np.clip(out + stint * tint_mask, 0.0, 1.0)
    else:
        # 6A. Kodak 2383 Photochemical Dye-Crosstalk Matrix
        if spec.subtractive_density > 0.01:
            m_mix = float(np.clip(spec.subtractive_density * 0.72, 0.0, 0.62))
            kodak_2383 = np.array(
                [
                    [1.06, -0.04, -0.02],
                    [-0.03, 1.01, 0.02],
                    [-0.02, 0.05, 0.97],
                ],
                dtype=np.float32,
            )
            mat = np.eye(3, dtype=np.float32) * (1.0 - m_mix) + kodak_2383 * m_mix
            rgb = np.clip(rgb @ mat.T, 0.0, 1.0)

        # 6B. 6-Vector Hue-vs-Hue & Hue-vs-Sat + Dedicated Skin Qualifier (HSL)
        hvh = (list(spec.hue_vs_hue) + [0.0] * 6)[:6]
        hvs = (list(spec.hue_vs_sat) + [1.0] * 6)[:6]
        need_hsv = (
            any(abs(x) > 0.05 for x in hvh)
            or any(abs(x - 1.0) > 0.005 for x in hvs)
            or abs(spec.skin_hue_shift) > 0.05
            or abs(spec.skin_sat_scale - 1.0) > 0.005
            or abs(spec.skin_luma_shift) > 0.002
        )
        if need_hsv:
            h_deg, s_val, v_val = _rgb_to_hsv_n3(rgb)
            # Smooth raised-cosine weights across the 6 primary hue centers [0, 60, 120, 180, 240, 300]
            h_shift_total = np.zeros_like(h_deg)
            s_mult_total = np.ones_like(s_val)
            chroma_gate = np.clip((s_val - 0.05) / 0.12, 0.0, 1.0)
            for idx, center_deg in enumerate((0.0, 60.0, 120.0, 180.0, 240.0, 300.0)):
                dist = _circular_deg_dist(h_deg, center_deg)
                w_band = np.where(dist < 60.0, 0.5 * (1.0 + np.cos(np.pi * dist / 60.0)), 0.0)
                if abs(hvh[idx]) > 0.05:
                    h_shift_total += w_band * float(hvh[idx])
                if abs(hvs[idx] - 1.0) > 0.005:
                    s_mult_total += w_band * (float(hvs[idx]) - 1.0)

            # Dedicated Smooth Skin Qualifier (targets 12°..46° warm tan/yellow-orange skin band)
            skin_dist = _circular_deg_dist(h_deg, 28.0)
            skin_h_w = np.exp(-0.5 * (skin_dist / 15.0) ** 2)
            skin_s_w = np.clip((s_val - 0.10) / 0.18, 0.0, 1.0) * np.clip((0.88 - s_val) / 0.25, 0.0, 1.0)
            skin_v_w = np.clip((v_val - 0.14) / 0.18, 0.0, 1.0) * np.clip((0.94 - v_val) / 0.18, 0.0, 1.0)
            skin_q = skin_h_w * skin_s_w * skin_v_w

            h_out = np.mod(h_deg + (h_shift_total * chroma_gate) + (spec.skin_hue_shift * skin_q), 360.0)
            s_out = np.clip(
                s_val * np.clip(s_mult_total, 0.0, 1.8) * (1.0 + (spec.skin_sat_scale - 1.0) * skin_q),
                0.0,
                1.0,
            )
            v_out = np.clip(v_val + (spec.skin_luma_shift * skin_q), 0.0, 1.0)
            rgb = _hsv_to_rgb_n3(h_out, s_out, v_out)

        # 6C. Subtractive Film Print Density (with skin protection)
        cmax = np.max(rgb, axis=1)
        cmin = np.min(rgb, axis=1)
        chroma = cmax - cmin
        skin_raw = (
            np.clip((rgb[:, 0] - rgb[:, 1]) * 4.5, 0.0, 1.0)
            * np.clip((rgb[:, 1] - rgb[:, 2]) * 4.5, 0.0, 1.0)
            * np.clip(1.0 - np.abs(luma_pre - 0.45) * 1.6, 0.0, 1.0)
        )
        skin_mask = (skin_raw * spec.skin_protect)[:, None]

        if spec.subtractive_density > 0.001:
            density_atten = 1.0 - (chroma[:, None] * spec.subtractive_density * 0.30) * (1.0 - skin_mask * 0.55)
            rgb = np.clip(rgb * density_atten, 0.0, 1.0)

        # 6D. Luminance-preserving Global Saturation + Luma-vs-Sat Print Roll-Off (clean shadows & silky highlights)
        luma = (0.2126 * rgb[:, 0] + 0.7152 * rgb[:, 1] + 0.0722 * rgb[:, 2])[:, None]
        eff_sat = spec.saturation + (1.0 - spec.saturation) * (skin_mask * 0.35)
        sh_w = np.clip((0.20 - luma) / 0.20, 0.0, 1.0)
        hi_w = np.clip((luma - 0.72) / 0.28, 0.0, 1.0)
        luma_sat_mult = (
            1.0
            + sh_w * (float(spec.shadow_sat_scale) - 1.0)
            + hi_w * (float(spec.highlight_sat_scale) - 1.0)
        )
        out = np.clip(luma + (rgb - luma) * eff_sat * luma_sat_mult, 0.0, 1.0)

        # 6D-bis. Final Skin-Tone Saturation Clamp (post-saturation soft knee at 0.60 prevents neon-orange skin!)
        h_fin, s_fin, v_fin = _rgb_to_hsv_n3(out)
        skin_fin_w = (
            np.exp(-0.5 * (_circular_deg_dist(h_fin, 26.0) / 14.0) ** 2)
            * np.clip((s_fin - 0.15) / 0.15, 0.0, 1.0)
            * np.clip((v_fin - 0.14) / 0.18, 0.0, 1.0)
        )
        skin_sat_cap = 0.60
        over_fin = np.maximum(s_fin - skin_sat_cap, 0.0)
        if float(np.max(over_fin * skin_fin_w)) > 1e-4:
            clamped_fin = skin_sat_cap + 0.10 * np.tanh(over_fin / 0.16)
            s_fin_out = s_fin * (1.0 - skin_fin_w) + np.minimum(s_fin, clamped_fin) * skin_fin_w
            out = _hsv_to_rgb_n3(h_fin, s_fin_out, v_fin)

        # 6E. Silver-Retention / Bleach-Bypass micro-contrast bite when desaturated + dense
        if spec.saturation < 0.55 and spec.subtractive_density > 0.35:
            luma_bb = (0.30 * out[:, 0] + 0.58 * out[:, 1] + 0.12 * out[:, 2])[:, None]
            silver_sl = np.where(
                luma_bb < 0.5,
                2.0 * out * luma_bb + out * out * (1.0 - 2.0 * luma_bb),
                2.0 * out * (1.0 - luma_bb) + np.sqrt(np.clip(out, 0.0, 1.0)) * (2.0 * luma_bb - 1.0),
            )
            bb_amt = float(np.clip((0.55 - spec.saturation) * 0.65, 0.0, 0.28))
            out = np.clip(out * (1.0 - bb_amt) + silver_sl * bb_amt, 0.0, 1.0)

    # 7. Matte Film Charcoal Black Floor
    if spec.black_floor > 0.001:
        bf = float(spec.black_floor)
        out = np.clip(bf + out * (1.0 - bf), 0.0, 1.0)

    return out.astype(np.float32)


def has_active_matte_split(spec: ColorGradeSpec) -> bool:
    """Return True when Tier-2 Matte-Aware Subject vs Background split adjustments are non-neutral."""
    if not spec.use_matte_split:
        return False
    return (
        abs(spec.fg_exposure_ev) > 0.005
        or abs(spec.fg_contrast_scale - 1.0) > 0.005
        or abs(spec.fg_sat_scale - 1.0) > 0.005
        or abs(spec.bg_exposure_ev) > 0.005
        or abs(spec.bg_sat_scale - 1.0) > 0.005
        or abs(spec.bg_temp_shift) > 0.005
    )


def apply_matte_split_pregrade(
    frame_rgb_01: np.ndarray,
    alpha_01: np.ndarray | None,
    spec: ColorGradeSpec,
) -> np.ndarray:
    """Tier-2 Matte-Aware Split Subject (Tex) vs Background (Set) Pre-Grade.

    Uses Node 3's cached `v7_adaptive` alpha matte (with a gentle 5px feather) to sculpt Tex's
    key exposure, contrast & vibrancy independently from the Set's depth, saturation & temperature
    BEFORE the unified 35mm film-print LUT & halation pass!
    """
    if alpha_01 is None or not has_active_matte_split(spec):
        return frame_rgb_01

    h, w = frame_rgb_01.shape[:2]
    a = alpha_01.astype(np.float32)
    if a.shape[:2] != (h, w):
        a = cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)
    a = np.clip(a, 0.0, 1.0)
    # Feather slightly so FG/BG color adjustments never leave a sharp rim seam
    k = max(5, (int(round(min(h, w) * 0.012)) | 1))
    a_soft = cv2.GaussianBlur(a, (k, k), 0)[..., None]

    # Foreground (Tex) branch
    fg = frame_rgb_01.copy()
    if abs(spec.fg_exposure_ev) > 0.005:
        fg = fg * float(2.0**spec.fg_exposure_ev)
    if abs(spec.fg_contrast_scale - 1.0) > 0.005:
        fg = (fg - 0.38) * float(spec.fg_contrast_scale) + 0.38
    fg = np.clip(fg, 0.0, 1.0)
    if abs(spec.fg_sat_scale - 1.0) > 0.005:
        fl = (0.2126 * fg[..., 0] + 0.7152 * fg[..., 1] + 0.0722 * fg[..., 2])[..., None]
        fg = np.clip(fl + (fg - fl) * float(spec.fg_sat_scale), 0.0, 1.0)

    # Background (Set) branch
    bg = frame_rgb_01.copy()
    if abs(spec.bg_exposure_ev) > 0.005:
        bg = bg * float(2.0**spec.bg_exposure_ev)
    if abs(spec.bg_temp_shift) > 0.005:
        bg[..., 0] *= 1.0 + 0.16 * float(spec.bg_temp_shift)
        bg[..., 2] *= 1.0 - 0.16 * float(spec.bg_temp_shift)
    bg = np.clip(bg, 0.0, 1.0)
    if abs(spec.bg_sat_scale - 1.0) > 0.005:
        bl = (0.2126 * bg[..., 0] + 0.7152 * bg[..., 1] + 0.0722 * bg[..., 2])[..., None]
        bg = np.clip(bl + (bg - bl) * float(spec.bg_sat_scale), 0.0, 1.0)

    return np.clip(fg * a_soft + bg * (1.0 - a_soft), 0.0, 1.0).astype(np.float32)


def bake_cinema_di_cube_lut(spec: ColorGradeSpec, output_path: Path, size: int = 33) -> Path:
    """Bake a 33x33x33 Adobe/OCIO `.cube` 3D LUT from the full Resolve Cinema DI pipeline."""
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
    alpha_01: np.ndarray | None = None,
    add_grain: bool = True,
    seed: int = 42,
) -> np.ndarray:
    """Apply the EXACT Resolve Cinema DI stack to an RGB frame:
    Matte-Split Pre-Grade -> 3D LUT Math -> Mid-Shadow Clarity -> Two-Stage Halation -> 35mm Grain -> Vignette.
    """
    h, w = frame_rgb_01.shape[:2]
    pre = apply_matte_split_pregrade(frame_rgb_01, alpha_01, spec)
    graded = apply_cinema_di_lut_math(pre.reshape(-1, 3), spec).reshape(h, w, 3)

    # 1. Mid-Shadow Sculptural Micro-Contrast / Clarity (specifically brings out dark puffer jacket folds!)
    if abs(spec.shadow_clarity) > 0.01:
        luma_c = (0.2126 * graded[..., 0] + 0.7152 * graded[..., 1] + 0.0722 * graded[..., 2]).astype(np.float32)
        k_cl = max(9, (int(round(min(h, w) * 0.025)) | 1))
        blur_l = cv2.GaussianBlur(luma_c, (k_cl, k_cl), 0)
        detail = luma_c - blur_l
        # Weight specifically onto dark-to-lower-mid tones [0.04..0.42] so skin highlights stay velvety smooth
        sh_band = (
            np.clip((luma_c - 0.03) / 0.07, 0.0, 1.0)
            * np.clip((0.46 - luma_c) / 0.16, 0.0, 1.0)
        )
        boost = (detail * sh_band * float(spec.shadow_clarity) * 1.15)[..., None]
        graded = np.clip(graded + boost, 0.0, 1.0)

    # 2. Two-Stage Optical 35mm Red-Orange Highlight Halation (anti-halation backing scatter)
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
        graded = np.clip(1.0 - (1.0 - graded) * (1.0 - halo_rgb), 0.0, 1.0)

    # 3. Luminance-Weighted 35mm Film Grain (organic midtone texture, clean blacks & highlights)
    if add_grain and spec.grain_strength > 0.2:
        rng = np.random.default_rng(seed)
        noise = rng.normal(0.0, (spec.grain_strength / 255.0) * 1.15, size=(h, w, 1)).astype(np.float32)
        luma_g = (0.2126 * graded[..., 0] + 0.7152 * graded[..., 1] + 0.0722 * graded[..., 2])[..., None]
        grain_mask = np.clip(4.0 * luma_g * (1.0 - luma_g) + 0.15, 0.0, 1.0)
        graded = np.clip(graded + noise * grain_mask, 0.0, 1.0)

    # 4. Subtle optical lens vignette
    if spec.vignette > 0.01:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx = (xx / max(w - 1, 1) - 0.5) * 2.0
        ny = (yy / max(h - 1, 1) - 0.5) * 2.0
        rad2 = nx * nx + ny * ny
        vig = np.clip(1.0 - rad2 * (spec.vignette * 0.36), 0.55, 1.0)[..., None]
        graded = np.clip(graded * vig, 0.0, 1.0)

    return graded.astype(np.float32)
