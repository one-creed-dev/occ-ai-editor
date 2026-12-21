"""Real Thinking Colorist Captain for Layer 3 (`core/colorist_captain_l3.py`).

Replaces blind hardcoded per-shot math with an intelligent Gemini Vision Colorist Captain who:
  1. Sees the Film-Wide Palette Strip (8 keyframes spanning the entire video) + exact [Incoming | Current | Outgoing]
     neighbor frames and tonal statistics.
  2. Controls a real 10-parameter film DI engine (`apply_parametric_bw_di`) — black_floor, shadow_toe, midtone_gamma,
     highlight_ceiling, highlight_knee, contrast_s_curve, micro_contrast, vignette, film_grain, slog_input.
  3. Renders, visually self-audits its OWN graded result side-by-side against its neighbors & Film Palette,
     and refines its own grade up to 3 internal passes until the shot truly lives inside the exact same world!
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.config import OCCSettings
from core.gemini_client import GeminiRouter
from core.node_captain import (
    FilmContextPack,
    NodeCaptainRuntime,
    build_in_context_comparison_strip,
    measure_frame_tonal_stats,
)
from core.storage import StorageBackend

COLORIST_PARAM_SCHEMA_DOC = """
- black_floor (float, 0.00 to 0.30): Input luminance level anchored to pure #000000 black (higher = deeper crushed shadows / removes grey wash on night skies or lifted S-Log3 blacks).
- gain (float, 0.65 to 2.60): True DaVinci Resolve Gain wheel (linear exposure multiplier AFTER anchoring black_floor). CRITICAL for continuous-take continuity: boosts raw S-Log3 performer faces up to match the incoming shot's `p98` highlight level WITHOUT lifting `#000000` blacks!
- shadow_toe (float, 0.70 to 2.80): Power curve applied preferentially to dark/shadow tones (< 0.45). Values > 1.25 deepen dark grey clouds/voids toward pure obsidian black while preserving bright silver highlights (faces/rims/moon).
- midtone_gamma (float, 0.65 to 2.20): Overall midtone gamma (> 1.0 darkens midtones into moody nocturnal density; < 1.0 lifts midtones).
- highlight_ceiling (float, 0.50 to 1.00): Maximum peak brightness ceiling (keeps bright faces/moons/sky highlights filmic and never blown out).
- highlight_knee (float, 0.45 to 0.88): Filmic soft-shoulder rolloff start point.
- contrast_s_curve (float, 0.00 to 0.90): Classic Kodak Tri-X 35mm S-curve contrast punch.
- micro_contrast (float, 0.00 to 0.70): Subtle local texture carve (e.g. cloud rims, tattoo ink, skin pores).
- vignette (float, 0.00 to 0.40): Optional edge lens falloff (use 0.0 on split-screens or full-frame city backgrounds; 0.08-0.20 works well on sky/void shots).
- film_grain (float, 0.004 to 0.022): Authentic 35mm silver-halide grain matching the film's sensor texture.
"""


def apply_parametric_bw_di(
    frames_rgb: list[np.ndarray],
    *,
    black_floor: float = 0.08,
    gain: float = 1.15,
    shadow_toe: float = 1.25,
    midtone_gamma: float = 1.15,
    highlight_ceiling: float = 0.88,
    highlight_knee: float = 0.64,
    contrast_s_curve: float = 0.35,
    micro_contrast: float = 0.15,
    vignette: float = 0.0,
    film_grain: float = 0.012,
    seed: int = 303,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """True 10-knob shot-constant 35mm monochrome Digital Intermediate (DI) engine driven by the Colorist Captain.

    Operates with 100% constant parameters across every frame of the shot (ZERO mid-clip threshold flipping!).
    """
    if not frames_rgb:
        return [], {}

    bf = float(np.clip(black_floor, 0.0, 0.35))
    gn = float(np.clip(gain, 0.55, 2.80))
    toe = float(np.clip(shadow_toe, 0.65, 3.20))
    gam = float(np.clip(midtone_gamma, 0.55, 2.60))
    ceil = float(np.clip(highlight_ceiling, 0.40, 1.00))
    knee = float(np.clip(highlight_knee, 0.35, 0.92))
    scurve = float(np.clip(contrast_s_curve, 0.0, 1.0))
    mcon = float(np.clip(micro_contrast, 0.0, 0.80))
    vig = float(np.clip(vignette, 0.0, 0.55))
    grain = float(np.clip(film_grain, 0.0, 0.030))

    h, w = frames_rgb[0].shape[:2]
    rng = np.random.default_rng(seed)
    vig_map: np.ndarray | None = None
    if vig > 0.005:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r2 = ((xx - w * 0.5) / (w * 0.5)) ** 2 + ((yy - h * 0.5) / (h * 0.5)) ** 2
        vig_map = np.clip(1.0 - vig * np.clip(r2 - 0.25, 0.0, 1.8), 0.25, 1.0).astype(np.float32)

    before_stats = measure_frame_tonal_stats(frames_rgb[len(frames_rgb) // 2])
    out_frames: list[np.ndarray] = []

    for fr in frames_rgb:
        f = fr.astype(np.float32) / 255.0
        # Classic cinema panchromatic B&W luminance weighting
        y = 0.22 * f[..., 0] + 0.58 * f[..., 1] + 0.20 * f[..., 2]

        # 1. Anchor exact black floor -> #000000 & apply DaVinci Gain wheel (boosts highlights without lifting #000000!)
        y = np.clip((y - bf) / max(0.25, 1.0 - bf), 0.0, 1.0)
        if abs(gn - 1.0) > 0.005:
            y = y * gn
            # Filmic highlight compression when gain > 1.0 so bright moons/lights roll off smoothly without hard clipping
            y = y / (1.0 + np.maximum(0.0, y - 0.85) * 0.85)
            y = np.clip(y, 0.0, 1.0)

        # 2. Shadow toe (deepens dark grey shadows/skies smoothly without flattening silver highlights!)
        shadow_w = np.clip(1.0 - y / 0.55, 0.0, 1.0)
        y_toe = np.power(np.maximum(y, 1e-6), toe)
        y = y * (1.0 - shadow_w) + y_toe * shadow_w

        # 3. Midtone gamma
        y = np.power(np.maximum(y, 1e-6), gam)

        # 4. Filmic Kodak Tri-X S-curve punch
        if scurve > 0.01:
            y_s = y * y * (3.0 - 2.0 * y)
            y = y * (1.0 - scurve) + y_s * scurve

        # 5. Soft highlight shoulder knee + ceiling
        above = np.maximum(0.0, y - knee)
        y = np.where(y > knee, knee + above / (1.0 + above * 2.2), y)
        y = np.clip(y * (ceil / max(0.4, knee + (1.0 - knee) / (1.0 + (1.0 - knee) * 2.2))), 0.0, ceil)

        # 6. Targeted local micro-contrast (crisp silver cloud rims / pores / ink without lifting black floor)
        if mcon > 0.01:
            blur = cv2.GaussianBlur(y, (0, 0), 2.4)
            detail = (y - blur) * (mcon * 1.15)
            # Gate micro-contrast off in deep blacks so #000000 stays velvety clean!
            luma_gate = np.clip(y / 0.12, 0.0, 1.0)
            y = np.clip(y + detail * luma_gate, 0.0, ceil)

        # 7. Optional subtle lens vignette
        if vig_map is not None:
            y = y * vig_map

        # 8. Unified 35mm silver-halide film grain (attenuated gently in pure #000000)
        if grain > 0.001:
            g_n = rng.normal(0.0, grain, size=(h, w)).astype(np.float32)
            g_gate = np.clip(0.25 + y * 2.0, 0.25, 1.0)
            y = np.clip(y + g_n * g_gate, 0.0, 1.0)

        u8 = np.clip(y * 255.0 + 0.5, 0, 255).astype(np.uint8)
        out_frames.append(np.stack([u8, u8, u8], axis=-1))

    after_stats = measure_frame_tonal_stats(out_frames[len(out_frames) // 2])
    stops_delta = round(float(np.log2(max(0.005, after_stats.get("p50", 0.01)) / max(0.005, before_stats.get("p50", 0.01)))), 2)
    return out_frames, {
        "engine": "parametric_colorist_captain_l3",
        "lock_per_shot": True,
        "exposure_delta_stops": stops_delta,
        "p50_before": before_stats.get("p50", 0.0),
        "p50_after": after_stats.get("p50", 0.0),
        "p10_after": after_stats.get("p10", 0.0),
        "p92_before": before_stats.get("p90", 0.0),
        "p92_after": after_stats.get("p90", 0.0),
        "top15_black_before": before_stats.get("p05", 0.0),
        "top15_black_after": after_stats.get("p05", 0.0),
        "applied_knobs": {
            "black_floor": round(bf, 3),
            "gain": round(gn, 2),
            "shadow_toe": round(toe, 2),
            "midtone_gamma": round(gam, 2),
            "highlight_ceiling": round(ceil, 2),
            "highlight_knee": round(knee, 2),
            "contrast_s_curve": round(scurve, 2),
            "micro_contrast": round(mcon, 2),
            "vignette": round(vig, 2),
            "film_grain": round(grain, 4),
        },
    }


def run_thinking_colorist_captain_layer3(
    *,
    raw_layer2_frames: list[np.ndarray],
    fps: float,
    context: FilmContextPack,
    work_dir: Path,
    settings: OCCSettings,
    storage: StorageBackend,
    gemini: GeminiRouter | None,
    upstream_feedback: str = "",
    max_internal_passes: int = 3,
    default_params: dict[str, Any] | None = None,
) -> tuple[list[np.ndarray], dict[str, Any], list[dict[str, Any]]]:
    """Run the REAL Thinking Colorist Captain in Layer 3 with Film-Wide + Neighbor Context & Vision Self-Audit."""
    captain = NodeCaptainRuntime(
        node_id="color_grade",
        captain_role="Senior DI Colorist Captain",
        domain_expertise=(
            "Feature-film 35mm monochrome Digital Intermediate (DI) color grading and cross-shot tonal continuity. "
            "Your #1 job is making EVERY shot, B-roll, 3D sky, and VFX pass look like it was shot on the EXACT SAME "
            "35mm film roll inside the EXACT SAME lit world as its incoming and outgoing shots. "
            "Never allow a washed-out grey night sky next to a pure obsidian #000000 performance void; "
            "anchor shadow floors and shadow density coherently across cuts while keeping key highlights luminous. "
            "MANDATE: All sky/atmospheric plates must be delivered to Layer 3 as 32-bit linear EXRs to prevent DI blowouts, strictly avoiding compressed AI video outputs. "
            "DIRECTOR MANDATE (v8.8 3D Volumetric Night Sky DI): When grading monochrome nocturnal shots transitioning from lit performer into 3D volumetric clouds, preserve subtle dark cloud volumetric depth (p98 ~0.20-0.28) without crushing wisps to flat black and without stretching cloud highlights above Tex lit face (~0.36). Maintain exact Frame-0 cut continuity (within 3% of incoming clip)."
        ),
        param_schema_doc=COLORIST_PARAM_SCHEMA_DOC,
        settings=settings,
        storage=storage,
        gemini=gemini,
    )

    # Build the raw Layer 2 in-context strip ([Incoming Graded Shot | 4x Raw Layer 2 | Outgoing Graded Shot])
    input_strip = build_in_context_comparison_strip(
        incoming_rgb=context.incoming_frame_rgb,
        current_frames_rgb=raw_layer2_frames,
        outgoing_rgb=context.outgoing_frame_rgb,
        output_jpg=work_dir / "color_l3_raw_input_context.jpg",
        window_start_s=context.window_start_s,
        fps=fps,
        title_prefix="RAW L2",
    )

    init_p = {
        "black_floor": 0.105,
        "gain": 1.55,
        "shadow_toe": 1.25,
        "midtone_gamma": 1.08,
        "highlight_ceiling": 0.88,
        "highlight_knee": 0.64,
        "contrast_s_curve": 0.35,
        "micro_contrast": 0.16,
        "vignette": 0.06,
        "film_grain": 0.012,
        **(default_params or {}),
    }

    def _exec(params: dict[str, Any], pass_i: int) -> tuple[list[np.ndarray], dict[str, Any]]:
        valid_keys = {
            "black_floor", "gain", "shadow_toe", "midtone_gamma", "highlight_ceiling",
            "highlight_knee", "contrast_s_curve", "micro_contrast", "vignette", "film_grain",
        }
        clean_p = {k: float(v) for k, v in params.items() if k in valid_keys}
        return apply_parametric_bw_di(raw_layer2_frames, **clean_p, seed=303 + pass_i)

    return captain.run_autonomous_loop(
        context=context,
        input_context_strip=input_strip,
        default_params=init_p,
        execute_fn=_exec,
        work_dir=work_dir,
        fps=fps,
        max_internal_passes=max_internal_passes,
        target_bar=8.0,
        upstream_feedback=upstream_feedback,
        tool_name="parametric_colorist_captain_l3",
    )
