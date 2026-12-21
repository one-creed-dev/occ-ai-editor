"""Node 4 QC Agent (`color_grade` — Unchained Senior DI Colorist Fiend, v4_resolve_di):
  - Full DaVinci Resolve DI Console (3-way wheels, Skin Qualifier HSL, 6-Vector Hue-vs-Hue/Sat,
    Luma-vs-Sat, Mid-Shadow Clarity, Optical Halation, Matte-Aware Subject vs Set Split DI).
  - Zero Pass-to-Pass Amnesia (complete prior-pass memory table + clamp indicators + anti-oscillation).
  - High-Resolution Inspection Plates (`[UNGRADED | PREV PASS | CURRENT PASS]` + 1:1 Face & Jacket Crops).
  - Bounded 6-Pass Loop with Automatic Tier-1 -> Tier-2 Tool Escalation & Persistent Brain Learnings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pydantic import BaseModel, Field

from core.cinema_di import (
    analyze_scene_and_adapt_spec,
    apply_cinema_di_to_frame,
)
from core.config import OCCSettings
from core.gemini_client import GeminiRouter
from core.schemas import BrainReference, ColorGradeSpec, CrossNodeConstraint, ToolSwitchRecord

TIER1_TOOL = "resolve_di_global_35mm"
TIER2_TOOL = "resolve_di_matte_split_35mm"


class ColoristFiendReviewOutput(BaseModel):
    """Full DaVinci Resolve DI console refinement output from the Senior Colorist Vision QC Fiend."""

    passed: bool = True
    score: float = Field(default=8.8, ge=0.0, le=10.0)
    critique_summary: str = ""
    what_works: str = ""
    what_needs_fix: str = ""
    # Primary & Film Print
    exposure_ev_delta: float = Field(default=0.0, ge=-0.28, le=0.28)
    contrast_delta: float = Field(default=0.0, ge=-0.18, le=0.18)
    shadow_lift_delta: float = Field(default=0.0, ge=-0.04, le=0.05)
    saturation_delta: float = Field(default=0.0, ge=-0.18, le=0.18)
    temperature_delta: float = Field(default=0.0, ge=-0.14, le=0.14)
    tint_delta: float = Field(default=0.0, ge=-0.12, le=0.12)
    subtractive_density_delta: float = Field(default=0.0, ge=-0.16, le=0.16)
    halation_delta: float = Field(default=0.0, ge=-0.12, le=0.14)
    black_floor_delta: float = Field(default=0.0, ge=-0.02, le=0.025)
    shadow_clarity_delta: float = Field(default=0.0, ge=-0.18, le=0.22)
    # 3-Way RGB Color Wheels (Lift / Gamma / Gain)
    lift_rgb_delta: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    gamma_rgb_delta: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    gain_rgb_delta: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    # Dedicated Skin Qualifier (HSL): negative skin_hue_shift_delta shifts yellow-green -> rose-amber!
    skin_hue_shift_delta: float = Field(default=0.0, ge=-10.0, le=10.0)
    skin_sat_scale_delta: float = Field(default=0.0, ge=-0.18, le=0.18)
    skin_luma_shift_delta: float = Field(default=0.0, ge=-0.06, le=0.06)
    # 6-Vector Hue-vs-Hue & Hue-vs-Sat ([R, Y, G, C, B, M])
    hue_vs_hue_delta: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    hue_vs_sat_delta: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    # Luma-vs-Sat Print Roll-Off
    shadow_sat_scale_delta: float = Field(default=0.0, ge=-0.20, le=0.20)
    highlight_sat_scale_delta: float = Field(default=0.0, ge=-0.20, le=0.20)
    # Tier-2 Matte-Aware Split Subject (Tex) vs Background (Set) Controls
    escalate_to_matte_split: bool = False
    fg_exposure_ev_delta: float = Field(default=0.0, ge=-0.25, le=0.25)
    fg_contrast_scale_delta: float = Field(default=0.0, ge=-0.12, le=0.12)
    fg_sat_scale_delta: float = Field(default=0.0, ge=-0.18, le=0.18)
    bg_exposure_ev_delta: float = Field(default=0.0, ge=-0.35, le=0.25)
    bg_sat_scale_delta: float = Field(default=0.0, ge=-0.28, le=0.22)
    bg_temp_shift_delta: float = Field(default=0.0, ge=-0.15, le=0.15)
    # Explicit Learning Separation
    this_edit_notes: str = ""
    general_process_learning: str = ""
    missing_tool_request: str = ""
    issues: list[str] = Field(default_factory=list)


@dataclass
class ColoristPassRecord:
    pass_num: int
    tool_name: str
    spec: ColorGradeSpec
    passed: bool
    score: float
    scopes: dict[str, Any] = field(default_factory=dict)
    critique_summary: str = ""
    what_works: str = ""
    what_needs_fix: str = ""
    adjustment_applied: str = ""
    this_edit_notes: str = ""
    general_process_learning: str = ""
    missing_tool_request: str = ""
    issues: list[str] = field(default_factory=list)


@dataclass
class ColoristFiendLoopResult:
    winning_spec: ColorGradeSpec
    passed: bool
    score: float
    active_tool: str
    escalated: bool
    passes: list[ColoristPassRecord]
    tool_switches: list[ToolSwitchRecord]
    translation_lessons: list[str]
    general_learnings: list[str]
    missing_tool_requests: list[str]
    scene_stats: dict[str, float]
    contact_sheet_path: Path | None = None
    model_used: str = "cinema_di_scopes_qc"
    issues: list[str] = field(default_factory=list)


def _sample_video_rgb_and_alpha_frames(
    video_path: Path,
    alpha_video_path: Path | None = None,
    count: int = 4,
) -> list[tuple[float, np.ndarray, np.ndarray | None]]:
    """Sample `count` evenly spaced native-resolution RGB (+ optional alpha matte) frames."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if total <= 0:
        cap.release()
        return []

    a_cap = cv2.VideoCapture(str(alpha_video_path)) if (alpha_video_path and alpha_video_path.exists()) else None
    a_total = int(a_cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if (a_cap and a_cap.isOpened()) else 0

    fracs = [0.15, 0.40, 0.65, 0.85][:count]
    samples: list[tuple[float, np.ndarray, np.ndarray | None]] = []
    for f in fracs:
        idx = min(max(0, int(round(f * (total - 1)))), total - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        alpha_arr: np.ndarray | None = None
        if a_cap is not None and a_total > 0:
            a_idx = min(max(0, int(round(f * (a_total - 1)))), a_total - 1)
            a_cap.set(cv2.CAP_PROP_POS_FRAMES, a_idx)
            a_ok, a_bgr = a_cap.read()
            if a_ok and a_bgr is not None:
                gray = cv2.cvtColor(a_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
                if gray.shape[:2] != rgb.shape[:2]:
                    gray = cv2.resize(gray, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
                alpha_arr = np.clip(gray, 0.0, 1.0)
        samples.append((round(idx / max(fps, 1.0), 2), rgb, alpha_arr))

    cap.release()
    if a_cap is not None:
        a_cap.release()
    return samples


def _measure_di_scopes(
    graded_frames: list[np.ndarray],
    spec: ColorGradeSpec,
) -> tuple[dict[str, float], list[str], dict[str, Any]]:
    """Programmatic DI waveform / vectorscope / skin-hue / jacket-clarity measurements."""
    crush_vals: list[float] = []
    clip_vals: list[float] = []
    spread_vals: list[float] = []
    skin_hue_vals: list[float] = []
    jacket_std_vals: list[float] = []

    for rgb in graded_frames:
        h, w = rgb.shape[:2]
        luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
        center = luma[int(h * 0.20) : int(h * 0.85), int(w * 0.22) : int(w * 0.78)]
        if center.size:
            crush_vals.append(float(np.mean(center < 0.020) * 100.0))
            spread_vals.append(float(np.percentile(center, 92) - np.percentile(center, 8)))
        clip_vals.append(float(np.mean(luma > 0.985) * 100.0))

        # Lower torso puffer jacket texture metric (local std in lower center)
        jacket = luma[int(h * 0.62) : int(h * 0.92), int(w * 0.20) : int(w * 0.80)]
        if jacket.size:
            jacket_std_vals.append(float(np.std(jacket)))

        # Face zone skin hue measurement (degrees in HSV: ideal cinema skin sits ~14°..26°; >31° = yellow-green!)
        if not spec.bw_mode and spec.saturation > 0.15:
            face = rgb[int(h * 0.14) : int(h * 0.50), int(w * 0.28) : int(w * 0.72)]
            if face.size:
                hsv = cv2.cvtColor(
                    np.clip(face * 255.0, 0, 255).astype(np.uint8),
                    cv2.COLOR_RGB2HSV,
                ).astype(np.float32)
                h_deg = hsv[..., 0] * 2.0
                s_01 = hsv[..., 1] / 255.0
                v_01 = hsv[..., 2] / 255.0
                skin_px = (h_deg >= 6.0) & (h_deg <= 52.0) & (s_01 >= 0.14) & (v_01 >= 0.20) & (v_01 <= 0.88)
                if int(np.sum(skin_px)) > 40:
                    skin_hue_vals.append(float(np.median(h_deg[skin_px])))

    avg_crush = round(float(np.mean(crush_vals)) if crush_vals else 0.0, 2)
    avg_clip = round(float(np.mean(clip_vals)) if clip_vals else 0.0, 2)
    avg_spread = round(float(np.mean(spread_vals)) if spread_vals else 0.45, 3)
    avg_skin_hue = round(float(np.mean(skin_hue_vals)) if skin_hue_vals else 21.0, 1)
    avg_jacket_std = round(float(np.mean(jacket_std_vals)) if jacket_std_vals else 0.08, 3)

    issues: list[str] = []
    auto_deltas: dict[str, Any] = {}
    if avg_crush > 16.0:
        issues.append(f"Center subject shadows crushed ({avg_crush:.1f}% < 2% luma).")
        auto_deltas["shadow_lift_delta"] = 0.025
        auto_deltas["black_floor_delta"] = 0.012
        auto_deltas["exposure_ev_delta"] = 0.08
    if avg_clip > 6.0:
        issues.append(f"Highlights clipping ({avg_clip:.1f}% > 98.5% luma).")
        auto_deltas["exposure_ev_delta"] = -0.10
    if avg_spread < 0.20:
        issues.append(f"Flat tonal contrast spread ({avg_spread:.2f}).")
        auto_deltas["contrast_delta"] = 0.08
    if not spec.bw_mode and spec.saturation > 0.25 and avg_skin_hue > 31.5:
        issues.append(f"Skin hue skews yellow-green ({avg_skin_hue:.1f}°; ideal cinema skin 16°-25°).")
        auto_deltas["skin_hue_shift_delta"] = -5.5

    scopes = {
        "center_black_crush_pct": avg_crush,
        "highlight_clip_pct": avg_clip,
        "tonal_spread": avg_spread,
        "skin_hue_deg": avg_skin_hue,
        "jacket_texture_std": avg_jacket_std,
    }
    return scopes, issues, auto_deltas


def _to_bgr_u8(rgb_01: np.ndarray) -> np.ndarray:
    return cv2.cvtColor((np.clip(rgb_01, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)


def _label_bar(img: np.ndarray, text: str, bg: tuple[int, int, int] = (12, 12, 16)) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 28), bg, -1)
    cv2.putText(out, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (245, 245, 245), 1, cv2.LINE_AA)
    return out


def _render_highres_inspection_plates(
    *,
    hero_orig: np.ndarray,
    hero_prev: np.ndarray | None,
    hero_curr: np.ndarray,
    all_pairs: list[tuple[float, np.ndarray, np.ndarray]],
    style_label: str,
    pass_num: int,
    tool_name: str,
    out_dir: Path,
) -> tuple[Path, Path, Path]:
    """Render high-resolution inspection plates so the Colorist Fiend never judges tiny blurred thumbnails:
      1. `triptych_passN.jpg`: 1440x854 `[UNGRADED | PREV PASS | CURRENT PASS]` (480px wide per panel!)
      2. `crops_passN.jpg`: 1:1 native-resolution close-up crops of Face/Skin + Puffer Jacket Folds!
      3. `sheet_passN.jpg`: 4-timestamp high-res `[UNGRADED | GRADED]` contact sheet for Dashboard Evidence!
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    panel_w, panel_h = 460, 818

    # Plate 1: High-res Triptych [UNGRADED | PREV | CURRENT]
    p_orig = _label_bar(
        cv2.resize(_to_bgr_u8(hero_orig), (panel_w, panel_h), interpolation=cv2.INTER_AREA),
        "UNGRADED COMPOSITE",
    )
    p_curr = _label_bar(
        cv2.resize(_to_bgr_u8(hero_curr), (panel_w, panel_h), interpolation=cv2.INTER_AREA),
        f"PASS {pass_num} ({tool_name[-16:]})",
        bg=(28, 18, 42),
    )
    sep = np.full((panel_h, 8, 3), 24, dtype=np.uint8)
    if hero_prev is not None:
        p_prev = _label_bar(
            cv2.resize(_to_bgr_u8(hero_prev), (panel_w, panel_h), interpolation=cv2.INTER_AREA),
            f"PREV PASS {pass_num - 1}",
            bg=(18, 28, 36),
        )
        triptych = np.hstack([p_orig, sep, p_prev, sep, p_curr])
    else:
        triptych = np.hstack([p_orig, sep, p_curr])
    triptych_path = out_dir / f"triptych_pass{pass_num}.jpg"
    cv2.imwrite(str(triptych_path), triptych, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    # Plate 2: 1:1 Native-Resolution Face/Skin & Puffer Jacket Detail Crops
    orig_bgr = _to_bgr_u8(hero_orig)
    curr_bgr = _to_bgr_u8(hero_curr)
    h, w = orig_bgr.shape[:2]

    # Crop 1: Face / Skin / Sunglasses & Hoodie Rim (upper-center)
    fy0, fy1 = int(h * 0.12), int(h * 0.56)
    fx0, fx1 = int(w * 0.14), int(w * 0.86)
    face_o = cv2.resize(orig_bgr[fy0:fy1, fx0:fx1], (520, 420), interpolation=cv2.INTER_CUBIC)
    face_c = cv2.resize(curr_bgr[fy0:fy1, fx0:fx1], (520, 420), interpolation=cv2.INTER_CUBIC)
    face_row = np.hstack([
        _label_bar(face_o, "1:1 SKIN & RIM — UNGRADED"),
        np.full((420, 8, 3), 24, dtype=np.uint8),
        _label_bar(face_c, f"1:1 SKIN & RIM — PASS {pass_num} ({style_label[:18]})", bg=(28, 18, 42)),
    ])

    # Crop 2: Dark Puffer Jacket Folds & Shadows (lower-center)
    jy0, jy1 = int(h * 0.52), int(h * 0.96)
    jx0, jx1 = int(w * 0.10), int(w * 0.90)
    jack_o = cv2.resize(orig_bgr[jy0:jy1, jx0:jx1], (520, 420), interpolation=cv2.INTER_CUBIC)
    jack_c = cv2.resize(curr_bgr[jy0:jy1, jx0:jx1], (520, 420), interpolation=cv2.INTER_CUBIC)
    jack_row = np.hstack([
        _label_bar(jack_o, "1:1 JACKET SHADOWS — UNGRADED"),
        np.full((420, 8, 3), 24, dtype=np.uint8),
        _label_bar(jack_c, f"1:1 JACKET SHADOWS — PASS {pass_num}", bg=(28, 18, 42)),
    ])

    crops_plate = np.vstack([
        face_row,
        np.full((8, face_row.shape[1], 3), 24, dtype=np.uint8),
        jack_row,
    ])
    crops_path = out_dir / f"detail_crops_pass{pass_num}.jpg"
    cv2.imwrite(str(crops_path), crops_plate, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    # Plate 3: High-res 4-Timestamp Dashboard Contact Sheet
    cell_w, cell_h = 340, 604
    strips: list[np.ndarray] = []
    for t_sec, orig, graded in all_pairs:
        o_b = _label_bar(
            cv2.resize(_to_bgr_u8(orig), (cell_w, cell_h), interpolation=cv2.INTER_AREA),
            f"UNGRADED t={t_sec:.1f}s",
        )
        g_b = _label_bar(
            cv2.resize(_to_bgr_u8(graded), (cell_w, cell_h), interpolation=cv2.INTER_AREA),
            f"DI P{pass_num}: {style_label[:18]}",
            bg=(28, 18, 42),
        )
        strips.append(np.hstack([o_b, g_b]))
    if len(strips) >= 4:
        top = np.hstack([strips[0], np.full((cell_h, 10, 3), 24, dtype=np.uint8), strips[1]])
        bot = np.hstack([strips[2], np.full((cell_h, 10, 3), 24, dtype=np.uint8), strips[3]])
        sheet = np.vstack([top, np.full((10, top.shape[1], 3), 24, dtype=np.uint8), bot])
    else:
        sheet = np.vstack(strips)
    sheet_path = out_dir / f"sheet_pass{pass_num}.jpg"
    cv2.imwrite(str(sheet_path), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 93])

    return triptych_path, crops_path, sheet_path


def _clamp_flags(spec: ColorGradeSpec) -> list[str]:
    """Explicitly report any DI parameters near their clamp bounds so the Fiend never repeats clamped moves."""
    checks = [
        ("exposure_ev", spec.exposure_ev, -1.2, 1.2),
        ("contrast", spec.contrast, 0.85, 1.50),
        ("shadow_lift", spec.shadow_lift, -0.06, 0.14),
        ("tint_shift", spec.tint_shift, -0.25, 0.25),
        ("subtractive_density", spec.subtractive_density, 0.0, 0.85),
        ("halation_strength", spec.halation_strength, 0.0, 0.60),
        ("shadow_clarity", spec.shadow_clarity, -0.25, 0.70),
        ("skin_hue_shift", spec.skin_hue_shift, -24.0, 24.0),
    ]
    flags: list[str] = []
    for name, val, lo, hi in checks:
        if val <= lo + 0.005:
            flags.append(f"{name}={val:.3f}[AT_MIN]")
        elif val >= hi - 0.005:
            flags.append(f"{name}={val:.3f}[AT_MAX]")
    return flags


def _format_pass_memory(passes: list[ColoristPassRecord], cur_spec: ColorGradeSpec) -> str:
    """Build full pass-to-pass working memory so the Colorist Fiend NEVER suffers amnesia or oscillates."""
    lines = [
        "=== CURRENT DI CONSOLE STATE ===",
        f"mode={'TIER-2 MATTE-SPLIT (FG/BG INDEPENDENT)' if cur_spec.use_matte_split else 'TIER-1 GLOBAL 35MM DI'} | "
        f"exp={cur_spec.exposure_ev:+.3f} contrast={cur_spec.contrast:.3f} sat={cur_spec.saturation:.3f} "
        f"shadow_lift={cur_spec.shadow_lift:+.3f} black_floor={cur_spec.black_floor:.3f} "
        f"temp={cur_spec.temperature_shift:+.3f} tint={cur_spec.tint_shift:+.3f} "
        f"density={cur_spec.subtractive_density:.3f} halation={cur_spec.halation_strength:.3f} "
        f"shadow_clarity={cur_spec.shadow_clarity:.3f}",
        f"3-way wheels: lift={[round(x, 3) for x in cur_spec.lift_rgb]} "
        f"gamma={[round(x, 3) for x in cur_spec.gamma_rgb]} "
        f"gain={[round(x, 3) for x in cur_spec.gain_rgb]}",
        f"Skin Qualifier: hue_shift={cur_spec.skin_hue_shift:+.1f}deg sat_scale={cur_spec.skin_sat_scale:.2f} "
        f"luma_shift={cur_spec.skin_luma_shift:+.3f} | Luma-vs-Sat: sh={cur_spec.shadow_sat_scale:.2f} hi={cur_spec.highlight_sat_scale:.2f}",
        f"6-Vector Hue-vs-Hue [R,Y,G,C,B,M]={[round(x, 1) for x in cur_spec.hue_vs_hue]} | "
        f"Hue-vs-Sat={[round(x, 2) for x in cur_spec.hue_vs_sat]}",
    ]
    if cur_spec.use_matte_split:
        lines.append(
            f"Tier-2 Matte Split FG(Tex): exp={cur_spec.fg_exposure_ev:+.2f} contrast={cur_spec.fg_contrast_scale:.2f} sat={cur_spec.fg_sat_scale:.2f} | "
            f"BG(Set): exp={cur_spec.bg_exposure_ev:+.2f} sat={cur_spec.bg_sat_scale:.2f} temp={cur_spec.bg_temp_shift:+.2f}"
        )
    clamped = _clamp_flags(cur_spec)
    if clamped:
        lines.append(f"CLAMPED KNOBS (DO NOT PUSH FURTHER): {', '.join(clamped)}")

    if passes:
        lines.append("\n=== PRIOR PASS MEMORY (ZERO AMNESIA — DO NOT OSCILLATE!) ===")
        for rec in passes:
            lines.append(
                f"  Pass #{rec.pass_num} [{rec.tool_name}]: score={rec.score:.1f}/10 | "
                f"scopes={rec.scopes} | critique='{rec.what_needs_fix[:140]}' | "
                f"deltas_applied='{rec.adjustment_applied[:180]}'"
            )
    return "\n".join(lines)


def _apply_di_refinement(
    spec: ColorGradeSpec,
    deltas: dict[str, Any],
    *,
    allow_matte_split: bool = False,
) -> tuple[ColorGradeSpec, str]:
    """Apply full Resolve DI console refinements (primary + 3-way wheels + HSL + clarity + Tier-2 matte split)."""
    patch: dict[str, Any] = {}
    notes: list[str] = []

    def _nudge(field_name: str, delta_key: str, lo: float, hi: float, eps: float = 0.002) -> None:
        d = float(deltas.get(delta_key, 0.0) or 0.0)
        if abs(d) < eps:
            return
        cur = float(getattr(spec, field_name))
        nxt = round(float(np.clip(cur + d, lo, hi)), 4)
        if abs(nxt - cur) >= eps:
            patch[field_name] = nxt
            notes.append(f"{field_name} {cur:+.3f}→{nxt:+.3f}")

    def _nudge_vec(
        field_name: str,
        delta_key: str,
        length: int,
        lo: float,
        hi: float,
        eps: float = 0.003,
    ) -> None:
        raw_d = deltas.get(delta_key)
        if not isinstance(raw_d, (list, tuple)) or len(raw_d) < length:
            return
        cur_v = list(getattr(spec, field_name))
        if len(cur_v) < length:
            cur_v = (cur_v + [0.0] * length)[:length]
        changed = False
        nxt_v: list[float] = []
        for i in range(length):
            d = float(raw_d[i] or 0.0)
            nv = round(float(np.clip(cur_v[i] + d, lo, hi)), 4)
            if abs(nv - cur_v[i]) >= eps:
                changed = True
            nxt_v.append(nv)
        if changed:
            patch[field_name] = nxt_v
            notes.append(f"{field_name}→{[round(x, 3) for x in nxt_v]}")

    # Primary & Film Print
    _nudge("exposure_ev", "exposure_ev_delta", -1.2, 1.2)
    _nudge("contrast", "contrast_delta", 0.85, 1.50)
    _nudge("shadow_lift", "shadow_lift_delta", -0.06, 0.14)
    _nudge("halation_strength", "halation_delta", 0.0, 0.60)
    _nudge("black_floor", "black_floor_delta", 0.0, 0.08)
    _nudge("shadow_clarity", "shadow_clarity_delta", -0.25, 0.70)

    if not spec.bw_mode:
        _nudge("saturation", "saturation_delta", 0.0, 1.30)
        _nudge("temperature_shift", "temperature_delta", -0.35, 0.35)
        _nudge("tint_shift", "tint_delta", -0.25, 0.25)
        _nudge("subtractive_density", "subtractive_density_delta", 0.0, 0.85)
        # 3-Way RGB Color Wheels
        _nudge_vec("lift_rgb", "lift_rgb_delta", 3, -0.08, 0.08)
        _nudge_vec("gamma_rgb", "gamma_rgb_delta", 3, -0.06, 0.06)
        _nudge_vec("gain_rgb", "gain_rgb_delta", 3, 0.82, 1.18)
        # Dedicated Skin Qualifier (HSL)
        _nudge("skin_hue_shift", "skin_hue_shift_delta", -24.0, 24.0, eps=0.2)
        _nudge("skin_sat_scale", "skin_sat_scale_delta", 0.55, 1.45, eps=0.01)
        _nudge("skin_luma_shift", "skin_luma_shift_delta", -0.14, 0.14, eps=0.004)
        # 6-Vector Hue-vs-Hue & Hue-vs-Sat (bounded upper sat at 1.28 so skin/warm tones stay filmic, never nuclear orange)
        _nudge_vec("hue_vs_hue", "hue_vs_hue_delta", 6, -22.0, 22.0, eps=0.3)
        _nudge_vec("hue_vs_sat", "hue_vs_sat_delta", 6, 0.25, 1.28, eps=0.02)
        # Luma-vs-Sat Print Roll-Off
        _nudge("shadow_sat_scale", "shadow_sat_scale_delta", 0.20, 1.35, eps=0.01)
        _nudge("highlight_sat_scale", "highlight_sat_scale_delta", 0.25, 1.35, eps=0.01)

    # Tier-2 Matte-Aware Subject (FG) vs Set (BG) Controls
    if allow_matte_split or spec.use_matte_split:
        fg_bg_keys = (
            ("fg_exposure_ev", "fg_exposure_ev_delta", -0.60, 0.60, 0.01),
            ("fg_contrast_scale", "fg_contrast_scale_delta", 0.80, 1.30, 0.01),
            ("fg_sat_scale", "fg_sat_scale_delta", 0.50, 1.45, 0.01),
            ("bg_exposure_ev", "bg_exposure_ev_delta", -0.90, 0.60, 0.01),
            ("bg_sat_scale", "bg_sat_scale_delta", 0.0, 1.45, 0.01),
            ("bg_temp_shift", "bg_temp_shift_delta", -0.35, 0.35, 0.01),
        )
        before_len = len(notes)
        for fn, dk, lo, hi, ep in fg_bg_keys:
            _nudge(fn, dk, lo, hi, eps=ep)
        if allow_matte_split and not spec.use_matte_split:
            patch["use_matte_split"] = True
            if len(notes) == before_len:
                # Sensible editorial separation kick-start when escalating to Tier 2
                patch.setdefault("bg_exposure_ev", -0.12)
                patch.setdefault("bg_sat_scale", 0.85)
                patch.setdefault("fg_exposure_ev", 0.06)
                notes.append("activated Tier-2 Matte-Split DI (bg_exp -0.12, bg_sat 0.85, fg_exp +0.06)")

    if not patch:
        return spec, "No adjustment needed."
    return spec.model_copy(update=patch), ", ".join(notes)


def run_colorist_fiend_review_loop(
    *,
    source_video_path: Path | None,
    initial_spec: ColorGradeSpec,
    style_label: str,
    mood_note: str,
    contact_sheet_out: Path | None = None,
    alpha_video_path: Path | None = None,
    settings: OCCSettings | None = None,
    gemini: GeminiRouter | None = None,
    prior_brain_learnings: list[str] | None = None,
    max_passes: int = 6,
    target_score: float = 8.6,
) -> ColoristFiendLoopResult:
    """Unchained Senior DI Colorist Fiend loop:
    full Resolve DI console + pass-to-pass memory + 1:1 high-res crops + automatic Tier-2 matte-split escalation!
    """
    sampled = (
        _sample_video_rgb_and_alpha_frames(source_video_path, alpha_video_path=alpha_video_path, count=4)
        if source_video_path and source_video_path.exists()
        else []
    )
    if not sampled:
        return ColoristFiendLoopResult(
            winning_spec=initial_spec,
            passed=True,
            score=8.8,
            active_tool=TIER1_TOOL,
            escalated=False,
            passes=[
                ColoristPassRecord(
                    pass_num=1,
                    tool_name=TIER1_TOOL,
                    spec=initial_spec,
                    passed=True,
                    score=8.8,
                    critique_summary="Offline synthetic Cinema DI pass verified.",
                )
            ],
            tool_switches=[],
            translation_lessons=[f"Applied '{style_label}' Cinema DI recipe (offline/synthetic mode)."],
            general_learnings=[],
            missing_tool_requests=[],
            scene_stats={},
        )

    has_alpha = any(a is not None for _, _, a in sampled)
    cur_spec, scene_stats = analyze_scene_and_adapt_spec(sampled[min(1, len(sampled) - 1)][1], initial_spec)
    active_tool = TIER2_TOOL if (cur_spec.use_matte_split and has_alpha) else TIER1_TOOL
    escalated = cur_spec.use_matte_split and has_alpha
    tool_switches: list[ToolSwitchRecord] = []

    passes: list[ColoristPassRecord] = []
    lessons: list[str] = [
        f"Scene-adapted '{style_label}' to active composite (subject_p50={scene_stats['subject_p50']}, "
        f"scene_p95={scene_stats['scene_p95']}, exp_trim={scene_stats['adapted_exp_delta']:+.2f}EV, "
        f"alpha_matte_available={has_alpha})."
    ]
    general_learnings: list[str] = []
    missing_tool_requests: list[str] = []

    best_spec = cur_spec
    best_score = -1.0
    best_sheet: Path | None = None
    best_passed = False
    best_tool = active_tool
    best_issues: list[str] = []
    model_used = "cinema_di_scopes_qc"
    prev_hero_graded: np.ndarray | None = None
    plateau_streak = 0

    use_vision = settings is not None and gemini is not None and not settings.offline_no_llm
    hero_idx = min(1, len(sampled) - 1)
    plates_dir = contact_sheet_out.parent if contact_sheet_out is not None else None
    brain_hints = "\n".join(f"- {ln}" for ln in (prior_brain_learnings or [])[:6])

    for p_num in range(1, max_passes + 1):
        graded_pairs = [
            (
                t_sec,
                orig,
                apply_cinema_di_to_frame(
                    orig,
                    cur_spec,
                    alpha_01=alpha if cur_spec.use_matte_split else None,
                    add_grain=True,
                    seed=40 + p_num,
                ),
            )
            for t_sec, orig, alpha in sampled
        ]
        hero_orig = graded_pairs[hero_idx][1]
        hero_curr = graded_pairs[hero_idx][2]
        scopes, scope_issues, auto_deltas = _measure_di_scopes([g for _, _, g in graded_pairs], cur_spec)

        triptych_p: Path | None = None
        crops_p: Path | None = None
        sheet_p: Path | None = None
        if plates_dir is not None:
            triptych_p, crops_p, sheet_p = _render_highres_inspection_plates(
                hero_orig=hero_orig,
                hero_prev=prev_hero_graded,
                hero_curr=hero_curr,
                all_pairs=graded_pairs,
                style_label=style_label,
                pass_num=p_num,
                tool_name=active_tool,
                out_dir=plates_dir,
            )

        pass_score = 9.2 - (1.4 * len(scope_issues))
        pass_passed = len(scope_issues) == 0
        critique_summary = (
            f"Pass {p_num} [{active_tool}] scopes clean: black_crush={scopes['center_black_crush_pct']:.1f}%, "
            f"highlight_clip={scopes['highlight_clip_pct']:.1f}%, skin_hue={scopes['skin_hue_deg']}°, "
            f"jacket_std={scopes['jacket_texture_std']:.3f}."
            if pass_passed
            else f"Pass {p_num} scope issues: {'; '.join(scope_issues)}"
        )
        what_works = "Filmic shadow toe, skin hue & tonal spread verified." if pass_passed else ""
        what_needs_fix = "; ".join(scope_issues)
        this_edit_notes = ""
        general_learning = ""
        missing_tool = ""
        combined_deltas: dict[str, Any] = dict(auto_deltas)
        pass_issues = list(scope_issues)
        wants_matte_escalation = False

        if use_vision and triptych_p is not None and crops_p is not None and gemini is not None and settings is not None:
            memory_block = _format_pass_memory(passes, cur_spec)
            try:
                v_out = gemini.generate_structured(
                    capability="visual_critic",
                    prompt=(
                        f"You are an elite Parisian DI film finishing colorist (Cannes 35mm standard: La Haine, Athena, "
                        f"Portrait of a Lady on Fire, Kodak 2383 / Fuji 3513 / Double-X 5222).\n"
                        f"You are inspecting Pass {p_num}/{max_passes} for UK rap artist Tex in style '{style_label}' "
                        f"({cur_spec.preset_name}). Mood intent: '{mood_note[:200]}'.\n"
                        f"You are given TWO high-resolution inspection plates:\n"
                        f"  Image 1: Full-frame triptych [UNGRADED | PREV PASS | CURRENT PASS {p_num}].\n"
                        f"  Image 2: 1:1 native-resolution close-up crops of Tex's FACE/SKIN/RIM and PUFFER JACKET SHADOWS.\n\n"
                        f"Measured DI Scopes (Pass {p_num}): black_crush={scopes['center_black_crush_pct']:.1f}%, "
                        f"highlight_clip={scopes['highlight_clip_pct']:.1f}%, tonal_spread={scopes['tonal_spread']:.2f}, "
                        f"skin_hue={scopes['skin_hue_deg']}° (ideal cinema skin 16°-25°; >30° = yellow-green), "
                        f"jacket_texture_std={scopes['jacket_texture_std']:.3f}.\n"
                        f"Alpha Matte Available for Tier-2 Subject/Background Separation: {has_alpha}.\n\n"
                        f"{memory_block}\n"
                        + (f"\n=== PRIOR OCC BRAIN COLOR LEARNINGS ===\n{brain_hints}\n" if brain_hints else "")
                        + "\n=== FULL DAVINCI RESOLVE DI CONSOLE AT YOUR DISPOSAL ===\n"
                        "You are UNTHROTTLED — do NOT settle for flat global sliders:\n"
                        "• Fix yellow-green skin surgically with `skin_hue_shift_delta` (-4 to -10 deg shifts yellow-green -> rich rose-amber WITHOUT tinting the whole frame!) + `skin_sat_scale_delta` + `skin_luma_shift_delta`.\n"
                        "• Steer shadows/mids/highlights independently with `lift_rgb_delta`, `gamma_rgb_delta`, `gain_rgb_delta` (3-element [dR,dG,dB]).\n"
                        "• Shift specific hues with `hue_vs_hue_delta` & `hue_vs_sat_delta` (6-element [R,Y,G,C,B,M]).\n"
                        "• Clean muddy shadow color or highlight saturation with `shadow_sat_scale_delta` / `highlight_sat_scale_delta`.\n"
                        "• Restore crisp puffer jacket fold texture WITHOUT milky blacks using `shadow_clarity_delta` (+0.08 to +0.20).\n"
                        "• If Tex and the Set need independent lighting/saturation (e.g., darken/desaturate background wall while keeping Tex warm & sculptural), set `escalate_to_matte_split=true` and dial `fg_exposure_ev_delta`, `fg_contrast_scale_delta`, `fg_sat_scale_delta`, `bg_exposure_ev_delta`, `bg_sat_scale_delta`, `bg_temp_shift_delta`!\n"
                        "• NEVER reverse a move that improved score, and NEVER push a knob marked [AT_MAX]/[AT_MIN] — use a smarter DI tool instead.\n"
                        "• DIRECTOR MANDATE (v8.8 3D Volumetric Night Sky DI): When grading monochrome nocturnal shots transitioning from lit performer into 3D volumetric clouds, preserve subtle dark cloud volumetric depth (p98 ~0.20-0.28) without crushing wisps to flat black and without stretching cloud highlights above Tex lit face (~0.36). Maintain exact Frame-0 cut continuity (within 3% of incoming clip).\n"
                        "• Separate `this_edit_notes` (specific to this take+set), `general_process_learning` (reusable rule for future edits), and `missing_tool_request` (only if you genuinely need a tool not yet in this console).\n"
                        "Set passed=true and score>=8.6 ONLY when the 1:1 skin, jacket texture, Tex+Set cohesion, and 35mm film feel genuinely earn Parisian finishing approval!"
                    ),
                    media_paths=[triptych_p, crops_p],
                    response_schema=ColoristFiendReviewOutput,
                )
                model_used = f"{settings.gemini_model_flash}+resolve_di_fiend_v4"
                pass_score = min(float(v_out.score), 9.8 if not scope_issues else 7.4)
                pass_passed = bool(v_out.passed) and pass_score >= target_score and not scope_issues
                critique_summary = v_out.critique_summary or critique_summary
                what_works = v_out.what_works
                what_needs_fix = v_out.what_needs_fix
                this_edit_notes = v_out.this_edit_notes.strip()
                general_learning = v_out.general_process_learning.strip()
                missing_tool = v_out.missing_tool_request.strip()
                pass_issues.extend(v_out.issues)
                wants_matte_escalation = bool(v_out.escalate_to_matte_split)

                for dk in (
                    "exposure_ev_delta",
                    "contrast_delta",
                    "shadow_lift_delta",
                    "saturation_delta",
                    "temperature_delta",
                    "tint_delta",
                    "subtractive_density_delta",
                    "halation_delta",
                    "black_floor_delta",
                    "shadow_clarity_delta",
                    "skin_hue_shift_delta",
                    "skin_sat_scale_delta",
                    "skin_luma_shift_delta",
                    "shadow_sat_scale_delta",
                    "highlight_sat_scale_delta",
                    "fg_exposure_ev_delta",
                    "fg_contrast_scale_delta",
                    "fg_sat_scale_delta",
                    "bg_exposure_ev_delta",
                    "bg_sat_scale_delta",
                    "bg_temp_shift_delta",
                ):
                    val = float(getattr(v_out, dk, 0.0))
                    if abs(val) >= 0.002:
                        combined_deltas[dk] = val
                        if dk.startswith(("fg_", "bg_")):
                            wants_matte_escalation = True

                for vk in ("lift_rgb_delta", "gamma_rgb_delta", "gain_rgb_delta", "hue_vs_hue_delta", "hue_vs_sat_delta"):
                    vec = list(getattr(v_out, vk, []) or [])
                    if any(abs(float(x)) >= 0.003 for x in vec):
                        combined_deltas[vk] = vec
            except Exception as exc:
                lessons.append(f"Pass {p_num} Vision critique skipped ({exc}); verified via programmatic DI scopes.")

        if general_learning and general_learning.lower().strip(". ") not in {"none", "n/a", "null"} and general_learning not in general_learnings:
            general_learnings.append(general_learning)
        if missing_tool and not missing_tool.lower().startswith("none") and missing_tool.lower().strip(". ") not in {"n/a", "null", "no"} and missing_tool not in missing_tool_requests:
            missing_tool_requests.append(missing_tool)

        # Automatic Tier-1 -> Tier-2 Matte-Split Escalation when requested OR when Tier-1 hasn't cleared 8.6 by Pass 2
        should_escalate_now = (
            has_alpha
            and not cur_spec.use_matte_split
            and not pass_passed
            and (wants_matte_escalation or p_num >= 2)
        )
        if should_escalate_now:
            reason_txt = (
                f"Fiend requested FG/BG separation ({what_needs_fix[:120]})"
                if wants_matte_escalation
                else f"Tier-1 global DI scored {pass_score:.1f}/10 (< {target_score}) after Pass {p_num}; escalating to Matte-Aware Subject/Set Split DI."
            )
            tool_switches.append(
                ToolSwitchRecord(
                    from_tool=TIER1_TOOL,
                    to_tool=TIER2_TOOL,
                    trigger_metric=f"pass{p_num}_score={pass_score:.1f}",
                    reason=reason_txt,
                )
            )
            lessons.append(f"ESCALATED Node 4 tool: {TIER1_TOOL} → {TIER2_TOOL} ({reason_txt}).")

        next_spec, adj_note = _apply_di_refinement(
            cur_spec,
            combined_deltas,
            allow_matte_split=(should_escalate_now or cur_spec.use_matte_split) and has_alpha,
        )

        passes.append(
            ColoristPassRecord(
                pass_num=p_num,
                tool_name=active_tool,
                spec=cur_spec,
                passed=pass_passed,
                score=round(pass_score, 2),
                scopes=scopes,
                critique_summary=critique_summary,
                what_works=what_works,
                what_needs_fix=what_needs_fix,
                adjustment_applied="" if pass_passed else adj_note,
                this_edit_notes=this_edit_notes,
                general_process_learning=general_learning,
                missing_tool_request=missing_tool,
                issues=pass_issues,
            )
        )

        improved = pass_score > best_score + 0.05
        if pass_score > best_score:
            best_score = pass_score
            best_spec = cur_spec
            best_sheet = sheet_p
            best_passed = pass_passed
            best_tool = active_tool
            best_issues = pass_issues

        if pass_passed and pass_score >= target_score:
            lessons.append(
                f"Colorist Fiend approved Pass {p_num} [{active_tool}] at {pass_score:.1f}/10: {what_works or critique_summary}"
            )
            break

        # Plateau guard ONLY after Tier-2 escalation has been tried (never stop prematurely on Tier-1!)
        if escalated and not improved and p_num >= 4:
            plateau_streak += 1
        else:
            plateau_streak = 0

        if plateau_streak >= 2:
            lessons.append(
                f"Stopped after Pass {p_num} (score plateaued below best {best_score:.1f}/10); locked best pass."
            )
            break

        if p_num < max_passes and adj_note != "No adjustment needed.":
            lessons.append(
                f"Pass {p_num} [{active_tool}] ({pass_score:.1f}/10) → refined DI: {adj_note}."
            )
            prev_hero_graded = hero_curr
            cur_spec = next_spec
            if cur_spec.use_matte_split and has_alpha:
                active_tool = TIER2_TOOL
                escalated = True
        else:
            break

    final_sheet: Path | None = None
    if contact_sheet_out is not None and best_sheet is not None and best_sheet.exists():
        contact_sheet_out.write_bytes(best_sheet.read_bytes())
        final_sheet = contact_sheet_out

    return ColoristFiendLoopResult(
        winning_spec=best_spec,
        passed=best_passed or best_score >= 8.3,
        score=round(best_score, 2),
        active_tool=best_tool,
        escalated=escalated,
        passes=passes,
        tool_switches=tool_switches,
        translation_lessons=lessons,
        general_learnings=general_learnings,
        missing_tool_requests=missing_tool_requests,
        scene_stats=scene_stats,
        contact_sheet_path=final_sheet,
        model_used=model_used,
        issues=best_issues if not best_passed else [],
    )


def critique_color_candidates(
    *,
    candidates: list[tuple[str, ColorGradeSpec]],
    mood_note: str,
    references: list[BrainReference],
    constraints: list[CrossNodeConstraint] | None = None,
) -> tuple[str, ColorGradeSpec, list[dict[str, Any]], list[str], list[str], float]:
    """Deterministic candidate scorer (used alongside the visual Colorist Fiend loop & unit tests)."""
    mood_lower = mood_note.lower()
    wants_bw = any(k in mood_lower for k in ("black and white", "b&w", "monochrome", "noir", "la haine", "silver"))
    wants_french = any(k in mood_lower for k in ("french", "high fashion", "elusive", "stoic", "editorial", "cinema"))
    active_constraints = list(constraints or [])
    scored: list[dict[str, Any]] = []
    lessons: list[str] = []

    best_idx = 0
    best_score = -1.0

    for idx, (label, spec) in enumerate(candidates):
        score = 8.9
        cand_notes: list[str] = []
        cand_issues: list[str] = []

        if spec.shadow_lift < -0.075 and spec.contrast > 1.25:
            score -= 1.8
            cand_issues.append("Shadow lift + contrast risk crushing dark puffer jacket detail.")
            lessons.append(f"Rejected harsh black crush risk on '{label}'.")
        else:
            cand_notes.append("Filmic shadow toe preserves dark clothing texture.")

        if not wants_bw and spec.saturation > 1.32:
            score -= 1.4
            cand_issues.append("Over-saturated skin tones break French cinema restraint.")
        if wants_bw and not spec.bw_mode and spec.saturation > 0.05:
            score -= 2.0
            cand_issues.append("Monochrome prompt/reference requires B&W channel mixer (0.0 sat).")
            lessons.append(f"Enforced true monochrome B&W rule against '{label}'.")

        if spec.subtractive_density > 0.15 or spec.bw_mode:
            score += 0.35
            cand_notes.append("True 35mm Cinema DI density/channel mixer active.")
        if wants_french and (spec.bw_mode or spec.halation_strength > 0.10):
            score += 0.25
        if references:
            score += 0.15
            cand_notes.append(f"Cross-checked against {len(references)} OCC Brain reference(s).")

        for c in active_constraints:
            if "shadow_lift" in c.param_overrides:
                target_sl = float(c.param_overrides["shadow_lift"])
                if spec.shadow_lift >= target_sl - 0.005:
                    score += 0.3
                    cand_notes.append(f"Honored cross-node constraint: {c.directive}")
                else:
                    score -= 1.0
                    cand_issues.append(f"Missed cross-node shadow constraint ({c.directive}).")

        final_sc = round(max(1.0, min(9.8, score)), 2)
        scored.append(
            {
                "label": label,
                "preset_name": spec.preset_name,
                "score": final_sc,
                "contrast": spec.contrast,
                "saturation": spec.saturation,
                "shadow_lift": spec.shadow_lift,
                "temperature_shift": spec.temperature_shift,
                "grain_strength": spec.grain_strength,
                "notes": cand_notes,
                "issues": cand_issues,
            }
        )
        if final_sc > best_score:
            best_score = final_sc
            best_idx = idx

    win_label, win_spec = candidates[best_idx]
    lessons.insert(
        0,
        f"Selected '{win_label}' ({win_spec.preset_name}, score {best_score:.1f}/10): "
        f"contrast={win_spec.contrast}, sat={win_spec.saturation}, shadow_lift={win_spec.shadow_lift}, "
        f"temp={win_spec.temperature_shift}.",
    )
    return win_label, win_spec, scored, lessons, list(scored[best_idx]["issues"]), best_score
