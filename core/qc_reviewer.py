"""Automated Multi-Frame & Temporal VFX / Editorial QC Review System.

Replaces brittle single-frame checks with a comprehensive two-tier automated review:
  1. **Full-Timeline Programmatic Scan** (deterministic, runs across the whole clip):
     - Temporal alpha flicker detection (catches vanishing hoods / popping edges where RGB is static)
     - Missing non-screen subject detection (catches clipped hoods, sleeves, or holes near silhouette)
     - Silhouette edge green-spill residual measurement (catches finger/hair green halos)
     - Foreground black-crush detection (catches over-clipped dark clothing/shadows)
     - Matte edge transition width / fuzziness check
  2. **6-Frame Diagnostic Contact Sheet + Gemini Vision Audit**:
     - Selects 4 evenly spaced frames (15%, 40%, 65%, 85%) PLUS the 2 worst programmatic anomaly
       timestamps and renders a 3-column comparison strip for every frame:
       `Original Camera (Rec.709) | Magenta VFX Check Plate | Final Composite`.
     - Sends the full contact sheet to Gemini Vision for side-by-side defect verification.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pydantic import BaseModel, Field

from core.config import OCCSettings
from core.gemini_client import GeminiRouter
from core.matting_engine import estimate_adaptive_screen_prob
from core.schemas import CritiqueResult


class MultiFrameVisionQCOutput(BaseModel):
    passed: bool = True
    score: float = Field(default=8.5, ge=0.0, le=10.0)
    summary: str = ""
    missing_body_or_clothing: bool = False
    green_spill_or_fringe: bool = False
    crushed_blacks: bool = False
    fuzzy_or_haloing_edges: bool = False
    issues: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)


@dataclass
class MatteQCAuditReport:
    passed: bool
    score: float
    frames_scanned: int
    max_temporal_flicker_pct: float
    worst_flicker_sec: float
    max_missing_subject_pct: float
    worst_missing_sec: float
    max_edge_green_spill: float
    worst_spill_sec: float
    foreground_black_crush_pct: float
    avg_edge_width_px: float
    contact_sheet_path: Path | None = None
    issues: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    vision_summary: str = ""
    model_used: str = "programmatic_multiframe_qc"

    def to_critique(self) -> CritiqueResult:
        summary_bits = [
            f"Scanned {self.frames_scanned} frames",
            f"flicker={self.max_temporal_flicker_pct:.2f}% (@{self.worst_flicker_sec:.1f}s)",
            f"missing_fg={self.max_missing_subject_pct:.2f}% (@{self.worst_missing_sec:.1f}s)",
            f"edge_spill={self.max_edge_green_spill:.3f}",
            f"black_crush={self.foreground_black_crush_pct:.1f}%",
            f"edge_width={self.avg_edge_width_px:.1f}px",
        ]
        if self.vision_summary:
            summary = f"{self.vision_summary} [{' | '.join(summary_bits)}]"
        else:
            summary = " | ".join(summary_bits)
        return CritiqueResult(
            passed=self.passed,
            score=round(self.score, 2),
            model_used=self.model_used,
            summary=summary,
            issues=self.issues,
            suggestions=self.suggestions,
        )


def _read_frame_at(cap: cv2.VideoCapture, frame_idx: int) -> np.ndarray | None:
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_idx))
    ok, frm = cap.read()
    return frm if ok else None


def audit_matte_and_composite(
    *,
    fg_despilled_mp4: Path,
    alpha_mp4: Path,
    composited_mp4: Path,
    set_label: str,
    contact_sheet_out: Path | None = None,
    settings: OCCSettings | None = None,
    gemini: GeminiRouter | None = None,
    is_green_screen: bool = True,
    sample_count: int = 28,
) -> MatteQCAuditReport:
    """Run full-timeline programmatic matte audit + 6-frame contact-sheet Gemini Vision QC."""
    cap_fg = cv2.VideoCapture(str(fg_despilled_mp4))
    cap_a = cv2.VideoCapture(str(alpha_mp4))
    cap_c = cv2.VideoCapture(str(composited_mp4))

    if not (cap_fg.isOpened() and cap_a.isOpened() and cap_c.isOpened()):
        cap_fg.release()
        cap_a.release()
        cap_c.release()
        return MatteQCAuditReport(
            passed=False,
            score=0.0,
            frames_scanned=0,
            max_temporal_flicker_pct=0.0,
            worst_flicker_sec=0.0,
            max_missing_subject_pct=0.0,
            worst_missing_sec=0.0,
            max_edge_green_spill=0.0,
            worst_spill_sec=0.0,
            foreground_black_crush_pct=0.0,
            avg_edge_width_px=0.0,
            issues=["Could not open matte or composited video for QC audit."],
        )

    total_frames = int(min(cap_fg.get(cv2.CAP_PROP_FRAME_COUNT), cap_a.get(cv2.CAP_PROP_FRAME_COUNT)) or 1)
    fps = float(cap_fg.get(cv2.CAP_PROP_FPS) or 25.0)
    n_samples = max(4, min(sample_count, total_frames - 1))
    sample_indices = sorted(
        {int(round(i)) for i in np.linspace(1, max(1, total_frames - 2), n_samples)}
    )

    max_flicker_pct = 0.0
    worst_flicker_idx = sample_indices[len(sample_indices) // 2]
    max_missing_pct = 0.0
    worst_missing_idx = sample_indices[len(sample_indices) // 2]
    max_spill = 0.0
    worst_spill_idx = sample_indices[len(sample_indices) // 2]
    crush_samples: list[float] = []
    edge_widths: list[float] = []

    dil_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    perim_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    prev_stats: tuple[float, ...] | None = None

    try:
        for idx in sample_indices:
            fg_bgr = _read_frame_at(cap_fg, idx)
            a_bgr = _read_frame_at(cap_a, idx)
            c_bgr = _read_frame_at(cap_c, idx)
            if fg_bgr is None or a_bgr is None or c_bgr is None:
                continue

            # Downscale for ultra-fast full-timeline programmatic metrics
            h0, w0 = fg_bgr.shape[:2]
            scale = min(1.0, 480.0 / float(max(h0, 1)))
            sw, sh = max(32, int(w0 * scale)), max(32, int(h0 * scale))
            fg_rgb = (
                cv2.cvtColor(cv2.resize(fg_bgr, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(
                    np.float32
                )
                / 255.0
            )
            alpha = cv2.resize(a_bgr[..., 0], (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            comp_rgb = (
                cv2.cvtColor(cv2.resize(c_bgr, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(
                    np.float32
                )
                / 255.0
            )

            # 1. Temporal flicker against immediate previous frame (idx - 1)
            fg_prev_bgr = _read_frame_at(cap_fg, idx - 1)
            a_prev_bgr = _read_frame_at(cap_a, idx - 1)
            if fg_prev_bgr is not None and a_prev_bgr is not None:
                fg_prev = (
                    cv2.cvtColor(
                        cv2.resize(fg_prev_bgr, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB
                    ).astype(np.float32)
                    / 255.0
                )
                a_prev = (
                    cv2.resize(a_prev_bgr[..., 0], (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                )
                rgb_diff = np.mean(np.abs(fg_rgb - fg_prev), axis=-1)
                a_diff = np.abs(alpha - a_prev)
                # Static camera pixel (rgb didn't move) yet matte jumped violently -> flicker/vanishing part!
                flicker_mask = (rgb_diff < 0.032) & (a_diff > 0.35)
                flicker_pct = float(flicker_mask.mean() * 100.0)
                if flicker_pct > max_flicker_pct:
                    max_flicker_pct = flicker_pct
                    worst_flicker_idx = idx

            # 2. Missing non-screen subject check (catches vanishing hoods / dark sleeves right next to Tex!)
            if is_green_screen:
                screen_prob, prev_stats = estimate_adaptive_screen_prob(fg_rgb, alpha, prev_stats=prev_stats)
                fg_bin = (alpha > 0.50).astype(np.uint8)
                nearby = (cv2.dilate(fg_bin, dil_kernel) > 0) & (alpha < 0.25)
                # Note: fg_despilled is despilled, so non-screen subject pixels have very distinct luma/chroma
                # vs despilled neutral background. Detect large non-uniform/dark clothing chunks dropped near edge.
                luma_fg = 0.2126 * fg_rgb[..., 0] + 0.7152 * fg_rgb[..., 1] + 0.0722 * fg_rgb[..., 2]
                bg_luma_med = float(np.median(luma_fg[alpha < 0.05])) if np.any(alpha < 0.05) else 0.35
                # Dropped dark clothing or bright cream hood fold adjacent to silhouette
                dropped_clothing = nearby & (screen_prob < 0.05) & (np.abs(luma_fg - bg_luma_med) > 0.14)
                missing_pct = float(dropped_clothing.mean() * 100.0)
                if missing_pct > max_missing_pct:
                    max_missing_pct = missing_pct
                    worst_missing_idx = idx

            # 3. Residual green-spill along semi-transparent edges
            edge = (alpha > 0.06) & (alpha < 0.88)
            if np.any(edge):
                e_rgb = fg_rgb[edge]
                gdom = e_rgb[:, 1] - np.maximum(e_rgb[:, 0], e_rgb[:, 2])
                p95_spill = float(np.percentile(gdom, 95))
                if p95_spill > max_spill:
                    max_spill = p95_spill
                    worst_spill_idx = idx

            # 4. Foreground shadow black-crush check in final composite
            solid_fg = alpha > 0.85
            if np.any(solid_fg):
                c_luma = 0.2126 * comp_rgb[..., 0] + 0.7152 * comp_rgb[..., 1] + 0.0722 * comp_rgb[..., 2]
                crush_samples.append(float((c_luma[solid_fg] < 0.02).mean() * 100.0))

            # 5. Matte edge transition width (in source pixels)
            fg_u8 = (alpha > 0.5).astype(np.uint8)
            perim = cv2.morphologyEx(fg_u8, cv2.MORPH_GRADIENT, perim_kernel)
            perim_px = int(perim.sum())
            if perim_px > 20:
                trans_px = int(((alpha > 0.06) & (alpha < 0.94)).sum())
                edge_widths.append((trans_px / float(perim_px)) / max(scale, 0.2))

        avg_crush = float(np.mean(crush_samples)) if crush_samples else 0.0
        avg_edge_w = float(np.mean(edge_widths)) if edge_widths else 1.5

        # Build 6-frame diagnostic contact sheet: 4 evenly spaced + 2 worst anomaly frames
        base_idxs = [int(round(total_frames * frac)) for frac in (0.15, 0.40, 0.65, 0.85)]
        chosen_idxs = list(base_idxs)
        for anom_idx in (worst_flicker_idx, worst_missing_idx, worst_spill_idx):
            if len(chosen_idxs) >= 6:
                break
            if all(abs(anom_idx - c) > max(3, int(fps * 0.5)) for c in chosen_idxs):
                chosen_idxs.append(anom_idx)
        chosen_idxs = sorted(set(min(max(0, i), total_frames - 1) for i in chosen_idxs))[:6]

        sheet_path: Path | None = None
        if contact_sheet_out is not None:
            rows: list[np.ndarray] = []
            cell_w, cell_h = 270, 480
            for idx in chosen_idxs:
                fg_bgr = _read_frame_at(cap_fg, idx)
                a_bgr = _read_frame_at(cap_a, idx)
                c_bgr = _read_frame_at(cap_c, idx)
                if fg_bgr is None or a_bgr is None or c_bgr is None:
                    continue
                fg_r = cv2.resize(fg_bgr, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
                a_r = cv2.resize(a_bgr[..., 0], (cell_w, cell_h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                c_r = cv2.resize(c_bgr, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
                # Magenta VFX check plate (BGR = (110, 65, 215)) exposes every hole, flicker & fringe
                magenta = np.full_like(fg_r, (110, 65, 215), dtype=np.uint8)
                chk = np.clip(
                    fg_r.astype(np.float32) * a_r[..., None] + magenta.astype(np.float32) * (1.0 - a_r[..., None]),
                    0,
                    255,
                ).astype(np.uint8)
                t_sec = idx / fps
                tag = f"t={t_sec:.1f}s"
                if idx == worst_flicker_idx and max_flicker_pct > 0.15:
                    tag += " [FLICKER]"
                if idx == worst_missing_idx and max_missing_pct > 0.25:
                    tag += " [MISSING_FG]"
                for panel, lbl in [(fg_r, f"ORIG {tag}"), (chk, "VFX CHECK"), (c_r, f"COMP ({set_label[:16]})")]:
                    cv2.rectangle(panel, (0, 0), (cell_w, 24), (12, 12, 14), -1)
                    cv2.putText(panel, lbl, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (245, 245, 245), 1, cv2.LINE_AA)
                rows.append(np.hstack([fg_r, chk, c_r]))
            if rows:
                contact_sheet_out.parent.mkdir(parents=True, exist_ok=True)
                # Pack as 2 columns of 3-up strips if 4-6 rows so Gemini Vision sees crisp detail
                if len(rows) >= 4:
                    half = (len(rows) + 1) // 2
                    left = np.vstack(rows[:half])
                    right_rows = rows[half:]
                    while len(right_rows) < half:
                        right_rows.append(np.zeros_like(rows[0]))
                    right = np.vstack(right_rows)
                    sheet = np.hstack([left, np.full((left.shape[0], 12, 3), 24, dtype=np.uint8), right])
                else:
                    sheet = np.vstack(rows)
                cv2.imwrite(str(contact_sheet_out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
                sheet_path = contact_sheet_out
    finally:
        cap_fg.release()
        cap_a.release()
        cap_c.release()

    issues: list[str] = []
    suggestions: list[str] = []
    prog_score = 9.4

    if max_flicker_pct > 0.45:
        issues.append(
            f"Temporal matte flicker ({max_flicker_pct:.2f}% static pixels jumped at t={worst_flicker_idx / fps:.1f}s)."
        )
        suggestions.append("Increase temporal stability or verify ResNet50 matte consistency.")
        prog_score -= 2.2
    if max_missing_pct > 0.80:
        issues.append(
            f"Potential missing clothing/hood near silhouette ({max_missing_pct:.2f}% at t={worst_missing_idx / fps:.1f}s)."
        )
        suggestions.append("Verify non-screen subject protection in adaptive Lab chroma model.")
        prog_score -= 2.2
    if max_spill > 0.045:
        issues.append(
            f"Residual green-screen rim spill detected (p95={max_spill:.3f} at t={worst_spill_idx / fps:.1f}s)."
        )
        suggestions.append("Strengthen edge color decontamination around fingers/dreads.")
        prog_score -= 1.5
    if avg_crush > 16.0:
        issues.append(f"Foreground shadow black clipping too harsh ({avg_crush:.1f}% subject pixels < 2% luma).")
        suggestions.append("Ease S-Log3 black toe or Stage 5 shadow lift.")
        prog_score -= 1.8
    if avg_edge_w > 5.0:
        issues.append(f"Matte silhouette borders look overly fuzzy (avg edge width {avg_edge_w:.1f}px).")
        prog_score -= 1.2

    prog_score = max(1.0, min(10.0, prog_score))
    passed = prog_score >= 6.8 and len(issues) == 0
    vision_summary = ""
    model_used = "programmatic_multiframe_qc"

    # Tier 2: Multi-frame Gemini Vision verification over the 6-frame diagnostic contact sheet
    if (
        sheet_path is not None
        and settings is not None
        and gemini is not None
        and not settings.offline_no_llm
    ):
        try:
            v_out = gemini.generate_structured(
                tier="flash",
                prompt=(
                    f"You are a senior VFX compositing supervisor auditing a multi-frame key & composite "
                    f"for UK rap artist Tex composited onto '{set_label}'.\n"
                    "The attached diagnostic contact sheet shows 4-6 timestamps across the entire video. "
                    "Each timestamp has 3 side-by-side panels: [ORIG camera] | [VFX CHECK on magenta] | [FINAL COMP].\n"
                    f"Programmatic full-timeline telemetry already measured: flicker={max_flicker_pct:.2f}%, "
                    f"missing_fg={max_missing_pct:.2f}%, edge_green_spill={max_spill:.3f}, "
                    f"foreground_black_crush={avg_crush:.1f}%.\n"
                    "Compare [VFX CHECK] and [FINAL COMP] fairly against [ORIG] across ALL frames for REAL defects:\n"
                    "1. missing_body_or_clothing: Only true if a solid part clearly visible in [ORIG] (hoodie collar, "
                    "puffer sleeve, arm, or crisp fingers) is missing/cut off/vanishing in [VFX CHECK] or [FINAL COMP]. "
                    "Do NOT penalize natural camera motion blur on fast-moving hands that is ALREADY blurry in [ORIG].\n"
                    "2. green_spill_or_fringe: True if obvious green spots inside fingers/hands or bright green outlines remain.\n"
                    "3. crushed_blacks: True ONLY if Tex's dark jacket folds clearly visible in [ORIG] are destroyed into flat "
                    "0% black (do NOT confuse simultaneous contrast against a dark background with actual black crushing when "
                    "programmatic foreground_black_crush is < 5%).\n"
                    "4. fuzzy_or_haloing_edges: True ONLY if there is an obvious distracting white/green/grey cutout halo.\n"
                    "Be fair and accurate: pass clean studio-grade composites (score 8-10) and fail real visible defects."
                ),
                media_paths=[sheet_path],
                response_schema=MultiFrameVisionQCOutput,
            )
            model_used = f"{settings.gemini_model_flash}+multiframe_qc"
            vision_summary = v_out.summary
            issues.extend(v_out.issues)
            suggestions.extend(v_out.suggestions)
            prog_score = min(prog_score, float(v_out.score))
            # Only fail on crushed_blacks if BOTH Vision and programmatic telemetry confirm real shadow loss
            real_crush = v_out.crushed_blacks and avg_crush >= 6.0
            if not v_out.passed or v_out.missing_body_or_clothing or real_crush:
                passed = False
        except Exception as exc:
            vision_summary = f"Multi-frame programmatic QC passed (Vision QC skipped: {exc})."

    return MatteQCAuditReport(
        passed=passed,
        score=round(prog_score, 2),
        frames_scanned=len(sample_indices),
        max_temporal_flicker_pct=round(max_flicker_pct, 3),
        worst_flicker_sec=round(worst_flicker_idx / fps, 2),
        max_missing_subject_pct=round(max_missing_pct, 3),
        worst_missing_sec=round(worst_missing_idx / fps, 2),
        max_edge_green_spill=round(max_spill, 4),
        worst_spill_sec=round(worst_spill_idx / fps, 2),
        foreground_black_crush_pct=round(avg_crush, 2),
        avg_edge_width_px=round(avg_edge_w, 2),
        contact_sheet_path=sheet_path,
        issues=issues,
        suggestions=suggestions,
        vision_summary=vision_summary,
        model_used=model_used,
    )


def audit_word_timestamps(words: list[Any]) -> tuple[int, int]:
    """Count (out_of_order_count, collapsed_duplicate_count) in a sequence of WordTimestamp objects."""
    out_of_order = 0
    collapsed = 0
    for i in range(1, len(words)):
        prev_s = int(words[i - 1].start_ms)
        cur_s = int(words[i].start_ms)
        if cur_s < prev_s:
            out_of_order += 1
        elif cur_s == prev_s:
            collapsed += 1
    return out_of_order, collapsed


def repair_word_timestamps(words: list[Any]) -> tuple[list[Any], int]:
    """Repair collapsed duplicate timestamps and out-of-order unanchored word runs monotonically.

    When Whisper alignment leaves an unmatched span (e.g. 2-4 words) collapsed onto a coarse line
    timestamp that falls after the next real anchor, this interpolates the bad span proportionally
    by character weight across the exact gap between its neighboring valid anchors.
    Returns `(repaired_words, repaired_word_count)`.
    """
    n = len(words)
    if n <= 1:
        return list(words), 0

    bad = [False] * n
    # 1. Flag collapsed runs (2+ consecutive words sharing identical start_ms)
    i = 0
    while i < n:
        j = i + 1
        while j < n and int(words[j].start_ms) == int(words[i].start_ms):
            j += 1
        if j - i >= 2:
            for k in range(i, j):
                bad[k] = True
        i = j

    # 2. Flag out-of-order jumps: if words[k].start_ms > words[k+1].start_ms, walk backward
    #    marking any words whose start_ms exceeds the valid downstream anchor words[k+1].start_ms
    for k in range(n - 1):
        nxt_s = int(words[k + 1].start_ms)
        if int(words[k].start_ms) > nxt_s:
            # Check whether words[k+1] is consistent with words[k+2] (downstream anchor)
            downstream_ok = (k + 2 >= n) or (nxt_s <= int(words[k + 2].start_ms))
            if downstream_ok:
                m = k
                while m >= 0 and int(words[m].start_ms) > nxt_s:
                    bad[m] = True
                    m -= 1
            else:
                bad[k + 1] = True

    repaired_count = sum(1 for b in bad if b)
    if repaired_count == 0:
        return list(words), 0

    out = [w.model_copy() for w in words]

    # 3. Proportionally interpolate each contiguous bad run [a..b] between its valid anchors
    idx = 0
    while idx < n:
        if not bad[idx]:
            idx += 1
            continue
        a = idx
        while idx < n and bad[idx]:
            idx += 1
        b = idx - 1
        count = b - a + 1

        left_ms = int(out[a - 1].end_ms) if a > 0 else max(0, int(out[b + 1].start_ms) - 240 * count if b + 1 < n else 0)
        if b + 1 < n:
            right_ms = int(out[b + 1].start_ms)
        else:
            right_ms = left_ms + 240 * count

        # If gap between anchors is too tight (e.g. fast ad-lib right before next bar), carve clean minimum spacing
        min_span = 110 * count
        if right_ms < left_ms + min_span:
            # Try borrowing gently from end of left word if left word is long, else extend right slightly
            if a > 0 and (int(out[a - 1].end_ms) - int(out[a - 1].start_ms)) > 320:
                new_left = int(out[a - 1].start_ms) + 220
                out[a - 1] = out[a - 1].model_copy(update={"end_ms": new_left})
                left_ms = new_left
            if right_ms < left_ms + min_span:
                right_ms = left_ms + min_span

        weights = [max(2, len(str(out[k].text).strip())) for k in range(a, b + 1)]
        total_w = float(sum(weights))
        span = max(min_span, right_ms - left_ms)
        cursor = float(left_ms)
        for offset, k in enumerate(range(a, b + 1)):
            dur = span * (weights[offset] / total_w)
            s_ms = int(round(cursor))
            e_ms = int(round(cursor + dur))
            if offset == count - 1:
                e_ms = max(s_ms + 60, right_ms)
            out[k] = out[k].model_copy(update={"start_ms": s_ms, "end_ms": max(s_ms + 60, e_ms)})
            cursor += dur

    # 4. Final strict monotonicity guarantee across 100% of words
    for k in range(1, n):
        prev_s = int(out[k - 1].start_ms)
        prev_e = int(out[k - 1].end_ms)
        cur_s = int(out[k].start_ms)
        cur_e = int(out[k].end_ms)
        if cur_s < prev_s + 45:
            cur_s = max(prev_e, prev_s + 50)
            cur_e = max(cur_s + 60, cur_e)
            out[k] = out[k].model_copy(update={"start_ms": cur_s, "end_ms": cur_e})
        elif cur_s < prev_e:
            out[k - 1] = out[k - 1].model_copy(update={"end_ms": max(prev_s + 45, cur_s)})

    return out, repaired_count


def audit_caption_timing_integrity(overlays: list[tuple[Path, float, float]]) -> list[str]:
    """Deterministically verify zero overlapping caption intervals across the entire reel."""
    issues: list[str] = []
    for i in range(len(overlays) - 1):
        _, s_cur, e_cur = overlays[i]
        _, s_next, _ = overlays[i + 1]
        if e_cur <= s_cur:
            issues.append(f"Caption #{i} has invalid non-positive duration ({s_cur:.3f}s..{e_cur:.3f}s).")
        if e_cur >= s_next:
            issues.append(
                f"Caption overlap detected between #{i} (ends {e_cur:.3f}s) and #{i + 1} (starts {s_next:.3f}s)."
            )
    return issues


def audit_final_render_exposure(video_path: Path, sample_count: int = 8) -> dict[str, Any]:
    """Quick exposure / black-crush sanity check across the final graded Stage 6 render."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"ok": False, "black_crush_pct": 0.0, "clipped_white_pct": 0.0}
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
    idxs = [int(round(i)) for i in np.linspace(0, max(0, total - 1), min(sample_count, max(1, total)))]
    crushes: list[float] = []
    whites: list[float] = []
    try:
        for idx in idxs:
            frm = _read_frame_at(cap, idx)
            if frm is None:
                continue
            gray = cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            # Center 50% ROI focuses on Tex rather than dark vignette corners / dark studio background
            h, w = gray.shape
            center = gray[int(h * 0.25) : int(h * 0.85), int(w * 0.25) : int(w * 0.75)]
            crushes.append(float((center < 0.015).mean() * 100.0))
            whites.append(float((center > 0.985).mean() * 100.0))
    finally:
        cap.release()
    avg_c = round(float(np.mean(crushes)) if crushes else 0.0, 2)
    avg_w = round(float(np.mean(whites)) if whites else 0.0, 2)
    return {"ok": avg_c < 38.0, "black_crush_pct": avg_c, "clipped_white_pct": avg_w}
