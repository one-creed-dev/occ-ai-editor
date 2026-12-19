"""Exact Pixel-Locked Matte-Grid Split-Screen Engine (`matte_grid_split`).

Obeys OCC Brain rules (`rule_creative_edit_56699ef3`, `rule_creative_edit_df16a906`):
- ZERO artificial white/silver borders.
- ZERO micro-push drift.
- Mathematically snapped straight black matte gutters (`gutter_px`) with continuous full-beat panel holds.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from nodes.creative_edit.timeline import apply_bw_cinema_grade, cover_crop_resize

MatteGridLayout = Literal["3panel_left_stack_right_tall", "2panel_vertical", "3panel_triptych"]


@dataclass
class MatteGridPanel:
    """One mathematically locked rectangular cell inside a matte-grid split-screen."""

    video_path: Path
    source_in_ms: int = 0
    enter_at_ms: int = 0  # Staggered entry time inside the beat (ms); stays locked until end!
    speed_factor: float = 1.0
    slot: Literal["right_tall", "left_bottom", "left_top", "left_half", "right_half", "col_0", "col_1", "col_2"] = "right_tall"


def _compute_panel_rect(
    slot: str, w: int, h: int, gutter_px: int = 6, right_split_ratio: float = 0.36
) -> tuple[int, int, int, int]:
    """Return exact integer `(x0, y0, x1, y1)` pixel coordinates with razor-straight black matte gutters."""
    g = max(0, int(gutter_px))
    if slot in ("right_tall", "left_bottom", "left_top"):
        # Right column spans exact right_split_ratio of canvas; Left column stacks Top (36%) & Bottom (64%) cleanly!
        split_x = int(round(w * (1.0 - right_split_ratio)))
        split_y = int(round(h * 0.36))
        if slot == "right_tall":
            return (split_x + g // 2, 0, w, h)
        if slot == "left_top":
            return (0, 0, split_x - (g - g // 2), split_y - g // 2)
        return (0, split_y + (g - g // 2), split_x - (g - g // 2), h)
    if slot == "left_half":
        mid = w // 2
        return (0, 0, mid - g // 2, h)
    if slot == "right_half":
        mid = w // 2
        return (mid + (g - g // 2), 0, w, h)
    # 3-column triptych
    c1 = w // 3
    c2 = (2 * w) // 3
    if slot == "col_0":
        return (0, 0, c1 - g // 2, h)
    if slot == "col_1":
        return (c1 + (g - g // 2), 0, c2 - g // 2, h)
    return (c2 + (g - g // 2), 0, w, h)


def render_matte_grid_split(
    *,
    panels: list[MatteGridPanel],
    duration_ms: int,
    output_mp4: Path,
    audio_source_path: Path | None = None,
    audio_start_ms: int = 0,
    base_video_path: Path | None = None,
    base_start_ms: int = 0,
    width: int = 1280,
    height: int = 720,
    fps: float = 24.0,
    gutter_px: int = 6,
    right_split_ratio: float = 0.37,
    grade_bw: bool = True,
) -> Path:
    """Render a pixel-locked, borderless Matte-Grid Split-Screen with razor-straight black matte gutters."""
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    w = width + (width % 2)
    h = height + (height % 2)
    n_frames = max(1, int(round((duration_ms / 1000.0) * fps)))

    caps: list[tuple[MatteGridPanel, cv2.VideoCapture, float, int, tuple[int, int, int, int]]] = []
    for p in panels:
        cap = cv2.VideoCapture(str(p.video_path))
        if not cap.isOpened():
            continue
        cfps = float(cap.get(cv2.CAP_PROP_FPS) or fps)
        ctot = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
        rect = _compute_panel_rect(p.slot, w, h, gutter_px=gutter_px, right_split_ratio=right_split_ratio)
        caps.append((p, cap, cfps, ctot, rect))

    base_cap = cv2.VideoCapture(str(base_video_path)) if (base_video_path and base_video_path.exists()) else None
    base_fps = float(base_cap.get(cv2.CAP_PROP_FPS) or fps) if base_cap else fps

    tmp_vid = output_mp4.with_name(f"{output_mp4.stem}_grid_noaudio.mp4")
    enc = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            f"{fps:.3f}",
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(tmp_vid),
        ],
        stdin=subprocess.PIPE,
    )

    try:
        for fi in range(n_frames):
            t_ms = int(round((fi / fps) * 1000.0))
            canvas = np.zeros((h, w, 3), dtype=np.uint8)
            if base_cap is not None:
                bf = int(round(((base_start_ms + t_ms) / 1000.0) * base_fps))
                base_cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, bf))
                ok_b, bgr_b = base_cap.read()
                if ok_b and bgr_b is not None:
                    canvas = cover_crop_resize(cv2.cvtColor(bgr_b, cv2.COLOR_BGR2RGB), w, h)

            active_any = False
            for p, cap, cfps, ctot, (x0, y0, x1, y1) in caps:
                if t_ms < p.enter_at_ms:
                    continue
                if not active_any:
                    # Once the matte-grid kicks in, clear background to pure #000 so gutters are razor-clean black!
                    canvas[:] = 0
                    active_any = True
                rel_ms = t_ms - p.enter_at_ms
                src_ms = p.source_in_ms + int(round(rel_ms * p.speed_factor))
                f_idx = min(ctot - 1, max(0, int(round((src_ms / 1000.0) * cfps))))
                cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                pw, ph = max(2, x1 - x0), max(2, y1 - y0)
                tile = cover_crop_resize(rgb, pw, ph)
                if grade_bw:
                    looks_slog = float(np.std(tile)) < 46.0 and float(np.percentile(tile, 5)) > 16.0
                    tile = apply_bw_cinema_grade(tile, is_slog3=looks_slog, film_grain=0.010)
                canvas[y0:y1, x0:x1] = tile

            assert enc.stdin is not None
            enc.stdin.write(canvas.tobytes())
    finally:
        for _, cap, _, _, _ in caps:
            cap.release()
        if base_cap is not None:
            base_cap.release()
        if enc.stdin:
            enc.stdin.close()
        rc = enc.wait()
        if rc != 0:
            raise RuntimeError(f"Matte-Grid FFmpeg encode failed (rc={rc})")

    if audio_source_path and audio_source_path.exists():
        mux = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(tmp_vid),
                "-ss",
                f"{audio_start_ms / 1000.0:.3f}",
                "-t",
                f"{duration_ms / 1000.0:.3f}",
                "-i",
                str(audio_source_path),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0?",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-shortest",
                "-movflags",
                "+faststart",
                str(output_mp4),
            ],
            capture_output=True,
            check=False,
        )
        tmp_vid.unlink(missing_ok=True)
        if mux.returncode != 0:
            raise RuntimeError(f"Matte-Grid audio mux failed: {mux.stderr.decode('utf-8', errors='replace')}")
    else:
        tmp_vid.replace(output_mp4)
    return output_mp4
