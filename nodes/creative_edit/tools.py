"""Node 5 Cinema Tool Bench (`nodes/creative_edit/tools.py`).

6 Programmatic Cinema Tools (millisecond beat-locked, deterministic, $0 API cost):
  1. `broll_cutaway`          — clean cover-cropped raw B-roll insert
  2. `rapid_flicker_burst`    — 2-4 frame rhythmic strobe bursts on snares/drops
  3. `behind_tex_matte_broll` — plays archival B-roll behind/through Tex's RVM alpha matte!
  4. `film_flash_cut`         — 35mm warm optical exposure flash + subtle vertical gate-weave
  5. `whip_pan_blur`          — beat-synced directional optical motion-blur whip across cut
  6. `archival_4x3_inset`     — raw 4:3 / 16mm inset frame floating cleanly over performance spine

2 Strictly-Capped Opt-In GenAI Tools (never spammed, <=1.5s, graded into same 35mm stock):
  7. `veo_atmospheric_broll_flash`     — brief blurred/moody Veo B-roll gap filler (<=1.5s)
  8. `veo_keyframe_bridge_transition`  — brief Veo first->last frame morph bridge (<=1.0s)
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.schemas import CreativeEditEvent, CreativeEditPlan

STARTER_TOOL_CATALOG: list[dict[str, Any]] = [
    {
        "tool": "broll_cutaway",
        "label": "B-Roll Cutaway",
        "category": "cutaway",
        "kind": "programmatic",
        "supports_demo": True,
        "description": "Clean beat-locked raw B-roll insert auto-framed to target aspect ratio with subtle pre-grade luma matching.",
        "best_used_for": "Breaking up setup bars or illustrating lyrics on safe cutaway windows without covering key punchlines.",
        "default_params": {"clip_in_ms": 500, "luma_match_strength": 0.38},
    },
    {
        "tool": "rapid_flicker_burst",
        "label": "Rapid Flicker Burst",
        "category": "rhythm",
        "kind": "programmatic",
        "supports_demo": True,
        "description": "2–4 frame rhythmic strobe burst cycling gritty archive shots on snare/kick drops.",
        "best_used_for": "High-tension transitions, snare fills, or subliminal texture flashes (inspired by gritty 35mm rap edits).",
        "default_params": {"frames_per_shot": 3, "duration_ms": 900},
    },
    {
        "tool": "behind_tex_matte_broll",
        "label": "Behind-Tex Matte B-Roll",
        "category": "matte_layer",
        "kind": "programmatic",
        "supports_demo": True,
        "description": "Plays nighttime/driving archive B-roll BEHIND or double-exposed through Tex using his RVM alpha matte (lip-sync stays 100% unbroken).",
        "best_used_for": "Adding environmental texture during vocal hooks/punchlines where you still want Tex's face & mouth locked on screen.",
        "default_params": {"double_exposure_mix": 0.22},
    },
    {
        "tool": "film_flash_cut",
        "label": "35mm Film Flash Cut",
        "category": "optical_transition",
        "kind": "programmatic",
        "supports_demo": True,
        "description": "Warm Kodak optical exposure flash + subtle vertical film gate-weave straddling a cut boundary (220ms).",
        "best_used_for": "Hiding hard cuts between different lighting setups or punctuating snare-locked B-roll entries.",
        "default_params": {"duration_ms": 220, "gate_jitter_px": 6},
    },
    {
        "tool": "whip_pan_blur",
        "label": "Whip-Pan Motion Blur",
        "category": "optical_transition",
        "kind": "programmatic",
        "supports_demo": True,
        "description": "Directional horizontal/vertical optical motion-blur whip transitioning cleanly on a beat hit (220ms).",
        "best_used_for": "Energetic camera-energy transitions between moving handheld shots or entering/exiting a cutaway.",
        "default_params": {"direction": "horizontal", "duration_ms": 220},
    },
    {
        "tool": "archival_4x3_inset",
        "label": "Archival 4:3 Inset (PiP)",
        "category": "frame_pip",
        "kind": "programmatic",
        "supports_demo": True,
        "description": "Raw 4:3 / 16mm floating archival inset box with warm ivory border & drop shadow framed cleanly below Tex's eyeline.",
        "best_used_for": "Showing London street/contextual texture simultaneously while Tex keeps delivering straight to camera.",
        "default_params": {"width_frac": 0.58, "y_center_frac": 0.66},
    },
    {
        "tool": "veo_atmospheric_broll_flash",
        "label": "Veo Atmospheric B-Roll Flash",
        "category": "genai_opt_in",
        "kind": "genai_opt_in",
        "supports_demo": False,
        "max_duration_s": 1.5,
        "description": "Opt-in Vertex AI Veo blurred/moody atmospheric gap filler (strictly ≤1.5s, never lingers on faces/hands).",
        "best_used_for": "Brief moody establishing flashes when no real archive B-roll exists for a specific lyric visual.",
        "default_params": {"max_duration_s": 1.5, "opt_in_only": True},
    },
    {
        "tool": "veo_keyframe_bridge_transition",
        "label": "Veo Keyframe Bridge",
        "category": "genai_opt_in",
        "kind": "genai_opt_in",
        "supports_demo": False,
        "max_duration_s": 1.0,
        "description": "Opt-in Vertex AI Veo first-frame → last-frame morph bridge between two real clips (strictly ≤1.0s).",
        "best_used_for": "Seamless surreal morph between two matched framing angles when a normal cut feels too abrupt.",
        "default_params": {"max_duration_s": 1.0, "opt_in_only": True},
    },
]


def cover_crop_resize(frame_rgb: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Aspect-preserving center cover-crop + resize (zero stretching on 16:9 <-> 9:16)."""
    h, w = frame_rgb.shape[:2]
    if w == target_w and h == target_h:
        return frame_rgb
    scale = max(target_w / max(w, 1), target_h / max(h, 1))
    nw = max(target_w, int(round(w * scale)))
    nh = max(target_h, int(round(h * scale)))
    resized = cv2.resize(frame_rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)
    x0 = (nw - target_w) // 2
    y0 = (nh - target_h) // 2
    return resized[y0 : y0 + target_h, x0 : x0 + target_w]


def apply_film_flash_frame(frame_rgb: np.ndarray, intensity_01: float, *, gate_jitter_px: int = 4) -> np.ndarray:
    """Apply warm 35mm optical exposure flash + subtle vertical film gate-weave to a single uint8 RGB frame."""
    if intensity_01 <= 0.01:
        return frame_rgb
    f = frame_rgb.astype(np.float32) / 255.0
    # Warm Kodak halation flash curve (amber-white bloom, preserves highlights softly)
    warm_tint = np.array([1.15, 0.96, 0.78], dtype=np.float32)[None, None, :]
    flash = np.clip(f + (intensity_01 * 0.72) * warm_tint * (0.45 + 0.55 * f), 0.0, 1.0)
    out = (flash * 255.0 + 0.5).astype(np.uint8)
    if gate_jitter_px > 0 and intensity_01 > 0.25:
        dy = int(round(gate_jitter_px * intensity_01))
        out = np.roll(out, shift=dy, axis=0)
    return out


def apply_whip_pan_blur_frame(
    frame_rgb: np.ndarray,
    intensity_01: float,
    *,
    direction: str = "horizontal",
) -> np.ndarray:
    """Apply directional 1D motion blur kernel simulating a fast 35mm whip-pan across a cut."""
    if intensity_01 <= 0.05:
        return frame_rgb
    ksize = max(5, int(round(9 + 36 * intensity_01)) | 1)
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    if direction == "vertical":
        kernel[:, ksize // 2] = 1.0 / ksize
    else:
        kernel[ksize // 2, :] = 1.0 / ksize
    return cv2.filter2D(frame_rgb, -1, kernel)


def apply_archival_4x3_inset(
    base_rgb: np.ndarray,
    inset_rgb: np.ndarray,
    *,
    width_frac: float = 0.58,
    y_center_frac: float = 0.66,
) -> np.ndarray:
    """Composite a crisp 4:3 archival B-roll inset with subtle film frame border & drop shadow."""
    h, w = base_rgb.shape[:2]
    # Scale tastefully on 16:9 widescreen so the PiP box feels editorial rather than oversized
    eff_w_frac = min(width_frac, 0.34) if w > h else width_frac
    iw = max(80, int(round(w * eff_w_frac)))
    ih = max(60, int(round(iw * 0.75)))  # classic 4:3 archival ratio
    ih = min(ih, int(h * 0.55))
    cropped = cover_crop_resize(inset_rgb, iw, ih)

    out = base_rgb.copy()
    x0 = (w - iw) // 2
    y0 = max(24, min(h - ih - 24, int(round(h * y_center_frac - ih / 2))))

    # Subtle dark drop shadow behind inset
    sh_pad = max(6, int(round(w * 0.015)))
    sy0, sy1 = min(h, y0 + sh_pad), min(h, y0 + ih + sh_pad)
    sx0, sx1 = min(w, x0 + sh_pad), min(w, x0 + iw + sh_pad)
    out[sy0:sy1, sx0:sx1] = (out[sy0:sy1, sx0:sx1].astype(np.float32) * 0.45).astype(np.uint8)

    # Crisp 2px warm ivory 16mm border
    border = 2
    by0, by1 = max(0, y0 - border), min(h, y0 + ih + border)
    bx0, bx1 = max(0, x0 - border), min(w, x0 + iw + border)
    out[by0:by1, bx0:bx1] = (232, 226, 212)
    out[y0 : y0 + ih, x0 : x0 + iw] = cropped
    return out


def apply_behind_tex_matte_frame(
    base_rgb: np.ndarray,
    broll_rgb: np.ndarray,
    alpha_01: np.ndarray | None = None,
    *,
    double_exposure_mix: float = 0.22,
) -> np.ndarray:
    """Place archival B-roll behind Tex using his RVM alpha matte (or tasteful double-exposure fallback)."""
    h, w = base_rgb.shape[:2]
    bg = cover_crop_resize(broll_rgb, w, h).astype(np.float32) / 255.0
    fg = base_rgb.astype(np.float32) / 255.0

    if alpha_01 is not None:
        a = alpha_01
        if a.shape[0] != h or a.shape[1] != w:
            a = cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)
        a3 = np.clip(a, 0.0, 1.0)[..., None]
        # Blend crisp foreground Tex over live B-roll + optional subtle silhouette double-exposure
        comp = fg * a3 + bg * (1.0 - a3)
        if double_exposure_mix > 0.01:
            screen = 1.0 - (1.0 - fg) * (1.0 - bg * 0.75)
            comp = comp * (1.0 - a3 * double_exposure_mix) + screen * (a3 * double_exposure_mix)
        return np.clip(comp * 255.0 + 0.5, 0, 255).astype(np.uint8)

    # Tasteful screen/lighten double-exposure blend when no separate alpha stream is present
    screen = 1.0 - (1.0 - fg * 0.85) * (1.0 - bg * 0.65)
    comp = fg * 0.55 + screen * 0.45
    return np.clip(comp * 255.0 + 0.5, 0, 255).astype(np.uint8)


class _BrollReaderPool:
    """Lazy bounded frame reader cache for B-roll clips during EDL assembly."""

    def __init__(self, clip_paths: dict[str, Path]) -> None:
        self.clip_paths = clip_paths
        self._caps: dict[str, tuple[cv2.VideoCapture, float, int]] = {}

    def read_frame_at_ms(self, clip_id: str, time_ms: int, target_w: int, target_h: int) -> np.ndarray | None:
        p = self.clip_paths.get(clip_id)
        if p is None or not p.exists():
            return None
        if clip_id not in self._caps:
            cap = cv2.VideoCapture(str(p))
            if not cap.isOpened():
                return None
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
            self._caps[clip_id] = (cap, fps, total)
        cap, fps, total = self._caps[clip_id]
        f_idx = int(round((max(0, time_ms) / 1000.0) * fps)) % total
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            return None
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return cover_crop_resize(rgb, target_w, target_h)

    def close(self) -> None:
        for cap, _, _ in self._caps.values():
            try:
                cap.release()
            except Exception:
                pass
        self._caps.clear()


def render_creative_edit_plan(
    *,
    base_video_path: Path,
    plan: CreativeEditPlan,
    clip_paths_by_id: dict[str, Path],
    output_mp4: Path,
    alpha_video_path: Path | None = None,
    target_height: int | None = None,
) -> Path:
    """Render any Declarative `CreativeEditPlan` frame-accurately over `base_video_path` with audio preserved."""
    output_mp4.parent.mkdir(parents=True, exist_ok=True)

    cap_base = cv2.VideoCapture(str(base_video_path))
    if not cap_base.isOpened():
        raise RuntimeError(f"Could not open base video: {base_video_path}")
    fps = float(cap_base.get(cv2.CAP_PROP_FPS) or 25.0)
    src_w = int(cap_base.get(cv2.CAP_PROP_FRAME_WIDTH) or 720)
    src_h = int(cap_base.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1280)

    if target_height and target_height < src_h:
        out_h = target_height + (target_height % 2)
        out_w = int(round(out_h * (src_w / max(src_h, 1))))
        out_w += out_w % 2
    else:
        out_w, out_h = src_w, src_h

    cap_alpha = (
        cv2.VideoCapture(str(alpha_video_path))
        if alpha_video_path and alpha_video_path.exists()
        else None
    )

    tmp_vid = output_mp4.with_name(f"{output_mp4.stem}_noaudio.mp4")
    enc_cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{out_w}x{out_h}",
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
    ]
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE)
    pool = _BrollReaderPool(clip_paths_by_id)
    events: list[CreativeEditEvent] = list(plan.events)
    max_demo_ms: int | None = None
    if plan.style_name.startswith("demo:"):
        planned_dur = plan.window_end_ms - plan.window_start_ms
        if 1500 <= planned_dur <= 10000:
            max_demo_ms = planned_dur

    try:
        f_idx = 0
        while True:
            ok, bgr = cap_base.read()
            if not ok or bgr is None:
                break
            t_ms = int(round((f_idx / max(fps, 1.0)) * 1000.0))
            if max_demo_ms is not None and t_ms >= max_demo_ms:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if rgb.shape[1] != out_w or rgb.shape[0] != out_h:
                rgb = cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_AREA)

            alpha_01: np.ndarray | None = None
            if cap_alpha is not None:
                ok_a, a_bgr = cap_alpha.read()
                if ok_a and a_bgr is not None:
                    a_gray = cv2.cvtColor(a_bgr, cv2.COLOR_BGR2GRAY)
                    alpha_01 = a_gray.astype(np.float32) / 255.0

            active = [ev for ev in events if ev.timeline_start_ms <= t_ms < ev.timeline_end_ms]
            # Always composite content layers FIRST, then optical transitions (flash / whip-pan) ON TOP!
            transition_tools = {"film_flash_cut", "whip_pan_blur", "veo_keyframe_bridge_transition"}
            active.sort(key=lambda e: 1 if e.tool in transition_tools else 0)

            base_luma_med = float(np.mean(rgb)) / 255.0
            frame_out = rgb
            for ev in active:
                rel_ms = max(0, t_ms - ev.timeline_start_ms)
                ev_dur = max(1, ev.timeline_end_ms - ev.timeline_start_ms)
                ev_prog = rel_ms / float(ev_dur)

                if ev.tool in ("broll_cutaway", "veo_atmospheric_broll_flash") and ev.clip_ids:
                    br = pool.read_frame_at_ms(ev.clip_ids[0], ev.clip_in_ms + rel_ms, out_w, out_h)
                    if br is not None:
                        # Subtle pre-grade tonal match so raw B-roll doesn't clash harshly against darker base plates
                        br_f = br.astype(np.float32) / 255.0
                        br_luma = max(0.08, float(np.mean(br_f)))
                        gain = float(np.clip(1.0 + (base_luma_med / br_luma - 1.0) * 0.38, 0.62, 1.35))
                        br_f = np.clip(br_f * gain, 0.0, 1.0)
                        frame_out = (br_f * 255.0 + 0.5).astype(np.uint8)
                        if ev.tool == "veo_atmospheric_broll_flash":
                            frame_out = cv2.GaussianBlur(frame_out, (5, 5), 1.2)
                elif ev.tool == "rapid_flicker_burst" and ev.clip_ids:
                    frames_per_shot = max(2, int(ev.params.get("frames_per_shot", 3)))
                    slot = (f_idx // frames_per_shot) % (len(ev.clip_ids) + 1)
                    if slot < len(ev.clip_ids):
                        cid = ev.clip_ids[slot]
                        br = pool.read_frame_at_ms(cid, ev.clip_in_ms + rel_ms + slot * 400, out_w, out_h)
                        if br is not None:
                            frame_out = br
                elif ev.tool == "behind_tex_matte_broll" and ev.clip_ids:
                    br = pool.read_frame_at_ms(ev.clip_ids[0], ev.clip_in_ms + rel_ms, out_w, out_h)
                    if br is not None:
                        frame_out = apply_behind_tex_matte_frame(
                            frame_out,
                            br,
                            alpha_01=alpha_01,
                            double_exposure_mix=float(ev.params.get("double_exposure_mix", 0.22)),
                        )
                elif ev.tool == "archival_4x3_inset" and ev.clip_ids:
                    br = pool.read_frame_at_ms(ev.clip_ids[0], ev.clip_in_ms + rel_ms, out_w, out_h)
                    if br is not None:
                        frame_out = apply_archival_4x3_inset(
                            frame_out,
                            br,
                            width_frac=float(ev.params.get("width_frac", 0.58)),
                            y_center_frac=float(ev.params.get("y_center_frac", 0.66)),
                        )
                elif ev.tool == "film_flash_cut":
                    # Strong 35mm optical exposure flash peaking at center of the straddling transition span
                    flash_env = float(np.power(np.sin(np.pi * ev_prog), 0.7))
                    frame_out = apply_film_flash_frame(frame_out, min(1.0, flash_env * 1.15), gate_jitter_px=6)
                elif ev.tool in ("whip_pan_blur", "veo_keyframe_bridge_transition"):
                    blur_env = float(np.sin(np.pi * ev_prog))
                    frame_out = apply_whip_pan_blur_frame(
                        frame_out,
                        blur_env,
                        direction=str(ev.params.get("direction", "horizontal")),
                    )

            assert enc.stdin is not None
            enc.stdin.write(frame_out.tobytes())
            f_idx += 1
    finally:
        cap_base.release()
        if cap_alpha is not None:
            cap_alpha.release()
        pool.close()
        if enc.stdin:
            enc.stdin.close()
        rc = enc.wait()
        if rc != 0:
            raise RuntimeError(f"FFmpeg creative edit encode failed (rc={rc})")

    # Mux original audio back seamlessly
    mux = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(tmp_vid),
            "-i",
            str(base_video_path),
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
        raise RuntimeError(f"Audio mux failed: {mux.stderr.decode('utf-8', errors='replace')}")
    return output_mp4


def build_transition_contact_sheet(
    video_path: Path,
    cut_timestamps_s: list[float],
    out_jpg: Path,
    *,
    max_cuts: int = 4,
) -> Path | None:
    """Build a visual Transition Contact Sheet: each row is [pre-cut (-0.12s) | cut | post-cut (+0.12s)]."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
    dur_s = total / max(fps, 1.0)

    # Pick distinct cuts spread evenly across the full reel (min 0.75s spacing) so Critic sees every move!
    valid_cuts = sorted(t for t in cut_timestamps_s if 0.15 < t < dur_s - 0.15)
    spaced: list[float] = []
    for t in valid_cuts:
        if not spaced or (t - spaced[-1]) >= 0.75:
            spaced.append(t)
    if len(spaced) > max_cuts:
        idxs = [int(round(i * (len(spaced) - 1) / max(1, max_cuts - 1))) for i in range(max_cuts)]
        picks = [spaced[i] for i in dict.fromkeys(idxs)]
    else:
        picks = spaced
    if not picks:
        picks = [dur_s * f for f in (0.20, 0.45, 0.70) if dur_s > 0.5]

    rows: list[np.ndarray] = []
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 720)
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1280)
    tile_w, tile_h = (360, 204) if src_w > src_h else (240, 360)
    for c_ts in picks:
        cols: list[np.ndarray] = []
        for label, dt in (("PRE", -0.10), ("CUT", 0.0), ("POST", 0.10)):
            ts = max(0.0, min(dur_s - 0.04, c_ts + dt))
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(total - 1, int(round(ts * fps))))
            ok, bgr = cap.read()
            if not ok or bgr is None:
                tile = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
            else:
                tile = cover_crop_resize(bgr, tile_w, tile_h)
            cv2.rectangle(tile, (0, 0), (tile_w, 26), (12, 12, 16), -1)
            cv2.putText(
                tile,
                f"{label} {ts:.2f}s",
                (8, 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (66, 194, 245) if label == "CUT" else (235, 235, 235),
                1,
                cv2.LINE_AA,
            )
            cols.append(tile)
        rows.append(np.hstack(cols))
    cap.release()

    if not rows:
        return None
    sheet = np.vstack(rows)
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_jpg), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return out_jpg
