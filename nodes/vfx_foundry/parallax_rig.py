"""2.5D Parallax Camera Tilt-Up Rig (`vfx_parallax_camera_rig`).

0% AI subject replacement — 100% real untouched Tex!
Solves the Outro pan-up (`2:42 -> 3:01`) cleanly in real Hollywood layers:
- Layer 0 (Background): Pure deep starry night sky + glowing full moon + soft out-of-focus bokeh horizon at bottom
  (NEVER pastes a duplicate crisp city skyline behind Tex!).
- Layer 1 (Sacred Subject): Real Tex matted cleanly via our Nocturnal Matte Captain (`RVM ResNet50 + ISNet`).
- Camera Tilt Motion: Both layers pan downward together with genuine physical 2.5D depth parallax
  (Foreground Tex drops smoothly at 1.0x cubic-eased speed while distant moon/stars glide down at 0.55x parallax
  with subtle directional vertical motion blur during peak pan velocity), settling peacefully on the moonlit sky
  for the centered golden `@ONLYONETEX` editorial Exit Card!
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

from core.storage import StorageBackend
from nodes.creative_edit.timeline import apply_bw_cinema_grade, cover_crop_resize
from nodes.set_matte.nocturnal import run_nocturnal_matte_captain


def build_pure_starry_sky_tall_plate(
    *,
    width: int,
    tall_height: int,
    moon_source_still: Path | None = None,
    seed: int = 77,
) -> np.ndarray:
    """Build a tall vertical monochrome starry-sky + moon panorama with a soft out-of-focus bokeh horizon
    at the very bottom (ZERO duplicate crisp city skyline!).
    Top 72%: deep velvety obsidian night sky with crisp full moon + multi-magnitude realistic stars.
    Bottom 28%: soft out-of-focus distant bokeh lights matching Tex's real blurred night background.
    """
    canvas = np.zeros((tall_height, width, 3), dtype=np.float32)

    # Subtle vertical atmospheric night gradient (velvet #020203 zenith -> #0a0b0e near horizon)
    yy = np.linspace(0.0, 1.0, tall_height, dtype=np.float32)[:, None, None]
    canvas += 0.008 + 0.026 * np.power(yy, 2.2)

    rng = np.random.default_rng(seed)
    # Realistic multi-magnitude starfield concentrated in upper 76% of the tall sky canvas
    sky_limit_y = int(round(tall_height * 0.78))
    for count, r_min, r_max, b_min, b_max in [
        (420, 0.6, 1.1, 0.22, 0.55),
        (110, 1.1, 1.7, 0.52, 0.85),
        (24, 1.6, 2.4, 0.82, 1.00),
    ]:
        xs = rng.uniform(8, width - 8, size=count)
        ys = rng.uniform(8, sky_limit_y, size=count)
        bs = rng.uniform(b_min, b_max, size=count)
        rs = rng.uniform(r_min, r_max, size=count)
        for x, y, b, r in zip(xs, ys, bs, rs, strict=False):
            # Fade stars naturally near horizon haze
            haze_fade = max(0.0, min(1.0, (sky_limit_y - y) / float(tall_height * 0.20)))
            val = float(b * (0.25 + 0.75 * haze_fade))
            cv2.circle(canvas, (int(round(x)), int(round(y))), max(1, int(round(r))), (val, val, val), -1, cv2.LINE_AA)

    # Soft faint high-altitude night clouds / atmospheric wisps for 35mm depth
    noise_small = rng.normal(0.0, 1.0, size=(tall_height // 24, width // 24)).astype(np.float32)
    cloud = cv2.resize(noise_small, (width, tall_height), interpolation=cv2.INTER_CUBIC)
    cloud = cv2.GaussianBlur(cloud, (0, 0), sigmaX=28.0, sigmaY=16.0)
    cloud = np.clip((cloud - 0.15) * 0.045, 0.0, 0.055)
    canvas = np.clip(canvas + cloud[..., None] * (1.0 - yy * 0.4), 0.0, 1.0)

    # Crisp luminous full moon positioned in upper-right resting zone (matches final resting frame!)
    moon_x = int(round(width * 0.74))
    moon_y = int(round(tall_height * 0.16))
    moon_r = max(14, int(round(width * 0.017)))
    gx, gy = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(tall_height, dtype=np.float32))
    dist_m = np.hypot(gx - moon_x, gy - moon_y)
    # Atmospheric lunar halo bloom (35mm halation!)
    halo = np.exp(-(dist_m / (moon_r * 4.2)) ** 2) * 0.24 + np.exp(-(dist_m / (moon_r * 1.6)) ** 2) * 0.48
    canvas = np.clip(canvas + halo[..., None], 0.0, 1.0)
    # Moon disc with subtle lunar maria texture
    disc_a = np.clip((moon_r + 1.2 - dist_m) / 2.2, 0.0, 1.0)
    maria = cv2.GaussianBlur(rng.uniform(0.84, 1.0, size=(tall_height // 8, width // 8)).astype(np.float32), (5, 5), 1.5)
    maria = cv2.resize(maria, (width, tall_height), interpolation=cv2.INTER_LINEAR)
    moon_lum = np.clip(0.95 * maria, 0.80, 1.0)
    canvas = canvas * (1.0 - disc_a[..., None]) + moon_lum[..., None] * disc_a[..., None]

    # Soft out-of-focus distant bokeh orbs ONLY at the very bottom (matches Tex's real blurred bokeh — NO crisp city!)
    bokeh_layer = np.zeros((tall_height, width, 3), dtype=np.float32)
    for _ in range(38):
        bx = int(rng.uniform(20, width - 20))
        by = int(rng.uniform(tall_height * 0.84, tall_height * 0.97))
        br = int(rng.uniform(7, 18))
        bv = float(rng.uniform(0.10, 0.32))
        cv2.circle(bokeh_layer, (bx, by), br, (bv, bv, bv), -1, cv2.LINE_AA)
    bokeh_layer = cv2.GaussianBlur(bokeh_layer, (0, 0), sigmaX=9.5, sigmaY=9.5)
    canvas = np.clip(canvas + bokeh_layer, 0.0, 1.0)

    # Subtle 35mm monochrome grain
    grain = rng.normal(0.0, 0.011, size=(tall_height, width, 1)).astype(np.float32)
    canvas = np.clip(canvas + grain, 0.0, 1.0)
    return np.clip(canvas * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _cubic_ease(t: float) -> float:
    t = max(0.0, min(1.0, float(t)))
    return t * t * (3.0 - 2.0 * t)


def render_25d_parallax_sky_tilt(
    *,
    tex_source_mp4: Path,
    source_in_ms: int,
    duration_ms: int,
    tilt_start_ms: int,
    tilt_duration_ms: int,
    output_mp4: Path,
    models_dir: Path,
    storage: StorageBackend | None = None,
    audio_source_path: Path | None = None,
    audio_start_ms: int = 0,
    width: int = 1280,
    height: int = 720,
    fps: float = 24.0,
    exit_card_start_ms: int | None = None,
    exit_card_text: str = "@ONLYONETEX",
    exit_card_sub: str = "O N E   C R E E D   C O L L E C T I V E   ·   L I T T L E   H I S T O R Y",
) -> Path:
    """Render a true 2.5D layered camera tilt-up from real matted Tex -> pure starry moonlit night sky!"""
    from PIL import Image, ImageDraw, ImageFont

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    w = width + (width % 2)
    h = height + (height % 2)
    n_frames = max(1, int(round((duration_ms / 1000.0) * fps)))

    # 1. Read real untouched Tex frames strictly for the visible foreground window [0 .. tilt_end]
    cap = cv2.VideoCapture(str(tex_source_mp4))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {tex_source_mp4}")
    cfps = float(cap.get(cv2.CAP_PROP_FPS) or fps)
    ctot = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
    tilt_end_ms = tilt_start_ms + tilt_duration_ms
    fg_frame_count = min(n_frames, max(1, int(round((tilt_end_ms / 1000.0) * fps)) + 4))

    raw_fg_frames: list[np.ndarray] = []
    graded_fg_frames: list[np.ndarray] = []
    for fi in range(fg_frame_count):
        t_ms = int(round((fi / fps) * 1000.0))
        src_ms = source_in_ms + t_ms
        f_idx = min(ctot - 1, max(0, int(round((src_ms / 1000.0) * cfps))))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            if raw_fg_frames:
                raw_fg_frames.append(raw_fg_frames[-1])
                graded_fg_frames.append(graded_fg_frames[-1])
            continue
        rgb = cover_crop_resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), w, h)
        raw_fg_frames.append(rgb)
        looks_slog = float(np.std(rgb)) < 46.0 and float(np.percentile(rgb, 5)) > 16.0
        graded_fg_frames.append(apply_bw_cinema_grade(rgb, is_slog3=looks_slog, film_grain=0.012))
    cap.release()

    # 2. Extract real Tex cleanly via our Nocturnal Matte Captain (RVM ResNet50 + ISNet — SACRED REAL TEX!)
    alphas, _signoff = run_nocturnal_matte_captain(
        clip_uid="parallax_outro_tex",
        frames_rgb=raw_fg_frames,
        models_dir=models_dir,
        out_dir=output_mp4.parent / "parallax_matte_qc",
        storage=storage,
        gemini=None,
        start_tier="tier2_isnet_fused",
    )

    # 3. Build tall 2.2x vertical pure starry-sky + moon canvas (ZERO duplicate city skyline!)
    tall_h = int(round(h * 2.15))
    sky_tall = build_pure_starry_sky_tall_plate(width=w, tall_height=tall_h).astype(np.float32) / 255.0
    max_sky_y = tall_h - h

    # Pre-render optional centered golden @ONLYONETEX editorial exit card RGBA
    exit_ov_rgb = np.zeros((h, w, 3), dtype=np.float32)
    exit_ov_a = np.zeros((h, w), dtype=np.float32)
    if exit_card_start_ms is not None and exit_card_text:
        ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov)
        disp = "  ".join(list(exit_card_text.strip().upper()))
        f_main = ImageFont.load_default()
        f_sub = ImageFont.load_default()
        for fp in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/System/Library/Fonts/Helvetica.ttc"):
            if Path(fp).exists():
                try:
                    f_main = ImageFont.truetype(fp, int(round(h * 0.044)))
                    f_sub = ImageFont.truetype(fp, max(14, int(round(h * 0.021))))
                    break
                except Exception:
                    pass
        bb = dr.textbbox((0, 0), disp, font=f_main)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        x = (w - tw) // 2
        y = int(round(h * 0.46 - th / 2))
        gold = (248, 224, 34, 255)
        dr.text((x + 2, y + 2), disp, font=f_main, fill=(5, 5, 8, 230), stroke_width=3, stroke_fill=(5, 5, 8, 230))
        dr.text((x, y), disp, font=f_main, fill=gold, stroke_width=1, stroke_fill=gold)
        sb = dr.textbbox((0, 0), exit_card_sub, font=f_sub)
        sx = (w - (sb[2] - sb[0])) // 2
        dr.text((sx, y + th + int(round(h * 0.036))), exit_card_sub, font=f_sub, fill=(215, 215, 222, 205))
        ov_np = np.asarray(ov, dtype=np.float32) / 255.0
        exit_ov_rgb = ov_np[..., :3]
        exit_ov_a = ov_np[..., 3]

    tmp_vid = output_mp4.with_name(f"{output_mp4.stem}_parallax_noaudio.mp4")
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
            "17",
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
            if t_ms <= tilt_start_ms:
                p = 0.0
                vel = 0.0
            elif t_ms >= tilt_end_ms:
                p = 1.0
                vel = 0.0
            else:
                u = (t_ms - tilt_start_ms) / float(max(1, tilt_duration_ms))
                p = _cubic_ease(u)
                # Derivative of smoothstep 6u(1-u) peaks cleanly in middle of tilt for natural shutter blur!
                vel = 6.0 * u * (1.0 - u)

            # Layer 0 (Distant Sky): glides smoothly upward from bottom bokeh zone -> top moonlit starry sky!
            sky_y0 = int(round((1.0 - p) * max_sky_y))
            sky_y0 = max(0, min(max_sky_y, sky_y0))
            bg_f = sky_tall[sky_y0 : sky_y0 + h, :, :].copy()

            # Layer 1 (Real Matted Tex): drops downward at 1.05x faster foreground parallax speed!
            canvas = bg_f
            if fi < len(graded_fg_frames) and p < 0.99:
                fg_f = graded_fg_frames[fi].astype(np.float32) / 255.0
                a_f = alphas[fi].astype(np.float32)
                fg_dy = int(round(p * h * 1.12))
                if fg_dy < h:
                    if fg_dy > 0:
                        M = np.float32([[1.0, 0.0, 0.0], [0.0, 1.0, float(fg_dy)]])
                        fg_s = cv2.warpAffine(fg_f, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0.0, 0.0, 0.0))
                        a_s = cv2.warpAffine(a_f, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
                    else:
                        fg_s, a_s = fg_f, a_f
                    # Subtle cool lunar rim wrap along Tex's real silhouette edge so he lives inside the starry night!
                    edge = np.clip(a_s - cv2.erode(a_s, np.ones((5, 5), np.uint8)), 0.0, 1.0)[..., None]
                    bg_blur = cv2.GaussianBlur(bg_f, (0, 0), sigmaX=11.0)
                    fg_lit = np.clip(fg_s + bg_blur * edge * 0.25, 0.0, 1.0)
                    a3 = np.clip(a_s, 0.0, 1.0)[..., None]
                    canvas = bg_f * (1.0 - a3) + fg_lit * a3

            # Subtle vertical optical shutter blur ONLY during peak tilt velocity (authentic cinema camera pan!)
            if vel > 0.15:
                k_v = max(3, int(round(vel * 9.0)) | 1)
                kern = np.zeros((k_v, 1), dtype=np.float32)
                kern[:, 0] = 1.0 / float(k_v)
                canvas = cv2.filter2D(canvas, -1, kern)

            # Editorial golden @ONLYONETEX Exit Card fading in peacefully over the moonlit night sky
            if exit_card_start_ms is not None and t_ms >= exit_card_start_ms:
                ex_a = _cubic_ease((t_ms - exit_card_start_ms) / 550.0)
                if ex_a > 0.01:
                    oa = exit_ov_a * ex_a
                    glow = cv2.GaussianBlur(oa, (0, 0), sigmaX=7.5, sigmaY=7.5)
                    canvas = np.clip(canvas + np.array([0.98, 0.84, 0.24], dtype=np.float32) * (glow[..., None] * 0.34), 0.0, 1.0)
                    oa3 = oa[..., None]
                    canvas = canvas * (1.0 - oa3) + exit_ov_rgb * oa3

            assert enc.stdin is not None
            enc.stdin.write(np.clip(canvas * 255.0 + 0.5, 0, 255).astype(np.uint8).tobytes())
    finally:
        if enc.stdin:
            enc.stdin.close()
        rc = enc.wait()
        if rc != 0:
            raise RuntimeError(f"Parallax Tilt FFmpeg encode failed (rc={rc})")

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
            raise RuntimeError(f"Parallax audio mux failed: {mux.stderr.decode('utf-8', errors='replace')}")
    else:
        tmp_vid.replace(output_mp4)
    return output_mp4
