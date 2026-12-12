"""Stage 4 Green-Screen Matting, Spill Suppression, Edge Light-Wrap & 2D Compositing Engine.

Uses Robust Video Matting (RVM MobileNetV3 ONNX) with temporal recurrent state across frames
so hair/dreads and silhouettes stay crisp and flicker-free, paired with Sony S-Log3 -> Rec.709
normalization, luminance-preserving green-spill suppression (`despill`), and ambient background
edge light-wrap.

Mattes (`alpha.mp4` + `fg_despilled.mp4` + `mid_alpha.png` + `mid_fg.png`) are cached once per
`(clip_id, start_ms, end_ms, height)` in GCS (`occ-proxies-and-intermediates/mattes/`) so swapping
across 5+ different background sets takes only seconds with zero re-matting.
"""

from __future__ import annotations

import subprocess
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

RVM_MODEL_URL = (
    "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/"
    "rvm_mobilenetv3_fp32.onnx"
)
RVM_MODEL_FILENAME = "rvm_mobilenetv3_fp32.onnx"
MATTE_ENGINE_VERSION = "v6_crisp"


@dataclass
class CachedMatteArtifacts:
    matte_key_prefix: str
    alpha_video_path: Path
    fg_despilled_path: Path
    mid_alpha_png: Path
    mid_fg_png: Path
    width: int
    height: int
    fps: float
    frame_count: int


def ensure_rvm_model(models_dir: Path) -> Path:
    """Ensure the official RVM MobileNetV3 ONNX model exists locally."""
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / RVM_MODEL_FILENAME
    if model_path.exists() and model_path.stat().st_size > 5_000_000:
        return model_path
    tmp_path = models_dir / f"{RVM_MODEL_FILENAME}.part"
    urllib.request.urlretrieve(RVM_MODEL_URL, tmp_path)
    tmp_path.replace(model_path)
    return model_path


def slog3_to_neutral_rec709(rgb_01: np.ndarray) -> np.ndarray:
    """Convert normalized Sony S-Log3 RGB [0..1] to clean neutral Rec.709 RGB [0..1].

    Matches the exact S-Log3 -> Rec.709 filmic tone-map in Stage 5 so matted foregrounds
    sit natively in Rec.709 space alongside generative 2D sets before Stage 5 creative LUTs.
    """
    x = np.clip((rgb_01 - 0.085) * 1.48, 0.0, 1.0)
    # Soft S-curve + clean gamma lift for natural skin tones
    x = np.power(x, 0.90)
    x = np.clip((x - 0.5) * 1.12 + 0.5, 0.0, 1.0)
    # Slight saturation recovery from flat log chroma
    luma = 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]
    luma_3 = luma[..., None]
    out = np.clip(luma_3 + (x - luma_3) * 1.24, 0.0, 1.0)
    return out.astype(np.float32)


def suppress_green_spill(
    fg_rgb_01: np.ndarray,
    alpha_01: np.ndarray,
    strength: float = 1.0,
) -> np.ndarray:
    """Luminance-preserving green-spill suppression (`despill`) on Rec.709 RGB [0..1].

    Aggressively neutralizes green bounce light on arms, hands, hair/dreads, and jacket
    edges without turning skin magenta or crushing brightness.
    """
    r = fg_rgb_01[..., 0]
    g = fg_rgb_01[..., 1]
    b = fg_rgb_01[..., 2]

    # Reference ceiling for green channel derived from red/blue balance
    rb_ref = 0.52 * r + 0.48 * b
    rb_max = np.maximum(r, b)
    edge_boost = np.clip(1.0 - alpha_01, 0.0, 1.0)
    # Tighter ceiling along edges and exposed skin/hands; preserves natural neutral tones inside
    spill_limit = rb_ref * (0.78 + 0.22 * edge_boost) + rb_max * (0.22 * (1.0 - edge_boost))

    excess = np.maximum(0.0, g - spill_limit) * strength
    g_clean = np.clip(g - excess, 0.0, 1.0)
    # Warm/neutral luminance recovery so despilled hands/sleeves keep natural skin/fabric warmth
    r_clean = np.clip(r + excess * 0.24, 0.0, 1.0)
    b_clean = np.clip(b + excess * 0.09, 0.0, 1.0)
    despilled = np.stack([r_clean, g_clean, b_clean], axis=-1).astype(np.float32)

    # Pro VFX edge color decontamination (Keylight/DeltaKeyer style):
    # Extrapolate pure interior skin/fabric RGB outward across semi-transparent edge pixels using a
    # tight 5x5 kernel so 1-2px boundaries stay razor-sharp with zero green fringe or blur.
    core = (alpha_01 > 0.90).astype(np.float32)
    core_blur = cv2.GaussianBlur(core, (5, 5), 0)
    valid_ext = core_blur > 0.05
    if np.any(valid_ext):
        inv_w = np.where(valid_ext, 1.0 / np.maximum(core_blur, 1e-4), 0.0)
        fg_ext = np.empty_like(despilled)
        for ch in range(3):
            fg_ext[..., ch] = cv2.GaussianBlur(despilled[..., ch] * core, (5, 5), 0) * inv_w
        edge_blend = (
            np.clip((0.92 - alpha_01) / 0.80, 0.0, 0.88)
            * (alpha_01 > 0.01).astype(np.float32)
            * valid_ext.astype(np.float32)
        )[..., None]
        despilled = despilled * (1.0 - edge_blend) + fg_ext * edge_blend

    return np.clip(despilled, 0.0, 1.0).astype(np.float32)


def _fast_guided_filter_gray(
    guide_gray: np.ndarray,
    src: np.ndarray,
    radius: int = 3,
    eps: float = 1.2e-3,
) -> np.ndarray:
    """Edge-preserving fast guided filter (He et al.) snapping soft neural alpha to crisp RGB edges."""
    k = (2 * radius + 1, 2 * radius + 1)
    mean_i = cv2.boxFilter(guide_gray, cv2.CV_32F, k)
    mean_p = cv2.boxFilter(src, cv2.CV_32F, k)
    corr_i = cv2.boxFilter(guide_gray * guide_gray, cv2.CV_32F, k)
    corr_ip = cv2.boxFilter(guide_gray * src, cv2.CV_32F, k)
    var_i = corr_i - mean_i * mean_i
    cov_ip = corr_ip - mean_i * mean_p
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    mean_a = cv2.boxFilter(a, cv2.CV_32F, k)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, k)
    return np.clip(mean_a * guide_gray + mean_b, 0.0, 1.0).astype(np.float32)


def refine_greenscreen_alpha(
    rvm_alpha: np.ndarray,
    rec709_rgb_01: np.ndarray,
    is_green_screen: bool = True,
) -> np.ndarray:
    """Refine RVM neural alpha: protect dark olive jacket sleeves, knock out trapped green gaps & finger fringes."""
    alpha = np.clip(rvm_alpha, 0.0, 1.0).astype(np.float32)
    h, w = alpha.shape[:2]

    r = rec709_rgb_01[..., 0]
    g = rec709_rgb_01[..., 1]
    b = rec709_rgb_01[..., 2]
    green_dom = g - np.maximum(r, b)
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b

    # 1. Pure green-screen chroma knockout: eliminates trapped bright-green triangles inside cupped
    #    fingers or between arms/torso that RVM occasionally leaves semi-opaque (never hits dark olive jacket!)
    if is_green_screen:
        pure_gs = (g > 0.22) & (green_dom > 0.068)
        gs_kill = np.clip((green_dom - 0.058) * 9.5, 0.0, 1.0)
        alpha = np.where(pure_gs, alpha * (1.0 - gs_kill), alpha)

    # 2. Border flood-fill: in the upper frame any alpha < 0.25 seeds background (handles dark studio corners);
    #    in the lower torso/sleeve region on green-screen shoots, ONLY lit green-screen pixels seed background
    #    so pitch-black shadow puffer sleeves touching the left/right border NEVER enter bg_seed!
    y_grid = np.arange(h)[:, None]
    lower_half = y_grid > int(h * 0.48)
    if is_green_screen:
        bg_seed = (
            ((~lower_half) & (alpha < 0.25))
            | (lower_half & (alpha < 0.35) & (g > 0.16) & (green_dom > 0.015))
        ).astype(np.uint8)
    else:
        bg_seed = (alpha < 0.25).astype(np.uint8)

    flood = bg_seed.copy()
    mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    for x in range(w):
        if flood[0, x] == 1:
            cv2.floodFill(flood, mask, (x, 0), 2)
    for y in range(h):
        if flood[y, 0] == 1:
            cv2.floodFill(flood, mask, (0, y), 2)
        if flood[y, w - 1] == 1:
            cv2.floodFill(flood, mask, (w - 1, y), 2)

    is_true_bg = flood == 2
    interior_fg = (~is_true_bg).astype(np.uint8)
    # Keep only non-background regions connected to confident neural foreground (alpha > 0.5)
    # so isolated dark studio props near borders never turn opaque while dark sleeves attached to torso do.
    num_labels, labels = cv2.connectedComponents(interior_fg, connectivity=8)
    confident_fg = alpha > 0.5
    connected_fg = np.zeros((h, w), dtype=np.uint8)
    for lbl in range(1, num_labels):
        comp = labels == lbl
        if np.any(comp & confident_fg):
            connected_fg[comp] = 1

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    deep_interior = cv2.erode(connected_fg, kernel, iterations=1)

    is_bright_greenscreen = (g > 0.22) & (green_dom > 0.050)
    # Protect dark non-green jacket/torso pixels attached to the subject even if RVM drops raw alpha to 0.0
    safe_interior = (deep_interior > 0) & (~is_bright_greenscreen)
    dark_jacket_border = (
        (connected_fg > 0)
        & (~is_bright_greenscreen)
        & (luma < 0.32)
        & (green_dom < 0.015)
        & lower_half
    )
    alpha = np.where(safe_interior | dark_jacket_border, np.maximum(alpha, 1.0), alpha)

    if is_green_screen:
        # Tightly choke remaining 1-2px green-contaminated motion-blur rim halos around fingers, arms & dreads
        edge_zone = (
            (~safe_interior)
            & (~dark_jacket_border)
            & (alpha > 0.01)
            & (alpha < 0.90)
            & (g > 0.17)
            & (green_dom > 0.015)
        )
        suppression = np.clip((green_dom - 0.015) * 8.0, 0.0, 0.98)
        alpha = np.where(edge_zone, alpha * (1.0 - suppression), alpha)

        # Edge-preserving guided filter snaps soft neural alpha directly onto crisp high-res RGB edges
        guide = np.clip(luma * 0.60 + np.clip(green_dom * 3.5, 0.0, 1.0) * 0.40, 0.0, 1.0).astype(
            np.float32
        )
        guided = _fast_guided_filter_gray(guide, alpha, radius=3, eps=1.2e-3)
        edge_band = (alpha > 0.01) & (alpha < 0.99)
        eb_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        eb_dilated = cv2.dilate(edge_band.astype(np.uint8), eb_kernel) > 0
        alpha = np.where(eb_dilated & (~safe_interior) & (~dark_jacket_border), 0.25 * alpha + 0.75 * guided, alpha)

        # Crisp optical matte contrast tightening (Nuke Clip Black/White 0.16..0.86 + smoothstep)
        # Converts wide 4-5px fuzzy neural feather into a clean 1-1.5px camera-sharp anti-aliased edge.
        alpha = np.clip((alpha - 0.16) / (0.86 - 0.16), 0.0, 1.0).astype(np.float32)
        alpha = (alpha * alpha * (3.0 - 2.0 * alpha)).astype(np.float32)

    alpha = np.where(alpha < 0.03, 0.0, alpha)
    alpha = np.where(alpha > 0.97, 1.0, alpha)
    return alpha.astype(np.float32)


def composite_frame_with_light_wrap(
    fg_despilled_rgb_01: np.ndarray,
    alpha_01: np.ndarray,
    bg_rgb_01: np.ndarray,
    light_wrap_strength: float = 0.10,
    light_wrap_blur_px: int = 11,
) -> np.ndarray:
    """Composite despilled Rec.709 foreground onto Rec.709 background with restrained crisp edge light-wrap."""
    if bg_rgb_01.shape[:2] != fg_despilled_rgb_01.shape[:2]:
        bg_rgb_01 = cv2.resize(
            bg_rgb_01,
            (fg_despilled_rgb_01.shape[1], fg_despilled_rgb_01.shape[0]),
            interpolation=cv2.INTER_AREA,
        )

    a = alpha_01[..., None] if alpha_01.ndim == 2 else alpha_01
    fg = fg_despilled_rgb_01

    # Subtle, tight light-wrap (capped at 0.09, small blur radius) so silhouettes stay crisp instead of hazy
    eff_wrap = min(light_wrap_strength * 0.40, 0.09)
    if eff_wrap > 0.001:
        h = fg.shape[0]
        k = min(light_wrap_blur_px, 11) | 1
        bg_blur = cv2.GaussianBlur(bg_rgb_01, (k, k), 0)
        inv_alpha_blur = cv2.GaussianBlur(1.0 - alpha_01, (k, k), 0)
        # Vertical taper: subtle wrap around head/hair/hood (top 58%), tapering to 0 on lower sleeves
        y_taper = np.clip((0.72 - np.linspace(0.0, 1.0, h, dtype=np.float32)) / 0.25, 0.0, 1.0)[:, None]
        wrap_mask = np.clip(alpha_01 * inv_alpha_blur * 1.5 * y_taper, 0.0, 1.0)[..., None]
        fg_wrapped = np.clip(
            fg + (bg_blur * wrap_mask * eff_wrap) * (1.0 - fg * 0.55),
            0.0,
            1.0,
        )
    else:
        fg_wrapped = fg

    out = fg_wrapped * a + bg_rgb_01 * (1.0 - a)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _create_rvm_session(model_path: Path):
    import onnxruntime as ort

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # CPUExecutionProvider on Apple Silicon uses optimized Accelerate/NEON and handles
    # RVM's dynamic recurrent tensor shapes reliably without CoreML shape recompilation stalls.
    providers = ["CPUExecutionProvider"]
    avail = ort.get_available_providers()
    if "CUDAExecutionProvider" in avail:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ort.InferenceSession(str(model_path), sess_options=sess_opts, providers=providers)


def extract_video_matte(
    *,
    input_video_path: Path,
    output_dir: Path,
    models_dir: Path,
    target_height: int = 960,
    is_log_profile: bool = True,
    is_green_screen: bool = True,
    despill_strength: float = 0.92,
) -> CachedMatteArtifacts:
    """Run temporal RVM matting + S-Log3 normalization + green despill over a video clip.

    Writes:
      - `alpha.mp4` (grayscale 8-bit matte, CRF 14)
      - `fg_despilled.mp4` (Rec.709 normalized + despilled foreground, CRF 16)
      - `mid_alpha.png` & `mid_fg.png` (exact ~35% representative frame for instant gallery previews)
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    alpha_mp4 = output_dir / "alpha.mp4"
    fg_mp4 = output_dir / "fg_despilled.mp4"
    mid_alpha_png = output_dir / "mid_alpha.png"
    mid_fg_png = output_dir / "mid_fg.png"

    cap = cv2.VideoCapture(str(input_video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for matting: {input_video_path}")

    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    # Scale preserving aspect ratio with even dimensions
    if src_h > target_height:
        scale = target_height / float(src_h)
        out_w = (int(round(src_w * scale)) // 2) * 2
        out_h = (target_height // 2) * 2
    else:
        out_w = (src_w // 2) * 2
        out_h = (src_h // 2) * 2

    if (
        alpha_mp4.exists()
        and fg_mp4.exists()
        and mid_alpha_png.exists()
        and mid_fg_png.exists()
        and alpha_mp4.stat().st_size > 10_000
    ):
        cap.release()
        return CachedMatteArtifacts(
            matte_key_prefix=output_dir.name,
            alpha_video_path=alpha_mp4,
            fg_despilled_path=fg_mp4,
            mid_alpha_png=mid_alpha_png,
            mid_fg_png=mid_fg_png,
            width=out_w,
            height=out_h,
            fps=fps,
            frame_count=total_frames,
        )

    model_path = ensure_rvm_model(models_dir)
    sess = _create_rvm_session(model_path)

    # Downsample ratio tuned for crisp hair/dreadlock/finger detail at native 720x1280
    ds_ratio = np.array([0.40 if out_h <= 1280 else 0.30], dtype=np.float32)
    rec = [np.zeros((1, 1, 1, 1), dtype=np.float32) for _ in range(4)]

    # Stream raw frames directly into FFmpeg encoders (fast, tiny memory footprint, browser-safe H.264)
    fg_proc = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{out_w}x{out_h}",
            "-r",
            f"{fps:.4f}",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(fg_mp4),
        ],
        stdin=subprocess.PIPE,
    )
    alpha_proc = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-s",
            f"{out_w}x{out_h}",
            "-r",
            f"{fps:.4f}",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(alpha_mp4),
        ],
        stdin=subprocess.PIPE,
    )

    mid_idx = max(1, int(total_frames * 0.35)) if total_frames > 10 else 0
    saved_mid = False
    idx = 0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if bgr.shape[1] != out_w or bgr.shape[0] != out_h:
                bgr = cv2.resize(bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            rec709 = slog3_to_neutral_rec709(rgb) if is_log_profile else rgb

            # Feed normalized Rec.709 frame to RVM so dark hair/shadows have crisp contrast
            src_tensor = np.transpose(rec709, (2, 0, 1))[None, ...]
            fgr_out, pha_out, rec[0], rec[1], rec[2], rec[3] = sess.run(
                None,
                {
                    "src": src_tensor,
                    "r1i": rec[0],
                    "r2i": rec[1],
                    "r3i": rec[2],
                    "r4i": rec[3],
                    "downsample_ratio": ds_ratio,
                },
            )
            del fgr_out
            raw_alpha = pha_out[0, 0]
            alpha = refine_greenscreen_alpha(raw_alpha, rec709, is_green_screen=is_green_screen)
            fg_clean = (
                suppress_green_spill(rec709, alpha, strength=despill_strength)
                if is_green_screen
                else rec709
            )

            fg_u8 = np.clip(fg_clean * 255.0 + 0.5, 0, 255).astype(np.uint8)
            alpha_u8 = np.clip(alpha * 255.0 + 0.5, 0, 255).astype(np.uint8)

            assert fg_proc.stdin is not None and alpha_proc.stdin is not None
            fg_proc.stdin.write(fg_u8.tobytes())
            alpha_proc.stdin.write(alpha_u8.tobytes())

            if not saved_mid and idx >= mid_idx:
                cv2.imwrite(str(mid_fg_png), cv2.cvtColor(fg_u8, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(mid_alpha_png), alpha_u8)
                saved_mid = True
            idx += 1
    finally:
        cap.release()
        if fg_proc.stdin:
            fg_proc.stdin.close()
        if alpha_proc.stdin:
            alpha_proc.stdin.close()
        fg_rc = fg_proc.wait()
        alpha_rc = alpha_proc.wait()
        if fg_rc != 0 or alpha_rc != 0:
            raise RuntimeError(f"FFmpeg matte encoding failed (fg={fg_rc}, alpha={alpha_rc})")

    return CachedMatteArtifacts(
        matte_key_prefix=output_dir.name,
        alpha_video_path=alpha_mp4,
        fg_despilled_path=fg_mp4,
        mid_alpha_png=mid_alpha_png,
        mid_fg_png=mid_fg_png,
        width=out_w,
        height=out_h,
        fps=fps,
        frame_count=idx,
    )


def composite_matte_on_background_video(
    *,
    fg_despilled_mp4: Path,
    alpha_mp4: Path,
    background_path: Path,
    audio_source_mp4: Path | None,
    output_mp4: Path,
    light_wrap_strength: float = 0.22,
    subtle_motion: bool = False,
) -> Path:
    """Composite cached `(fg_despilled.mp4, alpha.mp4)` onto a 2D image or looping video set.

    Applies ambient background edge light-wrap and optional gentle camera-drift parallax on 2D
    still backgrounds so sets feel alive, then muxes the locked audio track from `audio_source_mp4`.
    """
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    cap_fg = cv2.VideoCapture(str(fg_despilled_mp4))
    cap_a = cv2.VideoCapture(str(alpha_mp4))
    if not cap_fg.isOpened() or not cap_a.isOpened():
        raise RuntimeError("Could not open cached matte videos for compositing.")

    w = int(cap_fg.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap_fg.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap_fg.get(cv2.CAP_PROP_FPS) or 25.0)
    total_frames = max(1, int(cap_fg.get(cv2.CAP_PROP_FRAME_COUNT) or 1))

    is_bg_video = background_path.suffix.lower() in {".mp4", ".mov", ".mkv", ".webm"}
    bg_cap = cv2.VideoCapture(str(background_path)) if is_bg_video else None
    bg_still_large: np.ndarray | None = None
    if not is_bg_video:
        bg_bgr = cv2.imread(str(background_path), cv2.IMREAD_COLOR)
        if bg_bgr is None:
            raise RuntimeError(f"Could not read background image: {background_path}")
        bg_rgb = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        # Overscan 6% when subtle_motion=True so smooth zoom/pan drift never reveals borders
        overscan = 1.06 if subtle_motion else 1.0
        tw = int(round(w * overscan))
        th = int(round(h * overscan))
        # Center-crop to exact target aspect ratio before scaling
        src_h, src_w = bg_rgb.shape[:2]
        target_ar = tw / float(th)
        src_ar = src_w / float(src_h)
        if src_ar > target_ar:
            new_w = int(round(src_h * target_ar))
            x0 = max(0, (src_w - new_w) // 2)
            bg_rgb = bg_rgb[:, x0 : x0 + new_w]
        else:
            new_h = int(round(src_w / target_ar))
            y0 = max(0, (src_h - new_h) // 2)
            bg_rgb = bg_rgb[y0 : y0 + new_h, :]
        bg_still_large = cv2.resize(bg_rgb, (tw, th), interpolation=cv2.INTER_AREA)

    tmp_video = output_mp4.with_suffix(".video_only.mp4")
    enc_proc = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            f"{fps:.4f}",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(tmp_video),
        ],
        stdin=subprocess.PIPE,
    )

    frame_idx = 0
    try:
        while True:
            ok1, fg_bgr = cap_fg.read()
            ok2, a_bgr = cap_a.read()
            if not ok1 or not ok2:
                break
            fg_rgb = cv2.cvtColor(fg_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            alpha = a_bgr[..., 0].astype(np.float32) / 255.0

            if is_bg_video and bg_cap is not None:
                ok_bg, bg_bgr = bg_cap.read()
                if not ok_bg:
                    bg_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok_bg, bg_bgr = bg_cap.read()
                if not ok_bg or bg_bgr is None:
                    bg_frame = np.zeros_like(fg_rgb)
                else:
                    bg_frame = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            else:
                assert bg_still_large is not None
                if subtle_motion:
                    # Smooth sinusoidal micro-drift (cinematic slow handheld breathing)
                    t_norm = frame_idx / float(max(total_frames - 1, 1))
                    lh, lw = bg_still_large.shape[:2]
                    max_dx = max(1, lw - w)
                    max_dy = max(1, lh - h)
                    dx = int(round((0.5 + 0.45 * np.sin(t_norm * np.pi)) * max_dx))
                    dy = int(round((0.5 + 0.35 * np.cos(t_norm * np.pi * 0.8)) * max_dy))
                    dx = max(0, min(dx, lw - w))
                    dy = max(0, min(dy, lh - h))
                    bg_frame = bg_still_large[dy : dy + h, dx : dx + w]
                else:
                    bg_frame = bg_still_large

            comp = composite_frame_with_light_wrap(
                fg_rgb,
                alpha,
                bg_frame,
                light_wrap_strength=light_wrap_strength,
            )
            out_u8 = np.clip(comp * 255.0 + 0.5, 0, 255).astype(np.uint8)
            assert enc_proc.stdin is not None
            enc_proc.stdin.write(out_u8.tobytes())
            frame_idx += 1
    finally:
        cap_fg.release()
        cap_a.release()
        if bg_cap is not None:
            bg_cap.release()
        if enc_proc.stdin:
            enc_proc.stdin.close()
        rc = enc_proc.wait()
        if rc != 0:
            raise RuntimeError(f"FFmpeg composite encoding failed (rc={rc})")

    # Mux audio back from upstream Stage 3 preview if present
    if audio_source_mp4 is not None and audio_source_mp4.exists():
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(tmp_video),
                "-i",
                str(audio_source_mp4),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0?",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "256k",
                "-shortest",
                "-movflags",
                "+faststart",
                str(output_mp4),
            ],
            check=True,
            capture_output=True,
        )
        tmp_video.unlink(missing_ok=True)
    else:
        tmp_video.replace(output_mp4)
    return output_mp4


def composite_still_preview(
    *,
    mid_fg_png: Path,
    mid_alpha_png: Path,
    background_image_path: Path,
    out_jpg: Path,
    target_size: tuple[int, int] = (360, 640),
    light_wrap_strength: float = 0.22,
) -> Path:
    """Composite a single cached matted frame onto a 2D background for instant Set Gallery cards."""
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    fg_bgr = cv2.imread(str(mid_fg_png), cv2.IMREAD_COLOR)
    a_gray = cv2.imread(str(mid_alpha_png), cv2.IMREAD_GRAYSCALE)
    bg_bgr = cv2.imread(str(background_image_path), cv2.IMREAD_COLOR)
    if fg_bgr is None or a_gray is None or bg_bgr is None:
        raise RuntimeError("Missing foreground, alpha, or background image for still composite.")

    tw, th = target_size
    fg_rgb = cv2.cvtColor(cv2.resize(fg_bgr, (tw, th), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    alpha = cv2.resize(a_gray, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

    # Aspect-fill background crop
    bh, bw = bg_bgr.shape[:2]
    target_ar = tw / float(th)
    src_ar = bw / float(bh)
    if src_ar > target_ar:
        nw = int(round(bh * target_ar))
        x0 = max(0, (bw - nw) // 2)
        bg_bgr = bg_bgr[:, x0 : x0 + nw]
    else:
        nh = int(round(bw / target_ar))
        y0 = max(0, (bh - nh) // 2)
        bg_bgr = bg_bgr[y0 : y0 + nh, :]
    bg_rgb = cv2.cvtColor(cv2.resize(bg_bgr, (tw, th), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    comp = composite_frame_with_light_wrap(
        fg_rgb,
        alpha,
        bg_rgb,
        light_wrap_strength=light_wrap_strength,
        light_wrap_blur_px=15,
    )
    out_bgr = cv2.cvtColor(np.clip(comp * 255.0 + 0.5, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(out_jpg), out_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return out_jpg
