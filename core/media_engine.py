"""Programmatic FFmpeg/FFprobe media engine & deterministic signal diagnostics."""

from __future__ import annotations

import json
import math
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from core.schemas import ClipSignalMetrics, ClipTechnicalMetadata


class MediaEngineError(RuntimeError):
    """Raised when an FFmpeg/FFprobe subprocess fails."""


def _run_cmd(cmd: list[str]) -> subprocess.CompletedProcess[bytes]:
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise MediaEngineError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{stderr}")
    return proc


def _aspect_ratio_label(width: int, height: int) -> str:
    if width <= 0 or height <= 0:
        return "unknown"
    ratio = width / height
    known = [
        (16 / 9, "16:9"),
        (9 / 16, "9:16"),
        (4 / 5, "4:5"),
        (1.0, "1:1"),
        (2.39, "2.39:1"),
    ]
    for target, label in known:
        if abs(ratio - target) < 0.05:
            return label
    g = math.gcd(width, height)
    return f"{width // g}:{height // g}"


def probe_media(path: Path) -> ClipTechnicalMetadata:
    """Inspect video/audio file technical parameters using ffprobe."""
    proc = _run_cmd(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ]
    )
    info = json.loads(proc.stdout.decode("utf-8"))
    streams = info.get("streams", [])
    fmt = info.get("format", {})

    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    duration_sec = float(fmt.get("duration") or (v_stream or a_stream or {}).get("duration") or 0.0)
    duration_ms = int(round(duration_sec * 1000))

    width = int(v_stream.get("width", 0)) if v_stream else 0
    height = int(v_stream.get("height", 0)) if v_stream else 0

    # Respect displaymatrix rotation metadata (e.g. Sony cameras shooting 9:16 vertically)
    if v_stream:
        rotation = 0
        for sd in v_stream.get("side_data_list") or []:
            if "rotation" in sd:
                try:
                    rotation = int(round(float(sd["rotation"])))
                except (TypeError, ValueError):
                    rotation = 0
                break
        if rotation == 0 and isinstance(v_stream.get("tags"), dict) and "rotate" in v_stream["tags"]:
            try:
                rotation = int(round(float(v_stream["tags"]["rotate"])))
            except (TypeError, ValueError):
                rotation = 0
        if abs(rotation) % 180 == 90:
            width, height = height, width

    fps = 0.0
    if v_stream:
        rate_str = v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate") or "0/1"
        try:
            frac = Fraction(rate_str)
            fps = float(frac) if frac.denominator else 0.0
        except (ValueError, ZeroDivisionError):
            fps = 0.0

    audio_sr = int(a_stream["sample_rate"]) if (a_stream and a_stream.get("sample_rate")) else None
    return ClipTechnicalMetadata(
        duration_ms=duration_ms,
        width=width,
        height=height,
        fps=round(fps, 3),
        video_codec=str(v_stream.get("codec_name", "none")) if v_stream else "none",
        audio_codec=str(a_stream.get("codec_name")) if a_stream else None,
        audio_sample_rate=audio_sr,
        has_audio=a_stream is not None,
        is_4k=(max(width, height) >= 3840),
        aspect_ratio=_aspect_ratio_label(width, height),
    )


def extract_audio_wav(
    media_path: Path,
    output_wav: Path,
    sample_rate: int = 16000,
    mono: bool = True,
) -> Path:
    """Extract PCM 16-bit WAV audio from any video or audio file via FFmpeg."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    channels = "1" if mono else "2"
    _run_cmd(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(media_path),
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            channels,
            str(output_wav),
        ]
    )
    return output_wav


def extract_vocal_bandpass_wav(
    media_path: Path,
    output_wav: Path,
    sample_rate: int = 16000,
    low_hz: int = 300,
    high_hz: int = 3000,
) -> Path:
    """Extract vocal-focused 16kHz mono WAV (300Hz-3000Hz bandpass + dynamic norm) for sharper Whisper alignment."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    af = f"highpass=f={low_hz},lowpass=f={high_hz},dynaudnorm=f=150:g=15"
    _run_cmd(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(media_path),
            "-vn",
            "-af",
            af,
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            str(output_wav),
        ]
    )
    return output_wav


def load_wav_mono_float(wav_path: Path) -> tuple[int, np.ndarray]:
    """Load a WAV file into float32 mono waveform in [-1.0, 1.0]."""
    sr, data = wavfile.read(str(wav_path))
    if data.ndim > 1:
        data = data.mean(axis=1)
    if np.issubdtype(data.dtype, np.integer):
        max_val = float(np.iinfo(data.dtype).max)
        samples = data.astype(np.float32) / max_val
    else:
        samples = data.astype(np.float32)
    return int(sr), samples


def transcode_proxy(
    video_path: Path,
    output_mp4: Path,
    height_px: int = 360,
    crf: int = 28,
) -> Path:
    """Create a lightweight H.264/AAC proxy clip for Gemini vision tagging & dashboard scrubbing."""
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    # Keep dimensions divisible by 2 for yuv420p compatibility
    scale_filter = f"scale=-2:'min({height_px},ih)'"
    _run_cmd(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(video_path),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0?",
            "-vf",
            scale_filter,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "96k",
            "-movflags",
            "+faststart",
            str(output_mp4),
        ]
    )
    return output_mp4


def extract_keyframes(
    video_path: Path,
    output_dir: Path,
    max_frames: int = 8,
    width_px: int = 640,
) -> list[Path]:
    """Sample evenly spaced JPEG keyframes across a video clip using fast input-seeking."""
    output_dir.mkdir(parents=True, exist_ok=True)
    meta = probe_media(video_path)
    duration_sec = max(meta.duration_ms / 1000.0, 0.2)
    count = max(1, min(max_frames, int(math.ceil(duration_sec))))
    paths: list[Path] = []
    for idx in range(count):
        # Seek cleanly inside (5% .. 95%) of clip duration to avoid black head/tail frames
        frac = (idx + 0.5) / count
        ts_sec = max(0.0, min(duration_sec - 0.05, frac * duration_sec))
        out_jpg = output_dir / f"frame_{idx + 1:03d}.jpg"
        _run_cmd(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-ss",
                f"{ts_sec:.3f}",
                "-i",
                str(video_path),
                "-map",
                "0:v:0",
                "-vf",
                f"scale={width_px}:-2",
                "-frames:v",
                "1",
                "-q:v",
                "4",
                str(out_jpg),
            ]
        )
        if out_jpg.exists():
            paths.append(out_jpg)
    return paths


def compute_clip_signal_metrics(
    video_path: Path,
    sample_count: int = 6,
    sample_width: int = 160,
    sample_height: int = 90,
) -> ClipSignalMetrics:
    """Compute fast deterministic luma, sharpness, S-Log profile, and chroma-green diagnostics.

    Uses fast input-seeking across `sample_count` timestamps and hue/ratio green detection
    calibrated for BOTH Rec.709 and flat camera log profiles (e.g. Sony S-Log3).
    """
    meta = probe_media(video_path)
    if meta.width == 0 or meta.height == 0:
        return ClipSignalMetrics()

    duration_sec = max(meta.duration_ms / 1000.0, 0.2)
    count = max(1, min(sample_count, int(math.ceil(duration_sec * 2))))
    frame_bytes = sample_width * sample_height * 3
    raw_chunks: list[bytes] = []

    for idx in range(count):
        ts_sec = max(0.0, min(duration_sec - 0.05, ((idx + 0.5) / count) * duration_sec))
        proc = _run_cmd(
            [
                "ffmpeg",
                "-v",
                "error",
                "-ss",
                f"{ts_sec:.3f}",
                "-i",
                str(video_path),
                "-map",
                "0:v:0",
                "-vf",
                f"scale={sample_width}:{sample_height}",
                "-frames:v",
                "1",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ]
        )
        if len(proc.stdout) >= frame_bytes:
            raw_chunks.append(proc.stdout[:frame_bytes])

    total_frames = len(raw_chunks)
    if total_frames == 0:
        return ClipSignalMetrics()

    frames = np.frombuffer(b"".join(raw_chunks), dtype=np.uint8).reshape(
        (total_frames, sample_height, sample_width, 3)
    )
    rgb = frames.astype(np.float32)

    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b

    avg_luma = float(np.mean(luma))
    clipped_highlights = float(np.mean(luma >= 245.0))
    crushed_blacks = float(np.mean(luma <= 10.0))

    # Flat log profile heuristic (S-Log3 / C-Log / V-Log): virtually zero crushed blacks or clipped
    # highlights combined with low overall luma spread & muted saturation
    p5, p95 = np.percentile(luma, [5, 95])
    chroma_spread = np.max(rgb, axis=-1) - np.min(rgb, axis=-1)
    is_log_profile = bool(
        clipped_highlights < 0.005
        and crushed_blacks < 0.005
        and (p95 - p5) < 135.0
        and float(np.mean(chroma_spread)) < 45.0
    )

    # Gradient-variance sharpness proxy on luma
    gx = np.diff(luma, axis=2)
    gy = np.diff(luma, axis=1)
    sharpness = float(0.5 * (np.var(gx) + np.var(gy)))

    # Log-aware chroma-key green detection:
    # In S-Log3, studio green screens sit around G=80-130 with G - max(R,B) ~ 10-25 and G/max(R,B) >= 1.10.
    max_rb = np.maximum(r, b)
    if is_log_profile:
        green_mask = (
            (g >= 45.0)
            & (g <= 235.0)
            & ((g - max_rb) >= 8.0)
            & (g / (max_rb + 1.0) >= 1.10)
        )
    else:
        green_mask = (
            (g >= 60.0)
            & ((g - max_rb) >= 22.0)
            & (g / (max_rb + 1.0) >= 1.20)
        )
    green_ratio = float(np.mean(green_mask))

    green_uniformity = 0.0
    if green_ratio >= 0.05:
        green_luma = luma[green_mask]
        std_luma = float(np.std(green_luma))
        green_uniformity = float(np.clip(1.0 - (std_luma / 65.0), 0.0, 1.0))

    # >= 20% chroma-green frame coverage indicates a green-screen backdrop
    auto_gs = green_ratio >= 0.20

    return ClipSignalMetrics(
        sampled_frames=int(total_frames),
        avg_luma=round(avg_luma, 2),
        clipped_highlights_ratio=round(clipped_highlights, 4),
        crushed_blacks_ratio=round(crushed_blacks, 4),
        sharpness_score=round(sharpness, 2),
        green_chroma_ratio=round(green_ratio, 4),
        green_uniformity_score=round(green_uniformity, 4),
        auto_green_screen_detected=auto_gs,
        is_log_profile=is_log_profile,
    )
