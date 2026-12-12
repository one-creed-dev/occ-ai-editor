"""Shared pytest fixtures generating synthetic audio & video test media via NumPy + FFmpeg."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from core.config import OCCSettings


def write_wav_pcm16(path: Path, samples: np.ndarray, sr: int = 16000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    wavfile.write(str(path), sr, pcm)
    return path


def synthesize_rich_track(duration_sec: float = 10.0, sr: int = 16000, seed: int = 42) -> np.ndarray:
    """Synthesize a deterministic broadband percussive + melodic track for realistic sync & BPM tests."""
    rng = np.random.default_rng(seed)
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float32) / sr

    # 120 BPM drum transient bursts (every 0.5s) with unique broadband texture per beat
    signal = np.zeros(n, dtype=np.float32)
    beat_step = int(0.5 * sr)
    for beat_idx, start in enumerate(range(0, n, beat_step)):
        burst_len = min(int(0.14 * sr), n - start)
        env = np.exp(-np.linspace(0.0, 6.0, burst_len, dtype=np.float32))
        noise_burst = rng.normal(0.0, 1.0, burst_len).astype(np.float32)
        pitch = 320.0 + (beat_idx % 7) * 85.0
        tone = np.sin(2.0 * np.pi * pitch * np.arange(burst_len, dtype=np.float32) / sr)
        signal[start : start + burst_len] += 0.55 * env * (0.65 * noise_burst + 0.35 * tone)

    # Continuous non-repeating vocal-band modulation so every timestamp slice is uniquely identifiable
    vocal_band = rng.normal(0.0, 0.25, n).astype(np.float32)
    mod = 0.5 + 0.5 * np.sin(2.0 * np.pi * 1.37 * t + 0.4 * np.sin(2.0 * np.pi * 0.29 * t))
    signal += vocal_band * mod
    signal /= float(np.max(np.abs(signal)) + 1e-6)
    return (0.85 * signal).astype(np.float32)


def mux_synthetic_video(
    output_mp4: Path,
    audio_wav: Path,
    *,
    duration_sec: float,
    green_screen: bool = True,
    width: int = 640,
    height: int = 360,
    fps: int = 24,
) -> Path:
    """Generate a real H.264/AAC MP4 clip using FFmpeg (either studio green-screen or dark street B-roll)."""
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    if green_screen:
        # Vivid uniform chroma-green backdrop with a centered dark silhouette representing Tex
        vf = (
            f"color=c=0x16B83E:s={width}x{height}:r={fps}:d={duration_sec:.3f},"
            f"drawbox=x={width // 3}:y={height // 5}:w={width // 3}:h={int(height * 0.8)}:color=0x222024@1.0:t=fill"
        )
    else:
        # Low-key urban concrete palette (no green screen)
        vf = (
            f"color=c=0x2B2F36:s={width}x{height}:r={fps}:d={duration_sec:.3f},"
            f"drawbox=x=40:y=40:w=180:h=120:color=0x9C6B3B@1.0:t=fill"
        )

    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        vf,
        "-i",
        str(audio_wav),
        "-shortest",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        str(output_mp4),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return output_mp4


@pytest.fixture
def local_settings(tmp_path: Path) -> OCCSettings:
    """Isolated local workspace settings with offline_no_llm enabled for deterministic tests."""
    return OCCSettings(
        OCC_STORAGE_MODE="local",
        OCC_WORKSPACE_DIR=tmp_path / ".occ_workspace",
        OCC_OFFLINE_NO_LLM=True,
        GCP_PROJECT_ID="occ-ai-517417",
    )


@pytest.fixture
def synthetic_master_track(tmp_path: Path) -> tuple[Path, np.ndarray, int]:
    sr = 16000
    samples = synthesize_rich_track(duration_sec=10.0, sr=sr, seed=101)
    wav_path = write_wav_pcm16(tmp_path / "tex_ready_or_not_master.wav", samples, sr=sr)
    return wav_path, samples, sr
