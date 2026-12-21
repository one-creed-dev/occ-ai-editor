"""Proving Runner for sync_audio: Audio DSP, Stem Separation, and Beat Tracking."""

import subprocess
from pathlib import Path

import librosa
import numpy as np
from PIL import Image, ImageDraw


def run_proving_challenge(*, challenge: dict, work_dir: Path, workshop_assets: dict, gemini=None) -> dict:
    """Execute the sync_audio proving challenge: percussive isolation, beat tracking, and waveform rendering."""
    audio_path = workshop_assets.get("sample_audio")
    if not audio_path or not Path(audio_path).exists():
        raise FileNotFoundError(f"sample_audio not found at {audio_path}")

    work_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Load real audio
    y, sr = librosa.load(audio_path, sr=None, mono=True)
    
    # 2. Stem Separation (Demucs)
    separation_method = "demucs"
    demucs_out = work_dir / "htdemucs" / Path(audio_path).stem
    drums_path = demucs_out / "drums.wav"
    
    try:
        subprocess.run(
            ["python3.11", "-m", "demucs", "--two-stems=drums", "-n", "htdemucs", "-d", "cuda", "-o", str(work_dir), str(audio_path)],
            check=True, capture_output=True
        )
    except Exception:
        try:
            subprocess.run(
                ["python3.11", "-m", "demucs", "--two-stems=drums", "-n", "htdemucs", "-d", "cpu", "-o", str(work_dir), str(audio_path)],
                check=True, capture_output=True
            )
        except Exception as e:
            raise RuntimeError(f"Demucs failed: {e}") from e

    if not drums_path.exists():
        raise FileNotFoundError(f"Demucs failed to produce drums.wav at {drums_path}")

    import soundfile as sf
    y_drums, sr_drums = sf.read(drums_path)
    if y_drums.ndim > 1:
        y_drums = y_drums.mean(axis=1)
    percussive_stem = y_drums
    
    # 3. Beat tracking on the isolated percussive stem
    onset_env = librosa.onset.onset_strength(y=percussive_stem, sr=sr_drums)
    bpm_raw, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr_drums)
    bpm = float(bpm_raw[0]) if isinstance(bpm_raw, np.ndarray) else float(bpm_raw)
    beat_times = librosa.frames_to_time(beat_frames, sr=sr_drums)
    
    # 4. Render crisp dark-theme high-res waveform + vertical gold beat-marker chart
    img_w, img_h = 1920, 400
    img = Image.new("RGB", (img_w, img_h), color=(15, 18, 25))
    draw = ImageDraw.Draw(img)
    
    samples_per_pixel = max(1, len(percussive_stem) // img_w)
    y_downsampled = np.array([
        np.max(np.abs(percussive_stem[i * samples_per_pixel : (i + 1) * samples_per_pixel]))
        for i in range(img_w)
    ])
    
    max_val = np.max(y_downsampled)
    if max_val > 0:
        y_norm = y_downsampled / max_val
    else:
        y_norm = y_downsampled
        
    # Draw base waveform (cyan/blue)
    for x in range(img_w):
        amp = y_norm[x] * (img_h / 2) * 0.85
        draw.line([(x, img_h / 2 - amp), (x, img_h / 2 + amp)], fill=(60, 120, 200), width=1)
        
    # Draw beat markers (gold)
    duration_sec = len(percussive_stem) / sr_drums
    for bt in beat_times:
        x = int((bt / duration_sec) * img_w)
        if 0 <= x < img_w:
            draw.line([(x, 0), (x, img_h)], fill=(255, 215, 0), width=2)
            
    proof_path = work_dir / "sync_audio_proof.png"
    img.save(proof_path)
    
    return {
        "proof_image": str(proof_path.absolute()),
        "captain_notes": f"Isolated percussive stem using {separation_method}. Extracted {len(beat_times)} beats at {bpm:.1f} BPM. Rendered high-res dark-theme waveform with gold beat markers.",
        "metrics": {
            "bpm": bpm,
            "beat_count": len(beat_times),
            "beat_timestamps_sec": [float(t) for t in beat_times],
            "separation_method": separation_method
        }
    }
