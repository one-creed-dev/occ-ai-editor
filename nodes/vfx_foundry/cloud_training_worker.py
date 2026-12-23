"""Cloud Run NVIDIA L4 GPU Layer-Squad Training Worker (`nodes/vfx_foundry/cloud_training_worker.py`).

Executes fast 3–5s practice effect renders (`OCC_TRAINING_JOB_URI`) on Cloud Run L4 GPU (`0%` local load!),
providing strict lane-separated helpers:
  - `set_matte_cutout`: Matte & Rotoscope Captain's BiRefNet 1024px CUDA performer cutout
  - `run_blender_cycles`: 3D World & Camera Captain's Blender 4.3.2 GPU Cycles runner
  - `read_clip_frames` / `write_frames_mp4`: clean 720p 24fps frame I/O with audio preservation
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
import traceback
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from dotenv import load_dotenv

from core.config import OCCSettings
from core.storage import build_storage
from core.studio_activity import record_studio_activity
from core.training_room import _now_iso, attempt_status_gcs_key, load_training_state, save_training_state

_BIREFNET_CACHE: dict[str, Any] = {}


def _read_clip_frames(
    clip_path: Path,
    max_frames: int = 96,
    size: tuple[int, int] = (1280, 720),
    fps: float = 24.0,
    start_s: float = 0.0,
) -> list[np.ndarray]:
    """Extract clean 720p 24fps RGB uint8 frames from any catalog video clip."""
    w, h = int(size[0]), int(size[1])
    tmp_mp4 = clip_path.parent / f"{clip_path.stem}_norm_{w}x{h}_{int(round(start_s * 10))}.mp4"
    dur_s = max(1.0, (max_frames + 4) / max(fps, 1.0))
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{max(0.0, float(start_s)):.2f}",
            "-i", str(clip_path),
            "-t", f"{dur_s:.2f}",
            "-vf", f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},fps={fps}",
            "-frames:v", str(max_frames),
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", "-pix_fmt", "yuv420p", "-an",
            str(tmp_mp4),
        ],
        check=True,
    )
    cap = cv2.VideoCapture(str(tmp_mp4))
    frames: list[np.ndarray] = []
    while len(frames) < max_frames:
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        frames = [np.zeros((h, w, 3), dtype=np.uint8)]
    return frames


def _write_frames_mp4(
    frames_rgb: list[np.ndarray],
    out_mp4: Path,
    fps: float = 24.0,
    audio_from: Path | None = None,
) -> Path:
    """Write RGB uint8 frames to H.264 MP4 with optional source clip audio muxed cleanly."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    if not frames_rgb:
        raise ValueError("frames_rgb is empty")
    h, w = frames_rgb[0].shape[:2]
    raw_mp4 = out_mp4.with_name(f"{out_mp4.stem}_noaud.mp4")
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps:.3f}",
            "-i", "pipe:0",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(raw_mp4),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    for fr in frames_rgb:
        if fr.shape[0] != h or fr.shape[1] != w:
            fr = cv2.resize(fr, (w, h))
        if fr.dtype != np.uint8:
            fr = np.clip(fr, 0, 255).astype(np.uint8)
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("FFmpeg raw frame encode failed")

    if audio_from and audio_from.exists():
        dur_s = len(frames_rgb) / max(fps, 1.0)
        mux = subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-i", str(raw_mp4),
                "-i", str(audio_from),
                "-t", f"{dur_s:.3f}",
                "-map", "0:v:0", "-map", "1:a:0?",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
                "-shortest", "-movflags", "+faststart",
                str(out_mp4),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if mux.returncode == 0 and out_mp4.exists() and out_mp4.stat().st_size > 1024:
            raw_mp4.unlink(missing_ok=True)
            return out_mp4
    shutil.move(str(raw_mp4), str(out_mp4))
    return out_mp4


def _set_matte_cutout(frames_rgb: list[np.ndarray], max_side: int = 768) -> list[np.ndarray]:
    """Matte & Rotoscope Captain's BiRefNet CUDA foreground matte helper (`[0.0..1.0]` float32 per frame)."""
    import torch
    from PIL import Image
    from torchvision import transforms
    from transformers import AutoModelForImageSegmentation

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if "model" not in _BIREFNET_CACHE:
        model = AutoModelForImageSegmentation.from_pretrained(
            "ZhengPeng7/BiRefNet", trust_remote_code=True
        )
        model.eval().to(device)
        if device == "cuda":
            model = model.half()
        _BIREFNET_CACHE["model"] = model
    model = _BIREFNET_CACHE["model"]
    dtype = next(model.parameters()).dtype

    tf = transforms.Compose([
        transforms.Resize((max_side, max_side)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    mattes: list[np.ndarray] = []
    with torch.no_grad():
        for fr in frames_rgb:
            h, w = fr.shape[:2]
            inp = tf(Image.fromarray(fr)).unsqueeze(0).to(device=device, dtype=dtype)
            preds = model(inp)[-1].float().sigmoid().squeeze().cpu().numpy()
            alpha = cv2.resize(preds.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            mattes.append(np.clip(alpha, 0.0, 1.0))
    return mattes


def _run_blender_cycles(script_code: str, cfg: dict[str, Any], work_dir: Path) -> subprocess.CompletedProcess[str]:
    """3D World & Camera Captain's Blender 4.3.2 Cycles GPU runner."""
    blender_bin = next(
        (c for c in ("/usr/local/blender/blender", shutil.which("blender")) if c and Path(c).exists()),
        "blender",
    )
    script_p = work_dir / "training_3d_scene.py"
    script_p.write_text(script_code, encoding="utf-8")
    return subprocess.run(
        [blender_bin, "--background", "--python", str(script_p), "--", json.dumps(cfg)],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )


def run_cloud_training_job(job_uri: str) -> dict[str, Any]:
    """Execute one Layer-Squad Training Room practice job on Cloud Run NVIDIA L4 GPU."""
    load_dotenv(override=False)
    s = OCCSettings()
    st = build_storage(s)
    t0 = time.time()

    work = Path("/tmp/occ_cloud_training_job")
    work.mkdir(parents=True, exist_ok=True)
    job_path = st.materialize_uri(job_uri, work)
    job = json.loads(job_path.read_text(encoding="utf-8"))

    session_id = str(job["session_id"])
    attempt_num = int(job["attempt_num"])
    effect_name = str(job.get("effect_name") or "Training Effect")
    clip_uris = [str(u) for u in (job.get("clip_uris") or [])]
    code = str(job.get("python_recipe_code") or "")
    out_gcs_key = str(job["output_gcs_key"])

    def _write_attempt_overlay(
        pct: int,
        stage_label: str,
        status: str = "running",
        output_video_uri: str = "",
        error_message: str = "",
    ) -> None:
        """Write race-free per-attempt status JSON so parallel L4 GPU workers NEVER overwrite each other."""
        try:
            payload = {
                "session_id": session_id,
                "attempt_num": attempt_num,
                "status": status,
                "progress_pct": pct,
                "stage_label": stage_label,
                "elapsed_s": round(time.time() - t0, 1),
                "output_video_uri": output_video_uri,
                "error_message": error_message,
                "updated_at": _now_iso(),
            }
            st.put_json(payload, s.bucket_brain, attempt_status_gcs_key(session_id, attempt_num))
        except Exception as _pe:
            print(f"[Cloud Training Worker overlay warn] {_pe}", flush=True)

    def _set_progress(pct: int, stage_label: str, status: str = "running") -> None:
        _write_attempt_overlay(pct=pct, stage_label=stage_label, status=status)

    _set_progress(45, f"NVIDIA L4 GPU booted · Materializing {len(clip_uris)} catalog clip(s)...")
    record_studio_activity(
        settings=s,
        storage=st,
        phase=f"Training · GPU Executing #{attempt_num}",
        message=f"Materializing {len(clip_uris)} catalog clip(s) & rendering '{effect_name}' on NVIDIA L4 GPU...",
        status="running",
        node_id="vfx_foundry",
    )

    sess_dir = work / f"{session_id}_a{attempt_num}"
    sess_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = sess_dir / "practice_output.mp4"

    err_msg = ""
    out_uri = ""
    try:
        clip_paths = [st.materialize_uri(u, sess_dir / "clips") for u in clip_uris]
        _set_progress(62, f"Running Layer 2 Squad recipe for '{effect_name}' on NVIDIA L4 GPU...")
        ns: dict[str, Any] = {}
        exec(compile(code, f"training_{session_id}_a{attempt_num}.py", "exec"), ns)
        fn = ns.get("render_training_effect")
        if not callable(fn):
            raise RuntimeError("Recipe did not define callable `render_training_effect`.")
        helpers = {
            "read_clip_frames": _read_clip_frames,
            "write_frames_mp4": _write_frames_mp4,
            "set_matte_cutout": _set_matte_cutout,
            "run_blender_cycles": _run_blender_cycles,
        }
        fn(clip_paths, sess_dir, out_mp4, helpers)
        if not out_mp4.exists() or out_mp4.stat().st_size < 1024:
            raise RuntimeError("Training effect script completed without writing a valid output MP4.")
        _set_progress(88, "Encoding complete · Uploading 1:1 practice MP4 to Studio...")
        out_uri = st.upload_file(out_mp4, s.bucket_proxies, out_gcs_key)
    except Exception as exc:
        err_msg = f"{exc}\n{traceback.format_exc()[-500:]}"
        print(f"[Cloud Training Worker ERROR] {session_id} a{attempt_num}: {err_msg}", flush=True)

    elapsed = round(time.time() - t0, 1)
    if out_uri and not err_msg:
        _write_attempt_overlay(
            pct=100,
            stage_label=f"Practice render ready ({elapsed}s on L4 GPU)",
            status="completed",
            output_video_uri=out_uri,
        )
    else:
        _write_attempt_overlay(
            pct=100,
            stage_label="Attempt hit execution error — inspect traceback & iterate",
            status="failed",
            error_message=err_msg[:800],
        )

    state = load_training_state(s, st)
    sess = next((x for x in state.sessions if x.session_id == session_id), None)
    if sess is not None:
        att = next((a for a in sess.attempts if a.attempt_num == attempt_num), None)
        if att is not None:
            att.elapsed_s = elapsed
            att.updated_at = _now_iso()
            if out_uri and not err_msg:
                att.status = "completed"
                att.progress_pct = 100
                att.stage_label = f"Practice render ready ({elapsed}s on L4 GPU)"
                att.output_video_uri = out_uri
            else:
                att.status = "failed"
                att.progress_pct = 100
                att.stage_label = "Attempt hit execution error — inspect traceback & iterate"
                att.error_message = err_msg[:800]
        sess.status = "review"
        sess.updated_at = _now_iso()
        save_training_state(state, s, st)

    record_studio_activity(
        settings=s,
        storage=st,
        phase="Training Practice Ready" if out_uri else "Training Practice Failed",
        message=(
            f"Practice take #{attempt_num} of '{effect_name}' ready in {elapsed}s — watch side-by-side in Training Room!"
            if out_uri
            else f"Practice take #{attempt_num} failed ({err_msg[:160]}) — hit Iterate to let the Squad self-fix!"
        ),
        status="succeeded" if out_uri else "failed",
        node_id="vfx_foundry",
    )
    return {"session_id": session_id, "attempt_num": attempt_num, "output_uri": out_uri, "error": err_msg, "elapsed_s": elapsed}
