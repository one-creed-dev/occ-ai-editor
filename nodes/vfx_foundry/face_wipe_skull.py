"""Hollywood MediaPipe 3D Face-Tracked Hand-Wipe Skull Reveal (`vfx_face_wipe_reveal`).

0% GenAI subject replacement — 100% real untouched hood, dreads, background, and moving hand!
Implements Alex's exact creative vision for 1:41 ("RIP HIS WHOLE FACE OUT"):
1. Tracks Tex's 478-point 3D Face Mesh (`MediaPipe FaceLandmarker`) on every frame (interpolating smoothly across hand occlusion).
2. Tracks Tex's real descending hand (`MediaPipe HandLandmarker` + foreground luminance lock).
3. Builds a monotonic cumulative wipe frontier `y_wipe(t)` trailing behind his descending hand:
   - ABOVE where his hand has already dragged: photoreal monochrome skull locked frame-by-frame to his tracked face eyes/nose/chin & real lighting!
   - BELOW his hand: 100% untouched real Tex flesh!
   - HIS REAL HAND: matted cleanly ON TOP so his fingers physically pull his face down to expose the skull!
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

from core.storage import StorageBackend

# Standard MediaPipe 478-landmark Face Oval ring indices (clockwise around forehead -> cheeks -> chin)
FACE_OVAL_INDICES = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
]

# Hand bone connections to build a tight, accurate real-hand foreground polygon mask
HAND_BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]


def _ensure_mediapipe_model(models_dir: Path, filename: str, storage: StorageBackend | None, bucket_brain: str = "occ-brain-preferences") -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    local_p = models_dir / filename
    if local_p.exists() and local_p.stat().st_size > 100_000:
        return local_p
    if storage is not None:
        try:
            p = storage.materialize_uri(f"gs://{bucket_brain}/models/{filename}", models_dir.parent)
            if p.exists() and p.stat().st_size > 100_000:
                return p
        except Exception:
            pass
    raise FileNotFoundError(f"MediaPipe model '{filename}' not found in {models_dir} or gs://{bucket_brain}/models/")


def render_frame_locked_skull_hand_peel(
    *,
    input_mp4: Path,
    matched_skull_frame_path: Path,
    ref_frame_rel_s: float,
    output_mp4: Path,
    window_start_s: float,
    wipe_start_abs_s: float,
    wipe_end_abs_s: float,
    models_dir: Path,
    storage: StorageBackend | None = None,
    hold_after_wipe_s: float = 0.55,
    snap_back: bool = True,
) -> Path:
    """v5.1 Hollywood Frame-Locked Anatomical Skull Hand-Peel Reveal:
    Uses an anatomically recessed skull sculpted 1:1 on Tex's EXACT reference frame (`matched_skull_frame_path`),
    rigidly motion-tracked to every frame via MediaPipe 478-pt FaceMesh delta (`estimateAffinePartial2D`),
    and peeled cleanly ONLY inside his face contour ABOVE his MediaPipe-tracked descending real hand
    (100% real live hood, dreads, ear, jacket, hand ON TOP, and background — ZERO floating sticker look!).
    """
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    face_model = _ensure_mediapipe_model(models_dir, "face_landmarker.task", storage)
    hand_model = _ensure_mediapipe_model(models_dir, "hand_landmarker.task", storage)

    cap = cv2.VideoCapture(str(input_mp4))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {input_mp4}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)

    frames_rgb: list[np.ndarray] = []
    while True:
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break
        frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    n_frames = len(frames_rgb)
    if n_frames == 0:
        raise RuntimeError(f"No frames in {input_mp4}")

    sk_bgr = cv2.imread(str(matched_skull_frame_path), cv2.IMREAD_COLOR)
    if sk_bgr is None:
        raise FileNotFoundError(f"Could not read matched skull frame: {matched_skull_frame_path}")
    sk_plate = cv2.cvtColor(cv2.resize(sk_bgr, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    # Track 478-pt face + 21-pt hand on night-lifted frames
    face_opts = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(face_model)),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.22,
        min_face_presence_confidence=0.22,
        min_tracking_confidence=0.22,
    )
    hand_opts = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(hand_model)),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.20,
        min_hand_presence_confidence=0.20,
        min_tracking_confidence=0.20,
    )

    face_oval_seq: list[np.ndarray | None] = [None] * n_frames
    hand_pts_seq: list[list[np.ndarray]] = [[] for _ in range(n_frames)]
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

    with mp_vision.FaceLandmarker.create_from_options(face_opts) as fl, mp_vision.HandLandmarker.create_from_options(hand_opts) as hl:
        for fi, rgb in enumerate(frames_rgb):
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            lifted = clahe.apply(np.clip(np.power(gray.astype(np.float32) / 255.0, 0.55) * 255.0, 0, 255).astype(np.uint8))
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(lifted, cv2.COLOR_GRAY2RGB))
            f_res = fl.detect(mp_img)
            if f_res.face_landmarks:
                lms = f_res.face_landmarks[0]
                face_oval_seq[fi] = np.array([[lms[idx].x * w, lms[idx].y * h] for idx in FACE_OVAL_INDICES], dtype=np.float32)
            h_res = hl.detect(mp_img)
            if h_res.hand_landmarks:
                for hlms in h_res.hand_landmarks:
                    hand_pts_seq[fi].append(np.array([[p.x * w, p.y * h] for p in hlms], dtype=np.float32))

    # Interpolate face oval smoothly across hand-occluded frames
    valid_f = [i for i, o in enumerate(face_oval_seq) if o is not None]
    ref_fi = min(n_frames - 1, max(0, int(round(ref_frame_rel_s * fps))))
    if not valid_f:
        raise RuntimeError("FaceLandmarker could not detect face on any frame.")
    for i in range(n_frames):
        if face_oval_seq[i] is None:
            pv = [v for v in valid_f if v < i]
            nv = [v for v in valid_f if v > i]
            if pv and nv:
                p0, p1 = pv[-1], nv[0]
                u = (i - p0) / float(p1 - p0)
                face_oval_seq[i] = face_oval_seq[p0] * (1.0 - u) + face_oval_seq[p1] * u  # type: ignore[operator]
            elif pv:
                face_oval_seq[i] = face_oval_seq[pv[-1]]
            else:
                face_oval_seq[i] = face_oval_seq[nv[0]]

    smooth_oval = [
        np.mean([face_oval_seq[k] for k in range(max(0, i - 1), min(n_frames, i + 2))], axis=0).astype(np.float32)
        for i in range(n_frames)
    ]
    ref_oval = smooth_oval[ref_fi]

    # Build a generous soft skull-region mask on the reference frame (expanded slightly around forehead/jaw so
    # the entire recessed cranium & chin blend seamlessly into the real hair/neck shadow with ZERO hard border!)
    rcx, rcy = float(np.mean(ref_oval[:, 0])), float(np.mean(ref_oval[:, 1]))
    ref_exp = ref_oval.copy()
    ref_exp[:, 0] = rcx + (ref_exp[:, 0] - rcx) * 1.24
    ref_exp[:, 1] = rcy + (ref_exp[:, 1] - rcy) * 1.26
    ref_face_mask = np.zeros((h, w), dtype=np.float32)
    cv2.fillPoly(ref_face_mask, [np.round(ref_exp).astype(np.int32)], 1.0)
    ref_h = float(np.max(ref_oval[:, 1]) - np.min(ref_oval[:, 1]))
    kf = max(15, int(round(ref_h * 0.22)) | 1)
    ref_face_soft = cv2.GaussianBlur(ref_face_mask, (kf, kf), ref_h * 0.08)

    tmp_vid = output_mp4.with_name(f"{output_mp4.stem}_peel_noaudio.mp4")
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

    wipe_frontier_norm = 0.0
    grid_y = np.arange(h, dtype=np.float32)[:, None]

    try:
        for fi, rgb in enumerate(frames_rgb):
            abs_t = window_start_s + (fi / fps)
            bf = rgb.astype(np.float32) / 255.0

            end_limit = (wipe_end_abs_s + hold_after_wipe_s + 0.20) if snap_back else 1e9
            if wipe_start_abs_s <= abs_t <= end_limit:
                oval = smooth_oval[fi]
                y_top = float(np.min(oval[:, 1])) - ref_h * 0.14
                y_bot = float(np.max(oval[:, 1])) + ref_h * 0.12
                face_h = max(24.0, y_bot - y_top)

                time_prog = max(0.0, min(1.0, (abs_t - wipe_start_abs_s) / max(0.15, wipe_end_abs_s - wipe_start_abs_s)))
                hand_prog = None
                if hand_pts_seq[fi]:
                    all_hy = np.concatenate([hp[:, 1] for hp in hand_pts_seq[fi]])
                    hand_top_y = float(np.percentile(all_hy, 25))
                    hand_prog = max(0.0, min(1.18, (hand_top_y - y_top) / face_h))

                target_prog = max(time_prog, hand_prog) if hand_prog is not None else time_prog
                wipe_frontier_norm = max(wipe_frontier_norm, min(1.15, target_prog))

                if snap_back and abs_t > wipe_end_abs_s + hold_after_wipe_s:
                    reveal_s = 1.0 - max(0.0, min(1.0, (abs_t - (wipe_end_abs_s + hold_after_wipe_s)) / 0.20))
                else:
                    reveal_s = 1.0

                if reveal_s > 0.01 and wipe_frontier_norm > 0.01:
                    # Rigid 2D similarity lock (translation + rotation + uniform scale) from ref_oval -> current oval!
                    M_rig, _ = cv2.estimateAffinePartial2D(ref_oval, oval, method=cv2.LMEDS)
                    if M_rig is None:
                        M_rig = np.float32([[1, 0, 0], [0, 1, 0]])
                    warped_sk = cv2.warpAffine(sk_plate, M_rig, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
                    warped_mask = cv2.warpAffine(ref_face_soft, M_rig, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

                    # Cumulative peel frontier trailing behind his descending fingers
                    y_wipe_px = y_top + wipe_frontier_norm * face_h
                    above_wipe = np.clip((y_wipe_px - grid_y) / max(10.0, face_h * 0.08), 0.0, 1.0)

                    # Keep Tex's REAL moving hand 100% ON TOP!
                    hand_mask = np.zeros((h, w), dtype=np.float32)
                    for hp in hand_pts_seq[fi]:
                        hull = cv2.convexHull(np.round(hp).astype(np.int32))
                        cv2.fillConvexPoly(hand_mask, hull, 1.0)
                        for a_i, b_i in HAND_BONES:
                            cv2.line(
                                hand_mask,
                                tuple(np.round(hp[a_i]).astype(int)),
                                tuple(np.round(hp[b_i]).astype(int)),
                                1.0,
                                thickness=max(12, int(round(face_h * 0.095))),
                            )
                    if float(np.max(hand_mask)) > 0.1:
                        hand_mask = cv2.GaussianBlur(hand_mask, (9, 9), 2.5)

                    eff_a = np.clip(warped_mask * above_wipe * (1.0 - hand_mask * 0.97) * reveal_s, 0.0, 1.0)[..., None]
                    comp = bf * (1.0 - eff_a) + warped_sk * eff_a
                    rgb = np.clip(comp * 255.0 + 0.5, 0, 255).astype(np.uint8)

            assert enc.stdin is not None
            enc.stdin.write(rgb.tobytes())
    finally:
        if enc.stdin:
            enc.stdin.close()
        rc = enc.wait()
        if rc != 0:
            raise RuntimeError(f"Frame-Locked Skull Peel FFmpeg encode failed (rc={rc})")

    mux = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(tmp_vid),
            "-i",
            str(input_mp4),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0?",
            "-c:v",
            "copy",
            "-c:a",
            "copy",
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
        raise RuntimeError(f"Frame-Locked Skull Peel audio mux failed: {mux.stderr.decode('utf-8', errors='replace')}")
    return output_mp4


def ensure_studio_skull_plate(cache_dir: Path, storage: StorageBackend | None = None, bucket_brain: str = "occ-brain-preferences") -> Path:
    """Return local path to our reusable anatomical monochrome front-facing skull studio plate (auto-pulling from GCS)."""
    vfx_dir = cache_dir / "vfx_assets"
    vfx_dir.mkdir(parents=True, exist_ok=True)
    local_p = vfx_dir / "skull_bone_front_plate.jpg"
    if local_p.exists() and local_p.stat().st_size > 10_000:
        return local_p
    if storage is not None:
        try:
            p = storage.materialize_uri(f"gs://{bucket_brain}/vfx_assets/skull_bone_front_plate.jpg", cache_dir)
            if p.exists() and p.stat().st_size > 10_000:
                return p
        except Exception:
            pass
    raise FileNotFoundError(f"Studio skull bone plate not found at {local_p} or gs://{bucket_brain}/vfx_assets/skull_bone_front_plate.jpg")


def _prep_skull_template(skull_image_path: Path, face_lm_model: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load clean monochrome skull plate and compute exact anatomical `(left_eye, right_eye, chin)` anchors
    STRICTLY inside the bone silhouette (never fooled by pitch-black background) + closed bone alpha mask!
    """
    bgr = cv2.imread(str(skull_image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read skull template: {skull_image_path}")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    sh, sw = gray.shape[:2]

    # 1. Isolate the bone silhouette bounding box strictly (ignore pitch-black studio margin!)
    bone_raw = (gray > 26).astype(np.uint8)
    bone_raw = cv2.morphologyEx(bone_raw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
    ys, xs = np.where(bone_raw > 0)
    if len(xs) > 100:
        bx0, bx1 = int(np.percentile(xs, 1)), int(np.percentile(xs, 99))
        by0, by1 = int(np.percentile(ys, 1)), int(np.percentile(ys, 99))
    else:
        bx0, bx1, by0, by1 = int(sw * 0.2), int(sw * 0.8), int(sh * 0.1), int(sh * 0.9)
    bw = max(20, bx1 - bx0)
    bh = max(20, by1 - by0)

    # Build a closed bone silhouette alpha (so dark eye sockets & nasal cavity stay opaque inside the skull!)
    contours, _ = cv2.findContours(bone_raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bone_alpha = np.zeros((sh, sw), dtype=np.float32)
    if contours:
        biggest = max(contours, key=cv2.contourArea)
        cv2.drawContours(bone_alpha, [biggest], -1, 1.0, thickness=-1)
        bone_alpha = cv2.GaussianBlur(bone_alpha, (15, 15), 4.0)
    else:
        bone_alpha[:] = 1.0

    # 2. Detect left & right eye sockets STRICTLY inside the upper-mid bone region!
    ey0, ey1 = by0 + int(bh * 0.30), by0 + int(bh * 0.60)
    ex_mid = bx0 + bw // 2

    def _find_socket_center(x_start: int, x_end: int, default_x: float, default_y: float) -> np.ndarray:
        roi = gray[ey0:ey1, x_start:x_end]
        if roi.size < 100:
            return np.array([default_x, default_y], dtype=np.float32)
        dark = (roi < max(45, int(np.percentile(roi, 30)))).astype(np.uint8)
        dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        num_l, _labels, stats, cents = cv2.connectedComponentsWithStats(dark)
        best = None
        best_area = 0
        for k in range(1, num_l):
            area = int(stats[k, cv2.CC_STAT_AREA])
            if area > best_area:
                best_area = area
                best = (float(cents[k, 0]) + x_start, float(cents[k, 1]) + ey0)
        if best is not None and best_area > 0.03 * roi.size:
            return np.array(best, dtype=np.float32)
        return np.array([default_x, default_y], dtype=np.float32)

    left_eye = _find_socket_center(bx0 + int(bw * 0.12), ex_mid - int(bw * 0.04), bx0 + bw * 0.31, by0 + bh * 0.45)
    right_eye = _find_socket_center(ex_mid + int(bw * 0.04), bx1 - int(bw * 0.12), bx0 + bw * 0.69, by0 + bh * 0.45)
    # Enforce clean horizontal eye level & exact anatomical mandible chin anchor
    eye_y = 0.5 * (float(left_eye[1]) + float(right_eye[1]))
    left_eye[1] = eye_y
    right_eye[1] = eye_y
    chin = np.array([0.5 * (float(left_eye[0]) + float(right_eye[0])), float(by1) - bh * 0.02], dtype=np.float32)

    # Rich gritty 35mm monochrome contrast curve for bone detail
    sf = gray.astype(np.float32) / 255.0
    sf = np.clip((sf - 0.04) / 0.92, 0.0, 1.0)
    sf = np.clip(np.power(sf, 1.08), 0.0, 1.0)
    skull_rgb = np.stack([sf, sf, sf], axis=-1)
    return skull_rgb, bone_alpha, np.stack([left_eye, right_eye, chin], axis=0)


def render_face_tracked_hand_wipe_skull(
    *,
    input_mp4: Path,
    skull_image_path: Path,
    output_mp4: Path,
    window_start_s: float,
    wipe_start_abs_s: float,
    wipe_end_abs_s: float,
    models_dir: Path,
    storage: StorageBackend | None = None,
    hold_after_wipe_s: float = 0.35,
) -> Path:
    """Render Hollywood MediaPipe 3D face-tracked hand-wipe skull reveal strictly inside real Tex's face oval!"""
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    face_model = _ensure_mediapipe_model(models_dir, "face_landmarker.task", storage)
    hand_model = _ensure_mediapipe_model(models_dir, "hand_landmarker.task", storage)

    skull_rgb, skull_bone_alpha, skull_anchors = _prep_skull_template(skull_image_path, face_model)

    cap = cv2.VideoCapture(str(input_mp4))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {input_mp4}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)

    frames_rgb: list[np.ndarray] = []
    while True:
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break
        frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    n_frames = len(frames_rgb)
    if n_frames == 0:
        raise RuntimeError(f"No frames in {input_mp4}")

    # Pass 1: Track real 478-point FaceLandmarker & 21-point HandLandmarker on shadow-lifted nocturnal frames!
    face_opts = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(face_model)),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.25,
        min_face_presence_confidence=0.25,
        min_tracking_confidence=0.25,
    )
    hand_opts = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(hand_model)),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.22,
        min_hand_presence_confidence=0.22,
        min_tracking_confidence=0.22,
    )

    face_anchors_seq: list[np.ndarray | None] = [None] * n_frames  # (3, 2): [left_eye, right_eye, chin]
    face_oval_seq: list[np.ndarray | None] = [None] * n_frames  # (36, 2)
    hand_pts_seq: list[list[np.ndarray]] = [[] for _ in range(n_frames)]

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    with mp_vision.FaceLandmarker.create_from_options(face_opts) as fl, mp_vision.HandLandmarker.create_from_options(hand_opts) as hl:
        for fi, rgb in enumerate(frames_rgb):
            # Night-vision contrast lift strictly for MediaPipe detectors (real render pixels stay untouched!)
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            lifted = clahe.apply(np.clip(np.power(gray.astype(np.float32) / 255.0, 0.58) * 255.0, 0, 255).astype(np.uint8))
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(lifted, cv2.COLOR_GRAY2RGB))

            f_res = fl.detect(mp_img)
            if f_res.face_landmarks:
                lms = f_res.face_landmarks[0]
                # Eye centers (average of inner/outer eye corners for rock-solid symmetry!)
                le = np.array([(lms[33].x + lms[133].x) * 0.5 * w, (lms[33].y + lms[133].y) * 0.5 * h], dtype=np.float32)
                re = np.array([(lms[362].x + lms[263].x) * 0.5 * w, (lms[362].y + lms[263].y) * 0.5 * h], dtype=np.float32)
                ch = np.array([lms[152].x * w, lms[152].y * h], dtype=np.float32)
                face_anchors_seq[fi] = np.stack([le, re, ch], axis=0)
                oval = np.array([[lms[idx].x * w, lms[idx].y * h] for idx in FACE_OVAL_INDICES], dtype=np.float32)
                face_oval_seq[fi] = oval

            h_res = hl.detect(mp_img)
            if h_res.hand_landmarks:
                for hlms in h_res.hand_landmarks:
                    pts = np.array([[p.x * w, p.y * h] for p in hlms], dtype=np.float32)
                    hand_pts_seq[fi].append(pts)

    # Interpolate face tracking smoothly across any frames occluded by Tex's hand!
    valid_f = [i for i, a in enumerate(face_anchors_seq) if a is not None]
    if not valid_f:
        # Fallback center face oval if clip had extreme shadow occlusion
        cx, cy = w * 0.5, h * 0.36
        iod = w * 0.085
        def_anc = np.array([[cx - iod * 0.5, cy], [cx + iod * 0.5, cy], [cx, cy + iod * 1.9]], dtype=np.float32)
        angs = np.linspace(0, 2 * np.pi, len(FACE_OVAL_INDICES), endpoint=False)
        def_oval = np.stack([cx + np.cos(angs) * iod * 1.15, cy + iod * 0.4 + np.sin(angs) * iod * 1.55], axis=1).astype(np.float32)
        face_anchors_seq = [def_anc] * n_frames
        face_oval_seq = [def_oval] * n_frames
    else:
        for i in range(n_frames):
            if face_anchors_seq[i] is None:
                # Find nearest valid frames before & after for linear interpolation
                prev_v = [v for v in valid_f if v < i]
                next_v = [v for v in valid_f if v > i]
                if prev_v and next_v:
                    p0, p1 = prev_v[-1], next_v[0]
                    u = (i - p0) / float(p1 - p0)
                    face_anchors_seq[i] = face_anchors_seq[p0] * (1.0 - u) + face_anchors_seq[p1] * u  # type: ignore[operator]
                    face_oval_seq[i] = face_oval_seq[p0] * (1.0 - u) + face_oval_seq[p1] * u  # type: ignore[operator]
                elif prev_v:
                    face_anchors_seq[i] = face_anchors_seq[prev_v[-1]]
                    face_oval_seq[i] = face_oval_seq[prev_v[-1]]
                else:
                    face_anchors_seq[i] = face_anchors_seq[next_v[0]]
                    face_oval_seq[i] = face_oval_seq[next_v[0]]

    # 3-frame temporal smoothing on face anchors & oval for rock-solid zero-jitter Hollywood lock!
    smooth_anc: list[np.ndarray] = []
    smooth_oval: list[np.ndarray] = []
    for i in range(n_frames):
        lo, hi = max(0, i - 1), min(n_frames, i + 2)
        smooth_anc.append(np.mean([face_anchors_seq[k] for k in range(lo, hi)], axis=0).astype(np.float32))
        smooth_oval.append(np.mean([face_oval_seq[k] for k in range(lo, hi)], axis=0).astype(np.float32))

    # Pass 2: Composite 3D-aligned skull layer strictly ABOVE the descending hand wipe frontier,
    # keeping Tex's REAL hand ON TOP and everything below the hand 100% untouched real Tex flesh!
    tmp_vid = output_mp4.with_name(f"{output_mp4.stem}_facewipe_noaudio.mp4")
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

    wipe_frontier_norm = 0.0  # 0.0 = forehead top, 1.0 = below chin (strictly monotonic during wipe!)
    grid_y = np.arange(h, dtype=np.float32)[:, None]

    try:
        for fi, rgb in enumerate(frames_rgb):
            abs_t = window_start_s + (fi / fps)
            bf = rgb.astype(np.float32) / 255.0

            # Preserve bottom yellow subtitles untouched
            yellow_mask = np.clip(((bf[..., 0] + bf[..., 1]) * 0.5 - bf[..., 2] - 0.25) * 4.0, 0.0, 1.0)

            reveal_strength = 0.0
            if wipe_start_abs_s <= abs_t <= (wipe_end_abs_s + hold_after_wipe_s + 0.22):
                oval = smooth_oval[fi]
                y_face_top = float(np.min(oval[:, 1]))
                y_face_bot = float(np.max(oval[:, 1]))
                face_h = max(20.0, y_face_bot - y_face_top)

                # Compute wipe progress driven by REAL tracked hand Y (when detected inside face ROI)
                # blended smoothly with the dramatic beat timing [wipe_start_abs_s -> wipe_end_abs_s]!
                time_prog = max(0.0, min(1.0, (abs_t - wipe_start_abs_s) / max(0.15, wipe_end_abs_s - wipe_start_abs_s)))
                hand_y_prog = None
                if hand_pts_seq[fi]:
                    # Use upper-mid knuckle line of the hand covering the face as the trailing peel edge!
                    all_hy = np.concatenate([hp[:, 1] for hp in hand_pts_seq[fi]])
                    hand_top_y = float(np.percentile(all_hy, 25))
                    hand_y_prog = max(0.0, min(1.15, (hand_top_y - y_face_top) / face_h))

                target_prog = max(time_prog, hand_y_prog) if hand_y_prog is not None else time_prog
                wipe_frontier_norm = max(wipe_frontier_norm, min(1.12, target_prog))

                # Crisp snap-back fade out cleanly after the hold window
                if abs_t > wipe_end_abs_s + hold_after_wipe_s:
                    fade_out = 1.0 - max(0.0, min(1.0, (abs_t - (wipe_end_abs_s + hold_after_wipe_s)) / 0.22))
                    reveal_strength = fade_out
                else:
                    reveal_strength = 1.0

                if reveal_strength > 0.01 and wipe_frontier_norm > 0.02:
                    # 1. Warp high-res monochrome skull + closed bone alpha strictly to Tex's tracked (left_eye, right_eye, chin)!
                    M_skull = cv2.getAffineTransform(skull_anchors, smooth_anc[fi])
                    warped_skull = cv2.warpAffine(
                        skull_rgb, M_skull, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)
                    )
                    warped_bone_a = cv2.warpAffine(
                        skull_bone_alpha, M_skull, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
                    )

                    # 2. Build slightly expanded cranium-inclusive face oval (extends forehead +12% upward inside hood!)
                    oval_exp = oval.copy()
                    cy_f = float(np.mean(oval_exp[:, 1]))
                    cx_f = float(np.mean(oval_exp[:, 0]))
                    oval_exp[:, 0] = cx_f + (oval_exp[:, 0] - cx_f) * 1.12
                    top_mask = oval_exp[:, 1] < cy_f
                    oval_exp[top_mask, 1] = cy_f + (oval_exp[top_mask, 1] - cy_f) * 1.24
                    oval_exp[~top_mask, 1] = cy_f + (oval_exp[~top_mask, 1] - cy_f) * 1.06
                    oval_i = np.round(oval_exp).astype(np.int32)
                    face_mask = np.zeros((h, w), dtype=np.float32)
                    cv2.fillPoly(face_mask, [oval_i], 1.0)
                    k_feath = max(9, int(round(face_h * 0.14)) | 1)
                    face_soft = cv2.GaussianBlur(face_mask, (k_feath, k_feath), face_h * 0.045)

                    # Match skull exposure & directional Rembrandt lighting directly to Tex's real face!
                    tex_luma = 0.299 * bf[..., 0] + 0.587 * bf[..., 1] + 0.114 * bf[..., 2]
                    light_field = cv2.GaussianBlur(tex_luma, (0, 0), sigmaX=max(12.0, face_h * 0.20))
                    if np.any(face_mask > 0.5):
                        tex_p85 = float(np.percentile(tex_luma[face_mask > 0.5], 88))
                        face_mean = float(np.mean(light_field[face_mask > 0.5]))
                    else:
                        tex_p85, face_mean = 0.58, 0.35
                    rel_light = np.clip(light_field / max(0.10, face_mean), 0.22, 1.48)
                    # Scale skull bone peak to match Tex's real 35mm exposure (~0.80x..1.05x)
                    exp_gain = max(0.55, min(1.02, tex_p85 * 1.22))
                    skull_relit = np.clip(warped_skull * exp_gain * (0.28 + 0.72 * rel_light[..., None]), 0.0, 1.0)

                    # 3. Cumulative Descending Hand-Wipe Mask: everything ABOVE y_wipe reveals skull, BELOW stays real flesh!
                    y_wipe_px = y_face_top + wipe_frontier_norm * face_h
                    wipe_feather = max(8.0, face_h * 0.075)
                    above_wipe = np.clip((y_wipe_px - grid_y) / wipe_feather, 0.0, 1.0)

                    # 4. Real Hand Foreground Occlusion Mask: Tex's REAL hand ALWAYS stays 100% ON TOP!
                    hand_mask = np.zeros((h, w), dtype=np.float32)
                    for hp in hand_pts_seq[fi]:
                        hull = cv2.convexHull(np.round(hp).astype(np.int32))
                        cv2.fillConvexPoly(hand_mask, hull, 1.0)
                        for a_i, b_i in HAND_BONES:
                            pt_a = tuple(np.round(hp[a_i]).astype(int))
                            pt_b = tuple(np.round(hp[b_i]).astype(int))
                            cv2.line(hand_mask, pt_a, pt_b, 1.0, thickness=max(10, int(round(face_h * 0.09))))
                    if float(np.max(hand_mask)) > 0.1:
                        hand_mask = cv2.GaussianBlur(hand_mask, (9, 9), 2.5)

                    # Combine: darken any leftover flesh rim inside face_soft into hollow skull shadow so ZERO pale jaw/cheek peeks around the bony mandible!
                    wipe_cov = np.clip(above_wipe * (1.0 - hand_mask * 0.96) * reveal_strength, 0.0, 1.0)
                    hollow_shadow = np.clip(face_soft * (1.0 - warped_bone_a) * wipe_cov, 0.0, 1.0)[..., None]
                    bf_hollowed = bf * (1.0 - hollow_shadow * 0.88)
                    eff_a = np.clip(warped_bone_a * face_soft * wipe_cov, 0.0, 1.0)[..., None]
                    comp = bf_hollowed * (1.0 - eff_a) + skull_relit * eff_a
                    ym3 = yellow_mask[..., None]
                    comp = comp * (1.0 - ym3) + bf * ym3
                    rgb = np.clip(comp * 255.0 + 0.5, 0, 255).astype(np.uint8)

            assert enc.stdin is not None
            enc.stdin.write(rgb.tobytes())
    finally:
        if enc.stdin:
            enc.stdin.close()
        rc = enc.wait()
        if rc != 0:
            raise RuntimeError(f"Face-Wipe Skull FFmpeg encode failed (rc={rc})")

    mux = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(tmp_vid),
            "-i",
            str(input_mp4),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0?",
            "-c:v",
            "copy",
            "-c:a",
            "copy",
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
        raise RuntimeError(f"Face-Wipe Skull audio mux failed: {mux.stderr.decode('utf-8', errors='replace')}")
    return output_mp4


def _blender_cycles_3d_skull_script() -> str:
    """Render a real 97,880-vertex CC0 photogrammetry 3D skull (`ScatteringSkull.glb`) in Blender 5.3 Cycles Metal GPU,
    locked frame-by-frame to MediaPipe 3D head pose & exact Rembrandt side key lighting with genuine 3D camera motion blur!
    """
    return r'''
import bpy, math, json, sys, os
from mathutils import Vector, Euler

argv = sys.argv[sys.argv.index("--") + 1:]
cfg = json.loads(argv[0])
glb_path = cfg["glb_path"]
out_dir = cfg["out_dir"]
w, h = int(cfg["width"]), int(cfg["height"])
fps = float(cfg["fps"])
poses = cfg["poses"]  # list of {"x": u, "y": v, "scale": float, "yaw": rad, "pitch": rad, "roll": rad}
key_side = float(cfg.get("key_side", 1.0))  # +1.0 = camera-right Rembrandt key, -1.0 = camera-left
key_energy = float(cfg.get("key_energy", 95.0))
fill_energy = float(cfg.get("fill_energy", 3.5))
ao_power = float(cfg.get("ao_power", 2.3))
bone_roughness = float(cfg.get("bone_roughness", 0.46))
bone_tex_path = cfg.get("bone_tex_path") or ""
samples = int(cfg.get("samples", 24))

os.makedirs(out_dir, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
try:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    for d in prefs.devices:
        if d.type == "METAL":
            d.use = True
            scene.cycles.device = "GPU"
except Exception:
    pass

scene.cycles.samples = samples
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 6
scene.cycles.diffuse_bounces = 3
scene.cycles.glossy_bounces = 3
scene.render.resolution_x = w
scene.render.resolution_y = h
scene.render.resolution_percentage = 100
scene.render.fps = int(round(fps))
scene.render.film_transparent = True
scene.render.use_motion_blur = True
scene.render.motion_blur_shutter = 0.48
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - High Contrast"

# Orthographic camera (`ortho_scale = 2.0`) guarantees EXACT 1:1 linear pixel-locked UV alignment (ZERO perspective drift!):
#   u in [0, 1] -> wx = (u - 0.5) * 2.0
#   v in [0, 1] -> wy = (0.5 - v) * 2.0 * aspect
cam_d = bpy.data.cameras.new("SkullCam")
cam_d.type = "ORTHO"
cam_d.ortho_scale = 2.0
cam_o = bpy.data.objects.new("SkullCam", cam_d)
cam_o.location = (0.0, 0.0, 2.0)
cam_o.rotation_euler = (0.0, 0.0, 0.0)
scene.collection.objects.link(cam_o)
scene.camera = cam_o

aspect = h / float(w)
half_w = 1.0
half_h = aspect

world = bpy.data.worlds.new("NoirDark")
scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0

# Import clinical anatomical human skull (multi-part CraniumUpper + MandibleLower, or single-mesh fallback)
bpy.ops.import_scene.gltf(filepath=glb_path)
meshes = [o for o in bpy.data.objects if o.type == "MESH"]
if not meshes:
    raise RuntimeError(f"No mesh found in {glb_path}")

# Bake exact centered front-facing (+Z front, +Y up) geometry into all imported skull meshes
all_verts_w = []
baked_per_obj = []
rot_fix = Euler((math.radians(-90.0), 0.0, 0.0), "XYZ").to_matrix().to_4x4()
for m_obj in meshes:
    mw_full = rot_fix @ m_obj.matrix_world.copy()
    vw_list = [mw_full @ v.co for v in m_obj.data.vertices]
    baked_per_obj.append((m_obj, vw_list))
    all_verts_w.extend(vw_list)

xs = [v.x for v in all_verts_w]
ys = [v.y for v in all_verts_w]
zs = [v.z for v in all_verts_w]
cx_m = 0.5 * (min(xs) + max(xs))
cy_m = 0.5 * (min(ys) + max(ys))
cz_m = 0.5 * (min(zs) + max(zs))
skull_native_h = max(1e-4, max(ys) - min(ys))

pivot = bpy.data.objects.new("SkullPivot", None)
scene.collection.objects.link(pivot)
pivot.location = (0.0, 0.0, 0.0)
pivot.rotation_mode = "XYZ"

mandible_obj = None
jaw_hinge_pt = Vector((0.0, -0.025 * skull_native_h, -0.065 * skull_native_h))
jaw_pivot = bpy.data.objects.new("JawHingePivot", None)
scene.collection.objects.link(jaw_pivot)
jaw_pivot.parent = pivot
jaw_pivot.location = jaw_hinge_pt

for m_obj, vw_list in baked_per_obj:
    m_obj.parent = None
    is_mandible = "mandible" in m_obj.name.lower()
    for v, vw in zip(m_obj.data.vertices, vw_list):
        centered = Vector((vw.x - cx_m, vw.y - cy_m, vw.z - cz_m))
        v.co = (centered - jaw_hinge_pt) if is_mandible else centered
    m_obj.data.update()
    for p in m_obj.data.polygons:
        p.use_smooth = True
    m_obj.location = (0.0, 0.0, 0.0)
    m_obj.rotation_euler = (0.0, 0.0, 0.0)
    m_obj.scale = (1.0, 1.0, 1.0)
    if is_mandible:
        m_obj.parent = jaw_pivot
        mandible_obj = m_obj
    else:
        m_obj.parent = pivot

# Fallback soft-vertex jaw weights ONLY for legacy single-mesh skulls (when no separate MandibleLower exists)
sk = meshes[0]
base_cos = [v.co.copy() for v in sk.data.vertices] if mandible_obj is None else []
jaw_hinge = Vector((0.0, -0.022 * skull_native_h, -0.040 * skull_native_h))
jaw_weights = []
if mandible_obj is None:
    for co in base_cos:
        if co.y < -0.165 * skull_native_h and co.z > -0.08 * skull_native_h:
            wy = min(1.0, max(0.0, (-0.165 * skull_native_h - co.y) / (0.075 * skull_native_h)))
            wz = min(1.0, max(0.0, (co.z - (-0.08 * skull_native_h)) / (0.12 * skull_native_h)))
            jaw_weights.append(wy * wy * (3.0 - 2.0 * wy) * wz)
        else:
            jaw_weights.append(0.0)

# Add solid matte-obsidian inner cranial cavity core DEEP inside the cranium so it NEVER bulges through
# the real Z-Anatomy eye sockets, while blocking any bright skin/mouth gaps behind the teeth & nasal cavity!
bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=1.0, location=(0.0, 0.0, 0.0))
core_obj = bpy.context.active_object
core_obj.name = "InnerCavityCore"
core_obj.parent = pivot
core_obj.location = (0.0, 0.01 * skull_native_h, -0.17 * skull_native_h)
core_obj.scale = (0.24 * skull_native_h, 0.28 * skull_native_h, 0.25 * skull_native_h)
core_mat = bpy.data.materials.new("ObsidianCavity")
core_mat.use_nodes = True
core_bsdf = core_mat.node_tree.nodes.get("Principled BSDF")
if core_bsdf:
    core_bsdf.inputs["Base Color"].default_value = (0.008, 0.008, 0.009, 1.0)
    core_bsdf.inputs["Roughness"].default_value = 0.96
core_obj.data.materials.append(core_mat)

# Replace Khronos jade shader with REAL PHOTOGRAPHIC MACRO BONE PBR SHADER (or procedural fallback)!
bone_mat = bpy.data.materials.new("RealAnatomicalBone")
bone_mat.use_nodes = True
nt = bone_mat.node_tree
nt.nodes.clear()
out_n = nt.nodes.new("ShaderNodeOutputMaterial")
bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
bsdf.inputs["Roughness"].default_value = bone_roughness
if "Subsurface Weight" in bsdf.inputs:
    bsdf.inputs["Subsurface Weight"].default_value = 0.06
if "Specular IOR Level" in bsdf.inputs:
    bsdf.inputs["Specular IOR Level"].default_value = 0.28

tex_coord = nt.nodes.new("ShaderNodeTexCoord")
mapping = nt.nodes.new("ShaderNodeMapping")
mapping.inputs["Scale"].default_value = (4.2, 4.2, 4.2)
nt.links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])

ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
ao.samples = 16
ao.only_local = True
ao.inputs["Distance"].default_value = 0.058

ao_pow = nt.nodes.new("ShaderNodeMath")
ao_pow.operation = "POWER"
ao_pow.inputs[1].default_value = ao_power

mix_ao = nt.nodes.new("ShaderNodeMix")
mix_ao.data_type = "RGBA"
mix_ao.blend_type = "MULTIPLY"
mix_ao.inputs["Factor"].default_value = 1.0

bump = nt.nodes.new("ShaderNodeBump")
bump.inputs["Strength"].default_value = 0.46
bump.inputs["Distance"].default_value = 0.0035

if bone_tex_path and os.path.exists(bone_tex_path):
    tex_img = nt.nodes.new("ShaderNodeTexImage")
    tex_img.projection = "BOX"
    tex_img.projection_blend = 0.28
    b_img = bpy.data.images.load(bone_tex_path)
    b_img.colorspace_settings.name = "sRGB"
    tex_img.image = b_img
    nt.links.new(mapping.outputs["Vector"], tex_img.inputs["Vector"])

    # Darken aged photographic bone slightly into nocturnal film gamut & multiply with deep AO!
    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.inputs["Saturation"].default_value = 0.15
    hsv.inputs["Value"].default_value = 0.72
    nt.links.new(tex_img.outputs["Color"], hsv.inputs["Color"])
    nt.links.new(ao.outputs["AO"], ao_pow.inputs[0])
    nt.links.new(hsv.outputs["Color"], mix_ao.inputs[6])
    nt.links.new(ao_pow.outputs["Value"], mix_ao.inputs[7])
    nt.links.new(mix_ao.outputs[2], bsdf.inputs["Base Color"])

    # Drive real matte bone roughness & real porous bone bump directly from the macro photo!
    ramp_r = nt.nodes.new("ShaderNodeValToRGB")
    ramp_r.color_ramp.elements[0].position = 0.25
    ramp_r.color_ramp.elements[0].color = (max(0.54, bone_roughness), 0.0, 0.0, 1.0)
    ramp_r.color_ramp.elements[1].position = 0.85
    ramp_r.color_ramp.elements[1].color = (min(0.95, bone_roughness + 0.24), 0.0, 0.0, 1.0)
    nt.links.new(tex_img.outputs["Color"], ramp_r.inputs["Fac"])
    nt.links.new(ramp_r.outputs["Color"], bsdf.inputs["Roughness"])
    nt.links.new(tex_img.outputs["Color"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
else:
    noise_macro = nt.nodes.new("ShaderNodeTexNoise")
    noise_macro.inputs["Scale"].default_value = 22.0
    noise_macro.inputs["Detail"].default_value = 12.0
    noise_macro.inputs["Roughness"].default_value = 0.78
    ramp_bone = nt.nodes.new("ShaderNodeValToRGB")
    ramp_bone.color_ramp.elements[0].position = 0.20
    ramp_bone.color_ramp.elements[0].color = (0.24, 0.22, 0.19, 1.0)
    ramp_bone.color_ramp.elements[1].position = 0.78
    ramp_bone.color_ramp.elements[1].color = (0.68, 0.64, 0.56, 1.0)
    nt.links.new(tex_coord.outputs["Object"], noise_macro.inputs["Vector"])
    nt.links.new(noise_macro.outputs["Fac"], ramp_bone.inputs["Fac"])
    nt.links.new(ao.outputs["AO"], ao_pow.inputs[0])
    nt.links.new(ramp_bone.outputs["Color"], mix_ao.inputs[6])
    nt.links.new(ao_pow.outputs["Value"], mix_ao.inputs[7])
    nt.links.new(mix_ao.outputs[2], bsdf.inputs["Base Color"])
    nt.links.new(noise_macro.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])

for m_obj in meshes:
    m_obj.data.materials.clear()
    m_obj.data.materials.append(bone_mat)

# EXACT Rembrandt directional side key light matching Tex's real nocturnal footage!
# Point key light directly at the skull center (0, 0, 0) from camera-right/front-right (`+X, +Z`)!
key_d = bpy.data.lights.new("RembrandtKey", type="AREA")
key_d.energy = key_energy
key_d.size = 0.65
key_d.color = (1.0, 0.98, 0.95)
key_o = bpy.data.objects.new("RembrandtKey", key_d)
key_o.location = (key_side * 1.35, 0.25, 0.62)
direction_k = Vector((0.0, 0.0, 0.0)) - key_o.location
key_o.rotation_euler = direction_k.to_track_quat("-Z", "Y").to_euler()
scene.collection.objects.link(key_o)

# Subtle dark fill on opposite cheek so silhouette never vanishes flatly
fill_d = bpy.data.lights.new("SubtleShadowFill", type="AREA")
fill_d.energy = fill_energy
fill_d.size = 1.2
fill_d.color = (0.85, 0.90, 1.0)
fill_o = bpy.data.objects.new("SubtleShadowFill", fill_d)
fill_o.location = (-key_side * 1.10, -0.10, 1.15)
direction_f = Vector((0.0, 0.0, 0.0)) - fill_o.location
fill_o.rotation_euler = direction_f.to_track_quat("-Z", "Y").to_euler()
scene.collection.objects.link(fill_o)

# Animate pivot across every frame so Blender Cycles renders genuine 3D camera motion blur!
n_frames = len(poses)
scene.frame_start = 0
scene.frame_end = max(0, n_frames - 1)
for i, p in enumerate(poses):
    wx = (float(p["x"]) - 0.5) * 2.0 * half_w
    wy = (0.5 - float(p["y"])) * 2.0 * half_h
    world_h = float(p["scale"]) * (2.0 * half_h)
    sc = world_h / skull_native_h
    pivot.location = (wx, wy, 0.0)
    # Slight anatomical width match (1.14x X) so Z-Anatomy clinical cranium & mandible fill Tex's cheek/jaw silhouette!
    x_mult = 1.14 if mandible_obj is not None else 1.0
    pivot.scale = (sc * x_mult, sc, sc)
    pivot.rotation_euler = (float(p["pitch"]), float(p["yaw"]), float(p["roll"]))
    pivot.keyframe_insert(data_path="location", frame=i)
    pivot.keyframe_insert(data_path="scale", frame=i)
    pivot.keyframe_insert(data_path="rotation_euler", frame=i)

for i in range(n_frames):
    scene.frame_set(i)
    # Articulate the 3D skull mandible jaw per frame in sync with Tex's vocal rapping!
    jaw_rad = math.radians(float(poses[i].get("jaw_deg", 0.0)))
    if mandible_obj is not None:
        # True rigid TMJ hinge rotation on clinical separate MandibleLower + 14 lower teeth!
        jaw_pivot.rotation_euler = (jaw_rad, 0.0, 0.0)
    elif abs(jaw_rad) > 0.002:
        ca, sa = math.cos(jaw_rad), math.sin(jaw_rad)
        for v, bco, jw in zip(sk.data.vertices, base_cos, jaw_weights):
            if jw > 0.001:
                rel = bco - jaw_hinge
                ny = rel.y * ca - rel.z * sa
                nz = rel.y * sa + rel.z * ca
                rot_co = jaw_hinge + Vector((rel.x, ny, nz))
                v.co = bco.lerp(rot_co, jw)
            else:
                v.co = bco
        sk.data.update()
    scene.render.filepath = os.path.join(out_dir, f"skull_{i:04d}.png")
    bpy.ops.render.render(write_still=True)

print("CYCLES_3D_SKULL_DONE", n_frames)
'''


def _ensure_skull_glb(models_dir: Path, storage: StorageBackend | None, bucket_brain: str = "occ-brain-preferences") -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    # Prioritize the 154,148-polygon Z-Anatomy Clinical Medical Skull (22 named cranial bones + 28 teeth + hinged mandible)!
    for fname in ("z_anatomy_clinical_skull.glb", "ScatteringSkull.glb"):
        local_p = models_dir / fname
        if local_p.exists() and local_p.stat().st_size > 1_000_000:
            return local_p
        if storage is not None:
            try:
                p = storage.materialize_uri(f"gs://{bucket_brain}/models/{fname}", models_dir.parent)
                if p.exists() and p.stat().st_size > 1_000_000:
                    return p
            except Exception:
                pass
    raise FileNotFoundError(f"No clinical skull GLB found in {models_dir} or gs://{bucket_brain}/models/")


def render_cycles_3d_tracked_skull_hand_peel(
    *,
    input_mp4: Path,
    output_mp4: Path,
    models_dir: Path,
    storage: StorageBackend | None = None,
    wipe_start_frac: float = 0.22,
    wipe_end_frac: float = 0.56,
    skull_scale_mult: float = 0.96,
    key_energy: float = 95.0,
    fill_energy: float = 3.5,
    ao_power: float = 2.3,
    bone_roughness: float = 0.46,
    bone_tex_path: Path | None = None,
    jaw_open_max_deg: float = 16.0,
    subdermal_skin_bleed: float = 0.14,
    peel_crease_darkness: float = 0.78,
    hollow_edge_shadow: float = 0.86,
    samples: int = 24,
) -> Path:
    """TRUE ZERO-AI Hollywood 3D Cycles Photogrammetry Skull + Real Foreground Hand-Occlusion Peel (UNGRADED Layer 2).

    Permanent OCC Brain Rule (`seed_vfx_zero_ai_talent_morph`):
    - 0% generative AI video morphing on live talent!
    - 100% real untouched camera footage for Tex's hoodie, dreadlocks, ears, neck, jacket, night bokeh & moving hand.
    - Tracks Tex's 478-pt 3D Face Mesh + 3D head Euler pose (interpolated smoothly across hand-occluded frames).
    - Renders the 97,880-vertex CC0 photogrammetry `ScatteringSkull.glb` in Blender 5.3 Cycles Metal GPU with matched
      Rembrandt side lighting, deep Ambient Occlusion sockets, porous bone bump, and genuine 3D camera motion blur.
    - Protects Tex's real moving hand strictly IN FRONT OF the skull via optical-flow downward-motion foreground matte
      + visceral ragged torn-flesh shadow lip along the descending hand-wipe frontier!
    """
    import json
    import shutil
    import tempfile

    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    blender_bin = next((c for c in ("/Applications/Blender.app/Contents/MacOS/Blender", "blender") if Path(c).exists() or shutil.which(c)), None)
    if not blender_bin:
        raise RuntimeError("Blender binary not found for 3D Cycles Tracked Skull")

    face_model = _ensure_mediapipe_model(models_dir, "face_landmarker.task", storage)
    skull_glb = _ensure_skull_glb(models_dir, storage)

    cap = cv2.VideoCapture(str(input_mp4))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {input_mp4}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    frames_rgb: list[np.ndarray] = []
    while True:
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break
        frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    n_frames = len(frames_rgb)
    if n_frames == 0:
        raise RuntimeError(f"Empty video: {input_mp4}")

    # 1. Track 478-pt FaceLandmarker + 3D head pose matrix across every frame (lifted exposure for tracker only!)
    fd = mp_vision.FaceLandmarker.create_from_options(
        mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(face_model)),
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=1,
            min_face_detection_confidence=0.14,
            min_face_presence_confidence=0.14,
            min_tracking_confidence=0.14,
        )
    )
    raw_tracks: list[dict[str, object] | None] = [None] * n_frames
    key_side_votes: list[float] = []
    for i, rgb in enumerate(frames_rgb):
        lifted = np.clip(np.power(rgb.astype(np.float32) / 255.0, 0.52) * 255.0, 0, 255).astype(np.uint8)
        res = fd.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=lifted))
        if not res.face_landmarks:
            continue
        lm = res.face_landmarks[0]
        oval_pts = np.array([[lm[idx].x * w, lm[idx].y * h] for idx in FACE_OVAL_INDICES], dtype=np.float32)
        cx_n = float((lm[10].x + lm[152].x + lm[234].x + lm[454].x) * 0.25)
        face_h_n = float(max(0.10, abs(lm[152].y - lm[10].y)))
        # Shift center slightly upward (-0.11 * face_h_n) so full 3D cranium covers Tex's ENTIRE forehead right up to hairline!
        cy_n = float((lm[10].y + lm[152].y) * 0.5) - face_h_n * 0.11
        # Extend top of face oval polygon upward into hairline/crown so zero human forehead strip peeks above the skull!
        top_lm_y = float(lm[10].y * h)
        mid_lm_y = float(((lm[10].y + lm[152].y) * 0.5) * h)
        for pi in range(len(oval_pts)):
            if oval_pts[pi, 1] < mid_lm_y:
                lift_w = max(0.0, (mid_lm_y - oval_pts[pi, 1]) / max(1.0, mid_lm_y - top_lm_y))
                oval_pts[pi, 1] -= face_h_n * h * 0.28 * lift_w
        # Extract 3D rotation (pitch, yaw, roll) from 4x4 facial transformation matrix
        pitch, yaw, roll = 0.0, 0.0, 0.0
        if res.facial_transformation_matrixes:
            m = np.array(res.facial_transformation_matrixes[0], dtype=np.float64)
            sy = float(np.hypot(m[0, 0], m[1, 0]))
            if sy > 1e-6:
                pitch = float(np.arctan2(m[2, 1], m[2, 2]))
                yaw = float(np.arctan2(-m[2, 0], sy))
                roll = float(np.arctan2(m[1, 0], m[0, 0]))
            # Dampen extreme occlusion jitter while preserving natural 3D head turn!
            pitch = float(np.clip(pitch * 0.65, -0.35, 0.35))
            yaw = float(np.clip(yaw * 0.72, -0.45, 0.45))
            roll = float(np.clip(roll * 0.85, -0.35, 0.35))

        # Measure which side of Tex's face is brighter (auto-detect Rembrandt key light side!)
        gray_f = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        x_mid = int(round(cx_n * w))
        y0 = max(0, int(round((cy_n - face_h_n * 0.35) * h)))
        y1 = min(h, int(round((cy_n + face_h_n * 0.35) * h)))
        half_span = max(8, int(round(face_h_n * h * 0.32)))
        l_mean = float(np.mean(gray_f[y0:y1, max(0, x_mid - half_span) : max(1, x_mid)]))
        r_mean = float(np.mean(gray_f[y0:y1, min(w - 1, x_mid) : min(w, x_mid + half_span)]))
        key_side_votes.append(1.0 if r_mean >= l_mean else -1.0)

        # Measure jaw-open amplitude from MediaPipe jawOpen blendshape + real lip aperture (`lm[14].y - lm[13].y`)
        jaw_bs = 0.0
        if res.face_blendshapes:
            jaw_bs = float(next((b.score for b in res.face_blendshapes[0] if b.category_name == "jawOpen"), 0.0))
        lip_gap = max(0.0, float(lm[14].y - lm[13].y)) / max(0.05, face_h_n)
        jaw_norm = float(np.clip(max(jaw_bs * 1.4, (lip_gap - 0.015) * 6.5), 0.0, 1.0))
        jaw_deg = jaw_norm * float(jaw_open_max_deg)

        raw_tracks[i] = {
            "x": cx_n,
            "y": cy_n,
            "scale": face_h_n * skull_scale_mult,
            "yaw": yaw,
            "pitch": pitch,
            "roll": roll,
            "jaw_deg": jaw_deg,
            "oval": oval_pts,
            "top_y": float(lm[10].y * h),
            "bot_y": float(lm[152].y * h),
            "face_luma_p90": float(np.percentile(gray_f[y0:y1, max(0, x_mid - half_span) : min(w, x_mid + half_span)], 92)),
            "face_luma_p15": float(np.percentile(gray_f[y0:y1, max(0, x_mid - half_span) : min(w, x_mid + half_span)], 15)),
        }

    valid_idxs = [i for i, t in enumerate(raw_tracks) if t is not None]
    if not valid_idxs:
        raise RuntimeError("FaceLandmarker detected zero faces across clip for 3D tracked skull")
    detected_key_side = 1.0 if (sum(key_side_votes) >= 0.0) else -1.0

    # Smooth linear interpolation across any occluded frames + gentle 3-tap temporal smoothing
    interp_tracks: list[dict[str, object]] = []
    for i in range(n_frames):
        if raw_tracks[i] is not None:
            interp_tracks.append(dict(raw_tracks[i]))  # type: ignore[arg-type]
        else:
            prev_i = max([v for v in valid_idxs if v < i], default=valid_idxs[0])
            next_i = min([v for v in valid_idxs if v > i], default=valid_idxs[-1])
            tp = raw_tracks[prev_i]
            tn = raw_tracks[next_i]
            assert tp is not None and tn is not None
            alpha = 0.0 if next_i == prev_i else (i - prev_i) / float(next_i - prev_i)
            d: dict[str, object] = {}
            for k in ("x", "y", "scale", "yaw", "pitch", "roll", "jaw_deg", "top_y", "bot_y", "face_luma_p90", "face_luma_p15"):
                d[k] = float(tp[k]) * (1.0 - alpha) + float(tn[k]) * alpha  # type: ignore[arg-type]
            d["oval"] = (tp["oval"] * (1.0 - alpha) + tn["oval"] * alpha).astype(np.float32)  # type: ignore[operator]
            interp_tracks.append(d)

    # Light temporal smoothing on pose scalars & oval polygons for rock-solid cinema tracking
    poses_for_blender: list[dict[str, float]] = []
    ovals_smooth: list[np.ndarray] = []
    for i in range(n_frames):
        i0, i1 = max(0, i - 1), min(n_frames - 1, i + 1)
        ws = [0.25, 0.50, 0.25] if (i0 < i < i1) else ([0.70, 0.30] if i == 0 else [0.30, 0.70])
        idxs = [i0, i, i1] if (i0 < i < i1) else ([i, i1] if i == 0 else [i0, i])
        p_out: dict[str, float] = {}
        for k in ("x", "y", "scale", "yaw", "pitch", "roll", "jaw_deg"):
            p_out[k] = sum(float(interp_tracks[j][k]) * wj for j, wj in zip(idxs, ws, strict=False))  # type: ignore[arg-type]
        poses_for_blender.append(p_out)
        ov_s = sum(interp_tracks[j]["oval"] * wj for j, wj in zip(idxs, ws, strict=False))  # type: ignore[operator]
        ovals_smooth.append(ov_s.astype(np.float32))

    # 2. Render 97,880-vertex 3D photogrammetry skull sequence in Blender 5.3 Cycles Metal GPU!
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="occ_cycles_skull_") as td:
        td_p = Path(td)
        out_dir = td_p / "skull_rgba"
        script_p = td_p / "cycles_3d_skull.py"
        script_p.write_text(_blender_cycles_3d_skull_script(), encoding="utf-8")
        cfg = {
            "glb_path": str(skull_glb),
            "out_dir": str(out_dir),
            "width": w,
            "height": h,
            "fps": fps,
            "poses": poses_for_blender,
            "key_side": detected_key_side,
            "key_energy": key_energy,
            "fill_energy": fill_energy,
            "ao_power": ao_power,
            "bone_roughness": bone_roughness,
            "bone_tex_path": str(bone_tex_path) if (bone_tex_path and bone_tex_path.exists()) else "",
            "samples": samples,
        }
        res = subprocess.run(
            [blender_bin, "--background", "--python", str(script_p), "--", json.dumps(cfg)],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        if res.returncode != 0 or "CYCLES_3D_SKULL_DONE" not in (res.stdout or ""):
            raise RuntimeError(
                f"Blender Cycles 3D Skull failed (rc={res.returncode}):\n"
                f"STDOUT: {(res.stdout or '')[-700:]}\nSTDERR: {(res.stderr or '')[-700:]}"
            )

        # 3. Compute dense optical flow between consecutive frames to protect Tex's real descending hand strictly ON TOP!
        grays = [cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY) for fr in frames_rgb]
        yy_grid = np.arange(h, dtype=np.float32)[:, None]
        # Organic ragged horizontal peel-line noise (visceral torn-flesh edge, NOT a sterile laser line!)
        rng = np.random.default_rng(141)
        ragged_1d = cv2.GaussianBlur(rng.normal(0.0, 1.0, size=(1, w)).astype(np.float32), (31, 1), 7.0)[0]
        ragged_1d = (ragged_1d / max(1e-5, float(np.std(ragged_1d)))) * 11.0  # ±11px organic irregular skin tear

        tmp_vid = output_mp4.with_name(f"{output_mp4.stem}_skull3d_noaud.mp4")
        enc = subprocess.Popen(
            [
                "ffmpeg", "-y", "-v", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps:.3f}",
                "-i", "pipe:0",
                "-c:v", "libx264", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(tmp_vid),
            ],
            stdin=subprocess.PIPE,
        )
        assert enc.stdin is not None
        try:
            for i, rgb in enumerate(frames_rgb):
                bf = rgb.astype(np.float32) / 255.0
                tr = interp_tracks[i]
                oval = ovals_smooth[i]
                top_y = float(tr["top_y"])  # type: ignore[arg-type]
                bot_y = float(tr["bot_y"])  # type: ignore[arg-type]
                face_h = max(30.0, bot_y - top_y)

                # Monotonic descending hand-wipe progress synchronized to Tex's downward hand drag!
                frac = i / float(max(1, n_frames - 1))
                if frac <= wipe_start_frac:
                    wipe_p = 0.0
                elif frac >= wipe_end_frac:
                    wipe_p = 1.18
                else:
                    u = (frac - wipe_start_frac) / max(1e-4, wipe_end_frac - wipe_start_frac)
                    wipe_p = u * u * (3.0 - 2.0 * u) * 1.18

                if wipe_p <= 0.01:
                    enc.stdin.write(rgb.tobytes())
                    continue

                sk_bgra = cv2.imread(str(out_dir / f"skull_{i:04d}.png"), cv2.IMREAD_UNCHANGED)
                if sk_bgra is None or sk_bgra.shape[2] < 4:
                    enc.stdin.write(rgb.tobytes())
                    continue
                if sk_bgra.shape[1] != w or sk_bgra.shape[0] != h:
                    sk_bgra = cv2.resize(sk_bgra, (w, h), interpolation=cv2.INTER_AREA)
                sk_rgb = cv2.cvtColor(sk_bgra[..., :3], cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                sk_a = sk_bgra[..., 3].astype(np.float32) / 255.0

                # Match 3D Cycles skull spatial lighting & exposure directly to Tex's REAL on-set camera light field!
                # Extracts smooth low-frequency spatial illumination from Tex's real face so camera-left falls off into
                # identical nocturnal shadow and camera-right matches his exact skin/hand/neck exposure (ZERO white mask pop!).
                bf_luma = 0.299 * bf[..., 0] + 0.587 * bf[..., 1] + 0.114 * bf[..., 2]
                if float(np.sum(sk_a > 0.20)) > 50:
                    sk_luma = 0.299 * sk_rgb[..., 0] + 0.587 * sk_rgb[..., 1] + 0.114 * sk_rgb[..., 2]
                    # Match real camera shallow-DOF optical MTF softness so 3D skull shares identical focus plane!
                    sk_luma = cv2.GaussianBlur(sk_luma, (5, 5), 1.25)
                    sk_p95 = max(0.08, float(np.percentile(sk_luma[sk_a > 0.20], 95)))
                    sk_rel = np.clip(sk_luma / sk_p95, 0.0, 1.15)

                    # Extract Tex's real spatial light field on this exact frame (low-frequency luminance across his face!)
                    k_lf = max(31, int(round(face_h * 0.28)) | 1)
                    real_light_field = cv2.GaussianBlur(bf_luma, (k_lf, k_lf), k_lf * 0.30)
                    lf_hi = max(0.12, float(np.percentile(real_light_field[sk_a > 0.20], 92)))
                    # Blend 3D Cycles shading (eye sockets/teeth/bone AO) with Tex's REAL spatial shadow-to-key field!
                    spatial_mod = np.clip(real_light_field / lf_hi, 0.14, 1.12)
                    # Anchor bone highlight cleanly to Tex's real cheek highlight (0.94x so 28 teeth & cheekbones read!)
                    target_hi = float(np.clip(float(tr["face_luma_p90"]) * 0.94, 0.24, 0.72))  # type: ignore[arg-type]
                    target_lo = float(np.clip(float(tr["face_luma_p15"]) * 0.55, 0.006, 0.08))  # type: ignore[arg-type]
                    bone_shaded = np.power(sk_rel, 1.02) * (0.46 + 0.54 * spatial_mod)
                    sk_matched_luma = np.clip(target_lo + bone_shaded * (target_hi - target_lo), 0.0, 0.85)
                    cam_mean = np.mean(bf[sk_a > 0.20], axis=0)
                    cam_tint = np.clip(cam_mean / max(0.05, float(np.mean(cam_mean))), 0.84, 1.16)
                    sk_matched = np.clip(sk_matched_luma[..., None] * cam_tint[None, None, :], 0.0, 1.0)
                else:
                    sk_matched = sk_rgb

                # Build organic feathered full-cranium mask (extends into hairline, ZERO thick black halo ring!)
                face_mask = np.zeros((h, w), dtype=np.float32)
                cv2.fillConvexPoly(face_mask, cv2.convexHull(oval.astype(np.int32)), 1.0)
                face_soft = cv2.GaussianBlur(face_mask, (21, 21), 6.5)
                # Subtle narrow recess ONLY immediately inside the skull's own contour (eliminates AR sticker ring!)
                sk_dil = cv2.dilate(sk_a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
                rim_shadow = cv2.GaussianBlur(np.clip(sk_dil - sk_a, 0.0, 1.0), (15, 15), 4.0) * face_soft

                # Smooth natural descending hand-wipe frontier (ZERO cartoon zig-zag black line!)
                y_wipe_line = (top_y - face_h * 0.24) + wipe_p * (face_h * 1.32)
                above_wipe = np.clip((y_wipe_line - yy_grid) / max(18.0, face_h * 0.12), 0.0, 1.0)
                # Subtle organic shadow feather right under the dragging fingers (NO hard black zig-zag!)
                crease_band = np.exp(-(((yy_grid - (y_wipe_line - 2.0)) / max(12.0, face_h * 0.07)) ** 2))
                crease_mask = crease_band * face_soft * (0.28 if wipe_p < 1.02 else 0.0)

                # REAL FOREGROUND HAND PROTECTION via optical flow downward motion (during hand wipe frames only!)
                hand_protect = np.zeros((h, w), dtype=np.float32)
                if 0 < i < n_frames - 1 and wipe_p < 1.08:
                    flow = cv2.calcOpticalFlowFarneback(grays[i - 1], grays[i], None, 0.5, 2, 13, 2, 5, 1.1, 0)
                    vy = flow[..., 1]
                    band_near_hand = np.exp(-(((yy_grid - (y_wipe_line + face_h * 0.12)) / max(18.0, face_h * 0.30)) ** 2))
                    bright_fg = np.clip((grays[i].astype(np.float32) / 255.0 - 0.14) / 0.22, 0.0, 1.0)
                    down_motion = np.clip((vy - 1.8) / 4.5, 0.0, 1.0)
                    hp = down_motion * bright_fg * band_near_hand
                    if float(np.max(hp)) > 0.15:
                        hand_protect = cv2.GaussianBlur(np.clip(hp * 1.6, 0.0, 1.0), (15, 15), 4.0)

                wipe_eff = np.clip(above_wipe * (1.0 - hand_protect * 0.96), 0.0, 1.0)
                # Close any tiny alpha pinhole under the zygomatic arch so bright skin doesn't poke through hollow bone!
                sk_closed = cv2.morphologyEx(sk_a, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
                zyg_shadow = np.clip(sk_closed - sk_a, 0.0, 1.0) * face_soft * wipe_eff
                # Softly feathered 3D skull alpha locked strictly inside extended cranium/face silhouette
                sk_a_soft = cv2.GaussianBlur(sk_a, (7, 7), 1.8)
                bone_a_raw = np.clip(sk_a_soft * face_soft * wipe_eff, 0.0, 1.0)
                # Organic sub-dermal skin-to-bone edge decay: subtle real skin/beard/temple contour bleeds
                # organically over the outer perimeter so the bone reads INSIDE his head rather than as a floating mask!
                inner_core = cv2.erode(face_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23)))
                inner_soft = cv2.GaussianBlur(inner_core, (25, 25), 8.0)
                bleed = float(np.clip(subdermal_skin_bleed, 0.0, 0.45))
                bone_a = np.clip(bone_a_raw * (1.0 - bleed * (1.0 - inner_soft * 0.65)), 0.0, 1.0)[..., None]
                # REAL LIVE HAND-CAST SHADOW ONTO THE 3D BONE!
                # Tex's real moving hand sits ~5cm in front of his face and blocks the directional streetlight,
                # casting a soft penumbra shadow across the 3D bone behind his fingers!
                hand_cast_shadow = np.zeros((h, w), dtype=np.float32)
                if float(np.max(hand_protect)) > 0.05:
                    sh_dx = -detected_key_side * 22.0
                    sh_dy = 14.0
                    M_sh = np.float32([[1.0, 0.0, sh_dx], [0.0, 1.0, sh_dy]])
                    shifted_h = cv2.warpAffine(hand_protect, M_sh, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
                    hand_cast_shadow = cv2.GaussianBlur(shifted_h, (29, 29), 9.0) * (1.0 - hand_protect)

                # Bleed subtle real camera sensor micro-grit into the bone so it shares identical lens texture!
                bf_hp = (bf_luma - cv2.GaussianBlur(bf_luma, (7, 7), 1.8))[..., None]
                sk_organic = np.clip((sk_matched * (1.0 - hand_cast_shadow[..., None] * 0.68)) + bf_hp * 0.45, 0.0, 1.0)
                # Eliminate ANY bright human cheek/jaw flesh sticking out behind the narrower anatomical skull!
                # Inside Tex's face oval (`face_soft`), wherever the skull silhouette ends (`1 - sk_a_soft`),
                # smoothly pull residual skin into deep nocturnal hood/neck shadow (`* 0.14`) so ZERO human chin peeks out!
                cheek_excess = np.clip(face_soft * (1.0 - sk_a_soft), 0.0, 1.0) * wipe_eff
                base_recessed = bf * (
                    1.0
                    - np.clip(
                        rim_shadow * wipe_eff * hollow_edge_shadow * 0.45 + zyg_shadow * 0.85 + cheek_excess * 0.86,
                        0.0,
                        0.92,
                    )[..., None]
                )
                comp = base_recessed * (1.0 - bone_a) + sk_organic * bone_a
                comp = comp * (1.0 - (crease_mask * peel_crease_darkness * (1.0 - hand_protect))[..., None])
                comp = comp * (1.0 - hand_protect[..., None]) + bf * hand_protect[..., None]

                rgb_out = np.clip(comp * 255.0 + 0.5, 0, 255).astype(np.uint8)
                enc.stdin.write(rgb_out.tobytes())
        finally:
            enc.stdin.close()
            rc = enc.wait()
            if rc != 0:
                raise RuntimeError(f"3D Cycles Skull FFmpeg encode failed (rc={rc})")

    mux = subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(tmp_vid), "-i", str(input_mp4),
            "-map", "0:v:0", "-map", "1:a:0?",
            "-c:v", "copy", "-c:a", "copy", "-shortest", "-movflags", "+faststart",
            str(output_mp4),
        ],
        capture_output=True,
        check=False,
    )
    tmp_vid.unlink(missing_ok=True)
    if mux.returncode != 0:
        raise RuntimeError(f"3D Cycles Skull audio mux failed: {mux.stderr.decode('utf-8', errors='replace')}")
    return output_mp4

