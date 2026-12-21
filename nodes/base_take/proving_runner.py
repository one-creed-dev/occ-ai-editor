"""Node 2 Proving Runner (`base_take`): Executes the Proving Ground challenge."""

from pathlib import Path

import cv2
import librosa
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from PIL import Image, ImageDraw


def run_proving_challenge(*, challenge: dict, work_dir: Path, workshop_assets: dict, gemini=None) -> dict:
    """Executes the base_take proving challenge: deterministic lip-sync analysis."""
    video_path = workshop_assets.get('sample_performance_video') or workshop_assets.get('sample_video')
    audio_path = workshop_assets.get('sample_audio')
    blazeface_model_path = workshop_assets.get('blazeface_model')

    if not video_path or not audio_path or not blazeface_model_path or not video_path.exists() or not audio_path.exists() or not blazeface_model_path.exists():
        return _generate_fallback_proof(work_dir)

    # 1. Audio Analysis (RMS Envelope)
    y, sr = librosa.load(str(audio_path), sr=None)
    rms = librosa.feature.rms(y=y)[0]
    rms_normalized = rms / (np.max(rms) + 1e-6)
    audio_duration = len(y) / sr

    # 2. Video Analysis (Face/Mouth Motion)
    cap = cv2.VideoCapture(str(video_path))
    
    base_options = python.BaseOptions(model_asset_path=str(blazeface_model_path))
    options = vision.FaceDetectorOptions(base_options=base_options, min_detection_confidence=0.35)
    detector = vision.FaceDetector.create_from_options(options)

    frames = []
    mouth_energies = []
    presence_mask = []
    prev_gray = None
    prev_face_box = None
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        gray_clahe = clahe.apply(gray)
        rgb_clahe = cv2.cvtColor(gray_clahe, cv2.COLOR_GRAY2RGB)
        
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_clahe)
        detection_result = detector.detect(mp_image)
        
        energy = 0.0
        present = False
        
        if detection_result.detections:
            present = True
            bbox = detection_result.detections[0].bounding_box
            curr_face = (bbox.origin_x, bbox.origin_y, bbox.width, bbox.height)
            
            if prev_face_box is not None:
                alpha = 0.2
                prev_face_box = (
                    int(alpha * curr_face[0] + (1 - alpha) * prev_face_box[0]),
                    int(alpha * curr_face[1] + (1 - alpha) * prev_face_box[1]),
                    int(alpha * curr_face[2] + (1 - alpha) * prev_face_box[2]),
                    int(alpha * curr_face[3] + (1 - alpha) * prev_face_box[3])
                )
            else:
                prev_face_box = curr_face
                
            fx, fy, fw, fh = prev_face_box
            mx = fx + int(fw * 0.25)
            my = fy + int(fh * 0.6)
            mw = int(fw * 0.5)
            mh = int(fh * 0.4)
            
            h_img, w_img = gray.shape
            mx, my = max(0, mx), max(0, my)
            mw, mh = min(w_img - mx, mw), min(h_img - my, mh)
            
            cv2.rectangle(rgb_frame, (mx, my), (mx+mw, my+mh), (0, 255, 0), 2)
            
            if prev_gray is not None and mw > 0 and mh > 0:
                prev_roi = prev_gray[my:my+mh, mx:mx+mw]
                curr_roi = gray[my:my+mh, mx:mx+mw]
                if prev_roi.shape == curr_roi.shape and prev_roi.size > 0:
                    flow = cv2.calcOpticalFlowFarneback(prev_roi, curr_roi, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                    mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                    energy = float(np.mean(mag))
        else:
            prev_face_box = None
            cv2.putText(rgb_frame, "SUBJECT ABSENT", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (150, 150, 150), 2)
            energy = 0.0
            
        frames.append(rgb_frame)
        mouth_energies.append(energy)
        presence_mask.append(present)
        prev_gray = gray
        
        if len(frames) >= 300:  # Safety limit
            break
            
    cap.release()

    if not frames:
        return _generate_fallback_proof(work_dir)

    mouth_energies = np.array(mouth_energies)
    max_energy = np.max(mouth_energies)
    mouth_energies_norm = mouth_energies / (max_energy + 1e-6) if max_energy > 0 else mouth_energies

    if len(mouth_energies_norm) > 0 and len(rms_normalized) > 0:
        rms_resized = np.interp(
            np.linspace(0, 1, len(mouth_energies_norm)),
            np.linspace(0, 1, len(rms_normalized)),
            rms_normalized
        )
        valid_idx = np.array(presence_mask, dtype=bool)
        if np.any(valid_idx):
            correlation_score = float(np.corrcoef(rms_resized[valid_idx], mouth_energies_norm[valid_idx])[0, 1])
            if np.isnan(correlation_score):
                correlation_score = 0.0
        else:
            correlation_score = 0.0
    else:
        correlation_score = 0.0

    face_presence_ratio = float(np.mean(presence_mask)) if presence_mask else 0.0

    # 3. Visualization (Proof Strip)
    num_frames = len(frames)
    indices = np.linspace(0, num_frames - 1, min(4, num_frames), dtype=int)
    sampled_frames = [frames[i] for i in indices]

    thumb_w, thumb_h = 480, 270
    strip_w = thumb_w * 4
    strip_h = thumb_h + 200

    canvas = Image.new('RGB', (strip_w, strip_h), color=(30, 30, 30))
    draw = ImageDraw.Draw(canvas)

    for i, frame_rgb in enumerate(sampled_frames):
        img = Image.fromarray(frame_rgb).resize((thumb_w, thumb_h))
        canvas.paste(img, (i * thumb_w, 0))
        draw.text((i * thumb_w + 10, 10), f"Frame {indices[i]}", fill=(255, 255, 255))

    chart_y_start = thumb_h + 20
    chart_h = 160
    
    draw.text((10, chart_y_start - 15), "Audio RMS Envelope (Blue Bars) vs Mouth Motion Energy (Red Line)", fill=(255, 255, 255))
    
    # Draw Audio RMS (Blue Bars)
    rms_x_step = strip_w / len(rms_normalized)
    for i in range(len(rms_normalized)):
        x = i * rms_x_step
        y_val = rms_normalized[i] * chart_h
        draw.rectangle([x, chart_y_start + chart_h - y_val, x + max(1, rms_x_step - 1), chart_y_start + chart_h], fill=(100, 150, 255))

    # Draw Mouth Energy (Red Line) & Absent Indicator (Grey)
    if len(mouth_energies_norm) > 1:
        mouth_x_step = strip_w / len(mouth_energies_norm)
        for i in range(len(mouth_energies_norm) - 1):
            x1 = i * mouth_x_step + (mouth_x_step / 2)
            x2 = (i + 1) * mouth_x_step + (mouth_x_step / 2)
            
            if not presence_mask[i]:
                draw.rectangle([x1 - mouth_x_step/2, chart_y_start, x2 - mouth_x_step/2, chart_y_start + chart_h], fill=(80, 80, 80))
            else:
                y1 = chart_y_start + chart_h - (mouth_energies_norm[i] * chart_h)
                y2 = chart_y_start + chart_h - (mouth_energies_norm[i+1] * chart_h)
                if presence_mask[i+1]:
                    draw.line([(x1, y1), (x2, y2)], fill=(255, 50, 50), width=3)

    proof_path = work_dir / "base_take_sync_proof.jpg"
    canvas.save(proof_path, quality=90)

    notes = (
        "Hollywood 2024 Craft-First Approach: "
        "Instead of relying on generative AI to guess lip-sync, we deterministically "
        "extract the vocal RMS envelope using librosa and correlate it with physical "
        "mouth motion energy tracked via OpenCV dense optical flow (Farneback) inside "
        "a MediaPipe FaceDetector-tracked lower-face ROI. This provides a mathematical foundation for "
        "ranking takes by true sync accuracy without legacy dependencies, with strict presence gating."
    )

    return {
        'proof_image': str(proof_path),
        'captain_notes': notes,
        'metrics': {
            'frames_analyzed': num_frames,
            'audio_duration_sec': round(audio_duration, 2),
            'max_mouth_opening': float(np.max(mouth_energies)),
            'detector': 'mediapipe.tasks.FaceDetector',
            'face_presence_ratio': round(face_presence_ratio, 3),
            'correlation_score': round(correlation_score, 3)
        }
    }

def _generate_fallback_proof(work_dir: Path) -> dict:
    """Generates a fallback proof image if assets are missing."""
    canvas = Image.new('RGB', (1920, 470), color=(50, 20, 20))
    draw = ImageDraw.Draw(canvas)
    draw.text((50, 200), "FALLBACK: Missing sample_video or sample_audio assets.", fill=(255, 255, 255))
    proof_path = work_dir / "base_take_sync_proof_fallback.jpg"
    canvas.save(proof_path, quality=90)
    return {
        'proof_image': str(proof_path),
        'captain_notes': "Fallback executed due to missing assets.",
        'metrics': {}
    }
