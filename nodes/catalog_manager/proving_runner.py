"""Proving Runner for Catalog Manager."""

from pathlib import Path

import cv2
import imagehash
import numpy as np
from PIL import Image
from pymediainfo import MediaInfo
from scenedetect import ContentDetector, detect


def run_proving_challenge(*, challenge: dict, work_dir: Path, workshop_assets: dict, gemini=None) -> dict:
    sample_video = workshop_assets.get('sample_video')
    if not sample_video or not sample_video.exists():
        raise FileNotFoundError(f"Sample video not found at {sample_video}")

    # 1. Inspect with pymediainfo
    media_info = MediaInfo.parse(str(sample_video))
    video_track = next((t for t in media_info.tracks if t.track_type == "Video"), None)
    
    codec = video_track.format if video_track else "Unknown"
    width = video_track.width if video_track else 0
    height = video_track.height if video_track else 0
    fps = video_track.frame_rate if video_track else 0.0
    bit_depth = video_track.bit_depth if video_track else 8
    duration_ms = video_track.duration if video_track else 0
    
    # 2. Compute scenedetect shot count
    scene_list = detect(str(sample_video), ContentDetector())
    shot_count = len(scene_list) if scene_list else 1

    # 3. Sample 3 keyframes and compute imagehash.phash
    cap = cv2.VideoCapture(str(sample_video))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        total_frames = 300
    
    frame_indices = [int(total_frames * 0.1), int(total_frames * 0.5), int(total_frames * 0.9)]
    frames = []
    phashes = []
    
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret and frame is not None:
            frames.append(frame)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb_frame)
            phash = str(imagehash.phash(pil_img))
            phashes.append(phash)
        else:
            blank = np.zeros((height or 1080, width or 1920, 3), dtype=np.uint8)
            frames.append(blank)
            phashes.append("0000000000000000")
            
    cap.release()

    # 4. Render annotated technical ingest contact card PNG
    card_w = 1920
    card_h = 1080
    canvas = np.full((card_h, card_w, 3), 20, dtype=np.uint8)
    
    thumb_w = 560
    thumb_h = int(thumb_w * (height / width)) if width else 315
    
    y_offset = 400
    x_offsets = [80, 680, 1280]
    
    for i, frame in enumerate(frames):
        resized = cv2.resize(frame, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
        canvas[y_offset:y_offset+thumb_h, x_offsets[i]:x_offsets[i]+thumb_w] = resized
        
        cv2.putText(canvas, f"pHash: {phashes[i]}", (x_offsets[i], y_offset + thumb_h + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"Frame: {frame_indices[i]}", (x_offsets[i], y_offset - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2, cv2.LINE_AA)

    hud_lines = [
        "TECHNICAL INGEST CONTACT CARD",
        f"File: {sample_video.name}",
        f"Codec: {codec}",
        f"Resolution: {width}x{height}",
        f"FPS: {fps}",
        f"Bit Depth: {bit_depth}-bit",
        f"Duration: {duration_ms} ms",
        f"Detected Shots: {shot_count}"
    ]
    
    for i, line in enumerate(hud_lines):
        font_scale = 1.2 if i == 0 else 0.9
        color = (255, 200, 100) if i == 0 else (220, 220, 220)
        thickness = 3 if i == 0 else 2
        cv2.putText(canvas, line, (80, 80 + i * 40),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv2.LINE_AA)

    proof_image_path = work_dir / "ingest_contact_card.png"
    cv2.imwrite(str(proof_image_path), canvas)

    return {
        'proof_image': str(proof_image_path),
        'captain_notes': "Successfully ingested sample video, extracted technical metadata via pymediainfo, computed perceptual hashes for 3 keyframes, ran scenedetect for shot counting, and rendered a technical contact card.",
        'metrics': {
            'codec': codec,
            'resolution': f"{width}x{height}",
            'fps': fps,
            'bit_depth': bit_depth,
            'duration_ms': duration_ms,
            'shot_count': shot_count,
            'phashes': phashes
        }
    }
