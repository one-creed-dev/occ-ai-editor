from pathlib import Path

import cv2
import numpy as np
import piq
import torch
from skimage.metrics import structural_similarity as ssim


def run_proving_challenge(*, challenge: dict, work_dir: Path, workshop_assets: dict, gemini=None) -> dict:
    sample_video = workshop_assets.get('sample_video')
    if not sample_video or not sample_video.exists():
        raise FileNotFoundError(f"Sample video not found at {sample_video}")

    # 1. Extract 6 sequential frames
    cap = cv2.VideoCapture(str(sample_video))
    frames = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, 24)
    for _ in range(6):
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(cv2.resize(frame, (320, 180)))
    cap.release()

    while len(frames) < 6:
        frames.append(np.zeros((180, 320, 3), dtype=np.uint8))

    # 2. Inject pure-black dropped frame at index 2
    frames[2] = np.zeros_like(frames[2])

    # 3. Inject heavy static-noise corrupted frame at index 4
    frames[4] = np.random.randint(0, 256, frames[4].shape, dtype=np.uint8)

    # 4. Run detection (Luma, BRISQUE, SSIM)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    processed_panels = []
    flagged_indices = []
    metrics_log = {}

    last_clean_gray = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)

    for i, frame in enumerate(frames):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean_luma = np.mean(gray)

        current_ssim = ssim(last_clean_gray, gray, data_range=255)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        tensor = tensor.to(device)
        try:
            brisque_score = piq.brisque(tensor, data_range=1.0).item()
        except Exception:
            brisque_score = 100.0

        is_black = mean_luma < 2.0
        is_noisy = brisque_score > 70.0 or (current_ssim < 0.2 and mean_luma > 10.0)
        is_flagged = is_black or is_noisy

        if is_flagged:
            flagged_indices.append(i)
        else:
            last_clean_gray = gray

        metrics_log[f"frame_{i}"] = {
            "luma": float(mean_luma),
            "ssim": float(current_ssim),
            "brisque": float(brisque_score),
            "flagged": is_flagged
        }

        # 5. Render panel
        panel = frame.copy()
        color = (0, 0, 255) if is_flagged else (0, 255, 0)
        cv2.rectangle(panel, (0, 0), (panel.shape[1], panel.shape[0]), color, 6)
        
        status_text = "FLAGGED" if is_flagged else "OK"
        cv2.putText(panel, f"[{i}] {status_text}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(panel, f"Luma: {mean_luma:.1f}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(panel, f"SSIM: {current_ssim:.2f}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(panel, f"BRISQ: {brisque_score:.1f}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        processed_panels.append(panel)

    # Combine into 6-panel strip
    strip = np.hstack(processed_panels)
    proof_path = work_dir / "final_composite_diagnostic_strip.png"
    cv2.imwrite(str(proof_path), strip)

    return {
        "proof_image": str(proof_path),
        "captain_notes": "Extracted 6 sequential frames, injected black drop at #2 and static noise at #4. Ran deterministic SSIM, piq.brisque, and luminance checks to flag bad frames. Rendered 6-panel diagnostic strip with HUD.",
        "metrics": {
            "flagged_indices": flagged_indices,
            "frame_metrics": metrics_log
        }
    }
