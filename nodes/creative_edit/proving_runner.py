from pathlib import Path

import cv2
import ffmpeg
import librosa
import numpy as np
import opentimelineio as otio


def run_proving_challenge(*, challenge: dict, work_dir: Path, workshop_assets: dict, gemini=None) -> dict:
    """
    Executes the Proving Ground quiz for the Creative Edit Captain.
    Builds an OTIO timeline, slices video to audio beats, renders via ffmpeg-python with a transition,
    and exports a 4-frame contact sheet.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    
    sample_video = workshop_assets.get('sample_video')
    sample_audio = workshop_assets.get('sample_audio')
    
    if not sample_video or not sample_audio:
        raise ValueError("Missing sample_video or sample_audio in workshop_assets")
        
    # 1. Analyze audio for beats using librosa
    y, sr = librosa.load(str(sample_audio), sr=None)
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
    beat_times = librosa.frames_to_time(beat_frames, sr=sr)
    
    valid_beats = [t for t in beat_times if t > 1.0]
    if len(valid_beats) < 3:
        valid_beats = [1.0, 2.0, 3.0]
        
    cut1, cut2, cut3 = valid_beats[0], valid_beats[1], valid_beats[2]
    
    # 2. Build OTIO Timeline
    timeline = otio.schema.Timeline(name="Proving Ground Timeline")
    track = otio.schema.Track(name="Video Track")
    timeline.tracks.append(track)
    
    cap = cv2.VideoCapture(str(sample_video))
    v_fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    clip1 = otio.schema.Clip(
        name="Clip 1",
        media_reference=otio.schema.ExternalReference(target_url=str(sample_video)),
        source_range=otio.opentime.TimeRange(
            start_time=otio.opentime.RationalTime(0, v_fps),
            duration=otio.opentime.RationalTime(cut1 * v_fps, v_fps)
        )
    )
    track.append(clip1)
    
    clip2 = otio.schema.Clip(
        name="Clip 2",
        media_reference=otio.schema.ExternalReference(target_url=str(sample_video)),
        source_range=otio.opentime.TimeRange(
            start_time=otio.opentime.RationalTime(cut1 * v_fps, v_fps),
            duration=otio.opentime.RationalTime((cut2 - cut1) * v_fps, v_fps)
        )
    )
    track.append(clip2)
    
    clip3 = otio.schema.Clip(
        name="Clip 3",
        media_reference=otio.schema.ExternalReference(target_url=str(sample_video)),
        source_range=otio.opentime.TimeRange(
            start_time=otio.opentime.RationalTime(cut2 * v_fps, v_fps),
            duration=otio.opentime.RationalTime((cut3 - cut2) * v_fps, v_fps)
        )
    )
    track.append(clip3)
    
    otio_path = work_dir / "timeline.otio"
    otio.adapters.write_to_file(timeline, str(otio_path))
    
    # 3. Render via ffmpeg-python piping with white-flash/zoom transition
    out_mp4 = work_dir / "rendered_edit.mp4"
    
    process = (
        ffmpeg
        .input('pipe:', format='rawvideo', pix_fmt='bgr24', s=f'{w}x{h}', r=v_fps)
        .output(ffmpeg.input(str(sample_audio)).audio, str(out_mp4), vcodec='libx264', acodec='aac', pix_fmt='yuv420p', t=cut3, loglevel='error')
        .overwrite_output()
        .run_async(pipe_stdin=True)
    )
    
    def get_frame_at(time_sec):
        cap.set(cv2.CAP_PROP_POS_MSEC, time_sec * 1000.0)
        ret, frame = cap.read()
        if not ret:
            return np.zeros((h, w, 3), dtype=np.uint8)
        return frame
        
    trans_dur = 0.3
    current_time = 0.0
    frame_step = 1.0 / v_fps
    
    frames_for_contact_sheet = []
    
    while current_time < cut3:
        frame = get_frame_at(current_time)
        
        is_trans = False
        trans_progress = 0.0
        
        for cut_time in [cut1, cut2]:
            if abs(current_time - cut_time) < trans_dur / 2:
                is_trans = True
                trans_progress = 1.0 - (abs(current_time - cut_time) / (trans_dur / 2))
                break
                
        if is_trans:
            zoom = 1.0 + 0.15 * trans_progress
            M = np.float32([[zoom, 0, (w * 0.5) * (1 - zoom)], [0, zoom, (h * 0.5) * (1 - zoom)]])
            frame = cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REFLECT)
            
            flash_intensity = trans_progress
            frame = cv2.addWeighted(frame, 1.0 - flash_intensity, np.full_like(frame, 255), flash_intensity, 0)
            
        if process.stdin:
            process.stdin.write(frame.tobytes())
        
        # Capture frames for contact sheet around cut1
        if len(frames_for_contact_sheet) == 0 and current_time >= cut1 - 0.5:
            frames_for_contact_sheet.append(frame.copy())
        elif len(frames_for_contact_sheet) == 1 and current_time >= cut1:
            frames_for_contact_sheet.append(frame.copy())
        elif len(frames_for_contact_sheet) == 2 and current_time >= cut1 + 0.1:
            frames_for_contact_sheet.append(frame.copy())
        elif len(frames_for_contact_sheet) == 3 and current_time >= cut1 + 0.5:
            frames_for_contact_sheet.append(frame.copy())
            
        current_time += frame_step
        
    if process.stdin:
        process.stdin.close()
    process.wait()
    cap.release()
    
    # 4. Create 4-frame contact sheet
    if len(frames_for_contact_sheet) < 4:
        frames_for_contact_sheet.extend([np.zeros((h, w, 3), dtype=np.uint8)] * (4 - len(frames_for_contact_sheet)))
        
    thumb_w, thumb_h = w // 2, h // 2
    thumbs = [cv2.resize(f, (thumb_w, thumb_h)) for f in frames_for_contact_sheet]
    
    labels = ["Pre-Cut (-0.5s)", "Cut Peak (Flash)", "Post-Cut (+0.1s)", "Settled (+0.5s)"]
    for i, thumb in enumerate(thumbs):
        cv2.putText(thumb, labels[i], (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        
    top_row = np.hstack((thumbs[0], thumbs[1]))
    bottom_row = np.hstack((thumbs[2], thumbs[3]))
    contact_sheet = np.vstack((top_row, bottom_row))
    
    proof_image = work_dir / "transition_contact_sheet.jpg"
    cv2.imwrite(str(proof_image), contact_sheet)
    
    return {
        'proof_image': str(proof_image),
        'captain_notes': "Built an OTIO timeline with 3 clips sliced to librosa-detected audio beats. Rendered a custom white-flash/zoom transition using OpenCV and muxed with ffmpeg-python. Exported a 4-frame contact sheet showing the transition progression.",
        'metrics': {
            'cut1_time': cut1,
            'cut2_time': cut2,
            'cut3_time': cut3,
            'timeline_tracks': len(timeline.tracks),
            'timeline_clips': len(track)
        }
    }
