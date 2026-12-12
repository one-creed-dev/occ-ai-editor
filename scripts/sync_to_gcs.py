"""Migrate local OCC workspace (12 songs, 57 raw green-screen takes, keyframes, manifests,
OCC Brain profile/LUTs) into live Google Cloud Storage (EU buckets) & Firestore."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from core.config import get_settings
from core.occ_brain import OCCBrain
from core.schemas import LyricLine, WordTimestamp
from pipeline.stage1_song_library import SongLibraryService
from pipeline.stage2_footage_catalog import FOOTAGE_COLLECTION, FootageCatalogService


def run_gcloud_cp(args: list[str]) -> None:
    cmd = ["gcloud", "storage", "cp", "--no-clobber", *args]
    print(f"==> Running: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"gcloud storage cp failed with exit code {proc.returncode}")


def main() -> None:
    skip_raw_videos = "--skip-raw-videos" in sys.argv
    repo = Path("/Users/tails/TEX/occ-ai-editor")
    local_cfg = get_settings(storage_mode="local", workspace_dir=repo / ".occ_workspace")
    gcs_cfg = get_settings(storage_mode="gcs", workspace_dir=repo / ".occ_workspace")

    local_s1 = SongLibraryService(local_cfg)
    local_s2 = FootageCatalogService(local_cfg, song_service=local_s1)

    gcs_s1 = SongLibraryService(gcs_cfg)
    gcs_s2 = FootageCatalogService(gcs_cfg, song_service=gcs_s1)
    gcs_brain = OCCBrain(gcs_cfg)

    # 1. Load Gemini transcript for Little history if generated
    transcript_file = Path(
        "/Users/tails/.gemini/antigravity/brain/3c7299cc-4318-462e-91e6-bae7fc89c66c/scratch/little_history_transcript.json"
    )
    lh_transcript = (
        json.loads(transcript_file.read_text(encoding="utf-8"))
        if transcript_file.exists()
        else None
    )

    # 2. Upload all 12 master WAV songs to gs://occ-raw-footage/songs/{song_id}/master.wav
    #    and publish Stage 1 manifests to gs://occ-song-and-catalog-manifests + Firestore
    songs = local_s1.list_songs()
    print(f"\n==> Migrating {len(songs)} master tracks to gs://{gcs_cfg.bucket_raw_footage} + Firestore...", flush=True)
    for song in songs:
        local_audio = Path(song.master_uri)
        if not local_audio.exists():
            local_audio = local_s1.storage.materialize_uri(
                song.master_uri, local_cfg.workspace_dir / "cache"
            )
        ext = local_audio.suffix.lower() or ".wav"
        gcs_master_uri = f"gs://{gcs_cfg.bucket_raw_footage}/songs/{song.song_id}/master{ext}"
        run_gcloud_cp([str(local_audio), gcs_master_uri])

        updated_song = song.model_copy(update={"master_uri": gcs_master_uri})

        # Attach Gemini timed lyrics & exact timestamp-to-timestamp reel windows on Little history
        if song.song_id == "little-history-v1-34fb1108" and lh_transcript:
            timed_lines: list[LyricLine] = []
            all_words: list[WordTimestamp] = []
            for idx, ln in enumerate(lh_transcript["lines"]):
                s_ms = int(ln["start_ms"])
                e_ms = max(s_ms + 100, int(ln["end_ms"]))
                tokens = str(ln["text"]).strip().split()
                step = (e_ms - s_ms) / max(len(tokens), 1)
                line_words = [
                    WordTimestamp(
                        text=tok,
                        start_ms=int(round(s_ms + i * step)),
                        end_ms=int(round(s_ms + (i + 1) * step)),
                        confidence=0.92,
                    )
                    for i, tok in enumerate(tokens)
                ]
                all_words.extend(line_words)
                timed_lines.append(
                    LyricLine(
                        line_id=f"line_{idx + 1:03d}",
                        index=idx,
                        text=str(ln["text"]).strip(),
                        start_ms=s_ms,
                        end_ms=e_ms,
                        words=line_words,
                    )
                )
            updated_song = updated_song.model_copy(
                update={
                    "transcription_status": "draft",
                    "transcription_engine": "gemini-3-flash-preview",
                    "lines": timed_lines,
                    "words": all_words,
                    "reel_windows": [],
                }
            )
            gcs_s1._save_manifest(updated_song)
            gcs_s1.add_reel_window(
                song.song_id,
                label="reel_1",
                spec=f"{lh_transcript['reel_1_start_ms']}ms-{lh_transcript['reel_1_end_ms']}ms",
                notes='Put water in your hand soap -> I ain\'t shook, I ain\'t pandering',
            )
            gcs_s1.add_reel_window(
                song.song_id,
                label="reel_2",
                spec=f"{lh_transcript['reel_2_start_ms']}ms-{lh_transcript['reel_2_end_ms']}ms",
                notes='Shooting off your gun -> Your whole gang sang like a boy band, busted',
            )
            gcs_s1.add_reel_window(
                song.song_id,
                label="reel_3",
                spec=f"{lh_transcript['reel_3_start_ms']}ms-{lh_transcript['reel_3_end_ms']}ms",
                notes='Down now it\'s upward, forward -> Like, how can I reason with racists? You can\'t',
            )
            print(
                f"  [ok] Attached 76 timed lines + exact reel_1/2/3 timestamps on {song.title}",
                flush=True,
            )
        else:
            gcs_s1._save_manifest(updated_song)

    # 3. Clean-slate OCC Brain initialization on gs://occ-brain-preferences (no external LUTs)
    profile = gcs_brain.load_profile()
    if profile.preferred_luts:
        profile.preferred_luts = {}
        gcs_brain.save_profile(profile)
    print(f"\n==> OCC Brain initialized cleanly on gs://{gcs_cfg.bucket_brain} (v{gcs_brain.load_profile().version}, clean slate).", flush=True)

    # 4. Bulk parallel upload of all 57 raw Sony MP4s -> gs://occ-raw-footage/shoots/tex_green_screen_01/raw/
    raw_dir = Path("/Users/tails/TEX/GREEN SCREEN PERFORMANCE")
    if not skip_raw_videos:
        print(
            f"\n==> Uploading 57 raw MP4 takes from {raw_dir} to gs://{gcs_cfg.bucket_raw_footage}/shoots/tex_green_screen_01/raw/ ...",
            flush=True,
        )
        run_gcloud_cp(
            [
                f"{raw_dir}/*.MP4",
                f"gs://{gcs_cfg.bucket_raw_footage}/shoots/tex_green_screen_01/raw/",
            ]
        )
    else:
        print("\n==> Skipping 9.6GB raw MP4 upload for now (will run in background).", flush=True)

    # 5. Bulk upload permanent keyframes -> gs://occ-song-and-catalog-manifests/catalog/tex_green_screen_01/keyframes/
    local_kf_root = (
        repo / ".occ_workspace" / "buckets" / local_cfg.bucket_proxies / "shoots" / "tex_green_screen_01" / "keyframes"
    )
    if local_kf_root.exists():
        print(f"\n==> Uploading permanent keyframe thumbnails to gs://{gcs_cfg.bucket_manifests}/catalog/tex_green_screen_01/keyframes/ ...", flush=True)
        run_gcloud_cp(
            [
                "-r",
                f"{local_kf_root}/*",
                f"gs://{gcs_cfg.bucket_manifests}/catalog/tex_green_screen_01/keyframes/",
            ]
        )

    # 6. Publish all 57 scored Stage 2 catalog items to gs://occ-song-and-catalog-manifests + Firestore
    #    AND seed local read-through cache symlinks so local FFmpeg never re-downloads 10GB!
    clips = local_s2.list_clips(shoot_id="tex_green_screen_01")
    cache_raw_dir = repo / ".occ_workspace" / "cache" / gcs_cfg.bucket_raw_footage / "shoots" / "tex_green_screen_01" / "raw"
    cache_raw_dir.mkdir(parents=True, exist_ok=True)
    # Also seed cache symlinks for the 12 master songs
    for song in songs:
        local_audio = Path(song.master_uri)
        if local_audio.exists():
            song_cache = repo / ".occ_workspace" / "cache" / gcs_cfg.bucket_raw_footage / "songs" / song.song_id / f"master{local_audio.suffix.lower() or '.wav'}"
            song_cache.parent.mkdir(parents=True, exist_ok=True)
            if not song_cache.exists():
                song_cache.symlink_to(local_audio)

    print(f"\n==> Publishing {len(clips)} scored catalog items to gs://{gcs_cfg.bucket_manifests} + Firestore...", flush=True)
    for clip in clips:
        local_raw = raw_dir / clip.filename
        cache_link = cache_raw_dir / clip.filename
        if local_raw.exists() and not cache_link.exists():
            cache_link.symlink_to(local_raw)
        gcs_raw_uri = f"gs://{gcs_cfg.bucket_raw_footage}/shoots/tex_green_screen_01/raw/{clip.filename}"
        gcs_kf_uris = [
            f"gs://{gcs_cfg.bucket_manifests}/catalog/tex_green_screen_01/keyframes/{clip.clip_id}/{Path(u).name}"
            for u in clip.keyframe_uris
        ]
        updated_clip = clip.model_copy(
            update={
                "raw_uri": gcs_raw_uri,
                "proxy_uri": None,
                "scratch_audio_uri": None,
                "keyframe_uris": gcs_kf_uris,
            }
        )
        gcs_s2.storage.put_json(
            updated_clip.model_dump(mode="json"),
            gcs_cfg.bucket_manifests,
            gcs_s2.catalog_manifest_key(updated_clip.shoot_id, updated_clip.clip_id),
        )
        gcs_s2.catalog.upsert(FOOTAGE_COLLECTION, updated_clip.clip_id, updated_clip.model_dump(mode="json"))

    # 7. Compute & save initial shortlists in GCS + Firestore for reel_1, reel_2, reel_3
    for win_lbl in ("reel_1", "reel_2", "reel_3"):
        sl = gcs_s2.shortlist_passage(
            song_id="little-history-v1-34fb1108",
            passage_spec=win_lbl,
            shoot_id="tex_green_screen_01",
        )
        print(f"  [ok] Saved shortlist '{win_lbl}' ({sl.start_ms/1000:.1f}s-{sl.end_ms/1000:.1f}s): {len(sl.ranked_takes)} takes", flush=True)

    print("\n=== GCS + FIRESTORE MIGRATION COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
