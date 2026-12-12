"""End-to-end smoke test covering Stages 1 -> 2 -> 3 -> 4 -> 5 -> 6, surgical re-runs & FastAPI API."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from core.config import OCCSettings
from pipeline.api import create_app
from pipeline.orchestrator import PipelineOrchestrator
from pipeline.stage1_song_library import SongLibraryService
from tests.conftest import mux_synthetic_video, write_wav_pcm16
from tests.test_stage1_song_library import StubWhisperTranscriber


def test_end_to_end_v01_pipeline_and_api(
    tmp_path: Path,
    local_settings: OCCSettings,
    synthetic_master_track: tuple[Path, np.ndarray, int],
) -> None:
    master_wav, master_samples, sr = synthetic_master_track

    # Stage 1: Ingest track with lyrics + custom reel window
    lyric_sheet = """
[Verse 1]
Step in the booth with the mandem
One Creed run the ends

[Hook 1]
Ready or not we apply pressure
"""
    s1 = SongLibraryService(settings=local_settings, transcriber=StubWhisperTranscriber())
    song = s1.ingest_song(
        audio_path=master_wav,
        title="Ready or Not",
        lyric_sheet_text=lyric_sheet,
        reel_windows={"reel_1": "00:02-00:06"},
    )

    # Stage 2: Ingest 2 green-screen takes overlapping 2.0s–6.5s
    orch = PipelineOrchestrator(local_settings)
    take_audio = 0.6 * master_samples[int(2.0 * sr) : int(6.5 * sr)]
    take_wav = write_wav_pcm16(tmp_path / "take_audio.wav", take_audio, sr=sr)

    for idx in (1, 2):
        mp4 = mux_synthetic_video(
            tmp_path / f"tex_take_{idx}.mp4",
            take_wav,
            duration_sec=4.5,
            green_screen=True,
            width=360,
            height=640,
            fps=25,
        )
        item = orch.stage2.ingest_clip(video_path=mp4, shoot_id="shoot_e2e", generate_proxy=False)
        assert item.classification == "performance"

    # Stages 3 -> 4 -> 5 -> 6 full edit run
    result = orch.run_full_edit(
        song_id=song.song_id,
        prompt="Gritty 9:16 performance reel for reel_1",
        window_spec="reel_1",
        color_preset="occ_gritty_clean",
        variant_b_color_preset="occ_cold_night",
        caption_style="occ_bold_clean",
        fade_out_ms=800,
    )
    pid = result["project_id"]

    assert result["stage3_rough"]["version"] == 1
    assert result["stage3_rough"]["preview_uri"] is not None
    # Two identical-vibe takes should NOT produce an unrequested composite Variant B
    assert result["stage3_rough"]["variant_b_preview_uri"] is None
    assert result["stage3_rough"]["decision_trail"]["has_distinct_ab"] is False
    assert result["stage4_fine"]["version"] == 1
    assert result["stage5_color"]["version"] == 1
    assert result["stage5_color"]["lut_uri"] is not None
    assert result["stage5_color"]["variant_b_preview_uri"] is not None
    assert result["stage6_captions"]["version"] == 1
    assert result["stage6_captions"]["final_clean_uri"] is not None
    assert result["stage6_captions"]["final_sfx_uri"] is not None
    assert result["stage6_captions"]["captions_ass_uri"] is not None

    # Surgical re-run of Stage 5 ONLY -> bumps Stage 5 to v2 while Stage 3 stays v1
    s5_v2 = orch.rerun_stage(
        project_id=pid,
        stage="stage5_color",
        params={"preset_name": "occ_high_contrast_hood", "mood_note": "more gritty"},
    )
    assert s5_v2.version == 2
    head = orch.versioning.get_head(pid)
    assert head is not None
    assert head.active_versions["stage3_rough"] == 1
    assert head.active_versions["stage5_color"] == 2
    assert "stage6_captions" in head.stale_stages

    # Verify FastAPI endpoints & Range-streamable video response
    app = create_app(local_settings)
    client = TestClient(app)

    assert client.get("/api/health").status_code == 200
    assert len(client.get("/api/songs").json()) == 1
    assert len(client.get("/api/footage").json()) == 2
    assert len(client.get("/api/projects").json()) == 1

    detail = client.get(f"/api/projects/{pid}").json()
    clean_url = detail["stages"]["stage6_captions"][0]["final_clean_url"]
    assert clean_url.startswith("/api/media/")
    media_resp = client.get(clean_url)
    assert media_resp.status_code == 200
    assert len(media_resp.content) > 1000

    # Submit A/B feedback via API -> updates OCC Brain version
    fb_resp = client.post(
        "/api/brain/feedback",
        json={
            "project_id": pid,
            "stage": "stage5_color",
            "winner_variant": "B",
            "human_note": "Option B is colder and cleaner",
            "option_a_params": {"temperature_shift": 0.0},
            "option_b_params": {"temperature_shift": -0.22},
        },
    )
    assert fb_resp.status_code == 200
    assert fb_resp.json()["brain"]["profile"]["version"] >= 2
