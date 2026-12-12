"""Unit & smoke tests for Stage 2: Footage Ingestion, Waveform Sync, Green-Screen & Shortlisting."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from core.config import OCCSettings
from core.gemini_client import Stage2VisionOutput
from core.schemas import (
    ClipSignalMetrics,
    ClipTechnicalMetadata,
    GreenScreenAssessment,
    QualityDefect,
    SubClipMoment,
    SubjectAnnotation,
    SyncResult,
)
from pipeline.stage1_song_library import SongLibraryService
from pipeline.stage2_footage_catalog import FootageCatalogService, match_audio_offset
from tests.conftest import mux_synthetic_video, write_wav_pcm16
from tests.test_stage1_song_library import StubWhisperTranscriber


def test_waveform_sync_handles_positive_and_negative_offsets_with_room_noise(
    synthetic_master_track: tuple[Path, np.ndarray, int],
) -> None:
    _wav, master, sr = synthetic_master_track
    rng = np.random.default_rng(7)

    # Case 1: Clip starts at 2500ms into master track + simulated camera speaker noise & gain drop
    offset_sec = 2.5
    clip_dur_sec = 4.0
    s0 = int(offset_sec * sr)
    s1 = int((offset_sec + clip_dur_sec) * sr)
    noisy_slice = 0.45 * master[s0:s1] + rng.normal(0.0, 0.08, s1 - s0).astype(np.float32)

    match_pos = match_audio_offset(master, noisy_slice, sr=sr, confidence_threshold=0.18)
    assert match_pos.matched is True
    assert abs(match_pos.sync_offset_ms - 2500) <= 25

    # Case 2: Camera starts rolling 1.5s BEFORE master audio begins (negative sync_offset_ms = -1500)
    pre_roll = rng.normal(0.0, 0.03, int(1.5 * sr)).astype(np.float32)
    clip_with_preroll = np.concatenate([pre_roll, 0.5 * master[: int(3.0 * sr)]])
    match_neg = match_audio_offset(master, clip_with_preroll, sr=sr, confidence_threshold=0.18)
    assert match_neg.matched is True
    assert abs(match_neg.sync_offset_ms - (-1500)) <= 25

    # Case 3: Unrelated street ambient noise -> B-roll (not matched)
    ambient = rng.normal(0.0, 0.12, int(4.0 * sr)).astype(np.float32)
    match_broll = match_audio_offset(master, ambient, sr=sr, confidence_threshold=0.18)
    assert match_broll.matched is False


def test_stage1_to_stage2_end_to_end_smoke_green_screen_and_broll(
    tmp_path: Path,
    local_settings: OCCSettings,
    synthetic_master_track: tuple[Path, np.ndarray, int],
) -> None:
    master_wav, master_samples, sr = synthetic_master_track
    rng = np.random.default_rng(2026)

    # 1. Stage 1: Ingest Tex's track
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
        reel_windows={"reel_1": "00:02-00:07"},
    )

    # 2. Synthesize a green-screen performance take covering master 2.5s -> 6.5s (4.0s clip)
    perf_slice = 0.55 * master_samples[int(2.5 * sr) : int(6.5 * sr)] + rng.normal(
        0.0, 0.05, int(4.0 * sr)
    ).astype(np.float32)
    perf_wav = write_wav_pcm16(tmp_path / "perf_scratch.wav", perf_slice, sr=sr)
    perf_mp4 = mux_synthetic_video(
        tmp_path / "tex_gs_take01.mp4",
        perf_wav,
        duration_sec=4.0,
        green_screen=True,
    )

    # 3. Synthesize a non-green-screen B-roll clip with unrelated ambient noise
    broll_audio = rng.normal(0.0, 0.08, int(3.0 * sr)).astype(np.float32)
    broll_wav = write_wav_pcm16(tmp_path / "broll_scratch.wav", broll_audio, sr=sr)
    broll_mp4 = mux_synthetic_video(
        tmp_path / "street_broll_01.mp4",
        broll_wav,
        duration_sec=3.0,
        green_screen=False,
    )

    # 4. Stage 2: Ingest both clips
    s2 = FootageCatalogService(settings=local_settings, song_service=s1)
    perf_item = s2.ingest_clip(video_path=perf_mp4, shoot_id="shoot_gs_01")
    broll_item = s2.ingest_clip(video_path=broll_mp4, shoot_id="shoot_gs_01")

    # Verify performance take auto-classified, synced accurately, mapped lyrics, and detected green screen
    assert perf_item.classification == "performance"
    assert perf_item.sync.matched is True
    assert perf_item.sync.song_id == song.song_id
    assert perf_item.sync.sync_offset_ms is not None
    assert abs(perf_item.sync.sync_offset_ms - 2500) <= 35
    assert "line_002" in perf_item.sync.covered_line_ids
    assert perf_item.signal_metrics.auto_green_screen_detected is True
    assert perf_item.green_screen.is_green_screen is True
    assert perf_item.green_screen.keyable is True
    assert perf_item.proxy_uri is not None
    assert len(perf_item.keyframe_uris) >= 1

    # Verify B-roll clip classified as b_roll and NOT green screen
    assert broll_item.classification == "b_roll"
    assert broll_item.sync.matched is False
    assert broll_item.green_screen.is_green_screen is False


class ScriptedVisionAnalyzer:
    """Controlled vision analyzer to verify comparative 'when would I reach for this?' shortlisting."""

    model_name = "scripted-test-vision"

    def __init__(self, profiles: list[dict[str, object]]) -> None:
        self._profiles = profiles
        self._idx = 0

    def analyze_clip(
        self,
        *,
        proxy_video_path: Path | None,
        keyframe_paths: list[Path],
        technical: ClipTechnicalMetadata,
        sync: SyncResult,
        signal_metrics: ClipSignalMetrics,
        covered_lyrics: list[str],
        occ_taste_hints: list[str] | None = None,
    ) -> Stage2VisionOutput:
        del proxy_video_path, keyframe_paths, sync, signal_metrics, covered_lyrics, occ_taste_hints
        prof = self._profiles[self._idx]
        self._idx += 1
        moments: list[SubClipMoment] = prof["moments"]  # type: ignore[assignment]
        return Stage2VisionOutput(
            green_screen=GreenScreenAssessment(
                is_green_screen=True,
                keyable=True,
                lighting_uniformity_score=0.9,
                spill_risk="low",
            ),
            moments=moments,
            summary_tags=["performance", "green-screen"],
            overall_delivery_score=float(prof["delivery"]),  # type: ignore[arg-type]
            overall_lip_sync_score=float(prof["lip_sync"]),  # type: ignore[arg-type]
            overall_energy_score=float(prof["energy"]),  # type: ignore[arg-type]
        )


def test_stage2_comparative_shortlisting_and_composite_candidate_rule(
    tmp_path: Path,
    local_settings: OCCSettings,
    synthetic_master_track: tuple[Path, np.ndarray, int],
) -> None:
    master_wav, master_samples, sr = synthetic_master_track
    s1 = SongLibraryService(settings=local_settings, transcriber=StubWhisperTranscriber())
    song = s1.ingest_song(
        audio_path=master_wav,
        title="Ready or Not",
        reel_windows={"hook_window": "00:02-00:06"},
    )

    # Create 4 clips all covering 2.0s–6.0s of master (4000ms each)
    base_audio = 0.6 * master_samples[int(2.0 * sr) : int(6.0 * sr)]
    take_wav = write_wav_pcm16(tmp_path / "take_audio.wav", base_audio, sr=sr)
    take_paths = [
        mux_synthetic_video(tmp_path / f"take_{i}.mp4", take_wav, duration_sec=4.0, green_screen=True)
        for i in range(1, 5)
    ]

    fg = [SubjectAnnotation(role="foreground", description="Tex rapping", action="rapping")]
    profiles = [
        # Take 1: Clean uninterrupted medium shot, strong score (~8.4) -> PRIMARY
        {
            "delivery": 8.0,
            "lip_sync": 0.90,
            "energy": 8.0,
            "moments": [
                SubClipMoment(
                    moment_id="m1",
                    in_ms=0,
                    out_ms=4000,
                    foreground_subjects=fg,
                    shot_type="medium",
                    lip_sync_accuracy=0.90,
                    energy_score=8.0,
                    delivery_score=8.0,
                    is_clean=True,
                )
            ],
        },
        # Take 2: Clean uninterrupted close-up (distinct angle!) -> ALTERNATE
        {
            "delivery": 7.5,
            "lip_sync": 0.88,
            "energy": 7.5,
            "moments": [
                SubClipMoment(
                    moment_id="m1",
                    in_ms=0,
                    out_ms=4000,
                    foreground_subjects=fg,
                    shot_type="close-up",
                    lip_sync_accuracy=0.88,
                    energy_score=7.5,
                    delivery_score=7.5,
                    is_clean=True,
                )
            ],
        },
        # Take 3: Clean uninterrupted duplicate medium shot, much weaker -> DEPRIORITIZED
        {
            "delivery": 5.0,
            "lip_sync": 0.70,
            "energy": 5.0,
            "moments": [
                SubClipMoment(
                    moment_id="m1",
                    in_ms=0,
                    out_ms=4000,
                    foreground_subjects=fg,
                    shot_type="medium",
                    lip_sync_accuracy=0.70,
                    energy_score=5.0,
                    delivery_score=5.0,
                    is_clean=True,
                )
            ],
        },
        # Take 4: Stumbled at 0–1200ms, BUT 1200–4000ms (2.8s) is an electric 9.8/10 clean bar -> COMPOSITE_CANDIDATE
        {
            "delivery": 6.8,
            "lip_sync": 0.80,
            "energy": 8.5,
            "moments": [
                SubClipMoment(
                    moment_id="m1",
                    in_ms=0,
                    out_ms=1200,
                    foreground_subjects=fg,
                    shot_type="medium",
                    lip_sync_accuracy=0.4,
                    energy_score=6.0,
                    delivery_score=4.0,
                    defects=[
                        QualityDefect(
                            defect_type="missed_word",
                            start_ms=200,
                            end_ms=1100,
                            severity="severe",
                            note="Missed opening bar",
                        )
                    ],
                    is_clean=False,
                ),
                SubClipMoment(
                    moment_id="m2",
                    in_ms=1200,
                    out_ms=4000,
                    foreground_subjects=fg,
                    shot_type="medium",
                    lip_sync_accuracy=0.98,
                    energy_score=9.8,
                    delivery_score=9.8,
                    is_clean=True,
                ),
            ],
        },
    ]

    s2 = FootageCatalogService(
        settings=local_settings,
        song_service=s1,
        vision_analyzer=ScriptedVisionAnalyzer(profiles),
    )
    for idx, p in enumerate(take_paths, start=1):
        s2.ingest_clip(video_path=p, shoot_id="shoot_rank", clip_id=f"take_{idx}", generate_proxy=False)

    shortlist = s2.shortlist_passage(song_id=song.song_id, passage_spec="hook_window")
    statuses = {entry.clip_id: entry.status for entry in shortlist.ranked_takes}

    assert statuses["take_1"] == "primary"
    assert statuses["take_2"] == "alternate"
    assert statuses["take_3"] == "deprioritized"
    assert statuses["take_4"] == "composite_candidate"
