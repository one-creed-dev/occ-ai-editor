"""Unit & smoke tests for Stage 1: Song & Lyric Library."""

from __future__ import annotations

from pathlib import Path

from core.config import OCCSettings
from core.schemas import WordTimestamp
from pipeline.stage1_song_library import (
    SongLibraryService,
    TranscriptionResult,
    resolve_window_spec,
)


class StubWhisperTranscriber:
    """Simulates faster-whisper returning realistic UK rap auto-transcription with minor slang errors."""

    def transcribe(
        self,
        wav_path: Path,
        initial_prompt: str | None = None,
    ) -> TranscriptionResult:
        del wav_path, initial_prompt
        # Deliberate Whisper mishearings: "mandem" -> "man them", "creed" -> "greed"
        raw = [
            ("Step", 500, 800),
            ("in", 820, 960),
            ("the", 980, 1120),
            ("booth", 1150, 1500),
            ("with", 1550, 1750),
            ("the", 1780, 1950),
            ("man", 1980, 2220),
            ("them", 2240, 2500),
            ("One", 3000, 3250),
            ("Greed", 3280, 3650),
            ("run", 3700, 3980),
            ("the", 4000, 4180),
            ("ends", 4200, 4650),
            ("Ready", 5200, 5600),
            ("or", 5620, 5780),
            ("not", 5800, 6150),
            ("we", 6200, 6380),
            ("apply", 6400, 6850),
            ("pressure", 6900, 7450),
        ]
        words = [
            WordTimestamp(text=t, start_ms=s, end_ms=e, confidence=0.9)
            for t, s, e in raw
        ]
        return TranscriptionResult(words=words, engine="stub-whisper")


def test_stage1_ingest_with_lyric_override_and_custom_reel_windows(
    local_settings: OCCSettings,
    synthetic_master_track: tuple[Path, object, int],
) -> None:
    wav_path, _samples, _sr = synthetic_master_track
    lyric_sheet = """
[Verse 1]
Step in the booth with the mandem
One Creed run the ends

[Hook 1]
Ready or not we apply pressure
"""
    service = SongLibraryService(
        settings=local_settings,
        transcriber=StubWhisperTranscriber(),
    )
    manifest = service.ingest_song(
        audio_path=wav_path,
        title="Ready or Not",
        artist="Tex",
        lyric_sheet_text=lyric_sheet,
        mood_tags=["gritty", "uk-rap", "high-energy"],
        reel_windows={
            "reel_1": "00:02-00:07",
            "hook_cut": "Hook 1",
        },
    )

    assert manifest.artist == "Tex"
    assert manifest.audio.duration_ms >= 9800
    assert manifest.audio.bpm > 0
    assert len(manifest.audio.energy_curve) > 0
    assert manifest.transcription_status == "verified"

    # Lyric override kept real Whisper timestamps while correcting "man them" -> "mandem" & "Greed" -> "Creed"
    line_texts = [ln.text for ln in manifest.lines]
    assert line_texts == [
        "Step in the booth with the mandem",
        "One Creed run the ends",
        "Ready or not we apply pressure",
    ]
    assert manifest.lines[0].start_ms == 500
    assert manifest.lines[2].section_label == "Hook 1"
    assert manifest.lines[2].start_ms == 5200
    assert manifest.lines[2].end_ms == 7450

    # Sections parsed from [Verse 1] and [Hook 1]
    assert [s.label for s in manifest.sections] == ["Verse 1", "Hook 1"]

    # Custom reel windows resolved accurately
    windows_by_label = {w.label: w for w in manifest.reel_windows}
    assert windows_by_label["reel_1"].start_ms == 2000
    assert windows_by_label["reel_1"].end_ms == 7000
    assert windows_by_label["hook_cut"].start_ms == 5200
    assert windows_by_label["hook_cut"].end_ms == 7450

    # Also verify line-range and lyric-phrase anchors resolve cleanly
    assert resolve_window_spec(manifest, "line:1-2") == (500, 4650)
    assert resolve_window_spec(manifest, "from One Creed to apply pressure") == (3000, 7450)

    # Reload from storage + catalog persistence
    reloaded = service.load_manifest(manifest.song_id)
    assert reloaded.song_id == manifest.song_id
    assert len(service.list_songs()) == 1


def test_stage1_draft_to_verified_correction_logging(
    local_settings: OCCSettings,
    synthetic_master_track: tuple[Path, object, int],
) -> None:
    wav_path, _samples, _sr = synthetic_master_track
    service = SongLibraryService(
        settings=local_settings,
        transcriber=StubWhisperTranscriber(),
    )
    # Ingest without lyric sheet -> starts as 'draft'
    manifest = service.ingest_song(audio_path=wav_path, title="Raw Draft Track")
    assert manifest.transcription_status == "draft"
    assert len(manifest.lines) >= 1

    # Human verifies and corrects line 0 -> status becomes 'verified' and diff is logged
    updated = service.verify_lyrics(
        manifest.song_id,
        corrected_lines={0: "Step in the booth with the mandem"},
    )
    assert updated.transcription_status == "verified"
    assert updated.lines[0].text == "Step in the booth with the mandem"
    assert len(updated.lyric_corrections) == 1
    assert updated.lyric_corrections[0].verified_text == "Step in the booth with the mandem"
