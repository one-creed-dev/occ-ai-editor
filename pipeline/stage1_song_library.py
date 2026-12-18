"""Stage 1: Song & Lyric Library.

Ingests master audio (.wav/.mp3), extracts BPM/beats/energy metadata, generates
word- and line-level lyric timestamps (with optional lyric sheet override and
draft-to-verified correction tracking), supports custom reel windows
(e.g. '00:34-01:07', 'Hook 1', or 'from <phrase A> to <phrase B>'), and persists
`song_manifest.json` to GCS/local storage + Firestore/local catalog.
"""

from __future__ import annotations

import difflib
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from rapidfuzz import fuzz
from scipy.signal import find_peaks

from core.catalog_store import CatalogStore, build_catalog_store
from core.config import OCCSettings
from core.media_engine import (
    extract_audio_wav,
    extract_vocal_bandpass_wav,
    load_wav_mono_float,
    probe_media,
)
from core.schemas import (
    AudioMetadata,
    LyricCorrection,
    LyricLine,
    ReelWindow,
    SongManifest,
    SongSection,
    WordTimestamp,
    utc_now,
)
from core.storage import StorageBackend, build_storage, sha256_file

SONGS_COLLECTION = "songs"
SECTION_HEADER_RE = re.compile(r"^\s*\[([^\]]+)\]\s*$")
TOKEN_CLEAN_RE = re.compile(r"[^a-z0-9']+")


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "track"


def normalize_token(token: str) -> str:
    return TOKEN_CLEAN_RE.sub("", token.lower())


# =============================================================================
# Audio Feature Extraction (BPM, beats, onsets, RMS energy curve)
# =============================================================================


def analyze_audio_features(
    wav_path: Path,
    energy_hop_ms: int = 500,
) -> AudioMetadata:
    """Extract duration, BPM, beat/onset timestamps, and RMS energy curve.

    Uses `librosa` when installed; falls back cleanly to a pure NumPy/SciPy
    envelope + autocorrelation estimator when running in lightweight environments.
    """
    tech = probe_media(wav_path)
    sr, samples = load_wav_mono_float(wav_path)
    duration_ms = tech.duration_ms or int(round(len(samples) / max(sr, 1) * 1000))

    # Compute normalized RMS energy curve at energy_hop_ms intervals
    hop_samples = max(int(sr * energy_hop_ms / 1000.0), 1)
    energy_vals: list[float] = []
    for start in range(0, max(len(samples), 1), hop_samples):
        frame = samples[start : start + hop_samples]
        rms = float(np.sqrt(np.mean(frame * frame))) if len(frame) > 0 else 0.0
        energy_vals.append(rms)
    max_rms = max(energy_vals) if energy_vals else 1.0
    if max_rms > 1e-9:
        energy_curve = [round(min(v / max_rms, 1.0), 4) for v in energy_vals]
    else:
        energy_curve = [0.0 for _ in energy_vals]
    overall_energy = round(float(np.mean(energy_curve)) if energy_curve else 0.0, 4)

    try:
        import librosa  # type: ignore[import-untyped]

        tempo, beat_frames = librosa.beat.beat_track(y=samples, sr=sr)
        bpm_val = float(np.asarray(tempo).reshape(-1)[0]) if tempo is not None else 0.0
        beat_times = librosa.frames_to_time(beat_frames, sr=sr)
        beat_timestamps_ms = [int(round(t * 1000)) for t in beat_times]

        onset_frames = librosa.onset.onset_detect(y=samples, sr=sr)
        onset_times = librosa.frames_to_time(onset_frames, sr=sr)
        onset_timestamps_ms = [int(round(t * 1000)) for t in onset_times]
    except Exception:
        bpm_val, beat_timestamps_ms, onset_timestamps_ms = _scipy_beat_onset_fallback(samples, sr)

    return AudioMetadata(
        duration_ms=duration_ms,
        sample_rate=tech.audio_sample_rate or sr,
        channels=1,
        bpm=round(bpm_val, 2),
        beat_timestamps_ms=beat_timestamps_ms,
        onset_timestamps_ms=onset_timestamps_ms,
        energy_hop_ms=energy_hop_ms,
        energy_curve=energy_curve,
        overall_energy=overall_energy,
    )


def _scipy_beat_onset_fallback(
    samples: np.ndarray,
    sr: int,
) -> tuple[float, list[int], list[int]]:
    """Lightweight energy-flux onset & autocorrelation BPM estimator (no librosa required)."""
    if len(samples) < sr // 2:
        return 0.0, [], []

    hop = max(int(sr * 0.02), 1)  # 20ms frame hop -> 50 Hz envelope
    n_frames = len(samples) // hop
    if n_frames < 8:
        return 0.0, [], []

    frames = samples[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    flux = np.maximum(np.diff(rms, prepend=rms[0]), 0.0)
    if float(np.max(flux)) <= 1e-7:
        return 0.0, [], []

    flux_norm = flux / float(np.max(flux))
    onset_indices, _ = find_peaks(flux_norm, height=0.25, distance=int(0.18 / 0.02))
    onset_ms = [int(round(idx * 20)) for idx in onset_indices]

    # Autocorrelation of onset envelope over 65–180 BPM range
    env_sr = 50.0  # 1 / 0.02s
    min_lag = int(round(env_sr * 60.0 / 180.0))
    max_lag = min(int(round(env_sr * 60.0 / 65.0)), len(flux_norm) - 1)
    bpm = 0.0
    beat_ms: list[int] = []
    if max_lag > min_lag:
        centered = flux_norm - float(np.mean(flux_norm))
        ac = np.correlate(centered, centered, mode="full")[len(centered) - 1 :]
        best_lag = int(np.argmax(ac[min_lag : max_lag + 1])) + min_lag
        if best_lag > 0 and ac[best_lag] > 0:
            bpm = 60.0 * env_sr / best_lag
            period_ms = int(round(60000.0 / bpm))
            first_beat = onset_ms[0] if onset_ms else 0
            total_ms = int(round(len(samples) / sr * 1000))
            beat_ms = list(range(first_beat, total_ms, max(period_ms, 200)))

    return bpm, beat_ms, onset_ms


# =============================================================================
# Transcription Protocols & Lyric Sheet Alignment
# =============================================================================


@dataclass
class TranscriptionResult:
    words: list[WordTimestamp]
    engine: str


class Transcriber(Protocol):
    """Pluggable speech/lyric transcription interface."""

    def transcribe(
        self,
        wav_path: Path,
        initial_prompt: str | None = None,
    ) -> TranscriptionResult: ...


class FasterWhisperTranscriber:
    """Local CTranslate2 Whisper transcriber with word-level timestamps."""

    def __init__(
        self,
        model_size: str = "small",
        device: str = "cpu",
        compute_type: str = "int8",
        use_vocal_bandpass: bool = True,
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.use_vocal_bandpass = use_vocal_bandpass
        self._model = None

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel  # type: ignore[import-untyped]

            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
            )
        return self._model

    def transcribe(
        self,
        wav_path: Path,
        initial_prompt: str | None = None,
    ) -> TranscriptionResult:
        model = self._load()
        # Vocal bandpass EQ (300Hz-3000Hz) strips 808 sub-bass & hi-hats before faster-whisper aligns vocals
        import tempfile

        samples = None
        if self.use_vocal_bandpass:
            try:
                with tempfile.TemporaryDirectory(prefix="occ_fw_bp_") as td:
                    bp_wav = extract_vocal_bandpass_wav(wav_path, Path(td) / "vocal_16k.wav", sample_rate=16000)
                    _sr, samples = load_wav_mono_float(bp_wav)
            except Exception:
                samples = None
        if samples is None:
            _sr, samples = load_wav_mono_float(wav_path)
            if _sr != 16000:
                with tempfile.TemporaryDirectory(prefix="occ_fw_") as td:
                    w16 = extract_audio_wav(wav_path, Path(td) / "a16.wav", sample_rate=16000)
                    _sr, samples = load_wav_mono_float(w16)
        segments, _info = model.transcribe(
            samples,
            word_timestamps=True,
            initial_prompt=initial_prompt,
            vad_filter=False,
        )
        words: list[WordTimestamp] = []
        for seg in segments:
            for w in seg.words or []:
                token = (w.word or "").strip()
                if not token:
                    continue
                start_ms = max(0, int(round(w.start * 1000)))
                end_ms = max(start_ms + 10, int(round(w.end * 1000)))
                prob = float(getattr(w, "probability", 0.9) or 0.9)
                words.append(
                    WordTimestamp(
                        text=token,
                        start_ms=start_ms,
                        end_ms=end_ms,
                        confidence=round(min(max(prob, 0.0), 1.0), 3),
                    )
                )
        return TranscriptionResult(words=words, engine=f"faster-whisper:{self.model_size}")


def find_unanchored_gap_spans(
    words: list[WordTimestamp],
    *,
    confidence_threshold: float = 0.55,
    min_gap_words: int = 2,
) -> list[tuple[int, int, int, int]]:
    """Identify contiguous unanchored/low-confidence word spans for targeted dual-pass Whisper medium recovery.

    Returns list of `(start_word_idx, end_word_idx_exclusive, start_ms, end_ms)`.
    """
    spans: list[tuple[int, int, int, int]] = []
    i = 0
    n = len(words)
    while i < n:
        if words[i].confidence < confidence_threshold:
            j = i
            while j < n and words[j].confidence < confidence_threshold:
                j += 1
            if (j - i) >= min_gap_words:
                s_ms = max(0, words[i].start_ms - 400)
                e_ms = words[j - 1].end_ms + 400
                spans.append((i, j, s_ms, e_ms))
            i = j
        else:
            i += 1
    return spans


class NullTranscriber:
    """No-op transcriber used when faster-whisper is not installed or skipped in dry runs."""

    def transcribe(
        self,
        wav_path: Path,
        initial_prompt: str | None = None,
    ) -> TranscriptionResult:
        del wav_path, initial_prompt
        return TranscriptionResult(words=[], engine="none")


def build_default_transcriber(settings: OCCSettings) -> Transcriber:
    """Use faster-whisper if installed, else gracefully fall back to NullTranscriber."""
    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        return NullTranscriber()
    return FasterWhisperTranscriber(
        model_size=settings.whisper_model_size,
        device=settings.whisper_device,
        compute_type=settings.whisper_compute_type,
    )


def parse_lyric_sheet(lyric_sheet_text: str) -> list[tuple[str | None, str]]:
    """Parse optional lyric sheet text into (section_label, line_text) pairs."""
    parsed: list[tuple[str | None, str]] = []
    current_section: str | None = None
    for raw_line in lyric_sheet_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        sec_match = SECTION_HEADER_RE.match(line)
        if sec_match:
            current_section = sec_match.group(1).strip()
            continue
        parsed.append((current_section, line))
    return parsed


def align_lyric_sheet_to_words(
    lyric_sheet_text: str,
    auto_words: list[WordTimestamp],
    duration_ms: int,
) -> tuple[list[WordTimestamp], list[LyricLine], list[SongSection]]:
    """Align user-supplied lyric sheet onto auto-transcribed word timestamps.

    Uses monotonic sequence matching + fuzzy token similarity so Tex's exact slang
    overrides Whisper misspellings while preserving real word timing. Unmatched
    words are interpolated smoothly between their nearest anchored neighbors.
    """
    parsed_lines = parse_lyric_sheet(lyric_sheet_text)
    if not parsed_lines:
        lines = group_words_into_lines(auto_words)
        return auto_words, lines, []

    sheet_tokens: list[tuple[int, str | None, str]] = []
    for line_idx, (section_label, line_text) in enumerate(parsed_lines):
        for raw_tok in line_text.split():
            sheet_tokens.append((line_idx, section_label, raw_tok))

    total_sheet_words = len(sheet_tokens)
    if total_sheet_words == 0:
        return [], [], []

    # Map each sheet token index -> anchored (start_ms, end_ms, confidence, corrected)
    anchored: list[tuple[int, int, float, bool] | None] = [None] * total_sheet_words

    if auto_words:
        sheet_norm = [normalize_token(t[2]) for t in sheet_tokens]
        auto_norm = [normalize_token(w.text) for w in auto_words]

        matcher = difflib.SequenceMatcher(a=sheet_norm, b=auto_norm, autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                for offset in range(i2 - i1):
                    aw = auto_words[j1 + offset]
                    anchored[i1 + offset] = (aw.start_ms, aw.end_ms, aw.confidence, False)
            elif tag == "replace":
                # Fuzzy monotonic pairing inside replacement spans (handles UK slang mishearings)
                span_s = i2 - i1
                span_a = j2 - j1
                if span_s == span_a:
                    for offset in range(span_s):
                        aw = auto_words[j1 + offset]
                        sim = fuzz.ratio(sheet_norm[i1 + offset], auto_norm[j1 + offset]) / 100.0
                        anchored[i1 + offset] = (
                            aw.start_ms,
                            aw.end_ms,
                            round(max(aw.confidence * sim, 0.5), 3),
                            True,
                        )
                elif span_s > 0 and span_a > 0:
                    span_start = auto_words[j1].start_ms
                    span_end = auto_words[j2 - 1].end_ms
                    step = max((span_end - span_start) / span_s, 20.0)
                    for offset in range(span_s):
                        s_ms = int(round(span_start + offset * step))
                        e_ms = int(round(min(span_end, s_ms + step)))
                        anchored[i1 + offset] = (s_ms, max(e_ms, s_ms + 10), 0.75, True)

    # Interpolate any remaining unanchored spans between nearest anchors (or across track duration)
    aligned_words: list[WordTimestamp] = []
    idx = 0
    while idx < total_sheet_words:
        if anchored[idx] is not None:
            s_ms, e_ms, conf, corrected = anchored[idx]  # type: ignore[misc]
            aligned_words.append(
                WordTimestamp(
                    text=sheet_tokens[idx][2],
                    start_ms=s_ms,
                    end_ms=max(e_ms, s_ms + 10),
                    confidence=conf,
                    corrected=corrected,
                )
            )
            idx += 1
            continue

        gap_start_idx = idx
        while idx < total_sheet_words and anchored[idx] is None:
            idx += 1
        gap_end_idx = idx
        gap_count = gap_end_idx - gap_start_idx

        left_ms = aligned_words[-1].end_ms if aligned_words else 0
        if gap_end_idx < total_sheet_words and anchored[gap_end_idx] is not None:
            right_ms = anchored[gap_end_idx][0]  # type: ignore[index]
        else:
            right_ms = max(duration_ms, left_ms + gap_count * 250)

        span_ms = max(right_ms - left_ms, gap_count * 40)
        step = span_ms / gap_count
        for k in range(gap_count):
            s_ms = int(round(left_ms + k * step))
            e_ms = int(round(left_ms + (k + 1) * step))
            aligned_words.append(
                WordTimestamp(
                    text=sheet_tokens[gap_start_idx + k][2],
                    start_ms=s_ms,
                    end_ms=max(e_ms, s_ms + 10),
                    confidence=0.7,
                    corrected=True,
                )
            )

    # Rebuild LyricLine objects preserving lyric-sheet line boundaries & section headers
    lines_by_idx: dict[int, list[WordTimestamp]] = {}
    for (line_idx, _sec, _tok), word in zip(sheet_tokens, aligned_words, strict=True):
        lines_by_idx.setdefault(line_idx, []).append(word)

    lines: list[LyricLine] = []
    section_bounds: list[tuple[str, int, int]] = []
    for line_idx, (sec_label, line_text) in enumerate(parsed_lines):
        line_words = lines_by_idx.get(line_idx, [])
        if not line_words:
            continue
        start_ms = line_words[0].start_ms
        end_ms = line_words[-1].end_ms
        lines.append(
            LyricLine(
                line_id=f"line_{line_idx + 1:03d}",
                index=line_idx,
                text=line_text,
                start_ms=start_ms,
                end_ms=end_ms,
                section_label=sec_label,
                words=line_words,
            )
        )
        if sec_label:
            if section_bounds and section_bounds[-1][0] == sec_label:
                prev_label, prev_start, _ = section_bounds[-1]
                section_bounds[-1] = (prev_label, prev_start, end_ms)
            else:
                section_bounds.append((sec_label, start_ms, end_ms))

    sections = [
        SongSection(label=lbl, start_ms=s_ms, end_ms=e_ms)
        for lbl, s_ms, e_ms in section_bounds
    ]
    return aligned_words, lines, sections


def group_words_into_lines(
    words: list[WordTimestamp],
    pause_threshold_ms: int = 700,
    max_words_per_line: int = 10,
) -> list[LyricLine]:
    """Group raw word timestamps into natural rap bar / lyric lines using pauses & length."""
    if not words:
        return []
    groups: list[list[WordTimestamp]] = [[words[0]]]
    for word in words[1:]:
        prev = groups[-1][-1]
        gap = word.start_ms - prev.end_ms
        if gap >= pause_threshold_ms or len(groups[-1]) >= max_words_per_line:
            groups.append([word])
        else:
            groups[-1].append(word)

    lines: list[LyricLine] = []
    for idx, grp in enumerate(groups):
        lines.append(
            LyricLine(
                line_id=f"line_{idx + 1:03d}",
                index=idx,
                text=" ".join(w.text for w in grp),
                start_ms=grp[0].start_ms,
                end_ms=grp[-1].end_ms,
                words=grp,
            )
        )
    return lines


def infer_sections_from_energy(
    audio: AudioMetadata,
    lines: list[LyricLine],
) -> list[SongSection]:
    """Infer coarse structural blocks (Intro / Verse / Hook) when no lyric section tags exist."""
    duration = audio.duration_ms
    if duration <= 0:
        return []

    def avg_energy_in(s_ms: int, e_ms: int) -> float:
        if not audio.energy_curve:
            return audio.overall_energy
        i0 = max(0, s_ms // audio.energy_hop_ms)
        i1 = min(len(audio.energy_curve), max(i0 + 1, e_ms // audio.energy_hop_ms))
        seg = audio.energy_curve[i0:i1]
        return round(float(np.mean(seg)) if seg else audio.overall_energy, 4)

    # Short track / snippet (< 45s): treat as single Verse 1 block
    if duration < 45_000:
        return [
            SongSection(
                label="Verse 1",
                start_ms=0,
                end_ms=duration,
                energy_avg=avg_energy_in(0, duration),
            )
        ]

    # Partition into ~16-bar or ~20s blocks and label high-energy blocks as Hook
    block_ms = max(15_000, min(30_000, duration // 4))
    sections: list[SongSection] = []
    cursor = 0
    verse_n = 1
    hook_n = 1
    while cursor < duration:
        end = min(cursor + block_ms, duration)
        if duration - end < 6_000:
            end = duration
        e_avg = avg_energy_in(cursor, end)
        if cursor == 0 and e_avg < audio.overall_energy * 0.75:
            label = "Intro"
        elif e_avg >= audio.overall_energy * 1.1:
            label = f"Hook {hook_n}"
            hook_n += 1
        else:
            label = f"Verse {verse_n}"
            verse_n += 1
        sections.append(SongSection(label=label, start_ms=cursor, end_ms=end, energy_avg=e_avg))
        cursor = end

    # Assign section labels back onto lyric lines
    for line in lines:
        mid = (line.start_ms + line.end_ms) // 2
        for sec in sections:
            if sec.start_ms <= mid <= sec.end_ms:
                line.section_label = sec.label
                break
    return sections


# =============================================================================
# Custom Reel Window Parsing ('00:34-01:07', 'Hook 1', 'line:4-12', 'from X to Y')
# =============================================================================


def parse_timestamp_to_ms(raw: str) -> int:
    """Parse '00:34', '1:07.5', '34s', or '34000ms' into milliseconds."""
    text = raw.strip().lower()
    if text.endswith("ms"):
        return int(round(float(text[:-2].strip())))
    if text.endswith("s") and ":" not in text:
        return int(round(float(text[:-1].strip()) * 1000))
    parts = text.split(":")
    if len(parts) == 2:
        mins, secs = int(parts[0]), float(parts[1])
        return int(round((mins * 60 + secs) * 1000))
    if len(parts) == 3:
        hrs, mins, secs = int(parts[0]), int(parts[1]), float(parts[2])
        return int(round((hrs * 3600 + mins * 60 + secs) * 1000))
    return int(round(float(text) * 1000))


def resolve_window_spec(manifest: SongManifest, spec: str) -> tuple[int, int]:
    """Resolve a human-friendly range spec into (start_ms, end_ms) on a SongManifest.

    Supported formats:
      - Timestamp ranges: '00:34-01:07', '0:34 to 1:07', '34s-67s'
      - Section label: 'Hook 1', 'Verse 1'
      - Line range: 'line:1-4' or 'lines 1 to 4' (1-indexed inclusive)
      - Lyric phrase anchor: 'from <phrase A> to <phrase B>'
    """
    cleaned = spec.strip()

    # 1. Exact or case-insensitive section label
    for sec in manifest.sections:
        if sec.label.lower() == cleaned.lower():
            return sec.start_ms, sec.end_ms

    # 2. Line index range (1-based inclusive): 'line:2-6' or 'lines 2 to 6'
    line_range = re.match(r"^lines?[:\s]+(\d+)\s*(?:-|–|—|to)\s*(\d+)$", cleaned, re.IGNORECASE)
    if line_range:
        i1 = int(line_range.group(1)) - 1
        i2 = int(line_range.group(2)) - 1
        if not manifest.lines or i1 < 0 or i2 >= len(manifest.lines) or i1 > i2:
            raise ValueError(f"Line range '{spec}' is out of bounds for {len(manifest.lines)} lines.")
        return manifest.lines[i1].start_ms, manifest.lines[i2].end_ms

    # 3. Lyric phrase anchor: 'from <phrase A> to <phrase B>'
    phrase_match = re.match(r"^from\s+(.+?)\s+to\s+(.+)$", cleaned, re.IGNORECASE)
    if phrase_match and not re.match(r"^[\d:.ms]+$", phrase_match.group(1).strip(), re.IGNORECASE):
        start_phrase = phrase_match.group(1).strip().strip("\"'")
        end_phrase = phrase_match.group(2).strip().strip("\"'")
        start_line = _best_matching_line(manifest.lines, start_phrase)
        end_line = _best_matching_line(manifest.lines, end_phrase)
        if start_line is None or end_line is None:
            raise ValueError(f"Could not match lyric phrase spec '{spec}' against manifest lyrics.")
        if end_line.end_ms < start_line.start_ms:
            raise ValueError(f"End phrase occurs before start phrase in '{spec}'.")
        # Linger as long as possible right up until the next spoken word begins (avoid clipping ad-libs)
        end_ms = end_line.end_ms
        next_line = next((ln for ln in manifest.lines if ln.index == end_line.index + 1), None)
        if next_line is not None and next_line.start_ms > end_line.end_ms:
            end_ms = max(end_line.end_ms, next_line.start_ms - 80)
        return start_line.start_ms, end_ms

    # 4. Timestamp range: '00:34-01:07', '0:34 to 1:07', '34s–67s'
    ts_match = re.match(
        r"^(?:from\s+)?([\d:.]+(?:ms|s)?)\s*(?:-|–|—|to)\s*([\d:.]+(?:ms|s)?)$",
        cleaned,
        re.IGNORECASE,
    )
    if ts_match:
        start_ms = parse_timestamp_to_ms(ts_match.group(1))
        end_ms = parse_timestamp_to_ms(ts_match.group(2))
        if end_ms <= start_ms:
            raise ValueError(f"Invalid timestamp range '{spec}': end must be > start.")
        clamped_end = min(end_ms, manifest.audio.duration_ms) if manifest.audio.duration_ms else end_ms
        return start_ms, clamped_end

    raise ValueError(
        f"Unrecognized window spec '{spec}'. Use 'MM:SS-MM:SS', a section label (e.g. 'Hook 1'), "
        "'line:1-4', or 'from <phrase A> to <phrase B>'."
    )


def _best_matching_line(lines: list[LyricLine], query: str) -> LyricLine | None:
    if not lines:
        return None
    best_line: LyricLine | None = None
    best_score = 0.0
    q_lower = query.lower()
    for line in lines:
        score = float(fuzz.partial_ratio(q_lower, line.text.lower()))
        if score > best_score:
            best_score = score
            best_line = line
    return best_line if best_score >= 55.0 else None


# =============================================================================
# Stage 1 Service: SongLibraryService
# =============================================================================


class SongLibraryService:
    """Orchestrates Stage 1 ingestion, custom reel window registration, and lyric verification."""

    def __init__(
        self,
        settings: OCCSettings,
        storage: StorageBackend | None = None,
        catalog: CatalogStore | None = None,
        transcriber: Transcriber | None = None,
    ) -> None:
        self.settings = settings
        self.storage = storage or build_storage(settings)
        self.catalog = catalog or build_catalog_store(settings)
        self.transcriber = transcriber or build_default_transcriber(settings)

    def manifest_key(self, song_id: str) -> str:
        return f"songs/{song_id}/song_manifest.json"

    def ingest_song(
        self,
        *,
        audio_path: Path,
        title: str,
        artist: str = "Tex",
        song_id: str | None = None,
        version: str = "v1",
        lyric_sheet_path: Path | None = None,
        lyric_sheet_text: str | None = None,
        mood_tags: list[str] | None = None,
        reel_windows: dict[str, str] | None = None,
        tex_vocabulary_hints: list[str] | None = None,
        copy_raw: bool = True,
    ) -> SongManifest:
        """Ingest master audio, extract tempo/energy + lyrics, and save `song_manifest.json`."""
        audio_path = Path(audio_path).expanduser().resolve()
        if not audio_path.exists():
            raise FileNotFoundError(f"Master audio file not found: {audio_path}")

        file_hash = sha256_file(audio_path)
        resolved_song_id = song_id or f"{slugify(title)}-{version}-{file_hash[:8]}"

        # 1. Store immutable master audio in occ-raw-footage (or reference in-place for local dry-runs)
        if copy_raw or self.settings.storage_mode == "gcs":
            ext = audio_path.suffix.lower() or ".wav"
            raw_key = f"songs/{resolved_song_id}/master{ext}"
            master_uri = self.storage.upload_file(
                audio_path, self.settings.bucket_raw_footage, raw_key
            )
        else:
            master_uri = str(audio_path)

        # Load optional lyric sheet
        if lyric_sheet_path and not lyric_sheet_text:
            lyric_sheet_text = Path(lyric_sheet_path).expanduser().read_text(encoding="utf-8")

        # 2. Normalize working 16kHz mono WAV for consistent DSP + transcription
        with tempfile.TemporaryDirectory(prefix="occ_s1_") as tmp:
            work_wav = extract_audio_wav(
                audio_path,
                Path(tmp) / "master_16k.wav",
                sample_rate=self.settings.sync_sample_rate,
                mono=True,
            )
            audio_meta = analyze_audio_features(work_wav)

            prompt_parts: list[str] = [f"UK rap vocals by {artist}."]
            if tex_vocabulary_hints:
                prompt_parts.append("Slang/terms: " + ", ".join(tex_vocabulary_hints))
            if lyric_sheet_text:
                prompt_parts.append(lyric_sheet_text[:800])
            initial_prompt = " ".join(prompt_parts)

            transcription = self.transcriber.transcribe(work_wav, initial_prompt=initial_prompt)

        # 3. Align lyric sheet override (if provided) or group auto-transcribed words
        if lyric_sheet_text:
            words, lines, sections = align_lyric_sheet_to_words(
                lyric_sheet_text=lyric_sheet_text,
                auto_words=transcription.words,
                duration_ms=audio_meta.duration_ms,
            )
            status = "verified" if transcription.words else "draft"
        else:
            words = transcription.words
            lines = group_words_into_lines(words)
            sections = []
            status = "draft"

        # 4. Fill section energy or auto-infer structural blocks if no section headers existed
        if not sections:
            sections = infer_sections_from_energy(audio_meta, lines)
        else:
            for sec in sections:
                i0 = max(0, sec.start_ms // audio_meta.energy_hop_ms)
                i1 = min(
                    len(audio_meta.energy_curve),
                    max(i0 + 1, sec.end_ms // audio_meta.energy_hop_ms),
                )
                seg = audio_meta.energy_curve[i0:i1]
                sec.energy_avg = round(float(np.mean(seg)) if seg else audio_meta.overall_energy, 4)

        manifest = SongManifest(
            song_id=resolved_song_id,
            title=title,
            artist=artist,
            version=version,
            master_uri=master_uri,
            sha256=file_hash,
            mood_tags=list(mood_tags or []),
            audio=audio_meta,
            transcription_status=status,
            transcription_engine=transcription.engine,
            words=words,
            lines=lines,
            sections=sections,
        )

        # 5. Attach any pre-defined reel windows (e.g. {'reel_1': '00:34-01:07'})
        for win_label, spec in (reel_windows or {}).items():
            self._attach_reel_window(manifest, label=win_label, spec=spec)

        self._save_manifest(manifest)
        return manifest

    def load_manifest(self, song_id: str) -> SongManifest:
        key = self.manifest_key(song_id)
        data = self.storage.get_json(self.settings.bucket_manifests, key)
        return SongManifest.model_validate(data)

    def list_songs(self) -> list[SongManifest]:
        docs = self.catalog.list_docs(SONGS_COLLECTION)
        manifests: list[SongManifest] = []
        for doc in docs:
            sid = doc.get("song_id")
            if sid and self.storage.exists(self.settings.bucket_manifests, self.manifest_key(sid)):
                manifests.append(self.load_manifest(sid))
        return manifests

    def add_reel_window(
        self,
        song_id: str,
        *,
        label: str,
        spec: str,
        notes: str = "",
    ) -> SongManifest:
        """Add or update a named reel window (e.g. 'reel_1' -> '00:34-01:07') on an existing song."""
        manifest = self.load_manifest(song_id)
        self._attach_reel_window(manifest, label=label, spec=spec, notes=notes)
        manifest.updated_at = utc_now()
        self._save_manifest(manifest)
        return manifest

    def verify_lyrics(
        self,
        song_id: str,
        *,
        corrected_lines: dict[int, str] | None = None,
        full_lyric_sheet: str | None = None,
    ) -> SongManifest:
        """Draft-to-Verified loop: apply human lyric fixes and log corrections for OCC Brain."""
        manifest = self.load_manifest(song_id)
        if full_lyric_sheet is not None:
            old_lines = {ln.index: ln.text for ln in manifest.lines}
            words, lines, sections = align_lyric_sheet_to_words(
                lyric_sheet_text=full_lyric_sheet,
                auto_words=manifest.words,
                duration_ms=manifest.audio.duration_ms,
            )
            for ln in lines:
                prev = old_lines.get(ln.index, "")
                if prev and prev.strip() != ln.text.strip():
                    manifest.lyric_corrections.append(
                        LyricCorrection(
                            line_index=ln.index,
                            auto_text=prev,
                            verified_text=ln.text,
                        )
                    )
            manifest.words = words
            manifest.lines = lines
            if sections:
                manifest.sections = sections

        if corrected_lines:
            for line_idx, new_text in corrected_lines.items():
                target = next((ln for ln in manifest.lines if ln.index == line_idx), None)
                if target is None:
                    raise ValueError(f"Line index {line_idx} not found in song '{song_id}'.")
                if target.text.strip() != new_text.strip():
                    manifest.lyric_corrections.append(
                        LyricCorrection(
                            line_index=line_idx,
                            auto_text=target.text,
                            verified_text=new_text.strip(),
                        )
                    )
                    # Re-distribute word timestamps cleanly across this line's time window
                    new_tokens = new_text.strip().split()
                    if new_tokens:
                        span = max(target.end_ms - target.start_ms, len(new_tokens) * 30)
                        step = span / len(new_tokens)
                        target.words = [
                            WordTimestamp(
                                text=tok,
                                start_ms=int(round(target.start_ms + i * step)),
                                end_ms=int(round(target.start_ms + (i + 1) * step)),
                                confidence=1.0,
                                corrected=True,
                            )
                            for i, tok in enumerate(new_tokens)
                        ]
                    target.text = new_text.strip()
            # Rebuild flattened word list
            manifest.words = [w for ln in manifest.lines for w in ln.words]

        manifest.transcription_status = "verified"
        manifest.updated_at = utc_now()
        self._save_manifest(manifest)
        return manifest

    def _attach_reel_window(
        self,
        manifest: SongManifest,
        *,
        label: str,
        spec: str,
        notes: str = "",
    ) -> ReelWindow:
        start_ms, end_ms = resolve_window_spec(manifest, spec)
        overlapping_lines = [
            ln for ln in manifest.lines if ln.end_ms > start_ms and ln.start_ms < end_ms
        ]
        overlapping_sections = [
            sec.label for sec in manifest.sections if sec.end_ms > start_ms and sec.start_ms < end_ms
        ]
        preview = " / ".join(ln.text for ln in overlapping_lines[:4])
        window_id = slugify(label)

        window = ReelWindow(
            window_id=window_id,
            label=label,
            start_ms=start_ms,
            end_ms=end_ms,
            source_spec=spec,
            section_labels=overlapping_sections,
            lyric_preview=preview,
            notes=notes,
        )
        manifest.reel_windows = [w for w in manifest.reel_windows if w.window_id != window_id]
        manifest.reel_windows.append(window)
        return window

    def _save_manifest(self, manifest: SongManifest) -> str:
        payload = manifest.model_dump(mode="json")
        uri = self.storage.put_json(
            payload, self.settings.bucket_manifests, self.manifest_key(manifest.song_id)
        )
        # Lightweight summary index in CatalogStore (Firestore / local JSON)
        self.catalog.upsert(
            SONGS_COLLECTION,
            manifest.song_id,
            {
                "song_id": manifest.song_id,
                "title": manifest.title,
                "artist": manifest.artist,
                "version": manifest.version,
                "duration_ms": manifest.audio.duration_ms,
                "bpm": manifest.audio.bpm,
                "mood_tags": manifest.mood_tags,
                "transcription_status": manifest.transcription_status,
                "master_uri": manifest.master_uri,
                "manifest_uri": uri,
                "reel_windows": [w.model_dump(mode="json") for w in manifest.reel_windows],
                "updated_at": manifest.updated_at.isoformat(),
            },
        )
        return uri
