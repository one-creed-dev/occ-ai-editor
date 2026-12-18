"""Node 1 Upgrade (`song_intel`): Local DSP Musical Anatomy + Editorial Lyric Drama Map.

Computes a reusable `SongDramaMap` once per song and shares it with every downstream Captain:
  - Node 2 (`base_take`): punchline hold windows vs safe B-roll cutaway windows
  - Node 5 (`creative_edit`): snare hits, beat dropouts, and visual-imagery cues
  - Node 7 (`captions`): solo 1-word impact moments + natural breath/clause phrasing

Supports `privacy_mode="acoustic_only"` so unreleased tracks stay 100% local (zero LLM calls).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field
from scipy.signal import butter, find_peaks, sosfilt

from core.config import OCCSettings
from core.gemini_client import GeminiRouter
from core.media_engine import extract_audio_wav, load_wav_mono_float
from core.qc_reviewer import repair_word_timestamps
from core.schemas import (
    BeatDropoutSpan,
    LyricDramaPhrase,
    SongDramaMap,
    SongManifest,
    WordTimestamp,
)


def _band_rms_envelope(
    samples: np.ndarray,
    sr: int,
    low_hz: float,
    high_hz: float,
    hop_ms: int = 50,
) -> np.ndarray:
    nyq = 0.5 * sr
    hi = min(high_hz, nyq * 0.95)
    lo = max(10.0, min(low_hz, hi * 0.5))
    sos = butter(4, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
    filtered = sosfilt(sos, samples).astype(np.float32)
    hop = max(1, int(round(sr * hop_ms / 1000.0)))
    n_frames = len(filtered) // hop
    if n_frames <= 0:
        return np.zeros(1, dtype=np.float32)
    frames = filtered[: n_frames * hop].reshape(n_frames, hop)
    return np.sqrt(np.mean(frames * frames, axis=1)).astype(np.float32)


def analyze_song_acoustics(
    audio_path: Path,
    *,
    bpm_hint: float = 0.0,
) -> dict[str, object]:
    """Pure-local NumPy/SciPy DSP analysis: detects snare hits & acapella beat-dropout spans."""
    import tempfile

    with tempfile.TemporaryDirectory(prefix="occ_song_dsp_") as td:
        wav16 = extract_audio_wav(audio_path, Path(td) / "song_16k.wav", sample_rate=16000)
        sr, samples = load_wav_mono_float(wav16)

    if samples.size < sr:
        return {"snare_timestamps_ms": [], "beat_dropouts": [], "hop_ms": 50, "vocal_env": []}

    hop_ms = 50
    low_env = _band_rms_envelope(samples, sr, 40.0, 180.0, hop_ms=hop_ms)
    voc_env = _band_rms_envelope(samples, sr, 300.0, 3000.0, hop_ms=hop_ms)
    snr_env = _band_rms_envelope(samples, sr, 1200.0, 5500.0, hop_ms=hop_ms)

    low_med = float(np.median(low_env[low_env > 1e-4])) if np.any(low_env > 1e-4) else 1e-4
    voc_med = float(np.median(voc_env[voc_env > 1e-4])) if np.any(voc_env > 1e-4) else 1e-4

    # 1. Detect beat-dropout / acapella spans: low-end drops sharply while vocals remain clear
    is_drop = (low_env < low_med * 0.30) & (voc_env > voc_med * 0.48)
    beat_dropouts: list[BeatDropoutSpan] = []
    i = 0
    n = len(is_drop)
    min_frames = max(1, int(round(450 / hop_ms)))  # >= 450ms exposed vocal moment
    while i < n:
        if is_drop[i]:
            j = i
            while j < n and is_drop[j]:
                j += 1
            if (j - i) >= min_frames:
                ratio = float(np.mean(low_env[i:j]) / max(low_med, 1e-6))
                beat_dropouts.append(
                    BeatDropoutSpan(
                        start_ms=i * hop_ms,
                        end_ms=j * hop_ms,
                        low_end_drop_ratio=round(max(0.0, min(1.0, 1.0 - ratio)), 3),
                        note="Beat low-end dropped while vocals stayed exposed — prime solo-word / face-hold moment.",
                    )
                )
            i = j
        else:
            i += 1

    # 2. Detect sharp snare / transient hits via positive derivative of high-mid envelope
    onset_flux = np.maximum(np.diff(snr_env, prepend=snr_env[0]), 0.0)
    flux_thresh = float(np.percentile(onset_flux, 82)) if onset_flux.size else 0.0
    min_dist_ms = int(round(60_000 / max(bpm_hint, 80.0) * 0.42)) if bpm_hint > 0 else 240
    min_dist_frames = max(3, min_dist_ms // hop_ms)
    peaks, _ = find_peaks(onset_flux, height=max(flux_thresh, 1e-4), distance=min_dist_frames)
    snare_timestamps_ms = [int(p * hop_ms) for p in peaks]

    voc_norm = (voc_env / max(float(np.percentile(voc_env, 95)), 1e-5)).clip(0.0, 1.0)
    return {
        "snare_timestamps_ms": snare_timestamps_ms,
        "beat_dropouts": beat_dropouts,
        "hop_ms": hop_ms,
        "vocal_env": voc_norm.tolist(),
    }


class _DramaEnrichmentItem(BaseModel):
    phrase_id: str
    display_mode: Literal["solo_impact", "tight_pair", "clause", "normal"] = "clause"
    is_punchline: bool = False
    safe_for_broll_cutaway: bool = True
    visual_imagery_cues: list[str] = Field(default_factory=list)


class _SongDramaLLMOutput(BaseModel):
    drama_summary: str = ""
    solo_impact_words: list[str] = Field(default_factory=list)
    phrase_overrides: list[_DramaEnrichmentItem] = Field(default_factory=list)


_CLAUSE_STOP_PUNCT = (".", "?", "!", ",", ";", ":")
_WEAK_SOLO_WORDS = frozenset(
    {"the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "at", "by", "it", "is", "be", "my", "your", "i"}
)


def segment_words_into_editorial_phrases(
    words: list[WordTimestamp],
    *,
    beat_dropouts: list[BeatDropoutSpan] | None = None,
    snare_timestamps_ms: list[int] | None = None,
    max_clause_words: int = 4,
    pause_split_ms: int = 230,
) -> list[LyricDramaPhrase]:
    """Deterministically group word timestamps into musical/spoken phrases + 1-word solo impact hits.

    Works 100% locally (even without an LLM) by combining:
      - real spoken breath pauses (>= 230ms)
      - punctuation boundaries (?, !, ,, .)
      - beat-dropout spans (exposed vocal moments -> dramatic solo or tight-pair isolation!)
      - rhetorical terminal words (e.g., final word before '?' or '!' after a short pause)
    """
    clean_words, _ = repair_word_timestamps(words)
    if not clean_words:
        return []

    dropouts = beat_dropouts or []
    snares = snare_timestamps_ms or []

    def _in_dropout(s_ms: int, e_ms: int) -> bool:
        for d in dropouts:
            if min(e_ms, d.end_ms) > max(s_ms, d.start_ms):
                return True
        return False

    def _near_snare(ms: int) -> bool:
        return any(abs(ms - st) <= 95 for st in snares)

    # First pass: split into natural breath/punctuation chunks (1..max_clause_words)
    raw_groups: list[list[WordTimestamp]] = []
    cur: list[WordTimestamp] = []

    for idx, w in enumerate(clean_words):
        if cur:
            gap_ms = w.start_ms - cur[-1].end_ms
            prev_txt = cur[-1].text.strip()
            prev_punct = prev_txt.endswith(_CLAUSE_STOP_PUNCT)
            cur_drop = _in_dropout(cur[-1].start_ms, cur[-1].end_ms)
            next_drop = _in_dropout(w.start_ms, w.end_ms)

            # Split on real spoken pause, terminal punctuation, beat-dropout edge, or max clause length
            should_split = (
                gap_ms >= pause_split_ms
                or prev_punct
                or (cur_drop != next_drop)
                or len(cur) >= max_clause_words
            )
            # Also split out a strong final impact word before '?' or '!' when preceded by 2+ words
            clean_tok = re.sub(r"[^a-zA-Z0-9']", "", w.text).lower()
            if (
                not should_split
                and len(cur) >= 2
                and (w.text.strip().endswith(("?", "!")) or (_near_snare(w.start_ms) and len(clean_tok) >= 6))
                and clean_tok not in _WEAK_SOLO_WORDS
                and (idx + 1 == len(clean_words) or (clean_words[idx + 1].start_ms - w.end_ms) >= 180)
            ):
                should_split = True

            if should_split:
                raw_groups.append(cur)
                cur = []
        cur.append(w)

    if cur:
        raw_groups.append(cur)

    phrases: list[LyricDramaPhrase] = []
    for p_idx, grp in enumerate(raw_groups):
        s_ms = grp[0].start_ms
        e_ms = grp[-1].end_ms
        txt = " ".join(w.text.strip() for w in grp if w.text.strip())
        in_drop = _in_dropout(s_ms, e_ms)
        has_q_bang = txt.rstrip().endswith(("?", "!"))
        clean_first = re.sub(r"[^a-zA-Z0-9']", "", grp[0].text).lower()

        if len(grp) == 1 and (clean_first not in _WEAK_SOLO_WORDS or in_drop or has_q_bang):
            mode: Literal["solo_impact", "tight_pair", "clause", "normal"] = "solo_impact"
        elif len(grp) == 2 and (in_drop or has_q_bang):
            mode = "tight_pair"
        else:
            mode = "clause"

        is_punch = bool(mode == "solo_impact" or in_drop or has_q_bang)
        phrases.append(
            LyricDramaPhrase(
                phrase_id=f"ph_{p_idx:03d}",
                start_ms=s_ms,
                end_ms=e_ms,
                text=txt,
                display_mode=mode,
                is_punchline=is_punch,
                is_beat_dropout=in_drop,
                safe_for_broll_cutaway=not is_punch,
                energy_score=0.85 if is_punch else 0.55,
            )
        )
    return phrases


def build_song_drama_map(
    manifest: SongManifest,
    *,
    audio_path: Path | None = None,
    settings: OCCSettings | None = None,
    privacy_mode: Literal["vertex_private", "acoustic_only"] = "vertex_private",
) -> SongDramaMap:
    """Build a complete `SongDramaMap` combining local DSP acoustics + optional private Vertex Pro phrasing."""
    acoustics: dict[str, object] = {"snare_timestamps_ms": [], "beat_dropouts": []}
    if audio_path is not None and audio_path.exists():
        try:
            acoustics = analyze_song_acoustics(audio_path, bpm_hint=manifest.audio.bpm)
        except Exception:
            acoustics = {"snare_timestamps_ms": [], "beat_dropouts": []}

    snare_ts = list(acoustics.get("snare_timestamps_ms") or [])  # type: ignore[arg-type]
    dropouts = list(acoustics.get("beat_dropouts") or [])  # type: ignore[arg-type]

    phrases = segment_words_into_editorial_phrases(
        manifest.words,
        beat_dropouts=dropouts,
        snare_timestamps_ms=snare_ts,
    )
    solo_words = [p.text for p in phrases if p.display_mode == "solo_impact"][:20]
    drama_summary = (
        f"Local acoustic map for '{manifest.title}' ({manifest.audio.bpm:.0f} BPM): "
        f"{len(snare_ts)} snare hits, {len(dropouts)} beat-dropout vocal moments, "
        f"{len(phrases)} editorial phrases ({len(solo_words)} solo-impact words)."
    )

    # Optional private Vertex AI Pro drama enrichment (strictly skipped in acoustic_only or offline mode!)
    if (
        privacy_mode == "vertex_private"
        and settings is not None
        and not settings.offline_no_llm
        and phrases
    ):
        try:
            gemini = GeminiRouter(settings)
            compact = [
                {
                    "id": p.phrase_id,
                    "t": f"{p.start_ms / 1000.0:.1f}s",
                    "text": p.text,
                    "dropout": p.is_beat_dropout,
                    "mode": p.display_mode,
                }
                for p in phrases[:120]
            ]
            out = gemini.generate_structured(
                capability="orchestrator",
                prompt=(
                    f"You are OCC's Musical & Editorial Director reading UK rap track '{manifest.title}' by {manifest.artist}.\n"
                    "Identify which moments are heavy punchlines (hold on Tex's face + dramatic solo-word or tight-pair captions), "
                    "which phrases are transitional/safe for B-roll cutaways, and concrete visual imagery cues (e.g. 'hand_soap', 'boy_band', 'gun', 'church', 'night_street').\n"
                    f"PHRASES ({len(compact)}):\n{json.dumps(compact)}\n\n"
                    "Only return `phrase_overrides` for the ~12-25 most impactful phrases where upgrading display_mode, punchline, cutaway safety, or visual imagery makes a clear editorial difference."
                ),
                response_schema=_SongDramaLLMOutput,
                temperature=0.2,
            )
            by_id = {o.phrase_id: o for o in out.phrase_overrides}
            updated_phrases: list[LyricDramaPhrase] = []
            for p in phrases:
                ov = by_id.get(p.phrase_id)
                if ov:
                    # Only allow solo_impact if phrase is 1-2 short words so captions stay crisp
                    n_toks = len(p.text.split())
                    mode = ov.display_mode if not (ov.display_mode == "solo_impact" and n_toks > 2) else "tight_pair"
                    updated_phrases.append(
                        p.model_copy(
                            update={
                                "display_mode": mode,
                                "is_punchline": ov.is_punchline,
                                "safe_for_broll_cutaway": ov.safe_for_broll_cutaway,
                                "visual_imagery_cues": ov.visual_imagery_cues[:5],
                            }
                        )
                    )
                else:
                    updated_phrases.append(p)
            phrases = updated_phrases
            if out.solo_impact_words:
                solo_words = list(dict.fromkeys([*out.solo_impact_words, *solo_words]))[:24]
            if out.drama_summary.strip():
                drama_summary = out.drama_summary.strip()
        except Exception:
            pass

    safe_broll = [(p.start_ms, p.end_ms) for p in phrases if p.safe_for_broll_cutaway and (p.end_ms - p.start_ms) >= 600]
    punch_holds = [(p.start_ms, p.end_ms) for p in phrases if p.is_punchline or p.is_beat_dropout]

    return SongDramaMap(
        song_id=manifest.song_id,
        privacy_mode=privacy_mode,
        bpm=manifest.audio.bpm,
        snare_timestamps_ms=snare_ts,
        beat_dropouts=dropouts,
        phrases=phrases,
        solo_impact_words=solo_words,
        safe_broll_windows_ms=safe_broll,
        punchline_hold_windows_ms=punch_holds,
        drama_summary=drama_summary,
    )
