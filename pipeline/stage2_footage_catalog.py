"""Stage 2: Footage Ingestion, Auto Waveform Sync, Vision Tagging & Comparative Shortlisting.

Converts raw shoot footage (green-screen performance takes, street B-roll, BTS) into a
deeply tagged, searchable Content Catalogue:
  1. Probes technical metadata & computes deterministic signal/green-screen diagnostics.
  2. Generates lightweight 360p proxies, keyframes, and 16kHz scratch audio WAVs.
  3. Cross-correlates camera scratch audio against Stage 1 Song Library (GCC-PHAT +
     bandpass RMS envelope) to auto-classify Performance vs B-Roll and lock exact
     `sync_offset_ms` + covered lyric lines/sections.
  4. Runs Gemini Flash multimodal vision analysis (foreground & background subjects,
     4K punch-in viability, shot type, camera motion, lip-sync, energy, defects,
     green-screen keyability).
  5. Applies the comparative "when would we reach for this?" shortlisting rule per passage.
"""

from __future__ import annotations

import subprocess
import tempfile
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import butter, correlate, sosfilt

from core.catalog_store import CatalogStore, build_catalog_store
from core.config import OCCSettings
from core.gemini_client import VisionAnalyzer, build_vision_analyzer
from core.media_engine import (
    compute_clip_signal_metrics,
    extract_audio_wav,
    extract_keyframes,
    load_wav_mono_float,
    probe_media,
    transcode_proxy,
)
from core.schemas import (
    FootageCatalogItem,
    PassageShortlist,
    SongManifest,
    SubClipMoment,
    SyncResult,
    TakeRankingEntry,
)
from core.storage import StorageBackend, build_storage, sha256_file
from pipeline.stage1_song_library import SongLibraryService, resolve_window_spec, slugify

FOOTAGE_COLLECTION = "footage_catalog"
SHORTLISTS_COLLECTION = "shortlists"
SUPPORTED_VIDEO_EXTS = {".mp4", ".mov", ".mxf", ".mkv", ".avi", ".m4v"}


# =============================================================================
# Robust Audio Cross-Correlation Sync Engine (GCC-PHAT + Bandpass Envelope)
# =============================================================================


@dataclass
class AudioSyncMatch:
    matched: bool
    sync_offset_ms: int
    confidence: float
    peak_to_noise_ratio: float


def _bandpass(samples: np.ndarray, sr: int, low_hz: float = 220.0, high_hz: float = 3800.0) -> np.ndarray:
    nyq = 0.5 * sr
    if len(samples) < 32 or high_hz >= nyq:
        return samples
    sos = butter(4, [low_hz / nyq, high_hz / nyq], btype="bandpass", output="sos")
    return sosfilt(sos, samples).astype(np.float32)


def _rms_envelope(samples: np.ndarray, sr: int, env_hz: int = 100) -> np.ndarray:
    hop = max(int(round(sr / env_hz)), 1)
    n_frames = len(samples) // hop
    if n_frames < 4:
        return np.zeros(0, dtype=np.float32)
    frames = samples[: n_frames * hop].reshape(n_frames, hop)
    env = np.sqrt(np.mean(frames * frames, axis=1)).astype(np.float32)
    env -= float(np.mean(env))
    std = float(np.std(env))
    if std > 1e-8:
        env /= std
    return env


def _gcc_phat_lag(master: np.ndarray, clip: np.ndarray, sr: int) -> tuple[int, float, float]:
    """Compute millisecond-accurate lag via Generalized Cross-Correlation with Phase Transform.

    Returns `(offset_ms, normalized_peak, peak_to_noise_ratio)` where
    `master_ms = clip_ms + offset_ms`.
    """
    n_master = len(master)
    n_clip = len(clip)
    if n_master < 64 or n_clip < 64:
        return 0, 0.0, 0.0

    # Zero-pad to next power of 2 >= n_master + n_clip - 1
    n_full = n_master + n_clip - 1
    n_fft = 1 << (n_full - 1).bit_length()

    fft_m = np.fft.rfft(master, n=n_fft)
    fft_c = np.fft.rfft(clip, n=n_fft)
    cross_spec = fft_m * np.conj(fft_c)
    mag = np.abs(cross_spec)
    # Regularized PHAT weighting suppresses reverberant/noisy frequencies
    eps = 1e-6 * float(np.max(mag) + 1e-12)
    cc = np.fft.irfft(cross_spec / (mag + eps), n=n_fft)

    # Map circular shift into valid linear lag range: [-(n_clip - 1), +(n_master - 1)]
    # Positive lags sit at cc[0 : n_master]; negative lags sit at cc[n_fft - (n_clip - 1) : n_fft]
    pos_part = cc[:n_master]
    neg_part = cc[n_fft - (n_clip - 1) :]
    linear_cc = np.concatenate([neg_part, pos_part])

    peak_idx = int(np.argmax(linear_cc))
    peak_val = float(linear_cc[peak_idx])
    lag_samples = peak_idx - (n_clip - 1)
    offset_ms = int(round(lag_samples / sr * 1000.0))

    # Measure peak distinctiveness against background correlation floor
    abs_cc = np.abs(linear_cc)
    noise_std = float(np.std(abs_cc)) + 1e-9
    pnr = float((peak_val - float(np.median(abs_cc))) / noise_std)

    # Also compute normalized cosine similarity on the aligned overlap slice
    m_start = max(0, lag_samples)
    c_start = max(0, -lag_samples)
    overlap = min(n_master - m_start, n_clip - c_start)
    if overlap < max(int(sr * 0.25), 64):
        return offset_ms, 0.0, 0.0
    seg_m = master[m_start : m_start + overlap]
    seg_c = clip[c_start : c_start + overlap]
    denom = float(np.linalg.norm(seg_m) * np.linalg.norm(seg_c)) + 1e-9
    norm_corr = float(abs(np.dot(seg_m, seg_c)) / denom)
    return offset_ms, min(max(norm_corr, 0.0), 1.0), max(pnr, 0.0)


def _envelope_correlation_lag(
    master: np.ndarray,
    clip: np.ndarray,
    sr: int,
    env_hz: int = 100,
) -> tuple[int, float, float]:
    """Compute acoustic-reverb-resilient lag on 100Hz RMS energy envelopes."""
    env_m = _rms_envelope(master, sr, env_hz=env_hz)
    env_c = _rms_envelope(clip, sr, env_hz=env_hz)
    if len(env_m) < 10 or len(env_c) < 10:
        return 0, 0.0, 0.0

    cc = correlate(env_m, env_c, mode="full", method="fft")
    peak_idx = int(np.argmax(cc))
    lag_frames = peak_idx - (len(env_c) - 1)
    offset_ms = int(round(lag_frames * (1000.0 / env_hz)))

    m_start = max(0, lag_frames)
    c_start = max(0, -lag_frames)
    overlap = min(len(env_m) - m_start, len(env_c) - c_start)
    # Require meaningful overlap (at least 60% of the clip and >= 1.5s) to prevent silent-tail false locks
    min_required = max(int(1.5 * env_hz), int(0.6 * len(env_c)))
    if overlap < min_required:
        return offset_ms, 0.0, 0.0

    seg_m = env_m[m_start : m_start + overlap]
    seg_c = env_c[c_start : c_start + overlap]
    denom = float(np.linalg.norm(seg_m) * np.linalg.norm(seg_c)) + 1e-9
    norm_corr = float(max(np.dot(seg_m, seg_c) / denom, 0.0))

    noise_std = float(np.std(cc)) + 1e-9
    pnr = float((float(cc[peak_idx]) - float(np.median(cc))) / noise_std)
    return offset_ms, min(norm_corr, 1.0), max(pnr, 0.0)


def match_audio_offset(
    master_samples: np.ndarray,
    clip_samples: np.ndarray,
    sr: int,
    confidence_threshold: float = 0.18,
) -> AudioSyncMatch:
    """Match camera scratch audio against a song master and return exact `sync_offset_ms`.

    Uses GCC-PHAT for millisecond-accurate phase alignment and 100Hz bandpass RMS
    envelope correlation as a reverb/speaker-playback resilience fallback.
    """
    if len(master_samples) < sr // 4 or len(clip_samples) < sr // 4:
        return AudioSyncMatch(matched=False, sync_offset_ms=0, confidence=0.0, peak_to_noise_ratio=0.0)

    # Real songs (>= 30s) cannot be reliably audio-matched from < 4.5s camera hiccups/rolls;
    # requiring >= 4.5s prevents short chatter/noise bursts from false-matching random songs in the library.
    if len(master_samples) >= 30 * sr and len(clip_samples) < int(4.5 * sr):
        return AudioSyncMatch(matched=False, sync_offset_ms=0, confidence=0.0, peak_to_noise_ratio=0.0)

    # Check if clip audio is essentially silent
    if float(np.sqrt(np.mean(clip_samples * clip_samples))) < 1e-4:
        return AudioSyncMatch(matched=False, sync_offset_ms=0, confidence=0.0, peak_to_noise_ratio=0.0)

    m_bp = _bandpass(master_samples, sr)
    c_bp = _bandpass(clip_samples, sr)

    phat_offset_ms, phat_corr, phat_pnr = _gcc_phat_lag(m_bp, c_bp, sr)
    env_offset_ms, env_corr, env_pnr = _envelope_correlation_lag(m_bp, c_bp, sr)

    # Strong GCC-PHAT spike gives millisecond precision; require either a very high PNR (>= 18)
    # corroborated by envelope energy, OR cross-method agreement between GCC-PHAT and RMS envelope
    # so random impulses/clicks never trigger false-positive matches on unrelated songs.
    methods_agree = abs(phat_offset_ms - env_offset_ms) <= 150
    phat_strong = (
        phat_pnr >= 18.0 and (methods_agree or env_corr >= max(confidence_threshold, 0.25))
    ) or (
        phat_pnr >= 9.5 and methods_agree and env_corr >= max(confidence_threshold * 1.4, 0.26)
    )
    env_strong = env_corr >= max(confidence_threshold * 2.1, 0.42) and env_pnr >= 6.0

    if phat_strong:
        combined_conf = min(1.0, round(max(phat_corr, 0.5 * phat_corr + 0.5 * env_corr, min(phat_pnr / 20.0, 0.98)), 4))
        return AudioSyncMatch(
            matched=True,
            sync_offset_ms=phat_offset_ms,
            confidence=combined_conf,
            peak_to_noise_ratio=round(phat_pnr, 2),
        )

    if env_strong:
        # If GCC-PHAT agrees within 60ms of envelope peak, keep PHAT's sharper offset
        final_offset = phat_offset_ms if abs(phat_offset_ms - env_offset_ms) <= 60 else env_offset_ms
        return AudioSyncMatch(
            matched=True,
            sync_offset_ms=final_offset,
            confidence=round(env_corr, 4),
            peak_to_noise_ratio=round(env_pnr, 2),
        )

    best_conf = round(max(phat_corr, env_corr), 4)
    return AudioSyncMatch(
        matched=False,
        sync_offset_ms=phat_offset_ms,
        confidence=best_conf,
        peak_to_noise_ratio=round(max(phat_pnr, env_pnr), 2),
    )


# =============================================================================
# Stage 2 Service: FootageCatalogService
# =============================================================================


class FootageCatalogService:
    """Ingests raw shoot footage, auto-syncs to Stage 1 songs, tags with Gemini Flash, and shortlists takes."""

    def __init__(
        self,
        settings: OCCSettings,
        storage: StorageBackend | None = None,
        catalog: CatalogStore | None = None,
        song_service: SongLibraryService | None = None,
        vision_analyzer: VisionAnalyzer | None = None,
    ) -> None:
        self.settings = settings
        self.storage = storage or build_storage(settings)
        self.catalog = catalog or build_catalog_store(settings)
        self.song_service = song_service or SongLibraryService(
            settings=settings,
            storage=self.storage,
            catalog=self.catalog,
        )
        self.vision_analyzer = vision_analyzer or build_vision_analyzer(settings)
        self._song_wav_cache: dict[str, tuple[int, np.ndarray]] = {}
        self._last_matched_song_id: str | None = None

    def catalog_manifest_key(self, shoot_id: str, clip_id: str) -> str:
        return f"catalog/{shoot_id}/{clip_id}.json"

    def ingest_clip(
        self,
        *,
        video_path: Path,
        shoot_id: str,
        clip_id: str | None = None,
        candidate_song_ids: list[str] | None = None,
        occ_taste_hints: list[str] | None = None,
        generate_proxy: bool = True,
        copy_raw: bool = True,
    ) -> FootageCatalogItem:
        """Ingest a single raw video file into the Stage 2 Content Catalogue."""
        video_path = Path(video_path).expanduser().resolve()
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        file_hash = sha256_file(video_path)
        resolved_clip_id = clip_id or f"{slugify(video_path.stem)}-{file_hash[:8]}"
        technical = probe_media(video_path)

        # 1. Archive raw footage in occ-raw-footage (or reference in-place for local multi-GB shoots)
        if copy_raw or self.settings.storage_mode == "gcs":
            ext = video_path.suffix.lower() or ".mp4"
            raw_key = f"shoots/{shoot_id}/raw/{resolved_clip_id}{ext}"
            raw_uri = self.storage.upload_file(video_path, self.settings.bucket_raw_footage, raw_key)
        else:
            raw_uri = str(video_path)

        # 2. Fast deterministic frame-level diagnostics (exposure, sharpness, green-screen chroma)
        signal_metrics = compute_clip_signal_metrics(video_path)

        proxy_uri: str | None = None
        scratch_audio_uri: str | None = None
        keyframe_uris: list[str] = []

        with tempfile.TemporaryDirectory(prefix="occ_s2_") as tmp_str:
            tmp_dir = Path(tmp_str)

            # 3. Lightweight 360p proxy + keyframes
            proxy_path: Path | None = None
            if generate_proxy and technical.width > 0 and technical.height > 0:
                proxy_path = transcode_proxy(
                    video_path,
                    tmp_dir / f"{resolved_clip_id}_360p.mp4",
                    height_px=self.settings.proxy_height_px,
                    crf=self.settings.proxy_crf,
                )
                proxy_key = f"shoots/{shoot_id}/proxies/{resolved_clip_id}_360p.mp4"
                proxy_uri = self.storage.upload_file(
                    proxy_path, self.settings.bucket_proxies, proxy_key
                )

            keyframe_paths = (
                extract_keyframes(proxy_path or video_path, tmp_dir / "keyframes", max_frames=6)
                if technical.width > 0
                else []
            )
            for kf in keyframe_paths:
                # Keyframes are tiny permanent catalogue thumbnails — store alongside manifests (no 30-day delete)
                kf_key = f"catalog/{shoot_id}/keyframes/{resolved_clip_id}/{kf.name}"
                keyframe_uris.append(
                    self.storage.upload_file(kf, self.settings.bucket_manifests, kf_key)
                )

            # 4. Extract camera scratch audio & auto-sync against Stage 1 Song Library
            sync_result = SyncResult(matched=False)
            covered_lyrics: list[str] = []
            if technical.has_audio:
                scratch_wav = extract_audio_wav(
                    video_path,
                    tmp_dir / f"{resolved_clip_id}_scratch_16k.wav",
                    sample_rate=self.settings.sync_sample_rate,
                    mono=True,
                )
                scratch_key = f"shoots/{shoot_id}/scratch_audio/{resolved_clip_id}_16k.wav"
                scratch_audio_uri = self.storage.upload_file(
                    scratch_wav, self.settings.bucket_proxies, scratch_key
                )
                sync_result, matched_song = self._sync_against_song_library(
                    scratch_wav=scratch_wav,
                    clip_duration_ms=technical.duration_ms,
                    candidate_song_ids=candidate_song_ids,
                )
                if matched_song and sync_result.matched:
                    covered_lyrics = [
                        ln.text
                        for ln in matched_song.lines
                        if ln.line_id in set(sync_result.covered_line_ids)
                    ]

            # 5. Gemini Flash multimodal full-frame tagging (or offline heuristic fallback)
            vision_out = self.vision_analyzer.analyze_clip(
                proxy_video_path=proxy_path,
                keyframe_paths=keyframe_paths,
                technical=technical,
                sync=sync_result,
                signal_metrics=signal_metrics,
                covered_lyrics=covered_lyrics,
                occ_taste_hints=occ_taste_hints,
            )

        # Backfill master_in_ms / master_out_ms on each moment if synced to a song
        moments: list[SubClipMoment] = []
        for idx, m in enumerate(vision_out.moments):
            m_in = m.master_in_ms
            m_out = m.master_out_ms
            if sync_result.matched and sync_result.sync_offset_ms is not None:
                m_in = max(0, m.in_ms + sync_result.sync_offset_ms)
                m_out = max(m_in, m.out_ms + sync_result.sync_offset_ms)
            moments.append(
                m.model_copy(
                    update={
                        "moment_id": m.moment_id or f"m{idx + 1:03d}",
                        "master_in_ms": m_in,
                        "master_out_ms": m_out,
                    }
                )
            )

        classification = "performance" if sync_result.matched else "b_roll"
        item = FootageCatalogItem(
            clip_id=resolved_clip_id,
            shoot_id=shoot_id,
            filename=video_path.name,
            raw_uri=raw_uri,
            proxy_uri=proxy_uri,
            scratch_audio_uri=scratch_audio_uri,
            keyframe_uris=keyframe_uris,
            sha256=file_hash,
            technical=technical,
            classification=classification,
            sync=sync_result,
            signal_metrics=signal_metrics,
            green_screen=vision_out.green_screen,
            moments=moments,
            summary_tags=vision_out.summary_tags,
            performance_vibe=vision_out.performance_vibe,
            active_performance_ratio=round(vision_out.active_performance_ratio, 3),
            is_usable_performance=vision_out.is_usable_performance,
            rejection_reason=vision_out.rejection_reason,
            overall_delivery_score=round(vision_out.overall_delivery_score, 2),
            overall_lip_sync_score=round(vision_out.overall_lip_sync_score, 3),
            overall_energy_score=round(vision_out.overall_energy_score, 2),
            vision_model_used=self.vision_analyzer.model_name,
        )

        self._save_catalog_item(item)
        return item

    def ingest_shoot_directory(
        self,
        *,
        shoot_dir: Path,
        shoot_id: str,
        candidate_song_ids: list[str] | None = None,
        occ_taste_hints: list[str] | None = None,
        recursive: bool = False,
    ) -> list[FootageCatalogItem]:
        """Batch-ingest every supported video file inside a raw shoot folder."""
        shoot_dir = Path(shoot_dir).expanduser().resolve()
        if not shoot_dir.is_dir():
            raise NotADirectoryError(f"Shoot directory not found: {shoot_dir}")

        iterator: Iterable[Path] = shoot_dir.rglob("*") if recursive else shoot_dir.iterdir()
        video_files = sorted(
            p for p in iterator if p.is_file() and p.suffix.lower() in SUPPORTED_VIDEO_EXTS
        )
        return [
            self.ingest_clip(
                video_path=vf,
                shoot_id=shoot_id,
                candidate_song_ids=candidate_song_ids,
                occ_taste_hints=occ_taste_hints,
            )
            for vf in video_files
        ]

    def list_clips(
        self,
        *,
        shoot_id: str | None = None,
        song_id: str | None = None,
        classification: str | None = None,
    ) -> list[FootageCatalogItem]:
        """Query indexed clips from the CatalogStore."""
        filters: dict[str, object] = {}
        if shoot_id:
            filters["shoot_id"] = shoot_id
        if song_id:
            filters["sync.song_id"] = song_id
        if classification:
            filters["classification"] = classification
        docs = self.catalog.list_docs(FOOTAGE_COLLECTION, filters=filters or None)
        return [FootageCatalogItem.model_validate(d) for d in docs]

    def evaluate_passage_takes(
        self,
        *,
        song_id: str,
        passage_spec: str,
        passage_label: str | None = None,
        shoot_id: str | None = None,
        min_coverage_ratio: float = 0.88,
        max_workers: int = 4,
    ) -> PassageShortlist:
        """Job-specific Stage 2 evaluation: trim every covering clip to the EXACT target window
        `[start_ms..end_ms]` BEFORE Gemini evaluates it, and rank strictly by word-for-word lip-sync."""
        from core.gemini_client import GeminiRouter

        manifest = self.song_service.load_manifest(song_id)
        matched_window = next(
            (w for w in manifest.reel_windows if w.label.lower() == passage_spec.lower()),
            None,
        )
        if matched_window:
            start_ms, end_ms = matched_window.start_ms, matched_window.end_ms
            resolved_label = passage_label or matched_window.label
        else:
            start_ms, end_ms = resolve_window_spec(manifest, passage_spec)
            resolved_label = passage_label or passage_spec

        passage_len = max(end_ms - start_ms, 1)
        dur_sec = passage_len / 1000.0
        shortlist_id = f"{song_id}_{slugify(resolved_label)}_{start_ms}_{end_ms}"
        passage_lyrics = [
            f"[{(ln.start_ms - start_ms)/1000:.1f}s] {ln.text}"
            for ln in manifest.lines
            if ln.end_ms > start_ms and ln.start_ms < end_ms
        ]

        clips = self.list_clips(shoot_id=shoot_id, song_id=song_id, classification="performance")
        cache_dir = self.settings.workspace_dir.resolve() / "cache"
        trimmed_dir = cache_dir / "passage_clips" / shortlist_id
        trimmed_dir.mkdir(parents=True, exist_ok=True)
        router = GeminiRouter(self.settings)

        covering: list[tuple[FootageCatalogItem, float]] = []
        incomplete: list[tuple[FootageCatalogItem, float]] = []
        for clip in clips:
            cs = clip.sync.covered_start_ms
            ce = clip.sync.covered_end_ms
            if cs is None or ce is None:
                continue
            ov = max(0, min(end_ms, ce) - max(start_ms, cs))
            if ov <= 0:
                continue
            cov_ratio = min(ov / passage_len, 1.0)
            if cov_ratio >= min_coverage_ratio:
                covering.append((clip, cov_ratio))
            else:
                incomplete.append((clip, cov_ratio))

        def eval_one(clip: FootageCatalogItem, cov_ratio: float) -> dict[str, object]:
            offset = clip.sync.sync_offset_ms or 0
            clip_in_s = max(0.0, (start_ms - offset) / 1000.0)
            clip_dur_s = min(
                max(0.5, (clip.technical.duration_ms / 1000.0) - clip_in_s),
                dur_sec,
            )
            trimmed_mp4 = trimmed_dir / f"{clip.clip_id}.mp4"
            if not trimmed_mp4.exists():
                # Prefer already-cached 360p proxy for super-fast trimming, else raw file
                proxy_cache = cache_dir / "browser_proxies" / f"{clip.clip_id}_360p.mp4"
                src_path = (
                    proxy_cache
                    if proxy_cache.exists()
                    else self.storage.materialize_uri(clip.raw_uri, cache_dir)
                )
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-v",
                        "error",
                        "-ss",
                        f"{clip_in_s:.3f}",
                        "-t",
                        f"{clip_dur_s:.3f}",
                        "-i",
                        str(src_path),
                        "-map",
                        "0:v:0",
                        "-map",
                        "0:a:0?",
                        "-vf",
                        "scale=-2:'min(360,ih)'",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "veryfast",
                        "-crf",
                        "30",
                        "-pix_fmt",
                        "yuv420p",
                        "-c:a",
                        "aac",
                        "-b:a",
                        "96k",
                        "-movflags",
                        "+faststart",
                        str(trimmed_mp4),
                    ],
                    check=True,
                    capture_output=True,
                )

            out = router.evaluate_passage_lip_sync(
                trimmed_video_path=trimmed_mp4,
                passage_label=resolved_label,
                duration_sec=clip_dur_s,
                passage_lyrics=passage_lyrics,
            )
            # Upload small (~1.5MB) job-trimmed clip to proxies bucket for instant UI playback
            clip_key = f"passage_clips/{shortlist_id}/{clip.clip_id}.mp4"
            passage_uri = self.storage.upload_file(trimmed_mp4, self.settings.bucket_proxies, clip_key)
            # Mirror into local cache path too so materialize_uri returns instantly
            local_mirror = cache_dir / self.settings.bucket_proxies / clip_key
            local_mirror.parent.mkdir(parents=True, exist_ok=True)
            if not local_mirror.exists():
                local_mirror.symlink_to(trimmed_mp4)

            return {
                "clip": clip,
                "cov_ratio": round(cov_ratio, 3),
                "lip_sync_score": round(out.lip_sync_score, 3),
                "is_usable": bool(out.is_usable_for_passage and out.lip_sync_score >= 0.78),
                "vibe": out.performance_vibe,
                "notes": out.lip_sync_notes,
                "missed": out.missed_segments_sec,
                "passage_uri": passage_uri,
            }

        evaluated: list[dict[str, object]] = []
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {pool.submit(eval_one, c, cov): c.filename for c, cov in covering}
            for fut in as_completed(futs):
                try:
                    evaluated.append(fut.result())
                except Exception as exc:
                    print(f"  [eval err] {futs[fut]}: {exc}", flush=True)

        # Rank STRICTLY by lip-sync score for THIS exact passage!
        evaluated.sort(
            key=lambda r: (
                bool(r["is_usable"]),
                float(r["lip_sync_score"]),  # type: ignore[arg-type]
                float(r["cov_ratio"]),  # type: ignore[arg-type]
            ),
            reverse=True,
        )

        ranked_entries: list[TakeRankingEntry] = []
        for idx, row in enumerate(evaluated, start=1):
            clip: FootageCatalogItem = row["clip"]  # type: ignore[assignment]
            lip = float(row["lip_sync_score"])  # type: ignore[arg-type]
            usable = bool(row["is_usable"])
            vibe = str(row["vibe"])
            notes = str(row["notes"])
            missed: list[str] = row["missed"]  # type: ignore[assignment]
            cov_r = float(row["cov_ratio"])  # type: ignore[arg-type]
            shot_types = sorted({m.shot_type.strip().lower() for m in clip.moments if m.shot_type})

            if not usable:
                status = "deprioritized"
                suffix = f" ({'; '.join(missed[:2])})" if missed else ""
                rationale = f"BINNED ({lip:.0%} lip-sync): {notes}{suffix}"
            elif idx == 1:
                status = "primary"
                rationale = f"Top lip-synced continuous take ({lip:.0%}): {notes}"
            else:
                status = "alternate"
                rationale = f"Clean lip-synced take ({lip:.0%}): {notes}"

            ranked_entries.append(
                TakeRankingEntry(
                    clip_id=clip.clip_id,
                    filename=clip.filename,
                    rank=idx,
                    status=status,
                    composite_score=round(lip * 10.0, 2),
                    covered_ratio=cov_r,
                    is_uninterrupted_clean=usable,
                    clean_segments_master_ms=[(start_ms, end_ms)] if usable else [],
                    shot_types=shot_types,
                    performance_vibe=vibe,  # type: ignore[arg-type]
                    lip_sync_score=lip,
                    passage_clip_uri=str(row["passage_uri"]),
                    is_green_screen=clip.green_screen.is_green_screen,
                    keyable=clip.green_screen.keyable,
                    reach_for_rationale=rationale,
                )
            )

        # Append incomplete-coverage clips at the bottom as deprioritized
        for clip, cov_r in sorted(incomplete, key=lambda x: x[1], reverse=True):
            ranked_entries.append(
                TakeRankingEntry(
                    clip_id=clip.clip_id,
                    filename=clip.filename,
                    rank=len(ranked_entries) + 1,
                    status="deprioritized",
                    composite_score=0.0,
                    covered_ratio=round(cov_r, 3),
                    is_uninterrupted_clean=False,
                    performance_vibe=clip.performance_vibe,
                    lip_sync_score=0.0,
                    is_green_screen=clip.green_screen.is_green_screen,
                    keyable=clip.green_screen.keyable,
                    reach_for_rationale=f"Incomplete coverage ({cov_r:.0%} of target window).",
                )
            )

        shortlist = PassageShortlist(
            shortlist_id=shortlist_id,
            song_id=song_id,
            passage_label=resolved_label,
            start_ms=start_ms,
            end_ms=end_ms,
            ranked_takes=ranked_entries,
        )
        self.storage.put_json(
            shortlist.model_dump(mode="json"),
            self.settings.bucket_manifests,
            f"shortlists/{song_id}/{shortlist_id}.json",
        )
        self.catalog.upsert(SHORTLISTS_COLLECTION, shortlist_id, shortlist.model_dump(mode="json"))
        return shortlist

    def shortlist_passage(
        self,
        *,
        song_id: str,
        passage_spec: str,
        passage_label: str | None = None,
        shoot_id: str | None = None,
        min_composite_segment_ms: int = 1500,
        use_saved_job_evaluation: bool = True,
    ) -> PassageShortlist:
        """Return the job-evaluated passage shortlist (ranked strictly by lip-sync for THIS window),
        or compute a structural lip-sync shortlist from catalogued takes if not yet evaluated."""
        manifest = self.song_service.load_manifest(song_id)
        matched_window = next(
            (w for w in manifest.reel_windows if w.label.lower() == passage_spec.lower()),
            None,
        )
        if matched_window:
            start_ms, end_ms = matched_window.start_ms, matched_window.end_ms
            resolved_label = passage_label or matched_window.label
        else:
            start_ms, end_ms = resolve_window_spec(manifest, passage_spec)
            resolved_label = passage_label or passage_spec

        shortlist_id = f"{song_id}_{slugify(resolved_label)}_{start_ms}_{end_ms}"
        if use_saved_job_evaluation:
            saved = self.catalog.get(SHORTLISTS_COLLECTION, shortlist_id)
            if saved is not None:
                parsed = PassageShortlist.model_validate(saved)
                # Use saved evaluation when it already contains job-trimmed lip-sync clips
                if any(t.passage_clip_uri for t in parsed.ranked_takes):
                    return parsed

        passage_len = max(end_ms - start_ms, 1)
        clips = self.list_clips(shoot_id=shoot_id, song_id=song_id, classification="performance")

        scored: list[dict[str, object]] = []
        for clip in clips:
            c_start = clip.sync.covered_start_ms
            c_end = clip.sync.covered_end_ms
            if c_start is None or c_end is None:
                continue
            ov_start = max(start_ms, c_start)
            ov_end = min(end_ms, c_end)
            if ov_end <= ov_start:
                continue

            covered_ratio = min((ov_end - ov_start) / passage_len, 1.0)
            clean_segments = _compute_clean_master_segments(clip, start_ms, end_ms)
            clean_ms = sum(e - s for s, e in clean_segments)
            clean_ratio = min(clean_ms / passage_len, 1.0)
            defect_ms = max((ov_end - ov_start) - clean_ms, 0)

            lip_sync = clip.overall_lip_sync_score
            structurally_usable = clip.is_usable_performance and lip_sync >= 0.70
            tolerates_minor_slip = passage_len >= 15_000 and defect_ms <= 2_500 and clean_ratio >= 0.85
            is_uninterrupted_clean = (
                structurally_usable
                and covered_ratio >= 0.90
                and (clean_ratio >= 0.92 or tolerates_minor_slip)
            )

            best_clean_moment_score = _best_clean_moment_score(clip, start_ms, end_ms)

            # Rank strictly by lip-sync & clean coverage (NO active % or energy bias!)
            if not structurally_usable:
                composite = round(min(4.0, lip_sync * 4.0), 2)
            else:
                composite = round(min(10.0, 0.70 * (lip_sync * 10.0) + 0.30 * (clean_ratio * 10.0)), 2)

            shot_types = sorted({m.shot_type.strip().lower() for m in clip.moments if m.shot_type})
            vibe = clip.performance_vibe
            scored.append(
                {
                    "clip": clip,
                    "composite_score": composite,
                    "covered_ratio": round(covered_ratio, 3),
                    "clean_segments": clean_segments,
                    "is_uninterrupted_clean": is_uninterrupted_clean,
                    "structurally_usable": structurally_usable,
                    "best_clean_moment_score": best_clean_moment_score,
                    "shot_types": shot_types,
                    "performance_vibe": vibe,
                }
            )

        scored.sort(
            key=lambda row: (
                bool(row["structurally_usable"]),
                bool(row["is_uninterrupted_clean"]),
                float(row["composite_score"]),  # type: ignore[arg-type]
                float(row["covered_ratio"]),  # type: ignore[arg-type]
            ),
            reverse=True,
        )

        best_uninterrupted_score = max(
            (
                float(r["composite_score"])  # type: ignore[arg-type]
                for r in scored
                if r["is_uninterrupted_clean"]
            ),
            default=0.0,
        )

        ranked_entries: list[TakeRankingEntry] = []
        seen_primary_shots: set[str] = set()
        seen_vibes: set[str] = set()
        primary_score = float(scored[0]["composite_score"]) if scored else 0.0  # type: ignore[arg-type]

        for rank_idx, row in enumerate(scored, start=1):
            clip: FootageCatalogItem = row["clip"]  # type: ignore[assignment]
            comp_score = float(row["composite_score"])  # type: ignore[arg-type]
            cov_ratio = float(row["covered_ratio"])  # type: ignore[arg-type]
            clean_segs: list[tuple[int, int]] = row["clean_segments"]  # type: ignore[assignment]
            uninterrupted = bool(row["is_uninterrupted_clean"])
            usable = bool(row["structurally_usable"])
            best_seg_score = float(row["best_clean_moment_score"])  # type: ignore[arg-type]
            shot_types: list[str] = row["shot_types"]  # type: ignore[assignment]
            vibe = str(row["performance_vibe"])
            longest_clean_seg = max((e - s for s, e in clean_segs), default=0)

            if not usable:
                status = "deprioritized"
                why = clip.rejection_reason or f"Weak lip-sync ({clip.overall_lip_sync_score:.0%})"
                rationale = f"BINNED: {why}"
            elif rank_idx == 1:
                status = "primary"
                rationale = f"Top-ranked clean lip-synced take ({clip.overall_lip_sync_score:.0%} lip-sync)."
                seen_primary_shots.update(shot_types)
                seen_vibes.add(vibe)
            elif uninterrupted:
                has_new_vibe = vibe not in seen_vibes
                has_new_angle = any(st not in seen_primary_shots for st in shot_types)
                close_in_quality = (primary_score - comp_score) <= 1.0
                if has_new_vibe or has_new_angle or close_in_quality:
                    status = "alternate"
                    rationale = (
                        f"Clean lip-synced take ({clip.overall_lip_sync_score:.0%} lip-sync, "
                        f"{vibe.replace('_', ' ')})."
                    )
                    seen_primary_shots.update(shot_types)
                    seen_vibes.add(vibe)
                else:
                    status = "deprioritized"
                    rationale = "Lower-scoring duplicate take."
            else:
                beats_uninterrupted = (
                    longest_clean_seg >= min_composite_segment_ms
                    and best_seg_score > max(best_uninterrupted_score - 0.5, 0.0)
                )
                if beats_uninterrupted:
                    status = "composite_candidate"
                    rationale = (
                        f"Partial/flawed take, but contains a {longest_clean_seg}ms clean segment "
                        f"scoring {best_seg_score:.1f}."
                    )
                else:
                    status = "deprioritized"
                    rationale = f"Incomplete coverage ({cov_ratio:.0%}) or lip-sync breaks."

            ranked_entries.append(
                TakeRankingEntry(
                    clip_id=clip.clip_id,
                    filename=clip.filename,
                    rank=rank_idx,
                    status=status,
                    composite_score=comp_score,
                    covered_ratio=cov_ratio,
                    is_uninterrupted_clean=uninterrupted,
                    clean_segments_master_ms=clean_segs,
                    shot_types=shot_types,
                    performance_vibe=vibe,  # type: ignore[arg-type]
                    lip_sync_score=clip.overall_lip_sync_score,
                    is_green_screen=clip.green_screen.is_green_screen,
                    keyable=clip.green_screen.keyable,
                    reach_for_rationale=rationale,
                )
            )

        shortlist = PassageShortlist(
            shortlist_id=shortlist_id,
            song_id=song_id,
            passage_label=resolved_label,
            start_ms=start_ms,
            end_ms=end_ms,
            ranked_takes=ranked_entries,
        )
        self.storage.put_json(
            shortlist.model_dump(mode="json"),
            self.settings.bucket_manifests,
            f"shortlists/{song_id}/{shortlist_id}.json",
        )
        self.catalog.upsert(SHORTLISTS_COLLECTION, shortlist_id, shortlist.model_dump(mode="json"))
        return shortlist

    def _sync_against_song_library(
        self,
        *,
        scratch_wav: Path,
        clip_duration_ms: int,
        candidate_song_ids: list[str] | None,
    ) -> tuple[SyncResult, SongManifest | None]:
        if candidate_song_ids:
            songs = [self.song_service.load_manifest(sid) for sid in candidate_song_ids]
        else:
            songs = self.song_service.list_songs()

        if not songs:
            return SyncResult(matched=False), None

        # Check the most recently matched song first so multi-take shoots short-circuit quickly
        if self._last_matched_song_id:
            songs.sort(key=lambda s: s.song_id != self._last_matched_song_id)

        clip_sr, clip_samples = load_wav_mono_float(scratch_wav)
        best_match: AudioSyncMatch | None = None
        best_song: SongManifest | None = None

        for song in songs:
            master_sr, master_samples = self._load_song_samples(song)
            if master_sr != clip_sr:
                continue
            match = match_audio_offset(
                master_samples=master_samples,
                clip_samples=clip_samples,
                sr=clip_sr,
                confidence_threshold=self.settings.sync_confidence_threshold,
            )
            if best_match is None or (match.matched, match.confidence, match.peak_to_noise_ratio) > (
                best_match.matched,
                best_match.confidence,
                best_match.peak_to_noise_ratio,
            ):
                best_match = match
                best_song = song
            # Short-circuit on decisive high-confidence lock
            if match.matched and match.confidence >= 0.55 and match.peak_to_noise_ratio >= 15.0:
                break

        if (
            best_match is not None
            and best_match.matched
            and best_song is not None
            and best_match.peak_to_noise_ratio >= 15.0
        ):
            self._last_matched_song_id = best_song.song_id

        if best_match is None or best_song is None or not best_match.matched:
            return (
                SyncResult(
                    matched=False,
                    confidence=best_match.confidence if best_match else 0.0,
                    peak_to_noise_ratio=best_match.peak_to_noise_ratio if best_match else 0.0,
                ),
                None,
            )

        offset = best_match.sync_offset_ms
        covered_start = max(0, offset)
        covered_end = min(best_song.audio.duration_ms, max(0, clip_duration_ms + offset))
        covered_line_ids = [
            ln.line_id
            for ln in best_song.lines
            if ln.end_ms > covered_start and ln.start_ms < covered_end
        ]
        covered_sections = [
            sec.label
            for sec in best_song.sections
            if sec.end_ms > covered_start and sec.start_ms < covered_end
        ]

        return (
            SyncResult(
                matched=True,
                song_id=best_song.song_id,
                song_title=best_song.title,
                sync_offset_ms=offset,
                confidence=best_match.confidence,
                peak_to_noise_ratio=best_match.peak_to_noise_ratio,
                covered_start_ms=covered_start,
                covered_end_ms=covered_end,
                covered_line_ids=covered_line_ids,
                covered_sections=covered_sections,
            ),
            best_song,
        )

    def _load_song_samples(self, song: SongManifest) -> tuple[int, np.ndarray]:
        if song.song_id in self._song_wav_cache:
            return self._song_wav_cache[song.song_id]

        cache_dir = self.settings.workspace_dir.resolve() / "cache"
        master_local = self.storage.materialize_uri(song.master_uri, cache_dir)
        with tempfile.TemporaryDirectory(prefix="occ_song_sync_") as tmp_str:
            wav_path = extract_audio_wav(
                master_local,
                Path(tmp_str) / "song_16k.wav",
                sample_rate=self.settings.sync_sample_rate,
                mono=True,
            )
            sr, samples = load_wav_mono_float(wav_path)
        self._song_wav_cache[song.song_id] = (sr, samples)
        return sr, samples

    def _save_catalog_item(self, item: FootageCatalogItem) -> str:
        payload = item.model_dump(mode="json")
        uri = self.storage.put_json(
            payload,
            self.settings.bucket_manifests,
            self.catalog_manifest_key(item.shoot_id, item.clip_id),
        )
        self.catalog.upsert(FOOTAGE_COLLECTION, item.clip_id, payload)
        return uri


# =============================================================================
# Helpers for Clean Sub-Segment Calculation
# =============================================================================


def _compute_clean_master_segments(
    clip: FootageCatalogItem,
    window_start_ms: int,
    window_end_ms: int,
) -> list[tuple[int, int]]:
    """Return master-timeline clean intervals inside [window_start_ms, window_end_ms] after removing defects."""
    if clip.sync.sync_offset_ms is None or clip.sync.covered_start_ms is None or clip.sync.covered_end_ms is None:
        return []

    ov_start = max(window_start_ms, clip.sync.covered_start_ms)
    ov_end = min(window_end_ms, clip.sync.covered_end_ms)
    if ov_end <= ov_start:
        return []

    offset = clip.sync.sync_offset_ms
    bad_intervals: list[tuple[int, int]] = []
    for moment in clip.moments:
        for defect in moment.defects:
            if defect.severity in ("moderate", "severe"):
                d_s = max(ov_start, defect.start_ms + offset)
                d_e = min(ov_end, defect.end_ms + offset)
                if d_e > d_s:
                    bad_intervals.append((d_s, d_e))

    if not bad_intervals:
        return [(ov_start, ov_end)]

    bad_intervals.sort()
    merged_bad: list[tuple[int, int]] = [bad_intervals[0]]
    for s, e in bad_intervals[1:]:
        prev_s, prev_e = merged_bad[-1]
        if s <= prev_e:
            merged_bad[-1] = (prev_s, max(prev_e, e))
        else:
            merged_bad.append((s, e))

    clean: list[tuple[int, int]] = []
    cursor = ov_start
    for bs, be in merged_bad:
        if bs > cursor:
            clean.append((cursor, bs))
        cursor = max(cursor, be)
    if cursor < ov_end:
        clean.append((cursor, ov_end))
    return clean


def _best_clean_moment_score(
    clip: FootageCatalogItem,
    window_start_ms: int,
    window_end_ms: int,
) -> float:
    best = 0.0
    for m in clip.moments:
        if not m.is_clean:
            continue
        m_in = m.master_in_ms if m.master_in_ms is not None else 0
        m_out = m.master_out_ms if m.master_out_ms is not None else 0
        if m_out > window_start_ms and m_in < window_end_ms:
            score = 0.55 * m.delivery_score + 0.25 * (m.lip_sync_accuracy * 10.0) + 0.20 * m.energy_score
            best = max(best, score)
    return round(best, 2)
