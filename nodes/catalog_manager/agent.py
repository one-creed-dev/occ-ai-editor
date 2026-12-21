"""Brainy Catalog Manager Agent (`nodes/catalog_manager/agent.py`).

Designed to run either inside Google Cloud Run Jobs (`europe-west2`, 0% laptop CPU / $0 egress)
or locally for natural-language semantic search over Firestore's `footage_catalog`.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

from core.config import OCCSettings
from core.gemini_client import GeminiRouter
from core.media_engine import (
    compute_clip_signal_metrics,
    extract_audio_wav,
    load_wav_mono_float,
    probe_media,
    transcode_proxy,
)
from core.occ_brain import OCCBrain
from core.schemas import (
    CatalogContentRole,
    FootageCatalogItem,
    GreenScreenAssessment,
    ProcessImprovementProposal,
    RichCatalogProfile,
    SyncResult,
    utc_now,
)
from core.storage import StorageBackend, build_storage
from pipeline.stage1_song_library import SongLibraryService
from pipeline.stage2_footage_catalog import (
    FOOTAGE_COLLECTION,
    SUPPORTED_VIDEO_EXTS,
    FootageCatalogService,
    match_audio_offset,
)

CATALOG_AGENT_VERSION = "v1_catalog_brain"


@dataclass
class GCSArchiveClipEntry:
    """Canonical deduplicated video entry discovered directly from GCS object metadata."""

    canonical_uri: str
    bucket: str
    blob_name: str
    filename: str
    size_bytes: int
    crc32c: str
    source_folder_hints: list[str] = field(default_factory=list)
    duplicate_uris: list[str] = field(default_factory=list)


def deduplicate_gcs_videos(
    *,
    project_id: str,
    bucket_name: str,
    prefix: str = "archive/tex_drive/",
    exclude_folders: tuple[str, ...] = ("AP", "little_history_reel_3", "3d_renders", "vfx", "intermediate_renders"),
) -> tuple[list[GCSArchiveClipEntry], int]:
    """Scan GCS object metadata (ZERO downloading!) and deduplicate identical videos by CRC32C + size.

    Returns `(canonical_entries, duplicate_count)`.
    """
    from google.cloud import storage as gcs

    client = gcs.Client(project=project_id)
    clean_prefix = prefix.strip("/") + "/" if prefix.strip("/") else ""
    excl = {f.strip().lower() for f in exclude_folders}

    grouped: dict[str, GCSArchiveClipEntry] = {}
    dup_count = 0

    for blob in client.list_blobs(bucket_name, prefix=clean_prefix):
        name = blob.name
        base = Path(name).name
        if not base or base.startswith(".") or base.startswith("._"):
            continue
        ext = Path(base).suffix.lower()
        if ext not in SUPPORTED_VIDEO_EXTS:
            continue

        rel = name[len(clean_prefix) :] if name.startswith(clean_prefix) else name
        parts = [p for p in rel.split("/") if p]
        top_folder = parts[0].strip() if len(parts) > 1 else "root"
        if top_folder.lower() in excl:
            continue

        uri = f"gs://{bucket_name}/{name}"
        crc = str(blob.crc32c or "")
        size_b = int(blob.size or 0)
        dedup_key = f"{crc}:{size_b}" if crc else f"name:{base}:{size_b}"

        if dedup_key in grouped:
            dup_count += 1
            existing = grouped[dedup_key]
            if top_folder not in existing.source_folder_hints:
                existing.source_folder_hints.append(top_folder)
            if uri != existing.canonical_uri and uri not in existing.duplicate_uris:
                existing.duplicate_uris.append(uri)
        else:
            grouped[dedup_key] = GCSArchiveClipEntry(
                canonical_uri=uri,
                bucket=bucket_name,
                blob_name=name,
                filename=base,
                size_bytes=size_b,
                crc32c=crc,
                source_folder_hints=[top_folder],
                duplicate_uris=[],
            )

    entries = sorted(grouped.values(), key=lambda e: (e.source_folder_hints[0].lower(), e.filename.lower()))
    return entries, dup_count


def select_stratified_sample(
    entries: list[GCSArchiveClipEntry],
    *,
    limit: int,
) -> list[GCSArchiveClipEntry]:
    """Pick a balanced round-robin sample across every source folder so a 20-clip pilot covers ALL clip types."""
    if limit <= 0 or limit >= len(entries):
        return list(entries)

    by_folder: dict[str, list[GCSArchiveClipEntry]] = defaultdict(list)
    for e in entries:
        folder = e.source_folder_hints[0] if e.source_folder_hints else "root"
        by_folder[folder].append(e)

    # Order folders deterministically, prioritizing visually diverse folders first
    folder_keys = sorted(by_folder.keys(), key=lambda k: (-len(by_folder[k]), k.lower()))
    selected: list[GCSArchiveClipEntry] = []
    idx_map = {k: 0 for k in folder_keys}

    while len(selected) < limit:
        progressed = False
        for fk in folder_keys:
            if len(selected) >= limit:
                break
            bucket = by_folder[fk]
            i = idx_map[fk]
            if i < len(bucket):
                # Spread across the folder (start, middle, end) rather than taking adjacent shots
                stride_idx = (i * max(1, len(bucket) // max(1, min(len(bucket), 5)))) % len(bucket)
                cand = bucket[stride_idx]
                if cand in selected:
                    # fallback to next unseen
                    unseen = [x for x in bucket if x not in selected]
                    if not unseen:
                        idx_map[fk] = len(bucket)
                        continue
                    cand = unseen[0]
                selected.append(cand)
                idx_map[fk] = i + 1
                progressed = True
        if not progressed:
            break
    return selected


def compute_image_phash(img_path: Path) -> str:
    """Compute a fast 64-bit perceptual DCT hash (16-char hex) for near-duplicate Take Group clustering."""
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return ""
    resized = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(resized)
    low_freq = dct[:8, :8].flatten()
    median = float(np.median(low_freq[1:]))  # skip DC component
    bits = "".join("1" if float(v) > median else "0" for v in low_freq)
    return f"{int(bits, 2):016x}"


def phash_hamming_distance(h1: str, h2: str) -> int:
    """Bitwise Hamming distance between two 16-char hex perceptual hashes (0 = identical, <=10 = same setup)."""
    if not h1 or not h2 or len(h1) != len(h2):
        return 64
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


def assign_take_group_ids(
    clips: list[FootageCatalogItem],
    *,
    hamming_threshold: int = 10,
) -> dict[str, str]:
    """Cluster visually near-identical sub-clips into shared Take Group IDs (pHash-first, metadata fallback)."""
    group_reps: list[tuple[str, str]] = []  # (group_id, rep_phash)
    result: dict[str, str] = {}
    for c in clips:
        cp = c.catalog_profile
        if cp and cp.take_group_id:
            result[c.clip_id] = cp.take_group_id
            continue
        ph = cp.poster_phash if cp else ""
        if ph:
            matched_gid = ""
            for gid, rep_ph in group_reps:
                if phash_hamming_distance(ph, rep_ph) <= hamming_threshold:
                    matched_gid = gid
                    break
            if not matched_gid:
                matched_gid = f"tg_{ph[:8]}"
                group_reps.append((matched_gid, ph))
            result[c.clip_id] = matched_gid
        elif cp is not None:
            # Metadata setup signature fallback for legacy clips without backfilled pHash
            elems = ",".join(sorted(cp.visual_elements[:3]))
            sig = f"{c.shoot_id}:{cp.content_role}:{cp.setting}:{cp.time_of_day}:{elems}"
            result[c.clip_id] = f"tg_{hashlib.sha1(sig.encode()).hexdigest()[:8]}"
        else:
            result[c.clip_id] = f"tg_{c.clip_id}"
    return result


def build_clip_storyboard_sheet(
    video_path: Path,
    out_jpg: Path,
    *,
    duration_ms: int,
    n_frames: int = 6,
) -> tuple[Path | None, list[Path]]:
    """Extract 6 evenly-spaced frames across a clip into a crisp 3x2 labeled storyboard sheet + individual keyframes."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None, []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if total <= 0:
        cap.release()
        return None, []

    fracs = [0.06, 0.22, 0.40, 0.58, 0.76, 0.92][:n_frames]
    tiles: list[np.ndarray] = []
    kf_paths: list[Path] = []
    kf_dir = out_jpg.parent / "kfs"
    kf_dir.mkdir(parents=True, exist_ok=True)

    sample_w, sample_h = 0, 0
    for idx, frac in enumerate(fracs):
        f_i = min(max(0, int(round(frac * (total - 1)))), total - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_i)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            continue
        h0, w0 = bgr.shape[:2]
        if sample_w == 0:
            # Preserve portrait vs landscape cleanly in the 3x2 sheet
            if h0 >= w0:
                sample_w, sample_h = 300, 534
            else:
                sample_w, sample_h = 440, 248
        resized = cv2.resize(bgr, (sample_w, sample_h), interpolation=cv2.INTER_AREA)
        # Save 3 clean keyframes (early/mid/late) for inline card posters
        if idx in (0, 2, 4):
            kfp = kf_dir / f"kf_{idx:02d}.jpg"
            cv2.imwrite(str(kfp), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
            kf_paths.append(kfp)
        t_s = f_i / max(fps, 1.0)
        cv2.rectangle(resized, (0, 0), (sample_w, 24), (10, 10, 14), -1)
        cv2.putText(
            resized,
            f"t={t_s:.1f}s / {duration_ms / 1000.0:.1f}s",
            (8, 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (242, 242, 242),
            1,
            cv2.LINE_AA,
        )
        tiles.append(resized)
    cap.release()

    if not tiles:
        return None, []
    while len(tiles) < 6:
        tiles.append(tiles[-1].copy())

    sep_v = np.full((sample_h, 6, 3), 24, dtype=np.uint8)
    r1 = np.hstack([tiles[0], sep_v, tiles[1], sep_v, tiles[2]])
    r2 = np.hstack([tiles[3], sep_v, tiles[4], sep_v, tiles[5]])
    sheet = np.vstack([r1, np.full((6, r1.shape[1], 3), 24, dtype=np.uint8), r2])
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_jpg), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return out_jpg, kf_paths


class VisionCatalogTagOutput(BaseModel):
    """Structured objective visual truth + creative reach-for output from Gemini Flash Vision."""

    content_role: CatalogContentRole = "b_roll_environment"
    source_origin: Literal["in_camera_raw", "post_production_asset"] = "in_camera_raw"
    visual_elements: list[str] = Field(default_factory=list)
    subjects: list[str] = Field(default_factory=list)
    actions: list[str] = Field(default_factory=list)
    shot_scale: str = "medium"
    camera_motion: str = "handheld"
    motion_intensity: Literal["still", "subtle", "kinetic", "chaotic"] = "subtle"
    setting: str = "urban_street"
    time_of_day: Literal[
        "night", "dusk_golden", "overcast_day", "bright_day", "interior_dark", "studio", "unknown"
    ] = "unknown"
    lighting_mood: str = "natural"
    raw_palette_tags: list[str] = Field(default_factory=list)
    usable_start_s: float = Field(default=0.0, ge=0.0)
    usable_end_s: float = Field(default=0.0, ge=0.0)
    quality_score: float = Field(default=7.5, ge=0.0, le=10.0)
    is_junk: bool = False
    junk_reason: str = ""
    editor_pitch: str = ""
    vibe_references: list[str] = Field(default_factory=list)
    summary_tags: list[str] = Field(default_factory=list)


class CatalogBatchReflectionOutput(BaseModel):
    """Catalog Manager self-reflection emitted after processing a batch of raw footage."""

    summary: str = ""
    taxonomy_observation: str = ""
    proposed_upgrade: str = ""
    severity: Literal["minor", "high", "architectural"] = "minor"


class CatalogSearchHit(BaseModel):
    clip_id: str
    filename: str
    relevance_score: float = Field(ge=0.0, le=10.0)
    why_it_fits: str


class CatalogSearchLLMOutput(BaseModel):
    interpreted_brief: str = ""
    hits: list[CatalogSearchHit] = Field(default_factory=list)
    suggested_followups: list[str] = Field(default_factory=list)


class CatalogSearchResponse(BaseModel):
    query: str
    interpreted_brief: str
    total_catalog_clips: int
    hits: list[dict[str, Any]] = Field(default_factory=list)
    suggested_followups: list[str] = Field(default_factory=list)


class CatalogManagerAgent:
    """Brainy Content Library & Catalog Manager Agent powered by OCC Brain + Gemini Flash Vision."""

    def __init__(
        self,
        *,
        settings: OCCSettings,
        storage: StorageBackend | None = None,
        brain: OCCBrain | None = None,
        song_service: SongLibraryService | None = None,
        footage_service: FootageCatalogService | None = None,
        gemini: GeminiRouter | None = None,
    ) -> None:
        self.settings = settings
        self.storage = storage or build_storage(settings)
        self.brain = brain or OCCBrain(settings, storage=self.storage)
        self.song_service = song_service or SongLibraryService(settings, storage=self.storage)
        self.footage_service = footage_service or FootageCatalogService(
            settings, storage=self.storage, song_service=self.song_service
        )
        self.gemini = gemini or GeminiRouter(settings)
        self._song_wavs_cache: list[tuple[Any, np.ndarray]] | None = None
        self.catalog_bucket = os.environ.get("OCC_CATALOG_BUCKET", self.settings.bucket_proxies)

    def _load_all_song_masters(self, work_dir: Path) -> list[tuple[Any, np.ndarray]]:
        """Materialize all Stage 1 song masters once per worker process for fast multi-song sync."""
        if self._song_wavs_cache is not None:
            return self._song_wavs_cache
        songs = self.song_service.list_songs()
        loaded: list[tuple[Any, np.ndarray]] = []
        cache_dir = work_dir / "song_masters"
        cache_dir.mkdir(parents=True, exist_ok=True)
        for manifest in songs:
            try:
                raw_local = self.storage.materialize_uri(manifest.master_uri, cache_dir)
                wav_16k = cache_dir / f"{manifest.song_id}_{self.settings.sync_sample_rate}hz.wav"
                if not wav_16k.exists():
                    extract_audio_wav(raw_local, wav_16k, sample_rate=self.settings.sync_sample_rate)
                _, samples = load_wav_mono_float(wav_16k)
                if len(samples) > self.settings.sync_sample_rate * 5:
                    loaded.append((manifest, samples))
            except Exception:
                continue
        self._song_wavs_cache = loaded
        return loaded

    def _match_clip_audio_against_all_songs(
        self,
        clip_video_path: Path,
        duration_ms: int,
        work_dir: Path,
    ) -> SyncResult:
        """Strict multi-song waveform sync (`>= 4.5s`, high PNR) so only genuine performances match."""
        if duration_ms < 4500:
            return SyncResult(matched=False)
        wav_path = work_dir / "scratch_16k.wav"
        try:
            extract_audio_wav(clip_video_path, wav_path, sample_rate=self.settings.sync_sample_rate)
            _, clip_samples = load_wav_mono_float(wav_path)
        except Exception:
            return SyncResult(matched=False)

        if len(clip_samples) < int(self.settings.sync_sample_rate * 4.5):
            return SyncResult(matched=False)

        best_res = SyncResult(matched=False)
        best_score = 0.0
        for manifest, master_samples in self._load_all_song_masters(work_dir):
            try:
                m = match_audio_offset(
                    master_samples=master_samples,
                    clip_samples=clip_samples,
                    sr=self.settings.sync_sample_rate,
                    confidence_threshold=max(0.24, self.settings.sync_confidence_threshold),
                )
            except Exception:
                continue
            if m.matched and m.peak_to_noise_ratio >= 5.2 and m.confidence > best_score:
                best_score = m.confidence
                cov_start = max(0, m.sync_offset_ms)
                cov_end = min(manifest.audio.duration_ms, m.sync_offset_ms + duration_ms)
                best_res = SyncResult(
                    matched=True,
                    song_id=manifest.song_id,
                    song_title=manifest.title,
                    sync_offset_ms=m.sync_offset_ms,
                    confidence=round(m.confidence, 4),
                    peak_to_noise_ratio=round(m.peak_to_noise_ratio, 2),
                    covered_start_ms=cov_start,
                    covered_end_ms=cov_end,
                )
        return best_res

    def catalog_gcs_entry(
        self,
        entry: GCSArchiveClipEntry,
        *,
        shoot_id: str = "tex_archive_drive",
        skip_existing: bool = True,
        shared_work_dir: Path | None = None,
    ) -> tuple[FootageCatalogItem, bool]:
        """Download a single GCS clip into ephemeral `/tmp`, build proxy + 6-frame storyboard + sync + Gemini Vision tags.

        Returns `(item, skipped_existing)`.
        """
        stem = Path(entry.filename).stem.lower().replace(" ", "_")
        id_hash = hashlib.sha256(f"{entry.crc32c}:{entry.size_bytes}:{entry.blob_name}".encode()).hexdigest()[:8]
        clip_id = f"arc_{stem}_{id_hash}"

        if skip_existing:
            existing_doc = self.footage_service.catalog.get(FOOTAGE_COLLECTION, clip_id)
            if existing_doc:
                existing_item = FootageCatalogItem.model_validate(existing_doc)
                if existing_item.catalog_profile is not None and existing_item.proxy_uri:
                    return existing_item, True

        brain_rules = self.brain.list_node_rules(node_id="catalog_manager")
        rules_txt = "\n".join(f"- [{r.scope}] {r.title}: {r.directive}" for r in brain_rules) or "- Tag objective visual truth."

        with tempfile.TemporaryDirectory(prefix="occ_cat_clip_") as tmp_s:
            tmp_dir = Path(tmp_s)
            local_video = tmp_dir / entry.filename
            self.storage.download_file(entry.bucket, entry.blob_name, local_video)

            tech = probe_media(local_video)
            dur_s = round(tech.duration_ms / 1000.0, 2)

            # 1. Build fast 360p H.264 streamable proxy straight into GCS proxies bucket
            proxy_local = tmp_dir / f"{clip_id}_360p.mp4"
            transcode_proxy(
                local_video,
                proxy_local,
                height_px=self.settings.proxy_height_px,
                crf=self.settings.proxy_crf,
            )
            proxy_uri = self.storage.upload_file(
                proxy_local,
                self.settings.bucket_proxies,
                f"catalog_proxies/{shoot_id}/{clip_id}_360p.mp4",
            )

            # 2. Extract 6-frame 3x2 visual storyboard + 3 clean poster keyframes
            sheet_local = tmp_dir / f"{clip_id}_storyboard.jpg"
            sheet_path, kf_locals = build_clip_storyboard_sheet(
                proxy_local,
                sheet_local,
                duration_ms=tech.duration_ms,
                n_frames=6,
            )
            storyboard_uri: str | None = None
            if sheet_path and sheet_path.exists():
                storyboard_uri = self.storage.upload_file(
                    sheet_path,
                    self.settings.bucket_proxies,
                    f"catalog_storyboards/{shoot_id}/{clip_id}_sheet.jpg",
                )
            keyframe_uris: list[str] = []
            for k_i, kfp in enumerate(kf_locals):
                keyframe_uris.append(
                    self.storage.upload_file(
                        kfp,
                        self.settings.bucket_proxies,
                        f"catalog_keyframes/{shoot_id}/{clip_id}_kf{k_i}.jpg",
                    )
                )

            # 3. Deterministic signal / S-Log3 / Green-screen probe
            sig = compute_clip_signal_metrics(proxy_local)
            is_gs = bool(sig.auto_green_screen_detected or sig.green_chroma_ratio >= 0.22)
            gs_assess = GreenScreenAssessment(
                is_green_screen=is_gs,
                keyable=is_gs,
                lighting_uniformity_score=sig.green_uniformity_score,
                spill_risk="medium" if is_gs else "none",
                notes="Auto-detected studio green backdrop." if is_gs else "Natural / location footage.",
            )

            # 4. Strict multi-song audio sync against Stage 1 Song Library
            sync_work = shared_work_dir or tmp_dir
            sync_res = self._match_clip_audio_against_all_songs(local_video, tech.duration_ms, sync_work)

            # 5. Brainy Gemini Flash Vision Tagging over the 6-frame storyboard
            if not self.settings.offline_no_llm and sheet_path and sheet_path.exists():
                try:
                    v_out = self.gemini.generate_structured(
                        capability="bulk_vision",
                        prompt=(
                            "You are the OCC Catalog Manager Agent for UK rapper Tex (One Creed Collective).\n"
                            "You are watching a 6-frame storyboard (with timestamps) of a raw video clip from our archive.\n"
                            f"Filename: {entry.filename} | Duration: {dur_s:.1f}s | Resolution: {tech.width}x{tech.height} | "
                            f"S-Log3 flat profile: {sig.is_log_profile} | Green screen: {is_gs}\n"
                            f"Audio matched song: {sync_res.song_title if sync_res.matched else 'None (unmatched B-roll/texture/BTS)'}\n"
                            f"Weak source folder hint(s) (DO NOT blindly trust — verify with your own eyes!): {entry.source_folder_hints}\n\n"
                            f"OCC BRAIN CATALOG RULES:\n{rules_txt}\n\n"
                            "INSTRUCTIONS:\n"
                            "1. Focus on OBJECTIVE VISUAL TRUTH so any downstream editor, colorist, or effects agent can search cleanly:\n"
                            "   - `visual_elements`: concrete tangible things visible (e.g. 'brick_wall', 'council_flats', 'wet_asphalt', 'streetlights', 'car_dashboard', 'hoodie', 'puffer_jacket', 'alleyway', 'rooftop', 'fence', 'trees', 'smoke', 'hands', 'sunglasses', 'graffiti', 'skyline', 'crowd').\n"
                            "   - `subjects` & `actions`: who is on screen and what is physically happening.\n"
                            "   - `shot_scale`, `camera_motion`, `motion_intensity`, `setting`, `time_of_day`, `lighting_mood`.\n"
                            "   - `usable_start_s` / `usable_end_s`: trim off accidental camera-floor / setup fumble seconds at start or end if visible.\n"
                            "   - `source_origin`: 'post_production_asset' if this is a stock transition, VHS/glitch overlay, light leak, film burn, or downloaded editing pack asset (NOT real camera footage shot on set); otherwise 'in_camera_raw'. If 'post_production_asset', ALSO set `content_role='post_production_asset'`.\n"
                            "   - `is_junk`: set true ONLY if completely unusable (black lens cap, accidental pocket/floor recording, total blur).\n"
                            "   - `editor_pitch`: 1 sharp sentence on when an editor should reach for this clip (e.g. 'Gritty night tracking shot past East London brick flats — strong Wire-style flicker B-roll').\n"
                            "   - `vibe_references`: 2-4 visual/cultural anchors (e.g. 'The Wire', 'La Haine', 'Top Boy', '90s_cctv', 'brutalist_texture', 'high_fashion_editorial').\n"
                            "   - `summary_tags`: 5-8 concise lowercase snake_case tags for instant filtering.\n"
                            "Return strict JSON matching VisionCatalogTagOutput."
                        ),
                        media_paths=[sheet_path],
                        response_schema=VisionCatalogTagOutput,
                        temperature=0.2,
                    )
                    model_used = self.settings.gemini_model_flash
                except Exception as exc:
                    v_out = VisionCatalogTagOutput(
                        content_role="performance_lipsync" if sync_res.matched else "b_roll_environment",
                        usable_start_s=0.0,
                        usable_end_s=dur_s,
                        editor_pitch=f"Raw clip from {', '.join(entry.source_folder_hints)} (Vision fallback: {exc}).",
                        summary_tags=[h.lower().replace(" ", "_") for h in entry.source_folder_hints],
                    )
                    model_used = "local_fallback"
            else:
                v_out = VisionCatalogTagOutput(
                    content_role="performance_lipsync" if sync_res.matched else "b_roll_environment",
                    usable_start_s=0.0,
                    usable_end_s=dur_s,
                    editor_pitch=f"Offline clip from {', '.join(entry.source_folder_hints)}.",
                    summary_tags=[h.lower().replace(" ", "_") for h in entry.source_folder_hints],
                )
                model_used = "offline_heuristics"

            # Clamp usable window cleanly
            u_start = max(0.0, min(float(v_out.usable_start_s), max(0.0, dur_s - 0.5)))
            u_end = float(v_out.usable_end_s) if float(v_out.usable_end_s) > u_start + 0.3 else dur_s
            u_end = min(u_end, dur_s)

            resolved_role: CatalogContentRole = (
                "post_production_asset"
                if v_out.source_origin == "post_production_asset" or v_out.content_role == "post_production_asset"
                else ("performance_lipsync" if (sync_res.matched and not v_out.is_junk) else v_out.content_role)
            )
            poster_phash = compute_image_phash(kf_locals[0]) if kf_locals else ""
            profile = RichCatalogProfile(
                content_role=resolved_role,
                source_origin="post_production_asset" if resolved_role == "post_production_asset" else "in_camera_raw",
                source_folder_hints=list(entry.source_folder_hints),
                duplicate_uris=list(entry.duplicate_uris),
                gcs_crc32c=entry.crc32c,
                poster_phash=poster_phash,
                take_group_id=f"tg_{poster_phash[:8]}" if poster_phash else "",
                visual_elements=v_out.visual_elements[:12],
                subjects=v_out.subjects[:6],
                actions=v_out.actions[:6],
                shot_scale=v_out.shot_scale,
                camera_motion=v_out.camera_motion,
                motion_intensity=v_out.motion_intensity,
                setting=v_out.setting,
                time_of_day=v_out.time_of_day,
                lighting_mood=v_out.lighting_mood,
                raw_palette_tags=v_out.raw_palette_tags[:6],
                usable_start_s=round(u_start, 2),
                usable_end_s=round(u_end, 2),
                quality_score=round(float(v_out.quality_score), 2),
                is_junk=bool(v_out.is_junk),
                junk_reason=v_out.junk_reason,
                editor_pitch=v_out.editor_pitch,
                vibe_references=v_out.vibe_references[:6],
                storyboard_uri=storyboard_uri,
                catalog_agent_version=CATALOG_AGENT_VERSION,
            )

            merged_tags = list(
                dict.fromkeys(
                    [
                        profile.content_role,
                        profile.time_of_day,
                        profile.setting,
                        *v_out.summary_tags,
                        *v_out.visual_elements[:6],
                    ]
                )
            )[:16]

            item = FootageCatalogItem(
                clip_id=clip_id,
                shoot_id=shoot_id,
                filename=entry.filename,
                raw_uri=entry.canonical_uri,
                proxy_uri=proxy_uri,
                keyframe_uris=keyframe_uris,
                sha256=entry.crc32c or id_hash,
                technical=tech,
                classification="performance" if sync_res.matched else "b_roll",
                sync=sync_res,
                signal_metrics=sig,
                green_screen=gs_assess,
                summary_tags=merged_tags,
                catalog_profile=profile,
                is_usable_performance=bool(sync_res.matched and not profile.is_junk),
                rejection_reason=profile.junk_reason if profile.is_junk else "",
                overall_delivery_score=profile.quality_score,
                vision_model_used=model_used,
                created_at=utc_now(),
                updated_at=utc_now(),
            )
            self.footage_service.catalog.upsert(FOOTAGE_COLLECTION, clip_id, item.model_dump(mode="json"))
            return item, False

    def reflect_on_batch(self, items: list[FootageCatalogItem], *, batch_label: str = "cloud_pilot") -> ProcessImprovementProposal | None:
        """Let the Catalog Manager self-reflect on what it just saw and propose a taxonomy/process upgrade to OCC Brain."""
        if not items or self.settings.offline_no_llm:
            return None
        digest = [
            {
                "file": it.filename,
                "role": it.catalog_profile.content_role if it.catalog_profile else it.classification,
                "folders": it.catalog_profile.source_folder_hints if it.catalog_profile else [],
                "setting": it.catalog_profile.setting if it.catalog_profile else "",
                "time": it.catalog_profile.time_of_day if it.catalog_profile else "",
                "elements": (it.catalog_profile.visual_elements[:5] if it.catalog_profile else []),
                "junk": it.catalog_profile.is_junk if it.catalog_profile else False,
            }
            for it in items[:30]
        ]
        try:
            out = self.gemini.generate_structured(
                capability="reflection",
                prompt=(
                    "You are the OCC Catalog Manager Agent reflecting on a freshly tagged footage batch.\n"
                    f"Batch: {batch_label} ({len(items)} clips)\n"
                    f"Digest:\n{json.dumps(digest, indent=2)}\n\n"
                    "Reflect honestly: What patterns, surprises, or gaps did you spot in this footage archive? "
                    "Suggest ONE concrete, high-value taxonomy or cataloging pipeline upgrade (e.g., new tag dimension, "
                    "better handling of a specific footage type, or an editorial pairing idea for v0.3 B-roll edits)."
                ),
                response_schema=CatalogBatchReflectionOutput,
                temperature=0.3,
            )
            if not out.proposed_upgrade.strip():
                return None
            prop = ProcessImprovementProposal(
                proposal_id=f"prop_cat_{uuid.uuid4().hex[:8]}",
                from_node="catalog_manager",
                target_scope="self",
                severity=out.severity,
                project_id=batch_label,
                observation=out.taxonomy_observation.strip() or out.summary.strip(),
                proposed_upgrade=out.proposed_upgrade.strip(),
                rationale=out.summary.strip(),
            )
            return self.brain.record_process_proposal(prop)
        except Exception:
            return None

    def search_catalog(
        self,
        *,
        query: str,
        clips: list[FootageCatalogItem],
        top_k: int = 24,
    ) -> CatalogSearchResponse:
        """Translate a creative natural-language brief into ranked matching clips with 'why it fits' rationale."""
        q = query.strip()
        if not q:
            return CatalogSearchResponse(
                query="",
                interpreted_brief="Showing all cataloged clips.",
                total_catalog_clips=len(clips),
                hits=[],
            )

        # Build compact semantic index of all clips (prefers rich catalog_profile, works on legacy clips too)
        compact_rows: list[dict[str, Any]] = []
        by_id: dict[str, FootageCatalogItem] = {}
        for c in clips:
            by_id[c.clip_id] = c
            cp = c.catalog_profile
            if cp is not None:
                if cp.is_junk and "junk" not in q.lower():
                    continue
                if (
                    (cp.content_role == "post_production_asset" or cp.source_origin == "post_production_asset")
                    and not any(w in q.lower() for w in ("asset", "transition", "overlay", "vhs", "glitch"))
                ):
                    continue
                compact_rows.append(
                    {
                        "id": c.clip_id,
                        "file": c.filename,
                        "role": cp.content_role,
                        "time": cp.time_of_day,
                        "setting": cp.setting,
                        "light": cp.lighting_mood,
                        "scale": cp.shot_scale,
                        "motion": f"{cp.camera_motion}/{cp.motion_intensity}",
                        "elements": cp.visual_elements[:8],
                        "subjects": cp.subjects[:4],
                        "actions": cp.actions[:4],
                        "vibes": cp.vibe_references[:4],
                        "pitch": cp.editor_pitch[:140],
                        "folders": cp.source_folder_hints[:3],
                        "dur_s": round(c.technical.duration_ms / 1000.0, 1),
                    }
                )
            else:
                compact_rows.append(
                    {
                        "id": c.clip_id,
                        "file": c.filename,
                        "role": "performance_lipsync" if c.sync.matched else "b_roll_environment",
                        "time": "studio" if c.green_screen.is_green_screen else "unknown",
                        "setting": "studio_greenscreen" if c.green_screen.is_green_screen else "unknown",
                        "elements": c.summary_tags[:6],
                        "pitch": f"{c.performance_vibe} {c.sync.song_title or ''}".strip(),
                        "dur_s": round(c.technical.duration_ms / 1000.0, 1),
                    }
                )

        # Deterministic keyword pre-scoring if catalog grows huge (>180 clips) or offline fallback
        q_tokens = [t.strip(".,?!'\"()").lower() for t in q.split() if len(t.strip(".,?!'\"()")) >= 2]

        def _lex_score(row: dict[str, Any]) -> float:
            blob = json.dumps(row).lower()
            return sum(1.0 for tok in q_tokens if tok in blob)

        ranked_pool = sorted(compact_rows, key=_lex_score, reverse=True)[:160]

        take_groups = assign_take_group_ids(clips)
        want_all_variants = any(w in q.lower() for w in ("all takes", "variations", "every take", "duplicates"))
        max_per_group = top_k if want_all_variants else 2

        def _diversify_hits(raw_hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
            seen_per_group: dict[str, int] = {}
            diversified: list[dict[str, Any]] = []
            overflow: list[dict[str, Any]] = []
            for h in raw_hits:
                cid = str(h.get("clip_id", ""))
                gid = take_groups.get(cid, cid)
                cnt = seen_per_group.get(gid, 0)
                if cnt < max_per_group:
                    seen_per_group[gid] = cnt + 1
                    diversified.append({**h, "take_group_id": gid})
                else:
                    overflow.append({**h, "take_group_id": gid})
            # Top up from overflow only if diversified has fewer than min(top_k, 4)
            if len(diversified) < min(top_k, 4):
                diversified.extend(overflow[: min(top_k, 4) - len(diversified)])
            return diversified[:top_k]

        if not self.settings.offline_no_llm and ranked_pool:
            try:
                out = self.gemini.generate_structured(
                    capability="bulk_vision",
                    prompt=(
                        "You are the OCC Catalog Manager Agent translating an editor's creative brief into ranked footage picks.\n"
                        f"CREATIVE BRIEF: \"{q}\"\n\n"
                        "Remember: color grading & effects happen later — match based on actual subject matter, setting, "
                        "architecture (e.g. brick walls, council flats, streets), time of day, camera motion, lighting, and energy.\n"
                        f"AVAILABLE CATALOG CLIPS ({len(ranked_pool)}):\n{json.dumps(ranked_pool)}\n\n"
                        f"Return up to {top_k} best matching clips ordered by relevance_score (0-10), with a crisp 1-sentence "
                        "`why_it_fits` explaining why an editor should reach for each clip for this brief, plus 2-3 short "
                        "`suggested_followups` queries."
                    ),
                    response_schema=CatalogSearchLLMOutput,
                    temperature=0.2,
                )
                hits_out: list[dict[str, Any]] = []
                for h in out.hits[: top_k * 2]:
                    if h.clip_id in by_id:
                        hits_out.append(h.model_dump(mode="json"))
                hits_out = _diversify_hits(hits_out)
                if hits_out:
                    return CatalogSearchResponse(
                        query=q,
                        interpreted_brief=out.interpreted_brief or f"Matched {len(hits_out)} clips for '{q}'.",
                        total_catalog_clips=len(clips),
                        hits=hits_out,
                        suggested_followups=out.suggested_followups[:3],
                    )
            except Exception:
                pass

        # Deterministic fallback ranking (diversified across Take Groups)
        fb_hits = _diversify_hits(
            [
                {
                    "clip_id": r["id"],
                    "filename": r["file"],
                    "relevance_score": round(min(9.5, 5.0 + _lex_score(r) * 1.4), 1),
                    "why_it_fits": r.get("pitch") or f"Matched tags in {r.get('setting')} ({r.get('role')}).",
                }
                for r in ranked_pool
                if _lex_score(r) > 0
            ]
        )
        return CatalogSearchResponse(
            query=q,
            interpreted_brief=f"Keyword match over {len(clips)} cataloged clips for '{q}'.",
            total_catalog_clips=len(clips),
            hits=fb_hits,
            suggested_followups=[],
        )
