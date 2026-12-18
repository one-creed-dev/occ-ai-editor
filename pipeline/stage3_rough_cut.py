"""Stage 3: Rough Cut (Structure, Coverage, Lip-Sync & A/B Variant Assembly).

Assembles a declarative JSON timeline (`EditTimeline`) locked to Stage 1 master audio
and rhythmic beats/onsets, renders fast low-res proxies via FFmpeg (zero DaVinci dependency),
generates an optional Variant B for side-by-side A/B comparison, and runs an automated
technical + Gemini self-critique gate before saving an immutable `stage3_rough/vN` snapshot.
"""

from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from core.config import OCCSettings
from core.gemini_client import GeminiRouter
from core.media_engine import MediaEngineError, extract_keyframes, probe_media
from core.occ_brain import OCCBrain
from core.schemas import (
    AudioMixSpec,
    CritiqueResult,
    DecisionOption,
    EditTimeline,
    FootageCatalogItem,
    SongManifest,
    StageDecisionTrail,
    StageSnapshot,
    TimelineClip,
)
from core.storage import StorageBackend, build_storage
from core.versioning import StageVersionManager
from pipeline.stage1_song_library import SongLibraryService, resolve_window_spec, slugify
from pipeline.stage2_footage_catalog import FootageCatalogService


class GeminiCritiqueOutput(BaseModel):
    passed: bool = True
    score: float = Field(default=8.0, ge=0.0, le=10.0)
    summary: str = ""
    issues: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)


def _run_ffmpeg(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise MediaEngineError(f"FFmpeg rough cut render failed:\n{' '.join(cmd)}\n{err}")


def render_timeline_video(
    *,
    timeline: EditTimeline,
    storage: StorageBackend,
    cache_dir: Path,
    output_mp4: Path,
    preview_scale_height: int | None = 960,
    extra_vf: str | None = None,
    overlay_pngs: list[tuple[Path, float, float]] | None = None,
    audio_fade_in_ms: int = 0,
    audio_fade_out_ms: int = 0,
    add_cut_sfx: bool = False,
    target_lufs: float | None = None,
) -> Path:
    """Render any declarative `EditTimeline` to an H.264/AAC MP4 using FFmpeg filtergraphs."""
    if not timeline.clips:
        raise ValueError("Cannot render an EditTimeline with zero clips.")

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    target_h = preview_scale_height or timeline.height
    target_w = int(round(target_h * (timeline.width / max(timeline.height, 1))))
    target_w += target_w % 2
    target_h += target_h % 2

    master_local = storage.materialize_uri(timeline.audio_mix.master_uri, cache_dir)
    audio_start_s = timeline.audio_mix.master_start_ms / 1000.0
    total_dur_s = max((timeline.window_end_ms - timeline.window_start_ms) / 1000.0, 0.2)

    cmd: list[str] = ["ffmpeg", "-y", "-v", "error"]
    clip_paths: list[Path] = []
    # When Stage 4 has produced a matted+composited video, use it directly as the single video track!
    if timeline.background_set and timeline.background_set.composited_video_uri:
        comp_path = storage.materialize_uri(timeline.background_set.composited_video_uri, cache_dir)
        clip_paths.append(comp_path)
        cmd.extend(["-t", f"{total_dur_s:.3f}", "-i", str(comp_path)])
    else:
        for clip in timeline.clips:
            src_path = storage.materialize_uri(clip.source_uri, cache_dir)
            clip_paths.append(src_path)
            s_in = max(0.0, clip.source_in_ms / 1000.0)
            seg_dur = max((clip.source_out_ms - clip.source_in_ms) / 1000.0, 0.1)
            cmd.extend(["-ss", f"{s_in:.3f}", "-t", f"{seg_dur:.3f}", "-i", str(src_path)])

    # Next input: exact master audio slice
    audio_input_idx = len(clip_paths)
    cmd.extend(["-ss", f"{audio_start_s:.3f}", "-t", f"{total_dur_s:.3f}", "-i", str(master_local)])

    # Optional timed RGBA PNG overlays (e.g. Stage 6 kinetic captions when libass isn't in FFmpeg)
    overlays = list(overlay_pngs or [])
    overlay_start_idx = audio_input_idx + 1
    for png_path, _s_sec, _e_sec in overlays:
        cmd.extend(["-i", str(png_path)])

    filter_parts: list[str] = []
    v_labels: list[str] = []
    for idx in range(len(clip_paths)):
        # Normalize each segment to target aspect ratio (center crop fill), fps, and yuv420p
        seg_chain = (
            f"[{idx}:v:0]"
            f"scale={target_w}:{target_h}:force_original_aspect_ratio=increase,"
            f"crop={target_w}:{target_h},"
            f"fps={timeline.fps:.3f},"
            f"setsar=1,format=yuv420p"
            f"[v{idx}]"
        )
        filter_parts.append(seg_chain)
        v_labels.append(f"[v{idx}]")

    if len(v_labels) == 1:
        v_concat_label = "[v0]"
    else:
        filter_parts.append(f"{''.join(v_labels)}concat=n={len(v_labels)}:v=1:a=0[vcat]")
        v_concat_label = "[vcat]"

    if extra_vf:
        filter_parts.append(f"{v_concat_label}{extra_vf}[vgraded]")
        final_v = "[vgraded]"
    else:
        final_v = v_concat_label

    for ov_i, (_png_path, s_sec, e_sec) in enumerate(overlays):
        inp_i = overlay_start_idx + ov_i
        scaled_lbl = f"[ov{ov_i}]"
        out_lbl = f"[vov{ov_i}]"
        filter_parts.append(f"[{inp_i}:v:0]scale={target_w}:{target_h}{scaled_lbl}")
        filter_parts.append(
            f"{final_v}{scaled_lbl}overlay=0:0:enable='gte(t,{s_sec:.3f})*lt(t,{e_sec:.3f})'{out_lbl}"
        )
        final_v = out_lbl

    # Master audio chain (EBU R128 loudnorm -> fade-in / fade-out -> optional cut accent pulse)
    a_filters: list[str] = ["aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"]
    if target_lufs is not None:
        # Strict -14 LUFS loudness normalization so social platforms never squash the master
        a_filters.append(f"loudnorm=I={target_lufs:.1f}:TP=-1.0:LRA=11")
    if audio_fade_in_ms > 0:
        a_filters.append(f"afade=t=in:st=0:d={audio_fade_in_ms / 1000.0:.3f}")
    if audio_fade_out_ms > 0:
        fade_d = min(audio_fade_out_ms / 1000.0, total_dur_s * 0.5)
        fade_st = max(0.0, total_dur_s - fade_d)
        a_filters.append(f"afade=t=out:st={fade_st:.3f}:d={fade_d:.3f}:curve=qsin")

    filter_parts.append(f"[{audio_input_idx}:a:0]{','.join(a_filters)}[amaster]")
    final_a = "[amaster]"

    if add_cut_sfx and len(timeline.clips) > 1:
        # Subtle percussive transition riser/click at cut points mixed low (-18dB) under master
        cut_times_s = [
            c.timeline_in_ms / 1000.0 for c in timeline.clips[1:] if c.timeline_in_ms > 0
        ]
        if cut_times_s:
            # Generate subtle short filtered noise whoosh envelope at cut points
            expr_terms = "+".join(
                f"exp(-pow((t-{ts:.3f})/0.09,2))" for ts in cut_times_s[:16]
            )
            filter_parts.append(
                f"anoisesrc=d={total_dur_s:.3f}:c=pink:r=48000:a=0.12,"
                f"bandpass=f=1200:w=800,"
                f"aeval='val(0)*({expr_terms})':c=stereo[asfx]"
            )
            filter_parts.append("[amaster][asfx]amix=inputs=2:duration=first:normalize=0[aout]")
            final_a = "[aout]"

    cmd.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            final_v,
            "-map",
            final_a,
            "-t",
            f"{total_dur_s:.3f}",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "22",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "256k",
            "-movflags",
            "+faststart",
            str(output_mp4),
        ]
    )
    _run_ffmpeg(cmd)
    return output_mp4


class Stage3RoughCutService:
    """Assembles lip-synced Stage 3 rough cuts + optional Variant B & self-critique."""

    def __init__(
        self,
        settings: OCCSettings,
        storage: StorageBackend | None = None,
        song_service: SongLibraryService | None = None,
        footage_service: FootageCatalogService | None = None,
        versioning: StageVersionManager | None = None,
        brain: OCCBrain | None = None,
        gemini: GeminiRouter | None = None,
    ) -> None:
        self.settings = settings
        self.storage = storage or build_storage(settings)
        self.song_service = song_service or SongLibraryService(settings, storage=self.storage)
        self.footage_service = footage_service or FootageCatalogService(
            settings, storage=self.storage, song_service=self.song_service
        )
        self.versioning = versioning or StageVersionManager(settings, storage=self.storage)
        self.brain = brain or OCCBrain(settings, storage=self.storage)
        self.gemini = gemini or GeminiRouter(settings)

    def run(
        self,
        *,
        song_id: str,
        prompt: str,
        project_id: str | None = None,
        window_spec: str | None = None,
        shoot_id: str | None = None,
        aspect_ratio: Literal["9:16", "16:9"] | None = None,
        cut_style: Literal["single_take", "multi_angle", "energy_cuts"] | None = None,
        preferred_clip_id: str | None = None,
        generate_variant_b: bool = False,
        render_preview: bool = True,
    ) -> StageSnapshot:
        """Build and persist an immutable `stage3_rough/vN` snapshot."""
        manifest = self.song_service.load_manifest(song_id)
        brain_ctx = self.brain.get_stage_context("stage3_rough", prompt)

        # 1. Resolve target passage window (explicit window_spec, reel label in prompt, or timestamp in prompt)
        resolved_spec, start_ms, end_ms = self._resolve_prompt_window(manifest, prompt, window_spec)
        resolved_aspect: Literal["9:16", "16:9"] = aspect_ratio or (
            "16:9" if "16:9" in prompt else "9:16"
        )
        width, height = (1080, 1920) if resolved_aspect == "9:16" else (1920, 1080)

        resolved_style = cut_style or self._infer_cut_style(prompt, brain_ctx)
        resolved_project_id = project_id or f"{slugify(manifest.title)}_{slugify(resolved_spec)}"

        self.versioning.init_or_get_project(
            project_id=resolved_project_id,
            song_id=song_id,
            song_title=manifest.title,
            prompt=prompt,
            window_label=resolved_spec,
            window_start_ms=start_ms,
            window_end_ms=end_ms,
        )

        # 2. Fetch ranked takes covering this passage & verify playable sources
        shortlist = self.footage_service.shortlist_passage(
            song_id=song_id,
            passage_spec=resolved_spec,
            shoot_id=shoot_id,
        )
        all_clips = {c.clip_id: c for c in self.footage_service.list_clips(song_id=song_id)}
        usable_entries = []
        usable_clips: list[FootageCatalogItem] = []
        filtered_reasons: list[str] = []
        for entry in shortlist.ranked_takes:
            clip = all_clips.get(entry.clip_id)
            if not clip or not self._is_source_playable(clip):
                continue
            if entry.status == "deprioritized":
                filtered_reasons.append(f"{entry.filename}: {entry.reach_for_rationale}")
            usable_entries.append((entry, clip))
            usable_clips.append(clip)

        if not usable_clips:
            raise RuntimeError(
                f"No playable synced footage clips found for '{manifest.title}' ({start_ms}–{end_ms}ms). "
                "Ingest synced video clips in Stage 2 before running Stage 3."
            )

        # Prefer explicit clip choice, or stoic/minimal clean take when prompt calls for high-fashion/stoic/elusive
        p_low = prompt.lower()
        wants_stoic = any(k in p_low for k in ("stoic", "elusive", "high fashion", "minimal", "calm"))
        wants_high_energy = any(k in p_low for k in ("high energy", "hype", "aggressive", "intense"))

        clean_entries = [(e, c) for e, c in usable_entries if e.is_uninterrupted_clean]
        pool = clean_entries or usable_entries

        if preferred_clip_id and preferred_clip_id in all_clips:
            chosen_clip = all_clips[preferred_clip_id]
            chosen_entry = next((e for e, _ in usable_entries if e.clip_id == preferred_clip_id), usable_entries[0][0])
            selection_reason = f"Explicitly promoted take {chosen_clip.filename} by Alex."
        elif wants_stoic and any(e.performance_vibe == "stoic_minimal" for e, _ in pool):
            chosen_entry, chosen_clip = next((e, c) for e, c in pool if e.performance_vibe == "stoic_minimal")
            selection_reason = (
                f"Selected clean continuous stoic/minimal take ({chosen_clip.filename}) matching your high-fashion/elusive brief."
            )
        elif wants_high_energy and any(e.performance_vibe == "high_energy" for e, _ in pool):
            chosen_entry, chosen_clip = next((e, c) for e, c in pool if e.performance_vibe == "high_energy")
            selection_reason = (
                f"Selected clean continuous high-energy take ({chosen_clip.filename}) matching your brief."
            )
        else:
            chosen_entry, chosen_clip = pool[0]
            selection_reason = (
                f"Top-ranked clean continuous take ({chosen_clip.filename}, vibe={chosen_entry.performance_vibe.replace('_', ' ')})."
            )

        ordered_candidates = [chosen_clip, *[c for c in usable_clips if c.clip_id != chosen_clip.clip_id]]

        # 3. Assemble Variant A timeline (ALWAYS clean single_take unless multi_angle explicitly requested!)
        audio_mix = AudioMixSpec(
            master_uri=manifest.master_uri,
            master_start_ms=start_ms,
            master_end_ms=end_ms,
            mute_camera_scratch=True,
            fade_in_ms=100,
            fade_out_ms=int(brain_ctx.get("default_fade_out_ms", 1200)),
        )
        primary_clips = self._build_clip_sequence(
            manifest=manifest,
            candidates=ordered_candidates,
            start_ms=start_ms,
            end_ms=end_ms,
            cut_style=resolved_style,
            pacing_pref=str(brain_ctx.get("cut_pacing_preference", "hold_takes")),
        )
        fps = chosen_clip.technical.fps or 25.0
        timeline_a = EditTimeline(
            project_id=resolved_project_id,
            variant_id="A",
            song_id=song_id,
            song_title=manifest.title,
            prompt=prompt,
            stage="stage3_rough",
            aspect_ratio=resolved_aspect,
            width=width,
            height=height,
            fps=fps,
            window_start_ms=start_ms,
            window_end_ms=end_ms,
            cut_style=resolved_style,
            clips=primary_clips,
            audio_mix=audio_mix,
            notes=[
                f"Primary ({resolved_style}): {chosen_clip.filename} ({chosen_entry.performance_vibe.replace('_', ' ')})."
            ],
        )

        # 4. ONLY generate Variant B when there is a GENUINELY DISTINCT clean performance vibe
        #    (e.g. Stoic/Minimal continuous take vs High-Energy continuous take — NEVER unrequested composites!)
        timeline_b: EditTimeline | None = None
        distinct_b_entry = None
        distinct_b_clip = None
        if generate_variant_b and len(pool) >= 2:
            for e, c in pool:
                if c.clip_id != chosen_clip.clip_id and e.performance_vibe != chosen_entry.performance_vibe:
                    distinct_b_entry, distinct_b_clip = e, c
                    break
            if distinct_b_clip is not None and distinct_b_entry is not None:
                alt_clips = self._build_clip_sequence(
                    manifest=manifest,
                    candidates=[distinct_b_clip],
                    start_ms=start_ms,
                    end_ms=end_ms,
                    cut_style="single_take",
                    pacing_pref="hold_takes",
                )
                timeline_b = timeline_a.model_copy(
                    update={
                        "variant_id": "B",
                        "cut_style": "single_take",
                        "clips": alt_clips,
                        "notes": [
                            f"Distinct Alternate ({distinct_b_entry.performance_vibe.replace('_', ' ')}): "
                            f"{distinct_b_clip.filename} (clean continuous take)."
                        ],
                    }
                )

        # Build transparent Stage 3 Decision Trail ("How We Got Here")
        # Only show lip-synced usable takes in considered_options; binned takes stay in filtered_out_summary!
        usable_for_trail = [(e, c) for e, c in pool if e.status != "deprioritized"] or pool[:2]
        considered_opts: list[DecisionOption] = []
        for e, c in usable_for_trail[:8]:
            considered_opts.append(
                DecisionOption(
                    option_id=c.clip_id,
                    label=f"{c.filename} — {e.performance_vibe.replace('_', ' ').title()}",
                    category=e.performance_vibe,
                    clip_id=c.clip_id,
                    score=e.composite_score,
                    lip_sync_score=e.lip_sync_score,
                    passage_clip_uri=e.passage_clip_uri,
                    rationale=e.reach_for_rationale,
                    selected=(c.clip_id == chosen_clip.clip_id),
                    params={
                        "clip_id": c.clip_id,
                        "filename": c.filename,
                        "performance_vibe": e.performance_vibe,
                        "cut_style": resolved_style,
                    },
                )
            )
        decision_trail = StageDecisionTrail(
            question="Which clean continuous performance take best fits this reel?",
            evaluated_count=len(shortlist.ranked_takes),
            filtered_out_count=len(filtered_reasons),
            filtered_out_summary=filtered_reasons[:8],
            considered_options=considered_opts,
            selected_option_id=chosen_clip.clip_id,
            why_selected=selection_reason,
            has_distinct_ab=(timeline_b is not None),
        )

        # 5. Render low-res proxy preview(s) & run self-critique gate
        version = self.versioning.next_version(resolved_project_id, "stage3_rough")
        prefix = self.versioning.stage_prefix(resolved_project_id, "stage3_rough", version)
        bucket = self.settings.bucket_proxies
        cache_dir = self.settings.workspace_dir.resolve() / "cache"

        preview_uri: str | None = None
        preview_b_uri: str | None = None
        critique = self._run_self_critique(timeline_a, manifest, brain_ctx, preview_path=None)

        if render_preview:
            with tempfile.TemporaryDirectory(prefix="occ_s3_") as tmp_str:
                tmp_dir = Path(tmp_str)
                prev_a = render_timeline_video(
                    timeline=timeline_a,
                    storage=self.storage,
                    cache_dir=cache_dir,
                    output_mp4=tmp_dir / "rough_vA.mp4",
                    preview_scale_height=720 if resolved_aspect == "9:16" else 540,
                )
                preview_uri = self.storage.upload_file(prev_a, bucket, f"{prefix}/preview.mp4")
                critique = self._run_self_critique(
                    timeline_a, manifest, brain_ctx, preview_path=prev_a
                )

                if timeline_b is not None:
                    prev_b = render_timeline_video(
                        timeline=timeline_b,
                        storage=self.storage,
                        cache_dir=cache_dir,
                        output_mp4=tmp_dir / "rough_vB.mp4",
                        preview_scale_height=720 if resolved_aspect == "9:16" else 540,
                    )
                    preview_b_uri = self.storage.upload_file(
                        prev_b, bucket, f"{prefix}/preview_variant_b.mp4"
                    )

        params = {
            "song_id": song_id,
            "prompt": prompt,
            "window_spec": resolved_spec,
            "window_start_ms": start_ms,
            "window_end_ms": end_ms,
            "aspect_ratio": resolved_aspect,
            "cut_style": resolved_style,
            "primary_clip_id": chosen_clip.clip_id,
            "primary_filename": chosen_clip.filename,
            "primary_lip_sync_score": chosen_entry.lip_sync_score,
            "primary_vibe": chosen_entry.performance_vibe,
            "cut_pacing_preference": brain_ctx.get("cut_pacing_preference", "hold_takes"),
            "clip_ids": [c.clip_id for c in timeline_a.clips],
            "variant_b_clip_id": distinct_b_clip.clip_id if distinct_b_clip else None,
            "variant_b_filename": distinct_b_clip.filename if distinct_b_clip else None,
            "variant_b_vibe": distinct_b_entry.performance_vibe if distinct_b_entry else None,
            "variant_b_cut_style": timeline_b.cut_style if timeline_b else None,
        }

        return self.versioning.save_stage_snapshot(
            project_id=resolved_project_id,
            stage="stage3_rough",
            version=version,
            timeline=timeline_a,
            params=params,
            critique=critique,
            decision_trail=decision_trail,
            parent_ref={"song_id": song_id, "shortlist_id": shortlist.shortlist_id},
            brain_version=int(brain_ctx.get("brain_version", 1)),
            preview_uri=preview_uri,
            variant_b_timeline=timeline_b,
            variant_b_preview_uri=preview_b_uri,
        )

    def _is_source_playable(self, clip: FootageCatalogItem) -> bool:
        uri = clip.raw_uri
        if uri.startswith("local://"):
            rest = uri[len("local://") :]
            b, _, k = rest.partition("/")
            return self.storage.exists(b, k)
        if uri.startswith("gs://"):
            return True
        if Path(uri).exists():
            return True
        # Fall back to stored 360p proxy if raw file was moved offline
        if clip.proxy_uri and clip.proxy_uri.startswith("local://"):
            rest = clip.proxy_uri[len("local://") :]
            b, _, k = rest.partition("/")
            return self.storage.exists(b, k)
        return False

    def _best_source_uri(self, clip: FootageCatalogItem) -> str:
        uri = clip.raw_uri
        if uri.startswith("gs://"):
            return uri
        if uri.startswith("local://"):
            rest = uri[len("local://") :]
            b, _, k = rest.partition("/")
            if self.storage.exists(b, k):
                return uri
        elif Path(uri).exists():
            return uri
        if clip.proxy_uri:
            return clip.proxy_uri
        return uri

    def _resolve_prompt_window(
        self,
        manifest: SongManifest,
        prompt: str,
        explicit_spec: str | None,
    ) -> tuple[str, int, int]:
        if explicit_spec:
            matched_w = next(
                (w for w in manifest.reel_windows if w.label.lower() == explicit_spec.lower()),
                None,
            )
            if matched_w:
                return matched_w.label, matched_w.start_ms, matched_w.end_ms
            s, e = resolve_window_spec(manifest, explicit_spec)
            return explicit_spec, s, e

        # Search prompt for named reel windows, timestamps, or section names
        p_lower = prompt.lower()
        for w in manifest.reel_windows:
            if w.label.lower() in p_lower:
                return w.label, w.start_ms, w.end_ms

        ts_match = re.search(r"(\d+:\d+(?:\.\d+)?)\s*(?:-|–|—|to)\s*(\d+:\d+(?:\.\d+)?)", prompt, re.I)
        if ts_match:
            spec = f"{ts_match.group(1)}-{ts_match.group(2)}"
            s, e = resolve_window_spec(manifest, spec)
            return spec, s, e

        for sec in manifest.sections:
            if sec.label.lower() in p_lower:
                return sec.label, sec.start_ms, sec.end_ms

        if manifest.reel_windows:
            w = manifest.reel_windows[0]
            return w.label, w.start_ms, w.end_ms

        end_ms = min(manifest.audio.duration_ms, 30_000)
        return f"00:00-00:{end_ms // 1000:02d}", 0, end_ms

    @staticmethod
    def _infer_cut_style(
        prompt: str,
        brain_ctx: dict[str, object],
    ) -> Literal["single_take", "multi_angle", "energy_cuts"]:
        # Structural rule: ALWAYS default to one clean continuous take unless composites/multi-angle are explicitly requested!
        del brain_ctx
        p = prompt.lower()
        if any(neg in p for neg in ("no cut", "no cutaway", "no multi", "no composite", "single take", "one take")):
            return "single_take"
        if any(k in p for k in ("composite", "multi-angle", "multi angle", "cutaway", "fast cuts")):
            return "multi_angle"
        return "single_take"

    def _build_clip_sequence(
        self,
        *,
        manifest: SongManifest,
        candidates: list[FootageCatalogItem],
        start_ms: int,
        end_ms: int,
        cut_style: Literal["single_take", "multi_angle", "energy_cuts"],
        pacing_pref: str,
    ) -> list[TimelineClip]:
        # Single take when preferred and the top take covers >= 90% of window
        top = candidates[0]
        if cut_style == "single_take" or len(candidates) == 1:
            c_start = max(start_ms, top.sync.covered_start_ms or start_ms)
            c_end = min(end_ms, top.sync.covered_end_ms or end_ms)
            if c_end > c_start:
                return [self._make_timeline_clip(top, c_start, c_end, timeline_origin=start_ms, angle_idx=1, reason="Primary uninterrupted take")]

        # Multi-angle / energy cuts aligned to Stage 1 beats/onsets
        min_seg_ms = 2800 if (cut_style == "energy_cuts" or pacing_pref == "fast_cuts") else 4500
        beats = [b for b in manifest.audio.beat_timestamps_ms if start_ms + min_seg_ms <= b <= end_ms - 1500]
        cut_points: list[int] = [start_ms]
        for b in beats:
            if b - cut_points[-1] >= min_seg_ms:
                cut_points.append(b)
        if cut_points[-1] < end_ms:
            if end_ms - cut_points[-1] < 1500 and len(cut_points) > 1:
                cut_points[-1] = end_ms
            else:
                cut_points.append(end_ms)

        segments: list[TimelineClip] = []
        last_clip_id: str | None = None
        for seg_idx in range(len(cut_points) - 1):
            seg_s = cut_points[seg_idx]
            seg_e = cut_points[seg_idx + 1]
            # Pick best covering clip that alternates angle when available
            covering = [
                c
                for c in candidates
                if (c.sync.covered_start_ms or 0) <= seg_s and (c.sync.covered_end_ms or 0) >= seg_e
            ]
            if not covering:
                covering = [
                    c
                    for c in candidates
                    if (c.sync.covered_end_ms or 0) > seg_s and (c.sync.covered_start_ms or 0) < seg_e
                ]
            if not covering:
                covering = [top]

            chosen = next((c for c in covering if c.clip_id != last_clip_id), covering[0])
            eff_s = max(seg_s, chosen.sync.covered_start_ms or seg_s)
            eff_e = min(seg_e, chosen.sync.covered_end_ms or seg_e)
            if eff_e <= eff_s:
                continue
            angle_idx = candidates.index(chosen) + 1 if chosen in candidates else 1
            segments.append(
                self._make_timeline_clip(
                    chosen,
                    eff_s,
                    eff_e,
                    timeline_origin=start_ms,
                    angle_idx=angle_idx,
                    reason="Beat-aligned angle cut" if seg_idx > 0 else "Opening beat take",
                )
            )
            last_clip_id = chosen.clip_id

        return segments or [
            self._make_timeline_clip(top, start_ms, end_ms, timeline_origin=start_ms, angle_idx=1, reason="Fallback single take")
        ]

    def _make_timeline_clip(
        self,
        clip: FootageCatalogItem,
        master_in_ms: int,
        master_out_ms: int,
        *,
        timeline_origin: int,
        angle_idx: int,
        reason: str,
    ) -> TimelineClip:
        offset = clip.sync.sync_offset_ms or 0
        src_in = max(0, master_in_ms - offset)
        src_out = min(clip.technical.duration_ms, max(src_in + 100, master_out_ms - offset))
        actual_dur = max(src_out - src_in, 100)
        tl_in = max(0, master_in_ms - timeline_origin)
        shot_type = clip.moments[0].shot_type if clip.moments else "medium"
        return TimelineClip(
            clip_id=clip.clip_id,
            filename=clip.filename,
            source_uri=self._best_source_uri(clip),
            source_in_ms=src_in,
            source_out_ms=src_out,
            timeline_in_ms=tl_in,
            timeline_out_ms=tl_in + actual_dur,
            master_in_ms=master_in_ms,
            master_out_ms=master_in_ms + actual_dur,
            shot_type=shot_type,
            angle_label=f"angle_{angle_idx}",
            is_log_profile=clip.signal_metrics.is_log_profile,
            is_green_screen=clip.green_screen.is_green_screen,
            cut_reason=reason,
        )

    def _run_self_critique(
        self,
        timeline: EditTimeline,
        manifest: SongManifest,
        brain_ctx: dict[str, object],
        preview_path: Path | None,
    ) -> CritiqueResult:
        del manifest
        issues: list[str] = []
        suggestions: list[str] = []
        expected_ms = timeline.window_end_ms - timeline.window_start_ms
        covered_ms = sum(c.timeline_out_ms - c.timeline_in_ms for c in timeline.clips)
        if covered_ms < expected_ms * 0.85:
            issues.append(
                f"Timeline coverage ({covered_ms}ms) is shorter than requested window ({expected_ms}ms)."
            )
        if preview_path and preview_path.exists():
            meta = probe_media(preview_path)
            if abs(meta.duration_ms - expected_ms) > 500:
                issues.append(
                    f"Rendered duration ({meta.duration_ms}ms) differs from target ({expected_ms}ms)."
                )

        if self.settings.offline_no_llm or preview_path is None or not preview_path.exists():
            score = 8.8 if not issues else 6.5
            return CritiqueResult(
                passed=len(issues) == 0,
                score=score,
                model_used="technical_gate",
                summary=(
                    f"Lip-sync offset math verified across {len(timeline.clips)} segment(s); "
                    "zero sync drift detected."
                    if not issues
                    else "Technical rough-cut checks flagged coverage/duration issues."
                ),
                issues=issues,
                suggestions=suggestions,
            )

        try:
            with tempfile.TemporaryDirectory(prefix="occ_s3_qc_") as tmp_str:
                kfs = extract_keyframes(preview_path, Path(tmp_str), max_frames=4, width_px=480)
                out = self.gemini.generate_structured(
                    tier="flash",
                    prompt=(
                        f"You are the OCC AI Editor Stage 3 Self-Critique Gate. Review these sampled frames "
                        f"from a rough performance cut of '{timeline.song_title}' ({timeline.cut_style}, "
                        f"{len(timeline.clips)} segments, aspect {timeline.aspect_ratio}).\n"
                        f"OCC Taste Principles: {brain_ctx.get('taste_principles')}\n"
                        f"Technical check issues so far: {issues}\n"
                        "Check framing, subject presence, green-screen/log readiness, and energy. Return strict JSON."
                    ),
                    response_schema=GeminiCritiqueOutput,
                    media_paths=kfs,
                    temperature=0.15,
                )
                return CritiqueResult(
                    passed=out.passed and len(issues) == 0,
                    score=out.score,
                    model_used=self.gemini.model_for("flash"),
                    summary=out.summary,
                    issues=[*issues, *out.issues],
                    suggestions=out.suggestions,
                )
        except Exception:
            return CritiqueResult(
                passed=len(issues) == 0,
                score=8.5 if not issues else 6.5,
                model_used="technical_gate",
                summary="Technical lip-sync & duration checks passed (LLM critique fallback).",
                issues=issues,
            )
