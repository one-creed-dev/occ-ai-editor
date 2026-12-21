"""Vertex AI Gemini client wrapper with Flash/Pro model routing and structured outputs."""

from __future__ import annotations

import json
import mimetypes
from pathlib import Path
from typing import Any, Literal, Protocol, TypeVar

from pydantic import BaseModel, Field

from core.config import OCCSettings
from core.schemas import (
    ClipSignalMetrics,
    ClipTechnicalMetadata,
    GreenScreenAssessment,
    PerformanceVibe,
    QualityDefect,
    SubClipMoment,
    SubjectAnnotation,
    SyncResult,
)

ModelTier = Literal["flash", "pro"]
ModelCapability = Literal[
    "bulk_vision",
    "visual_critic",
    "orchestrator",
    "reflection",
    "code_architect",
]
TModel = TypeVar("TModel", bound=BaseModel)


class PassageLipSyncOutput(BaseModel):
    """Job-specific lip-sync evaluation strictly for a trimmed target passage slice."""

    lip_sync_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Fraction (0.0-1.0) of this exact trimmed clip where Tex is accurately lip-syncing the lyrics word-for-word.",
    )
    is_usable_for_passage: bool = Field(
        description="True if Tex lip-syncs cleanly across almost all of this trimmed passage (a brief 1-2 word slip is acceptable; stopping to talk/check lens/missing whole bars is False).",
    )
    performance_vibe: PerformanceVibe = Field(
        default="controlled_confident",
        description="Purely descriptive visual demeanor (NOT a quality score): stoic_minimal (calm/still/elusive), controlled_confident, or high_energy.",
    )
    lip_sync_notes: str = Field(
        description="Concise plain-English verdict strictly about lip-sync accuracy within this trimmed passage (mention exact seconds of any stumble or non-performance break).",
    )
    missed_segments_sec: list[str] = Field(
        default_factory=list,
        description="Any timestamp spans within this trimmed clip (e.g. '14.0s-18.5s: stopped rapping to talk') where lip-sync breaks.",
    )


class Stage2VisionOutput(BaseModel):
    """Structured schema expected from Gemini Flash during Stage 2 real-video footage tagging."""

    green_screen: GreenScreenAssessment
    moments: list[SubClipMoment]
    summary_tags: list[str]
    performance_vibe: PerformanceVibe = "controlled_confident"
    active_performance_ratio: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Fraction (0.0-1.0) of the video where the artist is actively rapping/performing to camera (NOT talking, adjusting clothes, checking camera lens, or standing idle).",
    )
    is_usable_performance: bool = Field(
        default=True,
        description="False if the artist stops performing to talk/reset, walks up to the camera lens, misses large stretches of lyrics, or performs for less than 80% of the clip.",
    )
    rejection_reason: str = Field(
        default="",
        description="Plain-English reason why this take should be binned if is_usable_performance is False.",
    )
    overall_delivery_score: float
    overall_lip_sync_score: float
    overall_energy_score: float


class VisionAnalyzer(Protocol):
    """Protocol allowing Stage 2 to swap between live Vertex AI Gemini and offline/test analyzers."""

    model_name: str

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
    ) -> Stage2VisionOutput: ...


class HeuristicFallbackVisionAnalyzer:
    """Deterministic zero-API-cost fallback for offline smoke tests & OCC_OFFLINE_NO_LLM=true."""

    model_name = "local_heuristics"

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
        del proxy_video_path, keyframe_paths, covered_lyrics, occ_taste_hints

        is_gs = signal_metrics.auto_green_screen_detected
        uniformity = signal_metrics.green_uniformity_score
        keyable = is_gs and uniformity >= 0.45 and signal_metrics.clipped_highlights_ratio < 0.15
        spill_risk: Literal["none", "low", "medium", "high"]
        if not is_gs:
            spill_risk = "none"
        elif uniformity >= 0.75:
            spill_risk = "low"
        elif uniformity >= 0.50:
            spill_risk = "medium"
        else:
            spill_risk = "high"

        gs_assessment = GreenScreenAssessment(
            is_green_screen=is_gs,
            keyable=keyable,
            lighting_uniformity_score=uniformity,
            spill_risk=spill_risk,
            wrinkle_or_shadow_issues=(
                ["Uneven backdrop illumination detected via luma variance"]
                if (is_gs and uniformity < 0.6)
                else []
            ),
            notes=(
                f"Auto-detected chroma green coverage ({signal_metrics.green_chroma_ratio:.0%})."
                if is_gs
                else "No green-screen backdrop detected."
            ),
        )

        defects: list[QualityDefect] = []
        if signal_metrics.clipped_highlights_ratio > 0.15:
            defects.append(
                QualityDefect(
                    defect_type="lighting_flicker",
                    start_ms=0,
                    end_ms=technical.duration_ms,
                    severity="moderate",
                    note="High clipped highlight ratio in sampled frames.",
                )
            )

        is_perf = sync.matched
        lip_sync = min(max(sync.confidence * 1.4, 0.55), 0.96) if is_perf else 0.0
        energy = 7.2 if is_perf else 5.5
        delivery = 7.5 if (is_perf and not defects) else (6.0 if is_perf else 5.5)

        fg_subject = SubjectAnnotation(
            role="foreground",
            description="Tex performing to camera" if is_perf else "Primary scene subject",
            action="rapping" if is_perf else "b-roll motion",
            position_hint="center",
            viable_4k_punch_in=technical.is_4k,
        )
        bg_subjects: list[SubjectAnnotation] = []
        if is_gs:
            bg_subjects.append(
                SubjectAnnotation(
                    role="background",
                    description="Green-screen studio backdrop",
                    action="static backdrop",
                    position_hint="full-frame",
                    viable_4k_punch_in=False,
                )
            )

        master_in = sync.covered_start_ms if is_perf else None
        master_out = sync.covered_end_ms if is_perf else None
        moment = SubClipMoment(
            moment_id="m001",
            in_ms=0,
            out_ms=technical.duration_ms,
            master_in_ms=master_in,
            master_out_ms=master_out,
            foreground_subjects=[fg_subject],
            background_subjects=bg_subjects,
            shot_type="green-screen" if is_gs else "medium",
            camera_motion="static",
            lip_sync_accuracy=round(lip_sync, 3),
            energy_score=energy,
            delivery_score=delivery,
            delivery_notes="Offline heuristic tag (enable Vertex AI Gemini for full visual critique).",
            defects=defects,
            is_clean=len(defects) == 0,
            composite_candidate=False,
        )

        tags = ["performance" if is_perf else "b-roll"]
        if is_gs:
            tags.append("green-screen")
        if keyable:
            tags.append("keyable")
        if technical.is_4k:
            tags.append("4k")

        return Stage2VisionOutput(
            green_screen=gs_assessment,
            moments=[moment],
            summary_tags=tags,
            performance_vibe="controlled_confident" if is_perf else "unknown",
            active_performance_ratio=1.0 if is_perf else 0.0,
            is_usable_performance=is_perf,
            rejection_reason="",
            overall_delivery_score=delivery,
            overall_lip_sync_score=round(lip_sync, 3),
            overall_energy_score=energy,
        )


class GeminiRouter:
    """Routes requests across Gemini Flash (bulk vision/drafts) and Pro (planning/critique) on Vertex AI."""

    def __init__(self, settings: OCCSettings) -> None:
        self.settings = settings
        self._client: Any | None = None

    @property
    def model_name(self) -> str:
        return self.settings.gemini_model_flash

    def model_for(self, tier: ModelTier) -> str:
        return (
            self.settings.gemini_model_flash
            if tier == "flash"
            else self.settings.gemini_model_pro
        )

    def model_for_capability(self, capability: ModelCapability) -> str:
        """Resolve a cognitive capability to its configured Vertex AI / specialist model."""
        routing = self.describe_routing_table()
        return routing[capability]["model"]

    def describe_routing_table(self) -> dict[str, dict[str, str]]:
        """Transparent capability -> model routing table surfaced in DAG & Evidence."""
        flash = self.settings.gemini_model_flash
        pro = self.settings.gemini_model_pro
        return {
            "bulk_vision": {
                "model": self.settings.model_bulk_vision or flash,
                "tier": "flash",
                "purpose": "High-volume clip tagging, storyboard scans, creative catalog search, fast intermediate checks.",
            },
            "visual_critic": {
                "model": self.settings.model_visual_critic or pro,
                "tier": "pro",
                "purpose": "High-judgment visual & taste critique (Color DI, 3D World realism, Captions, Final Coherence).",
            },
            "orchestrator": {
                "model": self.settings.model_orchestrator or pro,
                "tier": "pro",
                "purpose": "OCC Brain human feedback distillation, rule scoping, and cross-node conflict resolution.",
            },
            "reflection": {
                "model": self.settings.model_reflection or pro,
                "tier": "pro",
                "purpose": "Node Captain post-run self-reflection, Captains' Review Session, and ProcessImprovementProposals.",
            },
            "code_architect": {
                "model": self.settings.model_code_architect or pro,
                "tier": "pro",
                "purpose": "Procedural 3D shader/scene architecture, complex edit recipes, and pipeline design.",
            },
        }

    def _get_client(self) -> Any:
        if self._client is None:
            from google import genai
            from google.genai import types

            self._client = genai.Client(
                vertexai=True,
                project=self.settings.gcp_project_id,
                location=self.settings.gcp_vertex_location,
                http_options=types.HttpOptions(timeout=240_000),
            )
        return self._client

    def generate_structured(
        self,
        *,
        tier: ModelTier = "flash",
        capability: ModelCapability | None = None,
        prompt: str,
        response_schema: type[TModel],
        media_paths: list[Path] | None = None,
        gcs_media_uris: list[tuple[str, str]] | None = None,
        temperature: float = 0.2,
    ) -> TModel:
        """Invoke Vertex AI Gemini with multimodal parts (local files or gs:// URIs) and enforce JSON schema."""
        from google.genai import types

        client = self._get_client()
        parts: list[Any] = []
        for gcs_uri, mime in gcs_media_uris or []:
            parts.append(types.Part.from_uri(file_uri=gcs_uri, mime_type=mime))
        for path in media_paths or []:
            mime_type, _ = mimetypes.guess_type(str(path))
            mime_type = mime_type or "application/octet-stream"
            parts.append(types.Part.from_bytes(data=path.read_bytes(), mime_type=mime_type))
        parts.append(prompt)

        target_model = self.model_for_capability(capability) if capability else self.model_for(tier)
        response = client.models.generate_content(
            model=target_model,
            contents=parts,
            config=types.GenerateContentConfig(
                temperature=temperature,
                response_mime_type="application/json",
                response_schema=response_schema,
            ),
        )
        if getattr(response, "parsed", None) is not None and isinstance(
            response.parsed, response_schema
        ):
            return response.parsed
        raw_text = response.text or "{}"
        return response_schema.model_validate(json.loads(raw_text))

    def _compress_video_for_inline_review(self, video_path: Path, max_bytes: int = 10 * 1024 * 1024) -> Path:
        """Ensure an .mp4 sent inline to Gemini Vision is lightweight (<= 10 MB, 640x360 H.264)."""
        if video_path.stat().st_size <= max_bytes:
            return video_path
        import subprocess
        out = video_path.with_name(f"{video_path.stem}_gemini360p.mp4")
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-i", str(video_path),
                "-vf", "scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:(ow-iw)/2:(oh-ih)/2",
                "-c:v", "libx264", "-crf", "26", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-an",
                str(out),
            ],
            check=True,
        )
        return out

    def generate_with_media(
        self,
        *,
        prompt: str,
        media_paths: list[Path] | None = None,
        tier: ModelTier = "pro",
        temperature: float = 0.25,
    ) -> str:
        """Invoke Vertex AI Gemini with local images AND/OR .mp4 video clips (inline bytes) and return raw JSON/text."""
        from google.genai import types

        client = self._get_client()
        parts: list[Any] = []
        for path in media_paths or []:
            if not path.exists():
                continue
            ext = path.suffix.lower()
            if ext in (".mp4", ".mov", ".webm"):
                send_p = self._compress_video_for_inline_review(path)
                parts.append(types.Part.from_bytes(data=send_p.read_bytes(), mime_type="video/mp4"))
            else:
                mime_type, _ = mimetypes.guess_type(str(path))
                mime_type = mime_type or "image/jpeg"
                parts.append(types.Part.from_bytes(data=path.read_bytes(), mime_type=mime_type))
        parts.append(prompt)

        target_model = self.model_for(tier)
        response = client.models.generate_content(
            model=target_model,
            contents=parts,
            config=types.GenerateContentConfig(
                temperature=temperature,
                response_mime_type="application/json",
            ),
        )
        return str(response.text or "{}")

    def generate_with_images(
        self,
        *,
        prompt: str,
        image_paths: list[Path] | None = None,
        tier: ModelTier = "pro",
        temperature: float = 0.25,
    ) -> str:
        """Invoke Vertex AI Gemini Vision with local image contact sheets and return raw JSON/text."""
        return self.generate_with_media(
            prompt=prompt,
            media_paths=image_paths,
            tier=tier,
            temperature=temperature,
        )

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
        """Stage 2 multimodal footage tagging using Gemini Flash (cost-optimized)."""
        media_inputs: list[Path] = []
        # Prefer sending lightweight 360p proxy video (if <= 18MB); otherwise sampled keyframes
        if proxy_video_path and proxy_video_path.exists() and proxy_video_path.stat().st_size <= 18 * 1024 * 1024:
            media_inputs = [proxy_video_path]
        else:
            media_inputs = keyframe_paths[:8]

        lyrics_block = "\n".join(f"- {line}" for line in covered_lyrics[:24]) or "(none / B-roll)"
        taste_block = ", ".join(occ_taste_hints or []) or "raw UK rap authenticity, confident delivery, crisp framing"

        prompt = f"""You are a ruthless, accurate Stage 2 Performance QC Director for One Creed Collective (UK rapper Tex).
Watch this ACTUAL VIDEO CLIP AND LISTEN TO ITS AUDIO carefully from start to finish and return strict JSON.

Clip technical context:
- Duration: {technical.duration_ms} ms ({technical.width}x{technical.height} @ {technical.fps} fps, 4K={technical.is_4k})
- Audio sync match: {"performance" if sync.matched else "b_roll"} (covered master window: {sync.covered_start_ms}–{sync.covered_end_ms} ms)
- Pre-computed signal diagnostics: avg_luma={signal_metrics.avg_luma}, green_chroma_ratio={signal_metrics.green_chroma_ratio}, green_uniformity={signal_metrics.green_uniformity_score}, auto_green_screen_detected={signal_metrics.auto_green_screen_detected}
- Expected lyrics during this clip:
{lyrics_block}
- OCC Brand Taste Hints: {taste_block}

CRITICAL RULES — BE BRUTALLY HONEST ABOUT WHETHER HE IS ACTUALLY PERFORMING:
1. Audio playing in the background DOES NOT MEAN HE IS PERFORMING! Watch his face, mouth, and body across the ENTIRE duration:
   - Compute `active_performance_ratio` (0.0 to 1.0): what fraction of the clip is Tex ACTIVELY rapping/mouthing the lyrics to camera?
   - If he raps for 3 seconds and then stops to talk to the director/crew, checks the camera lens close-up, walks off frame, laughs, adjusts his hood/jacket, or stands silently while the track plays: those seconds DO NOT COUNT as active performance!
   - If `active_performance_ratio < 0.80` OR if he breaks character to have a conversation or puts his face right into the lens checking the camera, you MUST set `is_usable_performance = false`, `overall_delivery_score <= 3.0`, `overall_lip_sync_score <= 0.4`, and explain clearly in `rejection_reason` (e.g., "Performs for ~4s then stops to talk on set" or "Walks up close to camera lens checking framing").
2. Evaluate WORD-FOR-WORD LIP-SYNC (`overall_lip_sync_score`, 0.0 to 1.0) as the #1 structural driver:
   - Watch his mouth move against the vocal track and expected lyrics. Are his lips actually matching the words cleanly?
   - Log exact `defects` (`missed_word`, `lip_sync_drift`, `framing_cut_off`, `other` for talking/resetting) with accurate `start_ms` and `end_ms`.
3. Separate PERFORMANCE VIBE (`performance_vibe`) from QUALITY:
   - `stoic_minimal`: calm, composed, still, elusive high-fashion presence while nailing every lyric word-for-word. (A clean stoic take MUST score 8.5–10.0 on `overall_delivery_score`!)
   - `controlled_confident`: measured presence, subtle head nods / deliberate gestures while nailing every lyric.
   - `high_energy`: animated, intense movement, strong hand gestures while nailing every lyric.
   - `mixed`: shifts between calm/stoic and animated within the clip.
   - NEVER mistake walking around, adjusting clothes, or talking for `high_energy`!
4. Segment the clip into chronological `moments` (`in_ms`, `out_ms`) and mark `is_clean=true` ONLY for moments where he is actively performing word-for-word with clean framing and zero non-performance breaks.
5. Assess `green_screen` keyability, lighting uniformity, and spill risk accurately.
"""
        return self.generate_structured(
            tier="flash",
            prompt=prompt,
            response_schema=Stage2VisionOutput,
            media_paths=media_inputs,
            temperature=0.15,
        )

    def evaluate_passage_lip_sync(
        self,
        *,
        trimmed_video_path: Path,
        passage_label: str,
        duration_sec: float,
        passage_lyrics: list[str],
    ) -> PassageLipSyncOutput:
        """Evaluate lip-sync accuracy STRICTLY for a job-trimmed passage clip (ignores pre/post roll)."""
        lyrics_block = "\n".join(f"- {ln}" for ln in passage_lyrics) or "(listen to vocal track in clip)"
        prompt = f"""You are a ruthless Lip-Sync QC Evaluator for UK rapper Tex on '{passage_label}' ({duration_sec:.1f} seconds long).
This video has ALREADY been trimmed to the EXACT target section we need for the reel. Everything before and after has been cut off.

Expected lyrics during this exact {duration_sec:.1f}s clip:
{lyrics_block}

EVALUATE ONE THING ONLY: **WORD-FOR-WORD LIP SYNC ACROSS THIS EXACT CLIP.**
1. Watch Tex's mouth and face against the vocal audio from 0.0s to {duration_sec:.1f}s.
2. Score `lip_sync_score` (0.0 to 1.0): what fraction of THIS trimmed clip is he actually rapping/mouthing the lyrics accurately in time with the song?
   - DO NOT care how much he moves his hands or body! A completely still, stoic, elusive delivery where his mouth hits every word on time is a **0.95–1.00**!
   - If he stops rapping to talk to crew, laughs, checks the camera lens, or stands silently while the music plays INSIDE this trimmed clip, penalize `lip_sync_score` strictly for every second he isn't rapping and set `is_usable_for_passage = false` if he breaks out of the performance for more than ~2–3 seconds!
   - A minor 1–2 word slip inside a clean 30s take is still usable (`is_usable_for_passage = true`, score ~0.88–0.94).
3. Tag `performance_vibe` purely as a neutral filter (`stoic_minimal` = calm/still/minimal movement, `controlled_confident` = steady presence, `high_energy` = animated/intense). Do NOT let energy influence `lip_sync_score`.
4. Return concise `lip_sync_notes` and `missed_segments_sec`.
"""
        return self.generate_structured(
            tier="flash",
            prompt=prompt,
            response_schema=PassageLipSyncOutput,
            media_paths=[trimmed_video_path],
            temperature=0.1,
        )


def build_vision_analyzer(settings: OCCSettings) -> VisionAnalyzer:
    """Return Gemini Flash analyzer unless offline_no_llm is enabled."""
    if settings.offline_no_llm:
        return HeuristicFallbackVisionAnalyzer()
    return GeminiRouter(settings)
