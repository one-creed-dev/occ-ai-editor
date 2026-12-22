"""Pydantic v2 data contracts for OCC AI Video Editor stages, versioning, and OCC Brain."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


# =============================================================================
# Stage 1: Song & Lyric Library Schemas
# =============================================================================


class WordTimestamp(BaseModel):
    text: str
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    corrected: bool = False


class LyricLine(BaseModel):
    line_id: str
    index: int = Field(ge=0)
    text: str
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    section_label: str | None = None
    words: list[WordTimestamp] = Field(default_factory=list)


class SongSection(BaseModel):
    label: str
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    energy_avg: float = Field(default=0.5, ge=0.0, le=1.0)


class ReelWindow(BaseModel):
    window_id: str
    label: str
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    source_spec: str = Field(
        description="Original specification string, e.g. '00:34-01:07', 'Hook 1', or 'line:4-12'"
    )
    section_labels: list[str] = Field(default_factory=list)
    lyric_preview: str = ""
    notes: str = ""


class LyricCorrection(BaseModel):
    timestamp: datetime = Field(default_factory=utc_now)
    line_index: int
    auto_text: str
    verified_text: str


class AudioMetadata(BaseModel):
    duration_ms: int = Field(ge=0)
    sample_rate: int = Field(gt=0)
    channels: int = Field(ge=1)
    bpm: float = Field(default=0.0, ge=0.0)
    beat_timestamps_ms: list[int] = Field(default_factory=list)
    onset_timestamps_ms: list[int] = Field(default_factory=list)
    energy_hop_ms: int = Field(default=500, gt=0)
    energy_curve: list[float] = Field(default_factory=list)
    overall_energy: float = Field(default=0.5, ge=0.0, le=1.0)


class BeatDropoutSpan(BaseModel):
    """Detected span where instrumental beat/low-end drops out leaving exposed vocals."""

    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    low_end_drop_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    note: str = ""


class LyricDramaPhrase(BaseModel):
    """Editorial lyric phrasing unit driven by spoken pauses, beat dropouts, and punchline drama."""

    phrase_id: str
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    text: str
    display_mode: Literal["solo_impact", "tight_pair", "clause", "normal"] = "clause"
    is_punchline: bool = False
    is_beat_dropout: bool = False
    safe_for_broll_cutaway: bool = True
    visual_imagery_cues: list[str] = Field(default_factory=list)
    energy_score: float = Field(default=0.5, ge=0.0, le=1.0)


class SongDramaMap(BaseModel):
    """Unified upstream musical & lyrical drama intelligence shared by Base Take, Creative Edit, Color & Captions."""

    song_id: str
    privacy_mode: Literal["vertex_private", "acoustic_only"] = "vertex_private"
    bpm: float = Field(default=0.0, ge=0.0)
    snare_timestamps_ms: list[int] = Field(default_factory=list)
    beat_dropouts: list[BeatDropoutSpan] = Field(default_factory=list)
    phrases: list[LyricDramaPhrase] = Field(default_factory=list)
    solo_impact_words: list[str] = Field(default_factory=list)
    safe_broll_windows_ms: list[tuple[int, int]] = Field(default_factory=list)
    punchline_hold_windows_ms: list[tuple[int, int]] = Field(default_factory=list)
    drama_summary: str = ""
    generated_at: datetime = Field(default_factory=utc_now)


class SongManifest(BaseModel):
    schema_version: str = "1.0"
    song_id: str
    title: str
    artist: str = "Tex"
    version: str = "v1"
    master_uri: str
    sha256: str
    mood_tags: list[str] = Field(default_factory=list)
    audio: AudioMetadata
    transcription_status: Literal["draft", "verified"] = "draft"
    transcription_engine: str = "unknown"
    words: list[WordTimestamp] = Field(default_factory=list)
    lines: list[LyricLine] = Field(default_factory=list)
    sections: list[SongSection] = Field(default_factory=list)
    reel_windows: list[ReelWindow] = Field(default_factory=list)
    lyric_corrections: list[LyricCorrection] = Field(default_factory=list)
    drama_map: SongDramaMap | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


# =============================================================================
# Stage 2: Footage Ingestion & Content Catalogue Schemas
# =============================================================================


class ClipTechnicalMetadata(BaseModel):
    duration_ms: int = Field(ge=0)
    width: int = Field(ge=0)
    height: int = Field(ge=0)
    fps: float = Field(ge=0.0)
    video_codec: str = "unknown"
    audio_codec: str | None = None
    audio_sample_rate: int | None = None
    has_audio: bool = False
    is_4k: bool = False
    aspect_ratio: str = "unknown"


class SyncResult(BaseModel):
    matched: bool = False
    song_id: str | None = None
    song_title: str | None = None
    # master_ms = clip_ms + sync_offset_ms
    sync_offset_ms: int | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    peak_to_noise_ratio: float = Field(default=0.0, ge=0.0)
    covered_start_ms: int | None = None
    covered_end_ms: int | None = None
    covered_line_ids: list[str] = Field(default_factory=list)
    covered_sections: list[str] = Field(default_factory=list)


class ClipSignalMetrics(BaseModel):
    """Fast deterministic frame-level signal diagnostics computed before Vision LLM tagging."""

    sampled_frames: int = 0
    avg_luma: float = Field(default=0.0, ge=0.0, le=255.0)
    clipped_highlights_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    crushed_blacks_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    sharpness_score: float = Field(default=0.0, ge=0.0)
    green_chroma_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    green_uniformity_score: float = Field(default=0.0, ge=0.0, le=1.0)
    auto_green_screen_detected: bool = False
    is_log_profile: bool = False


class GreenScreenAssessment(BaseModel):
    """Easy-win green-screen diagnostics to prepare takes for Stage 3 cuts and v0.2 keying."""

    is_green_screen: bool = False
    keyable: bool = False
    lighting_uniformity_score: float = Field(default=0.0, ge=0.0, le=1.0)
    spill_risk: Literal["none", "low", "medium", "high"] = "none"
    wrinkle_or_shadow_issues: list[str] = Field(default_factory=list)
    notes: str = ""


class SubjectAnnotation(BaseModel):
    role: Literal["foreground", "background"]
    description: str
    action: str = ""
    position_hint: str = ""
    viable_4k_punch_in: bool = False


class QualityDefect(BaseModel):
    defect_type: Literal[
        "missed_word",
        "lip_sync_drift",
        "focus_blur",
        "camera_shake",
        "framing_cut_off",
        "lighting_flicker",
        "green_screen_spill",
        "other",
    ]
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    severity: Literal["minor", "moderate", "severe"] = "moderate"
    note: str = ""


PerformanceVibe = Literal[
    "stoic_minimal",
    "controlled_confident",
    "high_energy",
    "mixed",
    "unknown",
]


class SubClipMoment(BaseModel):
    moment_id: str
    in_ms: int = Field(ge=0)
    out_ms: int = Field(ge=0)
    master_in_ms: int | None = None
    master_out_ms: int | None = None
    foreground_subjects: list[SubjectAnnotation] = Field(default_factory=list)
    background_subjects: list[SubjectAnnotation] = Field(default_factory=list)
    shot_type: str = "medium"
    camera_motion: str = "static"
    performance_vibe: PerformanceVibe = "unknown"
    lip_sync_accuracy: float = Field(default=0.0, ge=0.0, le=1.0)
    energy_score: float = Field(default=5.0, ge=0.0, le=10.0)
    delivery_score: float = Field(default=5.0, ge=0.0, le=10.0)
    delivery_notes: str = ""
    defects: list[QualityDefect] = Field(default_factory=list)
    is_clean: bool = True
    composite_candidate: bool = False


CatalogContentRole = Literal[
    "performance_lipsync",
    "b_roll_subject",
    "b_roll_environment",
    "texture_surface",
    "driving_vehicle",
    "drone_aerial",
    "cctv_surveillance",
    "walking_tracking",
    "bts_chatter",
    "post_production_asset",
    "junk_unusable",
]


class RichCatalogProfile(BaseModel):
    """Brainy Catalog Manager visual truth & editor reach-for profile for any raw footage clip."""

    content_role: CatalogContentRole = "b_roll_environment"
    source_origin: Literal["in_camera_raw", "post_production_asset"] = "in_camera_raw"
    source_folder_hints: list[str] = Field(default_factory=list)
    duplicate_uris: list[str] = Field(default_factory=list)
    gcs_crc32c: str = ""
    poster_phash: str = ""
    take_group_id: str = ""
    visual_elements: list[str] = Field(default_factory=list)
    subjects: list[str] = Field(default_factory=list)
    actions: list[str] = Field(default_factory=list)
    shot_scale: str = "medium"
    camera_motion: str = "handheld"
    motion_intensity: Literal["still", "subtle", "kinetic", "chaotic"] = "subtle"
    setting: str = "unknown"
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
    storyboard_uri: str | None = None
    catalog_agent_version: str = "v1_catalog_brain"


class FootageCatalogItem(BaseModel):
    schema_version: str = "1.0"
    clip_id: str
    shoot_id: str
    filename: str
    raw_uri: str
    proxy_uri: str | None = None
    scratch_audio_uri: str | None = None
    keyframe_uris: list[str] = Field(default_factory=list)
    sha256: str
    technical: ClipTechnicalMetadata
    classification: Literal["performance", "b_roll"] = "b_roll"
    sync: SyncResult = Field(default_factory=SyncResult)
    signal_metrics: ClipSignalMetrics = Field(default_factory=ClipSignalMetrics)
    green_screen: GreenScreenAssessment = Field(default_factory=GreenScreenAssessment)
    moments: list[SubClipMoment] = Field(default_factory=list)
    summary_tags: list[str] = Field(default_factory=list)
    catalog_profile: RichCatalogProfile | None = None
    performance_vibe: PerformanceVibe = "unknown"
    active_performance_ratio: float = Field(default=1.0, ge=0.0, le=1.0)
    is_usable_performance: bool = True
    rejection_reason: str = ""
    overall_delivery_score: float = Field(default=0.0, ge=0.0, le=10.0)
    overall_lip_sync_score: float = Field(default=0.0, ge=0.0, le=1.0)
    overall_energy_score: float = Field(default=0.0, ge=0.0, le=10.0)
    vision_model_used: str = "local_heuristics"
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class TakeRankingEntry(BaseModel):
    clip_id: str
    filename: str
    rank: int = Field(ge=1)
    status: Literal["primary", "alternate", "composite_candidate", "deprioritized"]
    composite_score: float = Field(ge=0.0, le=10.0)
    covered_ratio: float = Field(ge=0.0, le=1.0)
    is_uninterrupted_clean: bool = False
    clean_segments_master_ms: list[tuple[int, int]] = Field(default_factory=list)
    shot_types: list[str] = Field(default_factory=list)
    performance_vibe: PerformanceVibe = "unknown"
    lip_sync_score: float = Field(default=0.0, ge=0.0, le=1.0)
    passage_clip_uri: str | None = None
    is_green_screen: bool = False
    keyable: bool = False
    reach_for_rationale: str


class PassageShortlist(BaseModel):
    schema_version: str = "1.0"
    shortlist_id: str
    song_id: str
    passage_label: str
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    ranked_takes: list[TakeRankingEntry] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)


# =============================================================================
# Stages 3-6: Declarative Timeline-as-Code, Critique & Stage Versioning Schemas
# =============================================================================


class TimelineClip(BaseModel):
    clip_id: str
    filename: str
    source_uri: str
    source_in_ms: int = Field(ge=0)
    source_out_ms: int = Field(ge=0)
    timeline_in_ms: int = Field(ge=0)
    timeline_out_ms: int = Field(ge=0)
    master_in_ms: int = Field(ge=0)
    master_out_ms: int = Field(ge=0)
    shot_type: str = "medium"
    angle_label: str = "angle_1"
    is_log_profile: bool = False
    is_green_screen: bool = False
    cut_reason: str = ""


class ColorGradeSpec(BaseModel):
    preset_name: str = "french_nocturne_35mm"
    lut_path: str | None = None
    apply_slog3_to_rec709: bool = False
    exposure_ev: float = Field(default=0.0, ge=-2.0, le=2.0)
    contrast: float = Field(default=1.10, ge=0.5, le=2.0)
    saturation: float = Field(default=0.88, ge=0.0, le=2.0)
    temperature_shift: float = Field(default=0.0, ge=-1.0, le=1.0)
    tint_shift: float = Field(default=0.0, ge=-1.0, le=1.0)
    shadow_lift: float = Field(default=0.0, ge=-0.25, le=0.25)
    highlight_rolloff: float = Field(default=0.92, ge=0.5, le=1.2)
    grain_strength: float = Field(default=5.0, ge=0.0, le=30.0)
    vignette: float = Field(default=0.18, ge=0.0, le=1.0)
    # Cinema DI controls (3-way color wheels, subtractive print density, B&W channel mixer, optical halation)
    lift_rgb: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    gamma_rgb: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    gain_rgb: list[float] = Field(default_factory=lambda: [1.0, 1.0, 1.0])
    subtractive_density: float = Field(default=0.20, ge=0.0, le=1.0)
    skin_protect: float = Field(default=0.65, ge=0.0, le=1.0)
    bw_mode: bool = False
    bw_channel_weights: list[float] = Field(default_factory=lambda: [0.52, 0.36, 0.12])
    bw_split_tint: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    halation_strength: float = Field(default=0.14, ge=0.0, le=1.0)
    black_floor: float = Field(default=0.0, ge=0.0, le=0.12)
    # Full Resolve DI Console (v4_resolve_di): Skin Qualifier, 6-Vector Hue-vs-Hue/Sat, Luma-vs-Sat, Shadow Clarity
    skin_hue_shift: float = Field(default=0.0, ge=-28.0, le=28.0)  # deg: negative = rose-redder, positive = more golden
    skin_sat_scale: float = Field(default=1.0, ge=0.4, le=1.6)
    skin_luma_shift: float = Field(default=0.0, ge=-0.18, le=0.18)
    hue_vs_hue: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # [R,Y,G,C,B,M] deg
    hue_vs_sat: list[float] = Field(default_factory=lambda: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0])  # [R,Y,G,C,B,M] mult
    shadow_sat_scale: float = Field(default=0.92, ge=0.0, le=1.5)
    highlight_sat_scale: float = Field(default=0.90, ge=0.0, le=1.5)
    shadow_clarity: float = Field(default=0.0, ge=-0.3, le=0.75)  # Local lower-mid micro-contrast (puffer/fabric texture)
    # Tier-2 Matte-Aware Subject (FG) vs Set (BG) Split DI (driven by Node 3 cached alpha matte)
    use_matte_split: bool = False
    fg_exposure_ev: float = Field(default=0.0, ge=-0.8, le=0.8)
    fg_contrast_scale: float = Field(default=1.0, ge=0.75, le=1.35)
    fg_sat_scale: float = Field(default=1.0, ge=0.4, le=1.5)
    bg_exposure_ev: float = Field(default=0.0, ge=-1.2, le=0.8)
    bg_sat_scale: float = Field(default=1.0, ge=0.0, le=1.6)
    bg_temp_shift: float = Field(default=0.0, ge=-0.4, le=0.4)
    baked_lut_uri: str | None = None


class CaptionStyleSpec(BaseModel):
    style_name: str = "occ_bold_clean"
    font_name: str = "Arial"
    font_size: int = Field(default=58, ge=18, le=140)
    primary_color_ass: str = "&H00FFFFFF"  # BGR ASS format (white)
    highlight_color_ass: str = "&H0038D9FF"  # Warm amber/gold highlight
    outline_color_ass: str = "&H00000000"
    outline_width: float = 3.5
    shadow_depth: float = 1.5
    uppercase: bool = True
    # 9:16 safe zone margins (pixels on 1080x1920 reference PlayRes)
    margin_bottom_px: int = Field(default=440, ge=80, le=900)
    margin_left_px: int = Field(default=80, ge=20, le=240)
    margin_right_px: int = Field(default=150, ge=20, le=280)
    max_words_per_chunk: int = Field(default=4, ge=1, le=10)


class CaptionEvent(BaseModel):
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    text: str
    words: list[WordTimestamp] = Field(default_factory=list)
    display_mode: Literal["normal", "solo_impact", "tight_pair", "clause"] = "normal"
    is_punchline: bool = False


class AudioMixSpec(BaseModel):
    master_uri: str
    master_start_ms: int = Field(ge=0)
    master_end_ms: int = Field(ge=0)
    mute_camera_scratch: bool = True
    fade_in_ms: int = Field(default=120, ge=0, le=5000)
    fade_out_ms: int = Field(default=1200, ge=0, le=8000)
    target_lufs: float = -14.0
    measured_lufs: float | None = None
    sfx_accent_timestamps_ms: list[int] = Field(default_factory=list)


class BackgroundSetSpec(BaseModel):
    """Stage 4 green-screen matting & 2D background set composite configuration."""

    set_id: str = "bypass_greenscreen"
    label: str = "Original Green Screen"
    asset_uri: str | None = None
    subtle_motion: bool = False
    light_wrap_strength: float = Field(default=0.22, ge=0.0, le=1.0)
    matte_key: str | None = None
    composited_video_uri: str | None = None
    normalized_rec709: bool = False


class GeneratedSetAsset(BaseModel):
    """Reusable 2D or Headless Blender 3D cinema set stored in OCC Brain."""

    set_id: str
    label: str
    description: str = ""
    prompt: str = ""
    render_mode: Literal["2d_still", "blender_3d"] = "2d_still"
    blender_spec: dict[str, Any] | None = None
    asset_uri: str
    subtle_motion: bool = False
    light_wrap_strength: float = Field(default=0.22, ge=0.0, le=1.0)
    style_tags: list[str] = Field(default_factory=list)
    model_used: str = "gemini-2.5-flash-image"
    created_at: datetime = Field(default_factory=utc_now)


class EditTimeline(BaseModel):
    schema_version: str = "1.0"
    project_id: str
    variant_id: str = "A"
    song_id: str
    song_title: str
    prompt: str
    stage: Literal["stage3_rough", "stage4_fine", "stage5_color", "stage6_captions"]
    aspect_ratio: Literal["9:16", "16:9"] = "9:16"
    width: int = 1080
    height: int = 1920
    fps: float = 25.0
    window_start_ms: int = Field(ge=0)
    window_end_ms: int = Field(ge=0)
    cut_style: Literal["single_take", "multi_angle", "energy_cuts"] = "single_take"
    clips: list[TimelineClip] = Field(default_factory=list)
    background_set: BackgroundSetSpec | None = None
    color: ColorGradeSpec | None = None
    caption_style: CaptionStyleSpec | None = None
    captions: list[CaptionEvent] = Field(default_factory=list)
    audio_mix: AudioMixSpec
    notes: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)


class CritiqueResult(BaseModel):
    passed: bool = True
    score: float = Field(default=8.0, ge=0.0, le=10.0)
    model_used: str = "local_heuristics"
    summary: str = ""
    issues: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)
    checked_at: datetime = Field(default_factory=utc_now)


class StageArtifactRef(BaseModel):
    stage: str
    version: int = Field(ge=1)
    uri: str
    sha256: str
    parent_ref: dict[str, Any] | None = None
    brain_version: int = 0
    created_at: datetime = Field(default_factory=utc_now)


class DecisionOption(BaseModel):
    option_id: str
    label: str
    category: str = ""
    clip_id: str | None = None
    preset_name: str | None = None
    score: float = 0.0
    lip_sync_score: float | None = None
    passage_clip_uri: str | None = None
    rationale: str = ""
    selected: bool = False
    params: dict[str, Any] = Field(default_factory=dict)


class StageDecisionTrail(BaseModel):
    question: str
    evaluated_count: int = 0
    filtered_out_count: int = 0
    filtered_out_summary: list[str] = Field(default_factory=list)
    considered_options: list[DecisionOption] = Field(default_factory=list)
    selected_option_id: str = ""
    why_selected: str = ""
    has_distinct_ab: bool = False


class StageSnapshot(BaseModel):
    project_id: str
    stage: Literal["stage3_rough", "stage4_fine", "stage5_color", "stage6_captions"]
    version: int = Field(ge=1)
    timeline_uri: str
    preview_uri: str | None = None
    variant_b_timeline_uri: str | None = None
    variant_b_preview_uri: str | None = None
    final_clean_uri: str | None = None
    final_sfx_uri: str | None = None
    lut_uri: str | None = None
    captions_ass_uri: str | None = None
    qc_receipt_uri: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    critique: CritiqueResult = Field(default_factory=CritiqueResult)
    qc_receipt: NodeQCReceipt | None = None
    decision_trail: StageDecisionTrail | None = None
    parent_ref: dict[str, Any] | None = None
    brain_version: int = 0
    sha256: str = ""
    created_at: datetime = Field(default_factory=utc_now)


class ProjectHead(BaseModel):
    project_id: str
    song_id: str
    song_title: str = ""
    prompt: str
    window_label: str = ""
    window_start_ms: int = 0
    window_end_ms: int = 0
    active_versions: dict[str, int] = Field(default_factory=dict)
    stale_stages: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


# =============================================================================
# OCC Brain Schemas (Portable Brand Taste & Feedback Store)
# =============================================================================


class BrainReference(BaseModel):
    ref_id: str
    category: Literal[
        "color_grade",
        "set_design",
        "lighting",
        "framing",
        "captions",
        "edit_rhythm",
        "tutorial",
        "tex_character",
        "color",
        "pacing",
        "typography",
        "moodboard",
        "lut",
    ] = "moodboard"
    title: str
    asset_uri: str = ""
    source_type: Literal["image", "video", "url", "chat_import", "lut"] = "image"
    source_url: str | None = None
    why_occ_likes_it: str = ""
    conversation_context: str = ""
    extracted_descriptors: list[str] = Field(default_factory=list)
    structured_signals: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)


class TexCharacterSheet(BaseModel):
    """Consistent character, wardrobe, framing & lighting sheet for Tex across shoots and sets."""

    artist_name: str = "Tex"
    brand: str = "One Creed Collective (OCC)"
    summary: str = ""
    appearance_and_wardrobe: list[str] = Field(default_factory=list)
    lighting_profile: list[str] = Field(default_factory=list)
    framing_and_eyeline_rules: list[str] = Field(default_factory=list)
    skin_tone_and_grading_notes: list[str] = Field(default_factory=list)
    reference_clip_ids: list[str] = Field(default_factory=list)
    keyframe_uris: list[str] = Field(default_factory=list)
    updated_at: datetime = Field(default_factory=utc_now)


class SavedColorLook(BaseModel):
    """Saved OCC house color look with downloadable 33x33x33 Rec.709 and S-Log3 monitor .cube LUTs."""

    look_id: str
    name: str
    description: str = ""
    spec: ColorGradeSpec
    source_ref_id: str | None = None
    rec709_cube_uri: str | None = None
    slog3_cube_uri: str | None = None
    created_at: datetime = Field(default_factory=utc_now)


class SlangParamMapping(BaseModel):
    phrase: str
    target_stage: Literal["stage3_rough", "stage5_color", "stage6_captions", "global"]
    param_deltas: dict[str, Any] = Field(default_factory=dict)
    rationale: str = ""
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    updated_at: datetime = Field(default_factory=utc_now)


class OCCBrainProfile(BaseModel):
    schema_version: str = "1.0"
    version: int = 1
    brand: str = "One Creed Collective (OCC)"
    artist: str = "Tex"
    cut_pacing_preference: Literal["hold_takes", "balanced", "fast_cuts"] = "balanced"
    preferred_aspect_ratio: Literal["9:16", "16:9"] = "9:16"
    default_fade_out_ms: int = 1200
    tolerate_minor_slip_ms: int = 2000
    color_defaults: ColorGradeSpec = Field(default_factory=ColorGradeSpec)
    caption_defaults: CaptionStyleSpec = Field(default_factory=CaptionStyleSpec)
    taste_principles: list[str] = Field(
        default_factory=lambda: [
            "Raw UK rap authenticity over over-polished commercial sheen",
            "Prefer confident eye contact and punchline holds over frantic random cuts",
            "Preserve natural skin tones while keeping moody contrast and subtle film grain",
            "Respect 9:16 TikTok/Reels safe zones so captions never collide with platform UI",
        ]
    )
    tex_slang_lexicon: list[str] = Field(
        default_factory=lambda: ["mandem", "ends", "One Creed", "pandering", "shook"]
    )
    preferred_luts: dict[str, str] = Field(default_factory=dict)
    updated_at: datetime = Field(default_factory=utc_now)


class BrainFeedbackEvent(BaseModel):
    event_id: str
    project_id: str
    stage: str
    winner_variant: Literal["A", "B", "single"] = "single"
    human_note: str
    option_a_params: dict[str, Any] = Field(default_factory=dict)
    option_b_params: dict[str, Any] = Field(default_factory=dict)
    computed_diff: dict[str, Any] = Field(default_factory=dict)
    translated_deltas: dict[str, Any] = Field(default_factory=dict)
    new_lexicon_entries: list[SlangParamMapping] = Field(default_factory=list)
    brain_version_after: int = 1
    created_at: datetime = Field(default_factory=utc_now)


# =============================================================================
# v2.2 Domain-Owned 6-Node DAG, Node QC Receipts, Operational Memory & Rules
# =============================================================================

DagNodeId = Literal[
    "studio_pm",
    "catalog_manager",
    "sync_audio",
    "base_take",
    "3d_set_world",
    "set_matte",
    "creative_edit",
    "vfx_foundry",
    "color_grade",
    "captions",
    "final_composite",
]


VFXPresetName = Literal[
    "vfx_3d_lens_shatter",
    "vfx_face_wipe_reveal",
    "vfx_parallax_camera_rig",
    "matte_grid_split",
]


class ShotLayerSpec(BaseModel):
    """Single composable layer inside a Hollywood Nuke-style Shot Layer Stack (strictly acyclic)."""

    layer_id: str
    layer_kind: Literal["background_world", "sacred_subject_matte", "physical_vfx_pass", "refraction_map", "typography"]
    owner_node: DagNodeId
    source_uri: str | None = None
    alpha_uri: str | None = None
    refraction_uv_uri: str | None = None
    parallax_speed: float = 1.0
    blend_mode: Literal["normal", "screen", "add", "refract_over", "wipe_reveal"] = "normal"
    params: dict[str, Any] = Field(default_factory=dict)
    notes: str = ""


class ShotLayerStack(BaseModel):
    """Structured multi-layer shot recipe emitted by Edit Director -> executed in parallel by Set, Matte & VFX Captains."""

    shot_id: str
    label: str
    start_s: float = Field(ge=0.0)
    end_s: float = Field(ge=0.0)
    sacred_subject_untouched: bool = True
    layers: list[ShotLayerSpec] = Field(default_factory=list)
    vfx_preset: VFXPresetName | None = None
    unified_grade_preset: str = "bw_cinema_high_contrast"
    critic_score: float = Field(default=0.0, ge=0.0, le=10.0)
    critic_summary: str = ""


class BrollHandoffMarker(BaseModel):
    """Safe cutaway vs punchline-hold marker emitted by Node 2 (`base_take`) for Node 5 (`creative_edit`)."""

    marker_id: str
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    kind: Literal["safe_broll_cutaway", "punchline_hold_face", "beat_dropout_hero"] = "safe_broll_cutaway"
    reason: str = ""
    lyric_context: str = ""


CreativeEditToolName = Literal[
    "broll_cutaway",
    "rapid_flicker_burst",
    "behind_tex_matte_broll",
    "film_flash_cut",
    "whip_pan_blur",
    "archival_4x3_inset",
    "veo_atmospheric_broll_flash",
    "veo_keyframe_bridge_transition",
]


class CreativeEditEvent(BaseModel):
    """Single atomic edit move inside a Declarative Creative Edit Plan (EDL)."""

    event_id: str
    tool: CreativeEditToolName
    timeline_start_ms: int = Field(ge=0)
    timeline_end_ms: int = Field(ge=0)
    clip_ids: list[str] = Field(default_factory=list)
    clip_filenames: list[str] = Field(default_factory=list)
    clip_in_ms: int = Field(default=0, ge=0)
    params: dict[str, Any] = Field(default_factory=dict)
    rationale: str = ""
    source: Literal["ai_director", "davinci_fcpxml", "davinci_polish"] = "ai_director"


class DownstreamColorHint(BaseModel):
    """Structured grading guidance passed from Node 5 (`creative_edit`) -> Node 6 (`color_grade`)."""

    recommended_preset: str = "french_nocturne_35mm"
    broll_shot_match_note: str = ""
    shadow_floor_guidance: str = ""
    halation_guidance: str = ""
    cut_heavy_segments_s: list[tuple[float, float]] = Field(default_factory=list)


class CreativeEditPlan(BaseModel):
    """Declarative Edit Decision List authored by Node 5 (`creative_edit`) — Mode A (Brief) or Mode B (DaVinci Polish)."""

    plan_id: str
    project_id: str
    mode: Literal["passthrough", "from_scratch", "davinci_polish"] = "from_scratch"
    style_name: str = "archival_wire_flicker"
    brief: str = ""
    source_fcpxml_name: str | None = None
    source_video_uri: str | None = None
    window_start_ms: int = Field(default=0, ge=0)
    window_end_ms: int = Field(default=0, ge=0)
    events: list[CreativeEditEvent] = Field(default_factory=list)
    cut_timestamps_s: list[float] = Field(default_factory=list)
    color_hint: DownstreamColorHint = Field(default_factory=DownstreamColorHint)
    rendered_video_uri: str | None = None
    transition_contact_sheet_uri: str | None = None
    critic_score: float = Field(default=8.5, ge=0.0, le=10.0)
    critic_summary: str = ""
    model_used: str = "gemini-3.1-pro-preview"
    created_at: datetime = Field(default_factory=utc_now)
NodeKind = Literal["operational", "taste"]
RuleScope = Literal["one_off", "brain_preference", "hard_rule"]
QCReceiptStatus = Literal["passed", "auto_fixed", "escalated_passed", "failed", "skipped"]


class ProcessImprovementProposal(BaseModel):
    """Self-reflection proposal emitted by any node QC agent on how to upgrade the pipeline/process."""

    proposal_id: str
    from_node: DagNodeId
    target_scope: str = "self"  # "self" | another DagNodeId | "engineering_backlog"
    severity: Literal["minor", "high", "architectural"] = "high"
    project_id: str = ""
    observation: str
    proposed_upgrade: str
    rationale: str = ""
    status: Literal["open", "applied", "dismissed"] = "open"
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class BrainRule(BaseModel):
    """Explicitly scoped rule/preference stored inside a node's OCC Brain memory."""

    rule_id: str
    node_id: DagNodeId
    scope: RuleScope = "brain_preference"
    title: str
    directive: str
    param_overrides: dict[str, Any] = Field(default_factory=dict)
    source: Literal["seeded", "human_feedback", "qc_agent", "reference"] = "human_feedback"
    project_id: str | None = None
    active: bool = True
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class ToolPolicyEntry(BaseModel):
    """Persistent operational memory entry mapping footage context -> winning tool & params."""

    policy_id: str
    node_id: DagNodeId
    context_match: dict[str, Any] = Field(default_factory=dict)
    preferred_tool: str
    default_params: dict[str, Any] = Field(default_factory=dict)
    reason: str = ""
    win_count: int = 1
    updated_at: datetime = Field(default_factory=utc_now)


class NodeAttemptRecord(BaseModel):
    """Single bounded attempt executed inside a node's self-healing QC loop."""

    attempt: int = Field(ge=1)
    tool_name: str
    params: dict[str, Any] = Field(default_factory=dict)
    passed: bool = True
    score: float = Field(default=8.5, ge=0.0, le=10.0)
    metrics: dict[str, Any] = Field(default_factory=dict)
    failure_reason: str = ""
    adjustment_made: str = ""


class ToolSwitchRecord(BaseModel):
    """Immutable audit record whenever an operational node escalates to a stronger tool."""

    from_tool: str
    to_tool: str
    trigger_metric: str
    reason: str
    timestamp: datetime = Field(default_factory=utc_now)


class CrossNodeConstraint(BaseModel):
    """Typed directive sent by the Overall Cross-Node Critic when two nodes clash."""

    constraint_id: str
    from_node: DagNodeId = "final_composite"
    to_node: DagNodeId
    clash_type: str
    directive: str
    param_overrides: dict[str, Any] = Field(default_factory=dict)
    resolved: bool = False
    created_at: datetime = Field(default_factory=utc_now)


class NodeLearningEntry(BaseModel):
    """Structured lesson recorded by a node (translation lesson, operational fix, or clash)."""

    learning_id: str
    node_id: DagNodeId
    project_id: str = ""
    category: Literal["operational_fix", "tool_escalation", "translation_lesson", "cross_node_clash"] = (
        "operational_fix"
    )
    summary: str
    what_worked: str = ""
    what_clashed: str = ""
    metrics: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


GapClassification = Literal["FIXABLE_NOW", "TOOL_CEILING", "TASTE_LOCKED"]


class DefectGate(BaseModel):
    """Zero-tolerance objective binary QC gate for an operational or visual requirement."""

    gate_id: str
    label: str
    passed: bool = True
    measured: str = ""
    threshold: str = ""
    evidence_timestamp_s: float | None = None


class GapToTenItem(BaseModel):
    """Explicit diagnosis of what stops a node/segment from earning a genuine 10/10."""

    gap_id: str
    classification: GapClassification = "FIXABLE_NOW"
    target_node: DagNodeId = "creative_edit"
    timestamp_s: float | None = None
    clip_uid: str | None = None
    description: str
    fix_action: str = ""
    missing_capability: str = ""


class CrossNodeWorkOrder(BaseModel):
    """Actionable dispatch issued by the Grand Critic / Showrunner to a specialist Captain."""

    order_id: str
    pass_index: int = Field(default=1, ge=1)
    from_node: DagNodeId = "final_composite"
    to_node: DagNodeId
    clip_uid: str | None = None
    timestamp_s: float | None = None
    defect_summary: str
    directive: str
    params_patch: dict[str, Any] = Field(default_factory=dict)
    status: Literal["dispatched", "applied", "verified", "ceiling_hit"] = "dispatched"
    artifact_uri: str | None = None
    result_note: str = ""
    created_at: datetime = Field(default_factory=utc_now)


class CrewCaptainSignOff(BaseModel):
    """Per-Captain verification receipt for a multi-track timeline segment."""

    node_id: DagNodeId
    captain_title: str
    status: Literal["passed", "converged", "ceiling_hit", "taste_locked", "failed", "skipped"] = "passed"
    score: float = Field(default=9.0, ge=0.0, le=10.0)
    engine_used: str = ""
    binary_gates: list[DefectGate] = Field(default_factory=list)
    gaps_to_ten: list[GapToTenItem] = Field(default_factory=list)
    evidence_uris: dict[str, str] = Field(default_factory=dict)
    summary: str = ""


class SegmentCrewConvergenceReport(BaseModel):
    """End-to-end multi-Captain convergence trace attached to a TimelineSegmentRender."""

    report_id: str
    passes_run: int = Field(default=1, ge=1)
    converged: bool = False
    stop_reason: Literal[
        "all_gates_passed_converged",
        "tool_ceiling_reached",
        "taste_locked_ready_for_human",
        "max_passes_reached",
    ] = "all_gates_passed_converged"
    final_score: float = Field(default=9.0, ge=0.0, le=10.0)
    watched_full_video: bool = True
    score_trajectory: list[float] = Field(default_factory=list)
    captain_signoffs: list[CrewCaptainSignOff] = Field(default_factory=list)
    work_orders: list[CrossNodeWorkOrder] = Field(default_factory=list)
    binary_gates: list[DefectGate] = Field(default_factory=list)
    gaps_to_ten: list[GapToTenItem] = Field(default_factory=list)
    grand_critic_summary: str = ""
    created_at: datetime = Field(default_factory=utc_now)


DifferentiationLevel = Literal[
    "L0_replica",
    "L1_cinema_polish",
    "L2_vfx_showdown",
    "L3_kinetic_rhythm",
    "L4_blender_3d_suite",
    "L5_director_reimagine",
]


class SpendLedgerEntry(BaseModel):
    """Tracks every paid Vertex AI generative call (Veo / Imagen) against hard budget caps."""

    entry_id: str
    model: str
    purpose: str
    estimated_gbp: float = Field(default=0.0, ge=0.0)
    artifact_uri: str | None = None
    created_at: datetime = Field(default_factory=utc_now)


class VFXCandidateResult(BaseModel):
    """One internal candidate generated for a signature VFX set-piece; only Top 3 surface to human."""

    candidate_id: str
    set_piece_id: str
    title: str
    technique: str
    engine_used: str
    video_uri: str | None = None
    contact_sheet_uri: str | None = None
    critic_score: float = Field(default=8.0, ge=0.0, le=10.0)
    critic_summary: str = ""
    selected_for_top3: bool = False
    is_winner: bool = False
    params: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


class VFXSetPieceShowdown(BaseModel):
    """Curated Top-3 VFX Showdown for one signature moment (e.g., Bullet Shatter, Skull Strobe, Smoke)."""

    set_piece_id: str
    title: str
    window_start_s: float = Field(ge=0.0)
    window_end_s: float = Field(ge=0.0)
    description: str = ""
    total_internal_candidates: int = 0
    top3: list[VFXCandidateResult] = Field(default_factory=list)
    winner_candidate_id: str | None = None


class BlenderSetShowcaseItem(BaseModel):
    """Interim L4 Blender 5.3 Gothic 3D World showcase with BOTH unobstructed flythrough & Tex negative-space proof."""

    set_id: str
    label: str
    description: str
    negative_space_design: str = ""
    flythrough_video_uri: str | None = None
    composited_tex_video_uri: str | None = None
    still_plate_uri: str | None = None
    proof_sheet_uri: str | None = None
    critic_score: float = Field(default=8.5, ge=0.0, le=10.0)
    critic_summary: str = ""
    engine_used: str = "blender_5.3_cycles_metal"


class LadderLevelArtifact(BaseModel):
    """Persisted output for one rung of the L0 -> L5 Differentiation Ladder."""

    level: DifferentiationLevel
    title: str
    description: str
    status: Literal["ready", "rendering", "planned"] = "planned"
    full_video_uri: str | None = None
    preview_sheet_uri: str | None = None
    chapter_renders: list[dict[str, Any]] = Field(default_factory=list)
    critic_score: float = Field(default=0.0, ge=0.0, le=10.0)
    summary: str = ""
    updated_at: datetime = Field(default_factory=utc_now)


class DifferentiationLadderState(BaseModel):
    """Full L0-L5 Differentiation Ladder, L2 Curated Top-3 VFX Showdowns, L4 Blender Suite & Spend Ledger."""

    project_id: str
    budget_cap_gbp: float = 20.0
    total_spent_gbp: float = 0.0
    spend_ledger: list[SpendLedgerEntry] = Field(default_factory=list)
    levels: list[LadderLevelArtifact] = Field(default_factory=list)
    vfx_showdowns: list[VFXSetPieceShowdown] = Field(default_factory=list)
    blender_l4_suite: list[BlenderSetShowcaseItem] = Field(default_factory=list)
    updated_at: datetime = Field(default_factory=utc_now)


class NodeQCReceipt(BaseModel):
    """Structured Node QC & Decision Receipt emitted alongside every DAG node artifact."""

    receipt_id: str
    project_id: str
    node_id: DagNodeId
    node_version: int = Field(default=1, ge=1)
    node_kind: NodeKind = "operational"
    status: QCReceiptStatus = "passed"
    active_tool: str = ""
    retry_count: int = Field(default=0, ge=0)
    escalated: bool = False
    score: float = Field(default=8.5, ge=0.0, le=10.0)
    plain_english_summary: str = ""
    params_used: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    attempts: list[NodeAttemptRecord] = Field(default_factory=list)
    tool_switches: list[ToolSwitchRecord] = Field(default_factory=list)
    cross_node_constraints_applied: list[CrossNodeConstraint] = Field(default_factory=list)
    brain_influences: list[str] = Field(default_factory=list)
    translation_lessons: list[str] = Field(default_factory=list)
    evidence_uris: dict[str, str] = Field(default_factory=dict)
    issues: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)
    binary_gates: list[DefectGate] = Field(default_factory=list)
    gaps_to_ten: list[GapToTenItem] = Field(default_factory=list)
    improvement_proposals: list[ProcessImprovementProposal] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)


class DAGCompositeManifest(BaseModel):
    """Immutable 6-node assembly manifest pinning exact node versions + cross-node audit."""

    manifest_id: str
    project_id: str
    composite_version: int = Field(default=1, ge=1)
    node_versions: dict[str, int] = Field(default_factory=dict)
    node_receipts: dict[str, NodeQCReceipt] = Field(default_factory=dict)
    cross_node_constraints: list[CrossNodeConstraint] = Field(default_factory=list)
    repair_cycles_run: int = 0
    overall_passed: bool = True
    overall_score: float = Field(default=9.0, ge=0.0, le=10.0)
    overall_summary: str = ""
    final_clean_uri: str | None = None
    created_at: datetime = Field(default_factory=utc_now)


class DistilledFeedbackDirective(BaseModel):
    """Single node-level directive distilled from broad natural-language human feedback."""

    node_id: DagNodeId
    action_summary: str
    param_updates: dict[str, Any] = Field(default_factory=dict)
    rule_title: str = ""
    rule_directive: str = ""
    scope: RuleScope = "brain_preference"


class FeedbackDistillationEvent(BaseModel):
    """Audit record showing how broad human feedback was distilled into node updates & Brain rules."""

    distill_id: str
    project_id: str
    human_feedback: str
    overall_rationale: str = ""
    directives: list[DistilledFeedbackDirective] = Field(default_factory=list)
    rules_created: list[str] = Field(default_factory=list)
    reran_nodes: list[str] = Field(default_factory=list)
    resulting_composite_version: int | None = None
    brain_version_after: int = 1
    created_at: datetime = Field(default_factory=utc_now)


# Resolve forward reference on StageSnapshot.qc_receipt
StageSnapshot.model_rebuild()
