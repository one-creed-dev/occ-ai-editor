// Empty default uses Next.js same-origin `/api/*` rewrite -> works seamlessly on localhost, LAN Wi-Fi, AND Tailscale mobile!
export const API_BASE = process.env.NEXT_PUBLIC_API_BASE || "";

export function mediaUrl(path?: string | null): string | null {
  if (!path) return null;
  if (path.startsWith("http://") || path.startsWith("https://")) return path;
  return `${API_BASE}${path}`;
}

export interface ReelWindow {
  window_id: string;
  label: string;
  start_ms: number;
  end_ms: number;
  source_spec: string;
  section_labels: string[];
  lyric_preview: string;
  notes: string;
}

export interface SongManifest {
  song_id: string;
  title: string;
  artist: string;
  version: string;
  mood_tags: string[];
  transcription_status: "draft" | "verified";
  audio: {
    duration_ms: number;
    bpm: number;
    overall_energy: number;
  };
  sections: { label: string; start_ms: number; end_ms: number }[];
  reel_windows: ReelWindow[];
  lines: { line_id: string; text: string; start_ms: number; end_ms: number }[];
  drama_map?: SongDramaMap | null;
}

export interface RichCatalogProfile {
  content_role: string;
  source_origin?: "in_camera_raw" | "post_production_asset";
  source_folder_hints: string[];
  duplicate_uris: string[];
  gcs_crc32c: string;
  visual_elements: string[];
  subjects: string[];
  actions: string[];
  shot_scale: string;
  camera_motion: string;
  motion_intensity: "still" | "subtle" | "kinetic" | "chaotic";
  setting: string;
  time_of_day: string;
  lighting_mood: string;
  raw_palette_tags: string[];
  usable_start_s: number;
  usable_end_s: number;
  quality_score: number;
  is_junk: boolean;
  junk_reason: string;
  editor_pitch: string;
  vibe_references: string[];
  storyboard_uri?: string | null;
  catalog_agent_version: string;
}

export interface FootageItem {
  clip_id: string;
  shoot_id: string;
  filename: string;
  classification: "performance" | "b_roll";
  technical: {
    duration_ms: number;
    width: number;
    height: number;
    fps: number;
    aspect_ratio: string;
    is_4k: boolean;
  };
  sync: {
    matched: boolean;
    song_id: string | null;
    song_title: string | null;
    sync_offset_ms: number | null;
    confidence: number;
    peak_to_noise_ratio: number;
    covered_start_ms: number | null;
    covered_end_ms: number | null;
  };
  signal_metrics: {
    is_log_profile: boolean;
    auto_green_screen_detected: boolean;
    green_chroma_ratio: number;
    green_uniformity_score: number;
  };
  green_screen: {
    is_green_screen: boolean;
    keyable: boolean;
    lighting_uniformity_score: number;
    spill_risk: string;
    notes: string;
  };
  summary_tags: string[];
  catalog_profile?: RichCatalogProfile | null;
  performance_vibe?: string;
  active_performance_ratio?: number;
  is_usable_performance?: boolean;
  rejection_reason?: string;
  overall_delivery_score: number;
  overall_lip_sync_score: number;
  overall_energy_score: number;
  vision_model_used: string;
  proxy_url?: string | null;
  video_url?: string | null;
  keyframe_urls?: string[];
  storyboard_url?: string | null;
  moments: {
    moment_id: string;
    in_ms: number;
    out_ms: number;
    shot_type: string;
    camera_motion: string;
    energy_score: number;
    delivery_score: number;
    is_clean: boolean;
    defects: { defect_type: string; start_ms: number; end_ms: number; severity: string; note: string }[];
  }[];
}

export interface DecisionOption {
  option_id: string;
  label: string;
  category: string;
  clip_id?: string | null;
  preset_name?: string | null;
  score: number;
  lip_sync_score?: number | null;
  passage_clip_uri?: string | null;
  passage_clip_url?: string | null;
  rationale: string;
  selected: boolean;
  params: Record<string, unknown>;
}

export interface StageDecisionTrail {
  question: string;
  evaluated_count: number;
  filtered_out_count: number;
  filtered_out_summary: string[];
  considered_options: DecisionOption[];
  selected_option_id: string;
  why_selected: string;
  has_distinct_ab: boolean;
}

export interface StageSnapshot {
  project_id: string;
  stage: "stage3_rough" | "stage4_fine" | "stage5_color" | "stage6_captions";
  version: number;
  preview_url?: string | null;
  variant_b_preview_url?: string | null;
  final_clean_url?: string | null;
  final_sfx_url?: string | null;
  base_take_filename?: string | null;
  version_label?: string | null;
  diff_summary?: string | null;
  params: Record<string, unknown>;
  critique: {
    passed: boolean;
    score: number;
    model_used: string;
    summary: string;
    issues: string[];
    suggestions: string[];
  };
  decision_trail?: StageDecisionTrail | null;
  parent_ref?: Record<string, unknown> | null;
  brain_version: number;
  created_at: string;
}

export interface ProjectHead {
  project_id: string;
  song_id: string;
  song_title: string;
  prompt: string;
  window_label: string;
  window_start_ms: number;
  window_end_ms: number;
  active_versions: Record<string, number>;
  stale_stages: string[];
  updated_at: string;
}

export interface SetPreviewOption {
  set_id: string;
  label: string;
  description: string;
  render_mode?: "2d_still" | "blender_3d";
  subtle_motion: boolean;
  preview_url: string;
  active: boolean;
  cached_video: boolean;
}

export interface BackgroundJobRecord {
  job_id: string;
  kind: string;
  project_id?: string | null;
  label: string;
  status: "queued" | "running" | "completed" | "failed";
  progress_pct: number;
  stage_message: string;
  result?: ProjectDetail | null;
  error?: string | null;
  created_at: string;
  updated_at: string;
}

export interface EffectRecipeItem {
  effect_id: string;
  label: string;
  category: string;
  description: string;
  opt_in_only: boolean;
  tags: string[];
}

export interface ColorPreviewOption {
  preset_name: string;
  label: string;
  description: string;
  preview_url: string;
  active: boolean;
  is_saved_look?: boolean;
  cached_video: boolean;
}

export interface CaptionPreviewOption {
  style_key: string;
  caption_style: string;
  burn_captions: boolean;
  label: string;
  description: string;
  preview_url: string;
  active: boolean;
  cached_video: boolean;
}

export interface NodePreviewsResponse {
  project_id: string;
  active_recipe: {
    clip_id: string;
    clip_filename: string;
    set_id: string;
    set_label: string;
    color_preset: string;
    color_label: string;
    caption_style: string;
    burn_captions: boolean;
    caption_label: string;
    fade_out_ms: number;
  };
  set_options: SetPreviewOption[];
  color_options: ColorPreviewOption[];
  caption_options: CaptionPreviewOption[];
}

export interface ProjectDetail {
  head: ProjectHead;
  stages: Record<string, StageSnapshot[]>;
  compose_meta?: {
    project_id: string;
    reused_stages: string[];
    instant: boolean;
    active_versions: Record<string, number>;
  };
}

export interface PresetsResponse {
  color_presets: string[];
  caption_styles: string[];
  registered_luts: Record<string, string>;
}

export type DagNodeId =
  | "studio_pm"
  | "catalog_manager"
  | "sync_audio"
  | "base_take"
  | "3d_set_world"
  | "set_matte"
  | "creative_edit"
  | "vfx_foundry"
  | "color_grade"
  | "captions"
  | "final_composite";

export interface VfxFoundryLayer {
  z_index: number;
  role: string;
  label: string;
  blend: string;
}

export interface VfxFoundryStack {
  stack_id: string;
  title: string;
  engine: string;
  ai_tex_replacement_pct: number;
  video_url?: string | null;
  standalone_demo_url?: string | null;
  layers: VfxFoundryLayer[];
}

export interface VfxFoundryResponse {
  node_id: "vfx_foundry";
  title: string;
  sacred_policy: string;
  layer_stacks: VfxFoundryStack[];
  polyhaven_worlds: {
    set_id: string;
    label: string;
    hdri_id: string;
    pbr_id: string;
    crown_model_id?: string | null;
    flank_model_id?: string | null;
  }[];
  rules: BrainRule[];
}

export interface SongDramaMap {
  song_id: string;
  privacy_mode: "vertex_private" | "acoustic_only";
  bpm: number;
  snare_timestamps_ms: number[];
  beat_dropouts: { start_ms: number; end_ms: number; low_end_drop_ratio: number; note: string }[];
  phrases: {
    phrase_id: string;
    start_ms: number;
    end_ms: number;
    text: string;
    display_mode: "solo_impact" | "tight_pair" | "clause" | "normal";
    is_punchline: boolean;
    is_beat_dropout: boolean;
    safe_for_broll_cutaway: boolean;
    visual_imagery_cues: string[];
  }[];
  solo_impact_words: string[];
  drama_summary: string;
}

export interface BrollHandoffMarker {
  marker_id: string;
  start_ms: number;
  end_ms: number;
  kind: "safe_broll_cutaway" | "punchline_hold_face" | "beat_dropout_hero";
  reason: string;
  lyric_context: string;
}

export interface CreativeEditEvent {
  event_id: string;
  tool: string;
  timeline_start_ms: number;
  timeline_end_ms: number;
  clip_ids: string[];
  clip_filenames: string[];
  clip_in_ms: number;
  params: Record<string, unknown>;
  rationale: string;
  source: string;
}

export interface CreativeEditPlan {
  plan_id: string;
  project_id: string;
  mode: "passthrough" | "from_scratch" | "davinci_polish";
  style_name: string;
  brief: string;
  source_fcpxml_name?: string | null;
  source_video_uri?: string | null;
  source_video_url?: string | null;
  window_start_ms: number;
  window_end_ms: number;
  events: CreativeEditEvent[];
  cut_timestamps_s: number[];
  color_hint: {
    recommended_preset: string;
    broll_shot_match_note: string;
    shadow_floor_guidance: string;
    halation_guidance: string;
  };
  rendered_video_uri?: string | null;
  rendered_video_url?: string | null;
  transition_contact_sheet_uri?: string | null;
  transition_contact_sheet_url?: string | null;
  critic_score: number;
  critic_summary: string;
  model_used: string;
  created_at: string;
}

export interface CreativeEditPlansResponse {
  project_id: string;
  song_id: string;
  has_drama_map: boolean;
  handoff_markers: BrollHandoffMarker[];
  plans: CreativeEditPlan[];
  styles: Record<string, { label: string; description: string; default_search: string }>;
  tools: { tool: string; kind: string; description: string; max_duration_s?: number }[];
}

export interface CreativeEditConceptLiveExample {
  plan_id: string;
  style_name: string;
  is_isolated_demo: boolean;
  rendered_video_url?: string | null;
  snippet_url?: string | null;
  snippet_start_s?: number;
  snippet_end_s?: number;
  snippet_duration_s?: number;
  transition_contact_sheet_url?: string | null;
  critic_score?: number;
  timestamps: {
    start_s: number;
    end_s: number;
    clips: string[];
    rationale: string;
  }[];
}

export interface CreativeEditConceptItem {
  tool: string;
  label: string;
  category: string;
  kind: "programmatic" | "genai_opt_in";
  supports_demo: boolean;
  max_duration_s?: number;
  description: string;
  best_used_for: string;
  default_params?: Record<string, unknown>;
  demo_plan?: CreativeEditPlan | null;
  live_examples: CreativeEditConceptLiveExample[];
}

export interface CreativeEditCatalogResponse {
  project_id: string;
  concepts: CreativeEditConceptItem[];
  camera_rhythm_effects: EffectRecipeItem[];
  reference_concepts: BrainSummary["references"];
  brain_rules: BrainRule[];
  proposals: ProcessImprovementProposal[];
}

export interface TimelineClipItem {
  clip_uid: string;
  name: string;
  filename: string;
  lane: number;
  timeline_start_ms: number;
  timeline_end_ms: number;
  source_in_ms: number;
  is_still: boolean;
  matched_clip_id?: string | null;
  raw_uri?: string | null;
  proxy_uri?: string | null;
  role: string;
  scale_x: number;
  scale_y: number;
  pos_x: number;
  pos_y: number;
  crop_top_pct: number;
  crop_bottom_pct: number;
  crop_left_pct: number;
  crop_right_pct: number;
  blend_mode: "normal" | "screen" | "lighten" | "add" | "multiply";
  opacity: number;
  speed_factor: number;
  matte_mode: "none" | "rvm_person" | "luma_stars";
  matte_tier?: "auto" | "tier1_rvm_resnet50" | "tier2_isnet_fused";
  owner_node?: DagNodeId;
  grade_black_floor_override?: number | null;
  grade_gamma_override?: number | null;
  replaced_by_set_uri?: string | null;
  source_tc_offset_ms?: number;
  fade_in_ms: number;
  fade_out_ms: number;
  enabled: boolean;
  notes: string;
}

export type GapClassification = "FIXABLE_NOW" | "TOOL_CEILING" | "TASTE_LOCKED";

export interface DefectGateItem {
  gate_id: string;
  label: string;
  passed: boolean;
  measured: string;
  threshold: string;
  evidence_timestamp_s?: number | null;
}

export interface GapToTenItem {
  gap_id: string;
  classification: GapClassification;
  target_node: DagNodeId;
  timestamp_s?: number | null;
  clip_uid?: string | null;
  description: string;
  fix_action: string;
  missing_capability: string;
}

export interface CrossNodeWorkOrderItem {
  order_id: string;
  pass_index: number;
  from_node: DagNodeId;
  to_node: DagNodeId;
  clip_uid?: string | null;
  timestamp_s?: number | null;
  defect_summary: string;
  directive: string;
  params_patch: Record<string, unknown>;
  status: "dispatched" | "applied" | "verified" | "ceiling_hit";
  artifact_uri?: string | null;
  artifact_url?: string | null;
  result_note: string;
  created_at: string;
}

export interface CrewCaptainSignOffItem {
  node_id: DagNodeId;
  captain_title: string;
  status: "passed" | "converged" | "ceiling_hit" | "taste_locked" | "failed" | "skipped";
  score: number;
  engine_used: string;
  binary_gates: DefectGateItem[];
  gaps_to_ten: GapToTenItem[];
  evidence_uris: Record<string, string>;
  evidence_urls?: Record<string, string>;
  summary: string;
}

export interface SegmentCrewConvergenceReportItem {
  report_id: string;
  passes_run: number;
  converged: boolean;
  stop_reason:
    | "all_gates_passed_converged"
    | "tool_ceiling_reached"
    | "taste_locked_ready_for_human"
    | "max_passes_reached";
  final_score: number;
  watched_full_video: boolean;
  score_trajectory: number[];
  captain_signoffs: CrewCaptainSignOffItem[];
  work_orders: CrossNodeWorkOrderItem[];
  binary_gates: DefectGateItem[];
  gaps_to_ten: GapToTenItem[];
  grand_critic_summary: string;
  created_at: string;
}

export interface TimelineTransitionItem {
  transition_uid: string;
  original_name: string;
  upgrade_style: "original_dissolve" | "luma_dissolve" | "film_flash_bw" | "whip_pan" | "hard_cut";
  lane: number;
  timeline_start_ms: number;
  duration_ms: number;
  notes: string;
}

export interface TimelineTitleItem {
  title_uid: string;
  lane: number;
  timeline_start_ms: number;
  timeline_end_ms: number;
  text: string;
  style: "hero_yellow" | "subtitle_yellow";
  enabled: boolean;
}

export interface TimelineSegmentRenderItem {
  render_id: string;
  label: string;
  start_ms: number;
  end_ms: number;
  grade_mode: "bw_cinema_high_contrast" | "french_nocturne_35mm" | "raw";
  rebuilt_video_uri?: string | null;
  rebuilt_video_url?: string | null;
  before_after_sheet_uri?: string | null;
  before_after_sheet_url?: string | null;
  original_slice_url?: string | null;
  critic_score: number;
  critic_summary: string;
  issues: string[];
  crew_report?: SegmentCrewConvergenceReportItem | null;
  created_at: string;
}

export type DifferentiationLevelId =
  | "L0_replica"
  | "L1_cinema_polish"
  | "L2_vfx_showdown"
  | "L3_kinetic_rhythm"
  | "L4_blender_3d_suite"
  | "L5_director_reimagine";

export interface SpendLedgerItem {
  entry_id: string;
  model: string;
  purpose: string;
  estimated_gbp: number;
  artifact_uri?: string | null;
  created_at: string;
}

export interface VFXCandidateItem {
  candidate_id: string;
  set_piece_id: string;
  title: string;
  technique: string;
  engine_used: string;
  video_uri?: string | null;
  video_url?: string | null;
  contact_sheet_uri?: string | null;
  contact_sheet_url?: string | null;
  critic_score: number;
  critic_summary: string;
  selected_for_top3: boolean;
  is_winner: boolean;
  params: Record<string, unknown>;
}

export interface VFXSetPieceShowdownItem {
  set_piece_id: string;
  title: string;
  window_start_s: number;
  window_end_s: number;
  description: string;
  total_internal_candidates: number;
  top3: VFXCandidateItem[];
  winner_candidate_id?: string | null;
}

export interface BlenderSetShowcaseItem {
  set_id: string;
  label: string;
  description: string;
  negative_space_design: string;
  flythrough_video_uri?: string | null;
  flythrough_video_url?: string | null;
  composited_tex_video_uri?: string | null;
  composited_tex_video_url?: string | null;
  still_plate_uri?: string | null;
  still_plate_url?: string | null;
  proof_sheet_uri?: string | null;
  proof_sheet_url?: string | null;
  critic_score: number;
  critic_summary: string;
  engine_used: string;
}

export interface LadderChapterRenderItem {
  chapter_id: string;
  label: string;
  start_s: number;
  end_s: number;
  render_id: string;
  video_uri?: string | null;
  video_url?: string | null;
  sheet_uri?: string | null;
  sheet_url?: string | null;
  score: number;
  summary: string;
}

export interface LadderLevelArtifactItem {
  level: DifferentiationLevelId;
  title: string;
  description: string;
  status: "ready" | "rendering" | "planned";
  full_video_uri?: string | null;
  full_video_url?: string | null;
  preview_sheet_uri?: string | null;
  preview_sheet_url?: string | null;
  chapter_renders: LadderChapterRenderItem[];
  critic_score: number;
  summary: string;
  updated_at: string;
}

export interface DifferentiationLadderData {
  project_id: string;
  budget_cap_gbp: number;
  total_spent_gbp: number;
  spend_ledger: SpendLedgerItem[];
  levels: LadderLevelArtifactItem[];
  vfx_showdowns: VFXSetPieceShowdownItem[];
  blender_l4_suite: BlenderSetShowcaseItem[];
  updated_at: string;
}

export interface OCCTimelineData {
  timeline_id: string;
  project_id: string;
  name: string;
  fps: number;
  width: number;
  height: number;
  duration_ms: number;
  total_clips: number;
  resolved_clips: number;
  unresolved_filenames: string[];
  source_fcpxml_uri?: string | null;
  reference_video_uri?: string | null;
  reference_video_url?: string | null;
  default_grade_mode: "bw_cinema_high_contrast" | "french_nocturne_35mm" | "raw";
  clips: TimelineClipItem[];
  transitions: TimelineTransitionItem[];
  titles: TimelineTitleItem[];
  segment_renders: TimelineSegmentRenderItem[];
  updated_at: string;
}

export interface LineageStageArtifact {
  stage_id: "stg_raw_assembly" | "int_vfx_foundry" | "int_color_di" | "mart_captions_qc" | "mart_blind_critic";
  node_owner: string;
  title: string;
  upstream_stage?: string | null;
  status: "passed" | "retried" | "failed";
  frame_uri?: string | null;
  frame_url?: string | null;
  video_uri?: string | null;
  video_url?: string | null;
  duration_s: number;
  contract_assertions: string[];
  metrics: Record<string, unknown>;
  handoff_note: string;
}

export interface CriticIterationAttempt {
  attempt: number;
  blind_artistic_score: number;
  kept_as_contender?: boolean;
  defects_found: string[];
  artistic_verdict: string;
  tech_post_mortem: string;
  captain_adjustment_applied: string;
  frame_uri?: string | null;
  frame_url?: string | null;
  video_uri?: string | null;
  video_url?: string | null;
}

export interface ShotLineageRun {
  shot_id: string;
  project_id: string;
  label: string;
  window_start_s: number;
  window_end_s: number;
  updated_at: string;
  stages: LineageStageArtifact[];
  critic_loop: CriticIterationAttempt[];
  final_score: number;
  best_attempt?: number;
  kept_attempts?: number[];
  score_trajectory?: number[];
  plateau_reason?: string;
  final_video_uri?: string | null;
  final_video_url?: string | null;
  proof_strip_uri?: string | null;
  proof_strip_url?: string | null;
}

export interface MacroDagLayer {
  layer_id: string;
  title: string;
  dbt_kind: "source" | "staging" | "intermediate" | "mart";
  nodes: { id: string; label: string; role: string }[];
}

export interface ConstitutionRule {
  rule_id: string;
  title: string;
  summary: string;
  directive: string;
}

export interface DepartmentToolItem {
  name: string;
  kind: string;
  status: "active" | "needs_upgrade" | "deprecated";
  summary: string;
  file_path: string;
}

export interface CaptainRunDebrief {
  run_status: "clean" | "friction" | "audited" | "idle";
  updated_at: string;
  how_we_got_here: string;
  winning_take_summary: string;
  genai_justification: string;
}

export interface PeerHandoffRequest {
  handoff_id: string;
  from_node: string;
  to_node: string;
  request: string;
  status: "open" | "agreed" | "blocked";
  response: string;
  agreed_contract: string;
  updated_at: string;
}

export interface DirectorFeedbackItem {
  item_id: string;
  text: string;
  category: "upgrade" | "architecture" | "creative" | "clarity";
  status: "open" | "approved" | "parked" | "pushed_back" | "completed";
  director_note: string;
  resolution_summary: string;
  updated_at: string;
}

export interface StudioBrief {
  brief_id: string;
  project_id: string;
  shot_id: string;
  title: string;
  director_raw_input: string;
  creative_intent: string;
  visual_reality: string;
  do_not_do: string[];
  timing_and_motion: string;
  department_briefs: Record<string, string>;
  blind_critic_rubric: string;
  pm_clarifying_note: string;
  status: "draft" | "approved" | "dispatched";
  last_execution_name?: string;
  last_dispatched_at?: string;
  last_job_uri?: string;
  updated_at: string;
}

export interface StudioActivityEvent {
  ts: string;
  phase: string;
  node_id: string;
  message: string;
  level: string;
}

export interface StudioLiveActivity {
  status: "idle" | "running" | "succeeded" | "failed";
  active_phase: string;
  active_detail: string;
  active_node_id: string;
  execution_name: string;
  started_at: string;
  updated_at: string;
  events: StudioActivityEvent[];
}

export interface DetectedTrainingEffect {
  effect_id: string;
  name: string;
  start_s: number;
  end_s: number;
  summary: string;
  how_hollywood_built_it: string;
  required_captains: string[];
  footage_needed: string;
  difficulty: "starter" | "intermediate" | "advanced";
  slice_video_uri?: string;
  slice_video_url?: string | null;
}

export interface TrainingReferenceItem {
  ref_id: string;
  source_kind: "url" | "upload" | "scene_description";
  source_url: string;
  title: string;
  raw_description: string;
  video_uri: string;
  video_url?: string | null;
  media_kind: "video" | "image" | "text";
  duration_s: number;
  effects: DetectedTrainingEffect[];
  created_at: string;
}

export interface TrainingPracticeAttemptItem {
  attempt_num: number;
  status: "queued" | "running" | "completed" | "failed";
  progress_pct?: number;
  stage_label?: string;
  execution_name: string;
  lane_split: Record<string, string>;
  python_recipe_code: string;
  captain_notes: string;
  output_video_uri: string;
  output_video_url?: string | null;
  error_message: string;
  director_feedback: string;
  elapsed_s: number;
  created_at: string;
  updated_at: string;
}

export interface TrainingSessionItem {
  session_id: string;
  layer_id: "layer2_vfx" | "layer1_assembly" | "layer3_color" | "layer4_captions";
  ref_id: string;
  effect_id: string;
  effect_name: string;
  effect_brief: string;
  reference_slice_uri: string;
  reference_slice_url?: string | null;
  required_captains: string[];
  selected_clip_ids: string[];
  selected_clip_labels: string[];
  selected_clip_uris: string[];
  catalog_gap_note: string;
  attempts: TrainingPracticeAttemptItem[];
  status: "planning" | "rendering" | "review" | "graduated" | "parked_for_upgrade";
  pipeline_sync_receipts?: string[];
  created_at: string;
  updated_at: string;
}

export interface MasteredEffectItem {
  catalog_effect_id: string;
  name: string;
  layer_id: string;
  category: string;
  summary: string;
  how_hollywood_built_it: string;
  required_captains: string[];
  clips_needed: string;
  reference_slice_uri: string;
  reference_slice_url?: string | null;
  winning_demo_uri: string;
  winning_demo_url?: string | null;
  reusable_python_code: string;
  taste_notes: string[];
  graduated_at: string;
}

export interface TrainingDiscussionMessageItem {
  msg_id: string;
  role: "director" | "squad";
  text: string;
  ready_now?: string[];
  needs_prep?: string[];
  recommended_first_tests?: string[];
  recommended_test_targets?: { ref_id: string; effect_id: string; label: string }[];
  suggested_upgrades?: { node_id: string; text: string }[];
  created_at: string;
}

export interface TrainingRoomStateResponse {
  references: TrainingReferenceItem[];
  sessions: TrainingSessionItem[];
  mastered_effects: MasteredEffectItem[];
  discussion_history?: TrainingDiscussionMessageItem[];
  updated_at: string;
}

export interface StudioSprintStatus {
  has_execution: boolean;
  execution_name: string;
  region?: string;
  state: "idle" | "running" | "succeeded" | "failed" | "unknown";
  started_at?: string;
  completed_at?: string;
  running_count?: number;
  succeeded_count?: number;
  failed_count?: number;
  message?: string;
  dispatched_at?: string;
  undeployed_captain_files?: string[];
  activity?: StudioLiveActivity;
}

export interface ProvingGroundTestItem {
  test_id: string;
  suite?: string;
  node_id: string;
  title: string;
  brief?: string;
  status: "passed" | "failed";
  elapsed_s: number;
  captain_notes?: string;
  critic_score?: number;
  critic_verdict?: string;
  details: string;
  metrics?: Record<string, unknown>;
  proof_uri?: string | null;
  proof_url?: string | null;
  tested_at?: string;
}

export interface ProvingGroundResponse {
  suite_name?: string;
  updated_at?: string;
  elapsed_s?: number;
  passed_count: number;
  total_count: number;
  avg_critic_score?: number;
  workshop_manifest?: {
    vdbs?: Record<string, { uri: string; bytes?: number; source?: string }>;
    hdris?: Record<string, { uri: string; bytes?: number; source?: string }>;
    pbr_materials?: Record<string, Record<string, string>>;
  };
  tests: ProvingGroundTestItem[];
}

export interface StudioStandupReport {
  updated_at: string;
  total_handoffs: number;
  agreed_count: number;
  blocked_count: number;
  summary_lines: string[];
  handoffs: PeerHandoffRequest[];
}

export interface DepartmentProfile {
  node_id: string;
  captain_title: string;
  layer_id: string;
  layer_title: string;
  is_critic: boolean;
  mission: string;
  out_of_scope?: string;
  last_tech_check_date: string;
  tech_check_summary: string;
  tech_check_due?: boolean;
  tools_and_capabilities: DepartmentToolItem[];
  techniques: string[];
  principles_and_learnings: string[];
  last_run_debrief: CaptainRunDebrief;
  peer_handoffs_sent?: PeerHandoffRequest[];
  peer_handoff_contracts?: PeerHandoffRequest[];
  director_feedback?: DirectorFeedbackItem[];
  direct_instructions_from_director?: string[];
  feedback_for_director: string[];
  audit_summary: string;
  updated_at: string;
}

export interface StudioDepartmentsResponse {
  constitution: ConstitutionRule[];
  standup?: StudioStandupReport | null;
  departments: DepartmentProfile[];
}

export interface ProjectLineageResponse {
  project_id: string;
  architecture_version: string;
  updated_at: string;
  is_single_take_synthesized?: boolean;
  runs: ShotLineageRun[];
  macro_dag_layers: MacroDagLayer[];
}

export interface ProcessImprovementProposal {
  proposal_id: string;
  from_node: DagNodeId;
  target_scope: string;
  severity: "minor" | "high" | "architectural";
  project_id: string;
  observation: string;
  proposed_upgrade: string;
  rationale: string;
  status: "open" | "applied" | "dismissed";
  created_at: string;
  updated_at: string;
}

export type RuleScope = "one_off" | "brain_preference" | "hard_rule";

export interface BrainRule {
  rule_id: string;
  node_id: DagNodeId;
  scope: RuleScope;
  title: string;
  directive: string;
  param_overrides: Record<string, unknown>;
  source: string;
  project_id?: string | null;
  active: boolean;
  created_at: string;
  updated_at: string;
}

export interface ToolPolicyEntry {
  policy_id: string;
  node_id: DagNodeId;
  context_match: Record<string, unknown>;
  preferred_tool: string;
  default_params: Record<string, unknown>;
  reason: string;
  win_count: number;
  updated_at: string;
}

export interface NodeLearningEntry {
  learning_id: string;
  node_id: DagNodeId;
  project_id: string;
  category: string;
  summary: string;
  what_worked: string;
  what_clashed: string;
  created_at: string;
}

export interface NodeAttemptRecord {
  attempt: number;
  tool_name: string;
  params: Record<string, unknown>;
  passed: boolean;
  score: number;
  metrics: Record<string, unknown>;
  failure_reason: string;
  adjustment_made: string;
}

export interface ToolSwitchRecord {
  from_tool: string;
  to_tool: string;
  trigger_metric: string;
  reason: string;
  timestamp: string;
}

export interface CrossNodeConstraint {
  constraint_id: string;
  from_node: DagNodeId;
  to_node: DagNodeId;
  clash_type: string;
  directive: string;
  param_overrides: Record<string, unknown>;
  resolved: boolean;
  created_at: string;
}

export interface NodeQCReceipt {
  receipt_id: string;
  project_id: string;
  node_id: DagNodeId;
  node_version: number;
  node_kind: "operational" | "taste";
  status: "passed" | "auto_fixed" | "escalated_passed" | "failed";
  active_tool: string;
  retry_count: number;
  escalated: boolean;
  score: number;
  plain_english_summary: string;
  params_used: Record<string, unknown>;
  metrics: Record<string, unknown>;
  attempts: NodeAttemptRecord[];
  tool_switches: ToolSwitchRecord[];
  cross_node_constraints_applied: CrossNodeConstraint[];
  brain_influences: string[];
  translation_lessons: string[];
  evidence_uris: Record<string, string>;
  evidence_urls?: Record<string, string>;
  issues: string[];
  suggestions: string[];
  created_at: string;
}

export interface DagCompositeManifest {
  manifest_id: string;
  project_id: string;
  composite_version: number;
  node_versions: Record<string, number>;
  cross_node_constraints: CrossNodeConstraint[];
  repair_cycles_run: number;
  overall_passed: boolean;
  overall_score: number;
  overall_summary: string;
  final_clean_uri?: string | null;
  final_clean_url?: string | null;
  created_at: string;
}

export interface FeedbackDistillationEvent {
  distill_id: string;
  project_id: string;
  human_feedback: string;
  overall_rationale: string;
  directives: {
    node_id: DagNodeId;
    action_summary: string;
    param_updates: Record<string, unknown>;
    rule_title: string;
    rule_directive: string;
    scope: RuleScope;
  }[];
  rules_created: string[];
  reran_nodes: string[];
  resulting_composite_version?: number | null;
  brain_version_after: number;
  created_at: string;
}

export interface DagNodeEvidence {
  node_id: DagNodeId;
  label: string;
  node_kind: "operational" | "taste";
  active_version: number;
  versions: {
    version: number;
    label: string;
    passed: boolean;
    score: number;
    created_at: string;
    active: boolean;
  }[];
  receipt: NodeQCReceipt | null;
  brain_memory: {
    node_id: DagNodeId;
    rules: BrainRule[];
    ops_memory: ToolPolicyEntry[];
    learnings: NodeLearningEntry[];
  };
}

export interface DagEvidenceResponse {
  project_id: string;
  song_title: string;
  window_label: string;
  active_manifest: DagCompositeManifest;
  composite_history: DagCompositeManifest[];
  nodes: DagNodeEvidence[];
  distillation_history: FeedbackDistillationEvent[];
  process_proposals?: ProcessImprovementProposal[];
  engine_versions: {
    matte_engine: string;
    color_engine?: string;
    caption_engine: string;
  };
}

export interface BrainSummary {
  profile: {
    version: number;
    brand: string;
    artist: string;
    cut_pacing_preference: string;
    default_fade_out_ms: number;
    color_defaults: Record<string, unknown>;
    caption_defaults: Record<string, unknown>;
    taste_principles: string[];
    tex_slang_lexicon: string[];
    preferred_luts: Record<string, string>;
    updated_at: string;
  };
  lexicon: {
    phrase: string;
    target_stage: string;
    param_deltas: Record<string, unknown>;
    rationale: string;
  }[];
  references: {
    ref_id: string;
    category: string;
    title: string;
    why_occ_likes_it: string;
    source_type?: string;
    source_url?: string | null;
    conversation_context?: string;
    extracted_descriptors?: string[];
    structured_signals?: {
      palette_hex?: string[];
      lighting_notes?: string;
      framing_and_motion_notes?: string;
      edit_rhythm_notes?: string;
      tutorial_takeaways?: string[];
      color_targets?: Record<string, unknown>;
    };
    tags: string[];
    asset_url?: string | null;
  }[];
  tex_character_sheet?: {
    artist_name: string;
    brand: string;
    summary: string;
    appearance_and_wardrobe: string[];
    lighting_profile: string[];
    framing_and_eyeline_rules: string[];
    skin_tone_and_grading_notes: string[];
    reference_clip_ids: string[];
    keyframe_urls?: (string | null)[];
  } | null;
  saved_looks?: {
    look_id: string;
    name: string;
    description: string;
    source_ref_id?: string | null;
    rec709_cube_url?: string;
    slog3_cube_url?: string;
    created_at: string;
  }[];
  recent_feedback: {
    event_id: string;
    project_id: string;
    stage: string;
    winner_variant: string;
    human_note: string;
    translated_deltas: Record<string, unknown>;
    brain_version_after: number;
    created_at: string;
  }[];
}

export interface PassageShortlist {
  shortlist_id: string;
  song_id: string;
  passage_label: string;
  start_ms: number;
  end_ms: number;
  ranked_takes: {
    clip_id: string;
    filename: string;
    rank: number;
    status: string;
    composite_score: number;
    covered_ratio: number;
    shot_types: string[];
    performance_vibe?: string;
    lip_sync_score?: number;
    passage_clip_url?: string | null;
    is_green_screen: boolean;
    keyable: boolean;
    reach_for_rationale: string;
  }[];
}

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers || {}),
    },
    cache: "no-store",
  });
  if (!res.ok) {
    let msg = `API error ${res.status}`;
    try {
      const err = await res.json();
      msg = err.detail || msg;
    } catch {
      // ignore
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export interface CatalogSearchHit {
  clip_id: string;
  filename: string;
  relevance_score: number;
  why_it_fits: string;
  clip: FootageItem;
}

export interface CatalogSearchResponse {
  query: string;
  interpreted_brief: string;
  total_catalog_clips: number;
  hits: CatalogSearchHit[];
  suggested_followups: string[];
}

export interface CatalogStatsResponse {
  total_clips: number;
  rich_cataloged_clips: number;
  duplicates_merged: number;
  by_shoot: Record<string, number>;
  by_role: Record<string, number>;
  by_time_of_day: Record<string, number>;
  brain_rules: BrainRule[];
  proposals: ProcessImprovementProposal[];
}

export interface CaptainRosterItem {
  node_id: string;
  order: number;
  title: string;
  node_kind: "operational" | "taste" | "orchestrator";
  owns: string;
  primary_engine: string;
  tool_bench: string[];
  critic_model: string;
  reflection_model: string;
  active_rules_count: number;
  ops_policies_count: number;
  open_proposals_count: number;
  applied_proposals_count: number;
  rules_preview: string[];
}

export interface CaptainsRosterResponse {
  total_captains: number;
  routing_table: Record<string, { model: string; tier: string; purpose: string }>;
  captains: CaptainRosterItem[];
}

export interface CaptainReviewEntry {
  node_id: string;
  title: string;
  node_kind: "operational" | "taste" | "orchestrator";
  health_grade: string;
  what_is_working: string;
  biggest_bottleneck: string;
  proposed_upgrade: string;
  target_scope: string;
  severity: string;
  quick_win: boolean;
  proposal_id?: string | null;
  model_used: string;
}

export interface CaptainsReviewSessionResponse {
  session_id: string;
  project_id: string;
  model_used: string;
  generated_at: string;
  total_captains: number;
  reviews: CaptainReviewEntry[];
}

export const api = {
  health: () => apiFetch<{ status: string; project_id: string; flash_model: string }>("/api/health"),
  presets: () => apiFetch<PresetsResponse>("/api/presets"),
  songs: () => apiFetch<SongManifest[]>("/api/songs"),
  addReelWindow: (songId: string, label: string, spec: string, notes = "") =>
    apiFetch<SongManifest>(`/api/songs/${songId}/reel-windows`, {
      method: "POST",
      body: JSON.stringify({ label, spec, notes }),
    }),
  footage: (params?: { song_id?: string; shoot_id?: string }) => {
    const q = new URLSearchParams();
    if (params?.song_id) q.set("song_id", params.song_id);
    if (params?.shoot_id) q.set("shoot_id", params.shoot_id);
    const qs = q.toString() ? `?${q.toString()}` : "";
    return apiFetch<FootageItem[]>(`/api/footage${qs}`);
  },
  shortlist: (song_id: string, passage_spec: string, shoot_id?: string) =>
    apiFetch<PassageShortlist>("/api/shortlists", {
      method: "POST",
      body: JSON.stringify({ song_id, passage_spec, shoot_id }),
    }),
  projects: () => apiFetch<ProjectHead[]>("/api/projects"),
  projectDetail: (projectId: string) => apiFetch<ProjectDetail>(`/api/projects/${projectId}`),
  runProject: (payload: Record<string, unknown>) =>
    apiFetch<ProjectDetail>("/api/projects/run", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  rerunStage: (
    projectId: string,
    stage: string,
    params: Record<string, unknown>,
    cascade = false
  ) =>
    apiFetch<ProjectDetail>(`/api/projects/${projectId}/rerun/${stage}`, {
      method: "POST",
      body: JSON.stringify({ params, cascade }),
    }),
  activateVersion: (projectId: string, stage: string, version: number) =>
    apiFetch<ProjectDetail>(`/api/projects/${projectId}/activate/${stage}/${version}`, {
      method: "POST",
    }),
  composeDag: (
    projectId: string,
    payload: {
      clip_id?: string | null;
      set_id?: string | null;
      color_preset?: string | null;
      caption_style?: string | null;
      burn_captions?: boolean | null;
      fade_out_ms?: number | null;
      color_mood_note?: string;
    }
  ) =>
    apiFetch<ProjectDetail>(`/api/projects/${projectId}/compose`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  composeDagAsync: (
    projectId: string,
    payload: {
      clip_id?: string | null;
      set_id?: string | null;
      color_preset?: string | null;
      caption_style?: string | null;
      burn_captions?: boolean | null;
      fade_out_ms?: number | null;
      color_mood_note?: string;
    }
  ) =>
    apiFetch<BackgroundJobRecord>(`/api/projects/${projectId}/compose-async`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getJob: (jobId: string) => apiFetch<BackgroundJobRecord>(`/api/jobs/${encodeURIComponent(jobId)}`),
  generateBlender3DSet: (payload: { label: string; prompt: string; description?: string }) =>
    apiFetch<{ set_id: string; label: string; asset_url?: string | null }>("/api/sets/generate-3d", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  effects: () => apiFetch<EffectRecipeItem[]>("/api/effects"),
  applyEffect: (projectId: string, effect_id: string) =>
    apiFetch<ProjectDetail>(`/api/projects/${projectId}/apply-effect`, {
      method: "POST",
      body: JSON.stringify({ effect_id }),
    }),
  cleanJunkClips: () =>
    apiFetch<{ cleaned_count: number; cleaned_clip_ids: string[] }>("/api/footage/clean-junk", {
      method: "POST",
    }),
  freedomCharterFontUrl: () => `${API_BASE}/api/brain/fonts/freedom-charter/download`,
  freedomCharterSpecimenUrl: () => `${API_BASE}/api/brain/fonts/freedom-charter/specimen`,
  export1080p: (projectId: string) =>
    apiFetch<{ project_id: string; stage6_version: number; download_url: string; resolution: string }>(
      `/api/projects/${projectId}/export-1080p`,
      { method: "POST" }
    ),
  generateSet: (payload: {
    label: string;
    prompt: string;
    description?: string;
    subtle_motion?: boolean;
    light_wrap_strength?: number;
  }) =>
    apiFetch<{ set_id: string; label: string; asset_url?: string | null }>("/api/sets/generate", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  nodePreviews: (projectId: string) =>
    apiFetch<NodePreviewsResponse>(`/api/projects/${projectId}/node-previews`),
  uploadBrainReference: async (formData: FormData) => {
    const res = await fetch(`${API_BASE}/api/brain/references/upload`, {
      method: "POST",
      body: formData,
    });
    if (!res.ok) {
      throw new Error(`Upload failed (${res.status})`);
    }
    return res.json() as Promise<{ reference: BrainSummary["references"][number]; brain: BrainSummary }>;
  },
  addBrainReferenceUrl: (payload: {
    url: string;
    title?: string;
    why_occ_likes_it?: string;
    category?: string;
  }) =>
    apiFetch<{ reference: BrainSummary["references"][number]; brain: BrainSummary }>(
      "/api/brain/references/url",
      { method: "POST", body: JSON.stringify(payload) }
    ),
  importBrainChatDump: (raw_text: string, max_items = 12) =>
    apiFetch<{ imported_count: number; brain: BrainSummary }>("/api/brain/references/chat-import", {
      method: "POST",
      body: JSON.stringify({ raw_text, max_items }),
    }),
  saveBrainLook: (payload: {
    name: string;
    description?: string;
    project_id?: string | null;
    preset_name?: string | null;
  }) =>
    apiFetch<{ look: NonNullable<BrainSummary["saved_looks"]>[number]; brain: BrainSummary }>(
      "/api/brain/looks/save",
      { method: "POST", body: JSON.stringify(payload) }
    ),
  createLookFromReference: (refId: string) =>
    apiFetch<{ look: NonNullable<BrainSummary["saved_looks"]>[number]; brain: BrainSummary }>(
      `/api/brain/looks/from-reference/${refId}`,
      { method: "POST" }
    ),
  lutDownloadUrl: (presetOrLookId: string, format: "rec709" | "slog3" = "slog3") =>
    `${API_BASE}/api/brain/luts/${encodeURIComponent(presetOrLookId)}/download?format=${format}`,
  brain: () => apiFetch<BrainSummary>("/api/brain"),
  submitFeedback: (payload: {
    project_id: string;
    stage: string;
    winner_variant: "A" | "B" | "single";
    human_note: string;
    option_a_params?: Record<string, unknown>;
    option_b_params?: Record<string, unknown>;
  }) =>
    apiFetch<{ event: BrainSummary["recent_feedback"][number]; brain: BrainSummary }>(
      "/api/brain/feedback",
      {
        method: "POST",
        body: JSON.stringify(payload),
      }
    ),
  dagEvidence: (projectId: string) =>
    apiFetch<DagEvidenceResponse>(`/api/projects/${projectId}/dag/evidence`),
  swapDagNode: (projectId: string, node_id: DagNodeId, version: number) =>
    apiFetch<{ evidence: DagEvidenceResponse; project: ProjectDetail }>(
      `/api/projects/${projectId}/dag/swap-node`,
      { method: "POST", body: JSON.stringify({ node_id, version }) }
    ),
  distillFeedback: (
    projectId: string,
    payload: {
      human_feedback: string;
      default_scope?: RuleScope | null;
      auto_rerun?: boolean;
      annotated_frame_b64?: string | null;
      timestamp_sec?: number | null;
    }
  ) =>
    apiFetch<{
      event: FeedbackDistillationEvent;
      annotated_frame_url?: string | null;
      created_rules: BrainRule[];
      evidence: DagEvidenceResponse;
      project: ProjectDetail;
    }>(`/api/projects/${projectId}/feedback/distill`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  updateBrainRule: (
    ruleId: string,
    payload: { scope?: RuleScope; active?: boolean; project_id?: string | null }
  ) =>
    apiFetch<{ rule: BrainRule }>(`/api/brain/rules/${encodeURIComponent(ruleId)}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),
  deleteBrainRule: (ruleId: string) =>
    apiFetch<{ deleted: boolean; rule_id: string }>(
      `/api/brain/rules/${encodeURIComponent(ruleId)}`,
      { method: "DELETE" }
    ),
  createBrainRule: (payload: {
    node_id: DagNodeId;
    scope: RuleScope;
    title: string;
    directive: string;
    project_id?: string | null;
  }) =>
    apiFetch<{ rule: BrainRule }>("/api/brain/rules", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  listProposals: (status?: "open" | "applied" | "dismissed") =>
    apiFetch<{ proposals: ProcessImprovementProposal[] }>(
      `/api/brain/proposals${status ? `?status=${status}` : ""}`
    ),
  updateProposalStatus: (proposalId: string, status: "open" | "applied" | "dismissed") =>
    apiFetch<{ proposal: ProcessImprovementProposal }>(
      `/api/brain/proposals/${encodeURIComponent(proposalId)}`,
      { method: "PATCH", body: JSON.stringify({ status }) }
    ),
  searchCatalog: (query: string, top_k = 24, shoot_id?: string | null) =>
    apiFetch<CatalogSearchResponse>("/api/catalog/search", {
      method: "POST",
      body: JSON.stringify({ query, top_k, shoot_id: shoot_id || null }),
    }),
  catalogStats: () => apiFetch<CatalogStatsResponse>("/api/catalog/stats"),
  deleteFootage: (clipId: string) =>
    apiFetch<{ deleted: boolean; clip_id: string }>(
      `/api/footage/${encodeURIComponent(clipId)}`,
      { method: "DELETE" }
    ),
  captainsRoster: (projectId?: string | null) =>
    apiFetch<CaptainsRosterResponse>(
      `/api/captains/roster${projectId ? `?project_id=${encodeURIComponent(projectId)}` : ""}`
    ),
  runCaptainsReviewSession: (projectId?: string | null) =>
    apiFetch<CaptainsReviewSessionResponse>("/api/captains/review-session", {
      method: "POST",
      body: JSON.stringify({ project_id: projectId || "little_history_reel_3", persist_proposals: true }),
    }),
  getSongDramaMap: (songId: string) =>
    apiFetch<{ song_id: string; title: string; has_drama_map: boolean; drama_map: SongDramaMap | null }>(
      `/api/songs/${encodeURIComponent(songId)}/drama-map`
    ),
  computeSongDramaMap: (
    songId: string,
    payload?: { privacy_mode?: "vertex_private" | "acoustic_only"; force?: boolean }
  ) =>
    apiFetch<{ song_id: string; cached: boolean; drama_map: SongDramaMap }>(
      `/api/songs/${encodeURIComponent(songId)}/drama-map`,
      { method: "POST", body: JSON.stringify(payload || {}) }
    ),
  listCreativeEditPlans: (projectId: string) =>
    apiFetch<CreativeEditPlansResponse>(`/api/projects/${encodeURIComponent(projectId)}/creative-edit/plans`),
  creativeEditCatalog: (projectId: string) =>
    apiFetch<CreativeEditCatalogResponse>(`/api/projects/${encodeURIComponent(projectId)}/creative-edit/catalog`),
  demoCreativeEditTool: (
    projectId: string,
    payload: { tool: string; clip_id?: string | null; dispatch_cloud?: boolean; target_height?: number }
  ) =>
    apiFetch<{ plan: CreativeEditPlan; tool: string; dispatched: boolean; region: string; output: string }>(
      `/api/projects/${encodeURIComponent(projectId)}/creative-edit/demo-tool`,
      { method: "POST", body: JSON.stringify(payload) }
    ),
  createCreativeEditPlan: (
    projectId: string,
    payload: { style_name: string; brief?: string; allow_genai?: boolean }
  ) =>
    apiFetch<{ plan: CreativeEditPlan }>(`/api/projects/${encodeURIComponent(projectId)}/creative-edit/plan`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  importDavinciFcpxml: async (
    projectId: string,
    file: File,
    polishBrief: string,
    allowGenai = false
  ) => {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("polish_brief", polishBrief);
    fd.append("allow_genai", String(allowGenai));
    const res = await fetch(`${API_BASE}/api/projects/${encodeURIComponent(projectId)}/creative-edit/import-fcpxml`, {
      method: "POST",
      body: fd,
    });
    if (!res.ok) {
      let msg = `DaVinci FCPXML import failed (${res.status})`;
      try {
        const err = await res.json();
        msg = err.detail || msg;
      } catch {
        // ignore
      }
      throw new Error(msg);
    }
    return res.json() as Promise<{
      plan: CreativeEditPlan;
      import_summary: {
        timeline_name: string;
        total_video_clips: number;
        resolved_count: number;
        unresolved_filenames: string[];
        notes: string[];
      };
    }>;
  },
  renderCreativeEditCloud: (projectId: string, planId: string, targetHeight = 720) =>
    apiFetch<{ dispatched: boolean; region: string; plan_id: string; output: string }>(
      `/api/projects/${encodeURIComponent(projectId)}/creative-edit/render-cloud`,
      { method: "POST", body: JSON.stringify({ plan_id: planId, target_height: targetHeight }) }
    ),
  getProjectTimeline: (projectId: string) =>
    apiFetch<{ has_timeline: boolean; timeline: OCCTimelineData | null }>(
      `/api/projects/${encodeURIComponent(projectId)}/timeline`
    ),
  importTimelineFcpxml: async (projectId: string, file: File, referenceVideoUri = "") => {
    const fd = new FormData();
    fd.append("file", file);
    if (referenceVideoUri) fd.append("reference_video_uri", referenceVideoUri);
    const res = await fetch(`${API_BASE}/api/projects/${encodeURIComponent(projectId)}/timeline/import-fcpxml`, {
      method: "POST",
      body: fd,
    });
    if (!res.ok) {
      let msg = `Timeline import failed (${res.status})`;
      try {
        const err = await res.json();
        msg = err.detail || msg;
      } catch {
        // ignore
      }
      throw new Error(msg);
    }
    return res.json() as Promise<{ timeline: OCCTimelineData }>;
  },
  patchTimelineClip: (projectId: string, clipUid: string, payload: Record<string, unknown>) =>
    apiFetch<{ timeline: OCCTimelineData }>(
      `/api/projects/${encodeURIComponent(projectId)}/timeline/clips/${encodeURIComponent(clipUid)}`,
      { method: "PATCH", body: JSON.stringify(payload) }
    ),
  patchTimelineTransition: (projectId: string, transitionUid: string, payload: Record<string, unknown>) =>
    apiFetch<{ timeline: OCCTimelineData }>(
      `/api/projects/${encodeURIComponent(projectId)}/timeline/transitions/${encodeURIComponent(transitionUid)}`,
      { method: "PATCH", body: JSON.stringify(payload) }
    ),
  patchTimelineTitle: (projectId: string, titleUid: string, payload: Record<string, unknown>) =>
    apiFetch<{ timeline: OCCTimelineData }>(
      `/api/projects/${encodeURIComponent(projectId)}/timeline/titles/${encodeURIComponent(titleUid)}`,
      { method: "PATCH", body: JSON.stringify(payload) }
    ),
  timelineBlockFeedback: (
    projectId: string,
    payload: { human_note: string; clip_uid?: string | null; transition_uid?: string | null; title_uid?: string | null }
  ) =>
    apiFetch<{
      timeline: OCCTimelineData;
      action_summary: string;
      recommended_segment_start_s: number;
      recommended_segment_end_s: number;
    }>(`/api/projects/${encodeURIComponent(projectId)}/timeline/block-feedback`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  renderTimelineSegmentCloud: (
    projectId: string,
    payload: {
      start_s: number;
      end_s: number;
      label: string;
      grade_mode?: string;
      target_height?: number;
      max_passes?: number;
    }
  ) =>
    apiFetch<{ dispatched: boolean; region: string; label: string; output: string }>(
      `/api/projects/${encodeURIComponent(projectId)}/timeline/render-segment`,
      { method: "POST", body: JSON.stringify(payload) }
    ),
  getProjectLadder: (projectId: string) =>
    apiFetch<{ ladder: DifferentiationLadderData }>(`/api/projects/${encodeURIComponent(projectId)}/ladder`),
  pickShowdownWinner: (
    projectId: string,
    payload: { set_piece_id: string; candidate_id: string; human_note?: string }
  ) =>
    apiFetch<{ picked: boolean; winner_title: string; rule_id: string; ladder: DifferentiationLadderData }>(
      `/api/projects/${encodeURIComponent(projectId)}/ladder/pick-winner`,
      { method: "POST", body: JSON.stringify(payload) }
    ),
  getVfxFoundry: (projectId: string) =>
    apiFetch<VfxFoundryResponse>(`/api/projects/${encodeURIComponent(projectId)}/vfx-foundry`),
  getLineage: (projectId: string) =>
    apiFetch<ProjectLineageResponse>(`/api/projects/${encodeURIComponent(projectId)}/lineage`),
  getStudioDepartments: () =>
    apiFetch<StudioDepartmentsResponse>("/api/studio/constitution-and-departments"),
  getActiveBrief: (projectId: string) =>
    apiFetch<{ brief: StudioBrief | null }>(`/api/projects/${encodeURIComponent(projectId)}/brief`),
  draftBriefWithPM: (projectId: string, payload: { shot_id?: string; director_raw_input: string }) =>
    apiFetch<{ brief: StudioBrief }>(`/api/projects/${encodeURIComponent(projectId)}/brief/draft`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  updateActiveBrief: (projectId: string, payload: Partial<StudioBrief>) =>
    apiFetch<{ brief: StudioBrief }>(`/api/projects/${encodeURIComponent(projectId)}/brief`, {
      method: "PUT",
      body: JSON.stringify(payload),
    }),
  runStudioSprint: (
    projectId: string,
    payload?: { max_critic_passes?: number; max_previz_passes?: number; min_splice_score?: number }
  ) =>
    apiFetch<{
      dispatched: boolean;
      auto_deploying?: boolean;
      execution_name: string;
      region: string;
      job_uri: string;
      undeployed_captain_files: string[];
      brief: StudioBrief;
    }>(`/api/projects/${encodeURIComponent(projectId)}/brief/run-sprint`, {
      method: "POST",
      body: JSON.stringify(payload || {}),
    }),
  getStudioSprintStatus: (projectId: string) =>
    apiFetch<StudioSprintStatus>(`/api/projects/${encodeURIComponent(projectId)}/brief/sprint-status`),
  getStudioLiveActivity: () =>
    apiFetch<StudioLiveActivity>("/api/studio/live-activity"),
  getTrainingState: () =>
    apiFetch<TrainingRoomStateResponse>("/api/training/state"),
  ingestTrainingUrls: (payload: { urls: string[]; browser_cookies?: string; director_note?: string }) =>
    apiFetch<{
      started?: boolean;
      queued_count?: number;
      skipped_count?: number;
      rss_cap_warning?: string;
      added: TrainingReferenceItem[];
      errors: { url: string; error: string }[];
      state: TrainingRoomStateResponse;
    }>(
      "/api/training/ingest-urls",
      { method: "POST", body: JSON.stringify(payload) }
    ),
  ingestTrainingUpload: async (file: File, directorNote = "") => {
    const fd = new FormData();
    fd.append("file", file);
    const qs = directorNote.trim() ? `?director_note=${encodeURIComponent(directorNote.trim())}` : "";
    const res = await fetch(`${API_BASE}/api/training/ingest-upload${qs}`, {
      method: "POST",
      body: fd,
    });
    if (!res.ok) {
      const txt = await res.text();
      throw new Error(txt || `Upload failed (${res.status})`);
    }
    return res.json() as Promise<{ reference: TrainingReferenceItem; state: TrainingRoomStateResponse }>;
  },
  ingestTrainingScene: (description: string) =>
    apiFetch<{ reference: TrainingReferenceItem; state: TrainingRoomStateResponse }>("/api/training/ingest-scene", {
      method: "POST",
      body: JSON.stringify({ description }),
    }),
  matchSpokenTrainingEffect: (refId: string, spokenText: string) =>
    apiFetch<{ effect_id: string; effect_name: string; extra_direction: string }>("/api/training/match-spoken-effect", {
      method: "POST",
      body: JSON.stringify({ ref_id: refId, spoken_text: spokenText }),
    }),
  startOrIterateTrainingPractice: (payload: {
    ref_id?: string;
    effect_id?: string;
    session_id?: string;
    layer_id?: string;
    director_note?: string;
    override_clip_ids?: string[];
  }) =>
    apiFetch<{ session: TrainingSessionItem; execution_name: string; state: TrainingRoomStateResponse }>(
      "/api/training/practice",
      { method: "POST", body: JSON.stringify(payload) }
    ),
  graduateTrainingEffect: (
    sessionId: string,
    payload: { attempt_num?: number; taste_note?: string; category?: string }
  ) =>
    apiFetch<{ graduated: boolean; effect: MasteredEffectItem; pipeline_sync_receipts?: string[]; state: TrainingRoomStateResponse }>(
      `/api/training/sessions/${encodeURIComponent(sessionId)}/graduate`,
      { method: "POST", body: JSON.stringify(payload) }
    ),
  parkTrainingGap: (sessionId: string, payload: { director_feedback: string }) =>
    apiFetch<{ parked: boolean; diagnosis: string; pipeline_sync_receipts: string[]; state: TrainingRoomStateResponse }>(
      `/api/training/sessions/${encodeURIComponent(sessionId)}/park-gap`,
      { method: "POST", body: JSON.stringify(payload) }
    ),
  discussTrainingWithSquad: (payload: {
    message: string;
    layer_id?: string;
    queue_suggested_upgrades?: boolean;
  }) =>
    apiFetch<{
      director_message: TrainingDiscussionMessageItem;
      squad_message: TrainingDiscussionMessageItem;
      queued_receipts: string[];
      state: TrainingRoomStateResponse;
    }>("/api/training/discuss", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  queueTrainingUpgrades: (payload: {
    upgrades: { node_id: string; text: string }[];
    director_note?: string;
  }) =>
    apiFetch<{ queued_receipts: string[]; count: number }>("/api/training/queue-upgrades", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  launchTrainingPracticeBatch: (payload: {
    targets: { ref_id: string; effect_id: string; label?: string }[];
    layer_id?: string;
    director_note?: string;
  }) =>
    apiFetch<{
      launched: { session: TrainingSessionItem; execution_name: string; job_uri: string }[];
      errors: { ref_id: string; effect_id: string; label: string; error: string }[];
      launched_count: number;
      state: TrainingRoomStateResponse;
    }>("/api/training/practice-batch", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getStudioProvingGround: () =>
    apiFetch<ProvingGroundResponse>("/api/studio/proving-ground"),
  runDepartmentAudit: (nodeId?: string) =>
    apiFetch<{ audited_count: number; constitution: ConstitutionRule[]; standup?: StudioStandupReport | null; departments?: DepartmentProfile[]; profile?: DepartmentProfile }>(
      "/api/studio/departments/audit",
      { method: "POST", body: JSON.stringify(nodeId ? { node_id: nodeId } : {}) }
    ),
  runCaptainsStandup: () =>
    apiFetch<StudioStandupReport>("/api/studio/standup", { method: "POST" }),
  decideDirectorFeedback: (
    nodeId: string,
    itemId: string,
    payload: { status: "approved" | "parked" | "pushed_back" | "open"; director_note?: string }
  ) =>
    apiFetch<{ profile: DepartmentProfile }>(
      `/api/studio/departments/${encodeURIComponent(nodeId)}/feedback/${encodeURIComponent(itemId)}/decide`,
      { method: "POST", body: JSON.stringify(payload) }
    ),
  instructCaptain: (nodeId: string, instruction: string) =>
    apiFetch<{ reply: string; profile: DepartmentProfile }>(
      `/api/studio/departments/${encodeURIComponent(nodeId)}/instruct`,
      { method: "POST", body: JSON.stringify({ instruction }) }
    ),
  executeCaptainWorkOrders: (nodeId: string) =>
    apiFetch<{ node_id: string; executed: number; applied_edits: string[]; rejected_edits: string[]; profile: DepartmentProfile }>(
      `/api/studio/departments/${encodeURIComponent(nodeId)}/execute-work-orders`,
      { method: "POST" }
    ),
  executeAllApprovedWorkOrders: () =>
    apiFetch<{ total_executed: number; captains_run: number; errors?: Record<string, string>; results: { node_id: string; captain_title?: string; executed: number; applied_edits: string[]; rejected_edits: string[] }[] }>(
      "/api/studio/work-orders/execute-all",
      { method: "POST" }
    ),
  selectLineagePass: (projectId: string, shotId: string, attempt: number) =>
    apiFetch<ProjectLineageResponse>(
      `/api/projects/${encodeURIComponent(projectId)}/lineage/${encodeURIComponent(shotId)}/select-pass`,
      { method: "POST", body: JSON.stringify({ attempt }) }
    ),
  calibrateBlindCritic: (
    projectId: string,
    shotId: string,
    payload: { attempt: number; director_score: number; director_note: string }
  ) =>
    apiFetch<{
      calibrated: boolean;
      shot_id: string;
      attempt: number;
      old_score: number;
      director_score: number;
      learned_principle: string;
      critic_ack: string;
    }>(`/api/projects/${encodeURIComponent(projectId)}/lineage/${encodeURIComponent(shotId)}/calibrate-critic`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  dispatchLadderCloud: (
    projectId: string,
    payload: { mode: "overnight_chapters" | "full_master" | "vfx_showdown"; target_height?: number }
  ) =>
    apiFetch<{ dispatched: boolean; mode: string; region: string; output: string }>(
      `/api/projects/${encodeURIComponent(projectId)}/ladder/dispatch`,
      { method: "POST", body: JSON.stringify(payload) }
    ),
  transcribeVoice: async (audioBlob: Blob) => {
    const fd = new FormData();
    const ext = audioBlob.type.includes("mp4") ? "m4a" : "webm";
    fd.append("audio", audioBlob, `voice_feedback.${ext}`);
    const res = await fetch(`${API_BASE}/api/transcribe-voice`, {
      method: "POST",
      body: fd,
    });
    if (!res.ok) {
      let msg = `Voice transcription failed (${res.status})`;
      try {
        const err = await res.json();
        msg = err.detail || msg;
      } catch {
        // ignore
      }
      throw new Error(msg);
    }
    return res.json() as Promise<{ text: string; duration_s: number; engine?: string }>;
  },
};
