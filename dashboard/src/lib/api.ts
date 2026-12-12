export const API_BASE =
  process.env.NEXT_PUBLIC_API_BASE || "http://localhost:8000";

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

export interface ColorPreviewOption {
  preset_name: string;
  label: string;
  description: string;
  preview_url: string;
  active: boolean;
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
    color_preset: string;
    color_label: string;
    caption_style: string;
    burn_captions: boolean;
    caption_label: string;
    fade_out_ms: number;
  };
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
    tags: string[];
    asset_url?: string | null;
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
  nodePreviews: (projectId: string) =>
    apiFetch<NodePreviewsResponse>(`/api/projects/${projectId}/node-previews`),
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
};
