"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  ArrowRight,
  Clapperboard,
  Download,
  Film,
  GraduationCap,
  Layers,
  Loader2,
  Network,
  Play,
  Plus,
  Scissors,
  Sparkles,
  Users,
  X,
} from "lucide-react";
import {
  api,
  BrainSummary,
  DagEvidenceResponse,
  EffectRecipeItem,
  FootageItem,
  mediaUrl,
  NodePreviewsResponse,
  PresetsResponse,
  ProjectDetail,
  ProjectHead,
  SongManifest,
} from "@/lib/api";
import { ABVideoPlayer } from "@/components/ABVideoPlayer";
import { ComposePayload, DagNodeKey, DagRecipeBar } from "@/components/DagRecipeBar";
import { NodeGalleryPanel } from "@/components/NodeGalleryPanel";
import { InteractiveTimelinePanel } from "@/components/InteractiveTimelinePanel";
import { SprintReviewStudio } from "@/components/SprintReviewStudio";
import { PipelineRoom } from "@/components/PipelineRoom";
import { TrainingRoom } from "@/components/TrainingRoom";
import { DepartmentId, DepartmentsRoom } from "@/components/DepartmentsRoom";

type StudioRoom = "studio" | "pipeline" | "training" | "departments";

function isMultiClipProject(projectId: string | null): boolean {
  return projectId === "little_history_reel_3";
}

function projectFormatLabel(p: ProjectHead): string {
  if (isMultiClipProject(p.project_id)) return "3-Min Video";
  const dur = Math.max(1, Math.round((p.window_end_ms - p.window_start_ms) / 1000));
  return `${dur}s Reel`;
}

export default function StudioPage() {
  const [room, setRoom] = useState<StudioRoom>("studio");
  const [studioMode, setStudioMode] = useState<"watch" | "timeline">("watch");
  const [pipelineNodeId, setPipelineNodeId] = useState<string | undefined>(undefined);
  const [activeDept, setActiveDept] = useState<DepartmentId>("vfx_foundry");

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [exportBanner, setExportBanner] = useState<{ url: string; label: string } | null>(null);

  const [songs, setSongs] = useState<SongManifest[]>([]);
  const [footage, setFootage] = useState<FootageItem[]>([]);
  const [projects, setProjects] = useState<ProjectHead[]>([]);
  const [presets, setPresets] = useState<PresetsResponse | null>(null);
  const [brain, setBrain] = useState<BrainSummary | null>(null);
  const [selectedProjectId, setSelectedProjectId] = useState<string | null>(null);
  const [projectDetail, setProjectDetail] = useState<ProjectDetail | null>(null);
  const [nodePreviews, setNodePreviews] = useState<NodePreviewsResponse | null>(null);
  const [dagEvidence, setDagEvidence] = useState<DagEvidenceResponse | null>(null);
  const [loadingEvidence, setLoadingEvidence] = useState(false);

  const [focusedNode, setFocusedNode] = useState<DagNodeKey>("set_background");
  const [composingLabel, setComposingLabel] = useState<string | null>(null);
  const [jobProgressPct, setJobProgressPct] = useState<number>(0);
  const [exporting1080p, setExporting1080p] = useState(false);

  // Unified "+ New Video" modal (Auto-Assemble from Clips OR Polish Existing Cut)
  const [showNewModal, setShowNewModal] = useState(false);
  const [newMode, setNewMode] = useState<"from_clips" | "polish_cut">("from_clips");
  const [newSongId, setNewSongId] = useState("");
  const [newWindow, setNewWindow] = useState("");
  const [newPrompt, setNewPrompt] = useState(
    "Gritty 2am East London cinema vibe, moody monochrome/nocturne contrast, beat-locked cuts, crisp typography"
  );
  const [newColorA, setNewColorA] = useState("french_nocturne_35mm");
  const [newFadeOut, setNewFadeOut] = useState(1200);
  const [runningEdit, setRunningEdit] = useState(false);

  const bootedRef = useRef(false);
  const activePidRef = useRef<string | null>(null);

  const refreshProjectAndPreviews = useCallback(async (pid: string) => {
    activePidRef.current = pid;
    setLoadingEvidence(true);
    try {
      // Load core project detail FIRST so Studio paints in < 1.5s without blocking on slow dagEvidence!
      const detail = await api.projectDetail(pid);
      if (activePidRef.current !== pid) return;
      setProjectDetail(detail);

      // Load previews & receipts concurrently in background (guarded against stale project switches!)
      const [prev, ev] = await Promise.all([
        api.nodePreviews(pid).catch(() => null),
        api.dagEvidence(pid).catch(() => null),
      ]);
      if (activePidRef.current !== pid) return;
      setNodePreviews(prev);
      setDagEvidence(ev);
    } finally {
      if (activePidRef.current === pid) {
        setLoadingEvidence(false);
      }
    }
  }, []);

  const loadAll = useCallback(async () => {
    try {
      setError(null);
      const [s, f, p, pr, br] = await Promise.all([
        api.songs(),
        api.footage(),
        api.projects(),
        api.presets(),
        api.brain(),
      ]);
      const sortedProjects = [...p].sort((a, b) => a.project_id.localeCompare(b.project_id));
      setSongs(s);
      setFootage(f);
      setProjects(sortedProjects);
      setPresets(pr);
      setBrain(br);

      const defaultSong =
        s.find((x) => x.title.toLowerCase().includes("little history")) || s[0];
      if (defaultSong) {
        setNewSongId((prev) => prev || defaultSong.song_id);
        setNewWindow((prev) => prev || defaultSong.reel_windows[0]?.label || "reel_1");
      }

      if (sortedProjects.length > 0) {
        const pid =
          activePidRef.current ||
          sortedProjects.find((x) => x.project_id === "little_history_reel_3")?.project_id ||
          sortedProjects[0].project_id;
        activePidRef.current = pid;
        setSelectedProjectId(pid);
        // Paint immediately once projectDetail returns — don't block whole app on dagEvidence!
        const detail = await api.projectDetail(pid);
        if (activePidRef.current === pid) {
          setProjectDetail(detail);
          setLoading(false);
          void Promise.all([
            api.nodePreviews(pid).catch(() => null),
            api.dagEvidence(pid).catch(() => null),
          ]).then(([prev, ev]) => {
            if (activePidRef.current === pid) {
              setNodePreviews(prev);
              setDagEvidence(ev);
            }
          });
        }
      } else {
        setLoading(false);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to connect to OCC API on :8000");
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (bootedRef.current) return;
    bootedRef.current = true;
    void loadAll();
  }, [loadAll]);

  const selectProject = async (pid: string) => {
    activePidRef.current = pid;
    setSelectedProjectId(pid);
    setExportBanner(null);
    setNodePreviews(null);
    setDagEvidence(null);
    window.scrollTo({ top: 0, behavior: "instant" });
    await refreshProjectAndPreviews(pid);
  };

  const switchRoom = (next: StudioRoom) => {
    setRoom(next);
    window.scrollTo({ top: 0, behavior: "instant" });
  };

  const openDepartment = (deptId: string) => {
    const mapId: Record<string, DepartmentId> = {
      song_intel: "sync_audio",
      catalog_takes: "catalog_manager",
      set_background: "3d_set_world",
      brain: "studio_memory",
    };
    setActiveDept((mapId[deptId] || deptId) as DepartmentId);
    switchRoom("departments");
  };

  const handleRunNewEdit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newSongId) return;
    setRunningEdit(true);
    setError(null);
    try {
      const detail = await api.runProject({
        song_id: newSongId,
        prompt: newPrompt,
        window_spec: newWindow || null,
        aspect_ratio: "9:16",
        cut_style: "single_take",
        color_preset: newColorA,
        variant_b_color_preset: null,
        fade_out_ms: newFadeOut,
      });
      setSelectedProjectId(detail.head.project_id);
      setProjectDetail(detail);
      setShowNewModal(false);
      setRoom("studio");
      await refreshProjectAndPreviews(detail.head.project_id);
      const updatedProjects = (await api.projects()).sort((a, b) =>
        a.project_id.localeCompare(b.project_id)
      );
      setProjects(updatedProjects);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Edit run failed");
    } finally {
      setRunningEdit(false);
    }
  };

  const handleComposeDag = async (payload: ComposePayload, statusLabel: string) => {
    if (!projectDetail) return;
    setError(null);
    setExportBanner(null);
    setComposingLabel(statusLabel);
    setJobProgressPct(10);
    try {
      const job = await api.composeDagAsync(projectDetail.head.project_id, payload);
      let cur = job;
      while (cur.status === "queued" || cur.status === "running") {
        setJobProgressPct(cur.progress_pct || 20);
        if (cur.stage_message) setComposingLabel(cur.stage_message);
        await new Promise((r) => setTimeout(r, 900));
        cur = await api.getJob(cur.job_id);
      }
      if (cur.status === "failed") {
        throw new Error(cur.error || "DAG compose job failed");
      }
      setJobProgressPct(100);
      await refreshProjectAndPreviews(projectDetail.head.project_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update layer");
    } finally {
      setComposingLabel(null);
      setJobProgressPct(0);
    }
  };

  const handleExport1080p = async () => {
    if (!projectDetail) return;
    setExporting1080p(true);
    setError(null);
    try {
      const res = await api.export1080p(projectDetail.head.project_id);
      const fullUrl = mediaUrl(res.download_url);
      if (fullUrl) {
        setExportBanner({ url: fullUrl, label: `${res.project_id}_v${res.stage6_version} (${res.resolution})` });
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "1080p export failed");
    } finally {
      setExporting1080p(false);
    }
  };

  const handleGenerateSet = async (label: string, prompt: string, mode: "2d" | "3d" = "2d") => {
    setError(null);
    setComposingLabel(
      mode === "3d"
        ? `Rendering 3D Blender world: "${label}"...`
        : `Generating studio set: "${label}"...`
    );
    try {
      if (mode === "3d") {
        await api.generateBlender3DSet({ label, prompt });
      } else {
        await api.generateSet({ label, prompt });
      }
      if (selectedProjectId) {
        const prev = await api.nodePreviews(selectedProjectId);
        setNodePreviews(prev);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Set generation failed");
    } finally {
      setComposingLabel(null);
    }
  };

  const handleSaveCurrentLook = async (name: string) => {
    if (!projectDetail) return;
    setError(null);
    setComposingLabel(`Saving "${name}" to Colorist DI presets...`);
    try {
      await api.saveBrainLook({ name, project_id: projectDetail.head.project_id });
      await refreshProjectAndPreviews(projectDetail.head.project_id);
      setBrain(await api.brain());
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save custom look");
    } finally {
      setComposingLabel(null);
    }
  };

  const handleFeedback = async (payload: {
    winner_variant: "A" | "B" | "single";
    human_note: string;
    option_a_params?: Record<string, unknown>;
    option_b_params?: Record<string, unknown>;
    annotated_frame_b64?: string | null;
    timestamp_sec?: number | null;
  }) => {
    if (!projectDetail) return null;
    const pid = projectDetail.head.project_id;
    const res = await api.distillFeedback(pid, {
      human_feedback: payload.human_note,
      auto_rerun: true,
      timestamp_sec: payload.timestamp_sec ?? null,
      annotated_frame_b64: payload.annotated_frame_b64 ?? null,
    });
    setBrain(await api.brain());
    setDagEvidence(res.evidence);
    setProjectDetail(res.project);
    await refreshProjectAndPreviews(pid);
    return res.event;
  };

  const handleApplyCameraEffect = async (fx: EffectRecipeItem) => {
    if (!projectDetail) return;
    setError(null);
    setComposingLabel(`Applying effect: ${fx.label}...`);
    setJobProgressPct(35);
    try {
      const updated = await api.applyEffect(projectDetail.head.project_id, fx.effect_id);
      setProjectDetail(updated);
      await refreshProjectAndPreviews(projectDetail.head.project_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to apply effect");
    } finally {
      setComposingLabel(null);
      setJobProgressPct(0);
    }
  };

  const handleLogClipNote = async (clipId: string, filename: string, note: string) => {
    const res = await api.submitFeedback({
      project_id: selectedProjectId || "tex_green_screen_01",
      stage: "stage2_catalog",
      winner_variant: "single",
      human_note: `[${filename}] ${note}`,
      option_a_params: { clip_id: clipId },
    });
    setBrain(res.brain);
  };

  const finalSnap =
    projectDetail &&
    ((projectDetail.stages.stage6_captions || []).find(
      (s) => s.version === projectDetail.head.active_versions.stage6_captions
    ) ||
      (projectDetail.stages.stage5_color || []).find(
        (s) => s.version === projectDetail.head.active_versions.stage5_color
      ) ||
      (projectDetail.stages.stage3_rough || []).find(
        (s) => s.version === projectDetail.head.active_versions.stage3_rough
      ));

  const baseTakeSnap =
    projectDetail &&
    (projectDetail.stages.stage3_rough || []).find(
      (s) => s.version === projectDetail.head.active_versions.stage3_rough
    );

  const selectedNewSong = songs.find((s) => s.song_id === newSongId);
  const multiClip = isMultiClipProject(selectedProjectId);
  const activeProjectHead = projects.find((p) => p.project_id === selectedProjectId) || null;

  return (
    <div className="min-h-screen flex flex-col bg-zinc-950">
      {/* CLEAN 3-ROOM TOP BAR + ALWAYS-VISIBLE PROJECT SWITCHER + NEW VIDEO */}
      <header className="sticky top-0 z-30 border-b border-zinc-800/90 bg-zinc-950/95 backdrop-blur">
        <div className="mx-auto flex max-w-[1520px] items-center justify-between gap-2 px-4 py-2.5">
          {/* Brand + Unified Project Selector */}
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-amber-400 text-zinc-950 font-black text-xs">
              OCC
            </div>
            <div className="hidden lg:block shrink-0">
              <h1 className="text-sm font-bold tracking-tight text-zinc-100 leading-none">
                One Creed Collective
              </h1>
              <p className="text-[11px] text-zinc-500 mt-0.5">
                AI Production Studio · v11.0
              </p>
            </div>

            {projects.length > 0 && (
              <div className="flex items-center gap-2 border-l border-zinc-800 pl-2.5 min-w-0">
                <select
                  aria-label="Active Project"
                  value={selectedProjectId || ""}
                  onChange={(e) => void selectProject(e.target.value)}
                  className="max-w-[210px] sm:max-w-[260px] truncate rounded-xl border border-zinc-800 bg-zinc-900 px-2.5 py-1.5 text-xs font-medium text-zinc-100 hover:border-zinc-700 focus:border-amber-400 focus:outline-none"
                >
                  {projects.map((p) => (
                    <option key={p.project_id} value={p.project_id}>
                      {p.project_id.replace(/_/g, " ")} · {projectFormatLabel(p)}
                    </option>
                  ))}
                </select>
                {activeProjectHead && (
                  <span
                    className={`hidden xl:inline-flex shrink-0 rounded-lg border px-2 py-0.5 font-mono text-[10px] font-semibold ${
                      multiClip
                        ? "border-amber-400/35 bg-amber-400/10 text-amber-300"
                        : "border-sky-500/35 bg-sky-500/10 text-sky-300"
                    }`}
                  >
                    {projectFormatLabel(activeProjectHead)}
                  </span>
                )}
              </div>
            )}
          </div>

          {/* ONLY 3 CLEAN ROOMS */}
          <nav className="flex items-center gap-1 rounded-xl border border-zinc-800 bg-zinc-900 p-1 shrink-0">
            {[
              { id: "studio" as const, label: "Sprint Review", icon: Clapperboard },
              { id: "pipeline" as const, label: "Pipeline", icon: Network },
              { id: "training" as const, label: "Training Room", icon: GraduationCap },
              { id: "departments" as const, label: "Departments", icon: Users },
            ].map((item) => {
              const Icon = item.icon;
              const active = room === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => switchRoom(item.id)}
                  className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-lg px-3.5 py-1.5 text-xs font-medium transition ${
                    active
                      ? "bg-amber-400 text-zinc-950 font-semibold shadow-sm"
                      : "text-zinc-400 hover:text-zinc-100"
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  {item.label}
                </button>
              );
            })}
          </nav>

          {/* Primary Creation CTA */}
          <button
            type="button"
            onClick={() => setShowNewModal((v) => !v)}
            className="inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-xl bg-amber-400 px-3 py-1.5 text-xs font-bold text-zinc-950 hover:bg-amber-300 transition"
          >
            {showNewModal ? <X className="h-3.5 w-3.5" /> : <Plus className="h-3.5 w-3.5" />}
            New Video
          </button>
        </div>
      </header>

      <main className="mx-auto w-full max-w-[1520px] flex-1 px-5 py-6 space-y-6">
        {/* Global Status Banners */}
        {error && (
          <div className="rounded-xl border border-red-500/40 bg-red-500/10 px-4 py-3 text-xs text-red-200 flex items-center justify-between">
            <span>{error}</span>
            <button type="button" onClick={() => setError(null)} className="text-red-300 hover:text-white">
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        )}

        {composingLabel && (
          <div className="rounded-xl border border-amber-400/40 bg-amber-500/10 px-4 py-3 space-y-2">
            <div className="flex items-center justify-between text-xs text-amber-200">
              <span className="inline-flex items-center gap-2 font-semibold">
                <Loader2 className="h-3.5 w-3.5 animate-spin text-amber-400" />
                {composingLabel}
              </span>
              <span className="font-mono text-[11px]">{jobProgressPct}%</span>
            </div>
            <div className="h-1.5 w-full rounded-full bg-zinc-800 overflow-hidden">
              <div
                className="h-full bg-amber-400 transition-all duration-300"
                style={{ width: `${Math.max(8, jobProgressPct)}%` }}
              />
            </div>
          </div>
        )}

        {exportBanner && (
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-emerald-500/40 bg-emerald-500/10 px-4 py-3 text-xs text-emerald-200">
            <span>
              Full-resolution 1080p master ready: <strong>{exportBanner.label}</strong>
            </span>
            <a
              href={exportBanner.url}
              download={exportBanner.label.split(" ")[0]}
              className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-400 px-3 py-1.5 font-bold text-zinc-950 hover:bg-emerald-300"
            >
              <Download className="h-3.5 w-3.5" /> Download 1080p MP4
            </a>
          </div>
        )}

        {/* UNIFIED "+ NEW VIDEO" PANEL (Auto-Assemble from Clips OR Polish Existing Cut) */}
        {showNewModal && (
          <section className="rounded-2xl border border-amber-500/40 bg-zinc-900/90 p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-800 pb-3">
              <div>
                <h2 className="text-sm font-bold text-zinc-100">Start a New Video</h2>
                <p className="text-xs text-zinc-400">
                  Same 4-layer workflow whether you start from raw clips or polish an existing DaVinci cut.
                </p>
              </div>
              <div className="flex items-center gap-1 rounded-xl border border-zinc-800 bg-zinc-950 p-1">
                <button
                  type="button"
                  onClick={() => setNewMode("from_clips")}
                  className={`rounded-lg px-3 py-1 text-xs font-semibold transition ${
                    newMode === "from_clips" ? "bg-amber-400 text-zinc-950" : "text-zinc-400 hover:text-zinc-100"
                  }`}
                >
                  Auto-Assemble from Clips
                </button>
                <button
                  type="button"
                  onClick={() => setNewMode("polish_cut")}
                  className={`rounded-lg px-3 py-1 text-xs font-semibold transition ${
                    newMode === "polish_cut" ? "bg-amber-400 text-zinc-950" : "text-zinc-400 hover:text-zinc-100"
                  }`}
                >
                  Polish Existing Cut (DaVinci)
                </button>
              </div>
            </div>

            {newMode === "from_clips" ? (
              <form onSubmit={handleRunNewEdit} className="grid grid-cols-1 md:grid-cols-12 gap-4 text-xs">
                <div className="md:col-span-6 space-y-1.5">
                  <label className="block text-[11px] text-zinc-400">Song</label>
                  <select
                    value={newSongId}
                    onChange={(e) => setNewSongId(e.target.value)}
                    className="w-full rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2 text-zinc-100"
                  >
                    {songs.map((s) => (
                      <option key={s.song_id} value={s.song_id}>
                        {s.title}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="md:col-span-6 space-y-1.5">
                  <label className="block text-[11px] text-zinc-400">Length / Section (30s Reel or Full Song)</label>
                  <input
                    type="text"
                    value={newWindow}
                    onChange={(e) => setNewWindow(e.target.value)}
                    placeholder="reel_1 or 00:20-00:50"
                    className="w-full rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2 text-zinc-100"
                  />
                  {selectedNewSong && selectedNewSong.reel_windows.length > 0 && (
                    <div className="flex flex-wrap gap-1 pt-0.5">
                      {selectedNewSong.reel_windows.map((w) => (
                        <button
                          key={w.window_id}
                          type="button"
                          onClick={() => setNewWindow(w.label)}
                          className="rounded bg-zinc-800 px-2 py-0.5 text-[10px] text-zinc-300 hover:bg-zinc-700"
                        >
                          {w.label}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
                <div className="md:col-span-9 space-y-1.5">
                  <label className="block text-[11px] text-zinc-400">Creative Vibe (Captains figure out cuts, VFX &amp; grade)</label>
                  <input
                    type="text"
                    value={newPrompt}
                    onChange={(e) => setNewPrompt(e.target.value)}
                    className="w-full rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2 text-zinc-100"
                  />
                </div>
                <div className="md:col-span-3 flex flex-col justify-end">
                  <button
                    type="submit"
                    disabled={runningEdit}
                    className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-amber-400 py-2.5 font-bold text-zinc-950 hover:bg-amber-300 disabled:opacity-40"
                  >
                    {runningEdit ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Sparkles className="h-3.5 w-3.5" />}
                    {runningEdit ? "Building..." : "Build Video"}
                  </button>
                </div>
                <div className="md:col-span-12 flex flex-wrap gap-4 pt-2 border-t border-zinc-800">
                  <div className="flex items-center gap-2">
                    <span className="text-zinc-400">Starting Color Look:</span>
                    <select
                      value={newColorA}
                      onChange={(e) => setNewColorA(e.target.value)}
                      className="rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1 text-zinc-200"
                    >
                      {(presets?.color_presets || ["french_nocturne_35mm"]).map((p) => (
                        <option key={p} value={p}>
                          {p.replace("occ_", "").replace(/_/g, " ")}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="text-zinc-400">End Fade-Out (ms):</span>
                    <input
                      type="number"
                      value={newFadeOut}
                      onChange={(e) => setNewFadeOut(Number(e.target.value))}
                      className="w-20 rounded-lg border border-zinc-700 bg-zinc-950 px-2 py-1 font-mono text-zinc-200"
                    />
                  </div>
                </div>
              </form>
            ) : (
              <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-zinc-800 bg-zinc-950 p-4 text-xs">
                <div className="space-y-1">
                  <div className="font-semibold text-zinc-100">Import DaVinci FCPXML &amp; Reference MP4</div>
                  <p className="text-zinc-400">
                    Reconstructs your timeline from raw 4K GCS footage and runs every shot through our 4-layer engine.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => {
                    setShowNewModal(false);
                    setStudioMode("timeline");
                    setRoom("studio");
                  }}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-amber-400 px-4 py-2 font-bold text-zinc-950 hover:bg-amber-300"
                >
                  <Scissors className="h-3.5 w-3.5" /> Open Timeline Importer →
                </button>
              </div>
            )}
          </section>
        )}

        {/* MAIN ROOM CONTENT */}
        {loading ? (
          <div className="flex items-center justify-center py-28 text-zinc-400 gap-2 text-sm">
            <Loader2 className="h-4 w-4 animate-spin text-amber-400" /> Loading OCC Studio...
          </div>
        ) : room === "studio" ? (
          projectDetail ? (
            <div className="space-y-5">
              {/* Clean Unified Studio Sub-Header (Identical for 30s Reel AND 3-Min Video!) */}
              <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-zinc-800 bg-zinc-900/50 px-4 py-3">
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setStudioMode("watch")}
                    className={`inline-flex items-center gap-1.5 rounded-xl px-4 py-2 text-xs font-bold transition ${
                      studioMode === "watch"
                        ? "bg-amber-400 text-zinc-950"
                        : "border border-zinc-800 bg-zinc-950 text-zinc-300 hover:border-zinc-700"
                    }`}
                  >
                    <Play className="h-3.5 w-3.5" /> Sprint Review
                  </button>
                  <button
                    type="button"
                    onClick={() => setStudioMode("timeline")}
                    className={`inline-flex items-center gap-1.5 rounded-xl px-4 py-2 text-xs font-bold transition ${
                      studioMode === "timeline"
                        ? "bg-amber-400 text-zinc-950"
                        : "border border-zinc-800 bg-zinc-950 text-zinc-300 hover:border-zinc-700"
                    }`}
                  >
                    <Layers className="h-3.5 w-3.5" />
                    {multiClip ? "Timeline (Multi-Clip)" : "Timeline (1-Clip Reel)"}
                  </button>
                </div>

                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setRoom("pipeline")}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs font-medium text-amber-300 hover:border-amber-400/50 transition"
                  >
                    Inspect 4 Layers in Pipeline <ArrowRight className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>

              {/* STUDIO BODY: Sprint Review Studio for multi-clip & clean 4-layer review */}
              {studioMode === "watch" ? (
                multiClip ? (
                  <SprintReviewStudio
                    projectId={projectDetail.head.project_id}
                    onOpenPipeline={(nodeId) => {
                      if (nodeId) setPipelineNodeId(nodeId);
                      setRoom("pipeline");
                    }}
                  />
                ) : (
                  <div className="space-y-5">
                    <DagRecipeBar
                      compact
                      project={projectDetail}
                      nodePreviews={nodePreviews}
                      focusedNode={focusedNode}
                      onFocusNode={setFocusedNode}
                      composingLabel={composingLabel}
                      exporting1080p={exporting1080p}
                      onExport1080p={handleExport1080p}
                      onCompose={handleComposeDag}
                      dagEvidence={dagEvidence}
                      onOpenEvidence={() => switchRoom("pipeline")}
                      onOpenNodeWorkspace={openDepartment}
                    />
                    <ABVideoPlayer
                      projectId={projectDetail.head.project_id}
                      snapshot={finalSnap || null}
                      onSubmitFeedback={handleFeedback}
                      onOpenEvidence={() => setRoom("pipeline")}
                    />
                    <NodeGalleryPanel
                      projectId={projectDetail.head.project_id}
                      focusedNode={focusedNode}
                      onFocusNode={setFocusedNode}
                      baseTakeSnapshot={baseTakeSnap || null}
                      nodePreviews={nodePreviews}
                      footage={footage}
                      composingLabel={composingLabel}
                      onCompose={handleComposeDag}
                      onGenerateSet={handleGenerateSet}
                      onSaveCurrentLook={handleSaveCurrentLook}
                      onLogClipNote={handleLogClipNote}
                    />
                  </div>
                )
              ) : multiClip ? (
                <InteractiveTimelinePanel
                  projectId={projectDetail.head.project_id}
                  onOpenNodeWorkspace={openDepartment}
                />
              ) : (
                /* Unified 1-Clip 4-Layer Timeline View for 30s Single-Take Reels */
                <div className="rounded-2xl border border-zinc-800 bg-zinc-900/50 p-5 space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h3 className="text-sm font-bold text-zinc-100 flex items-center gap-2">
                        <Film className="h-4 w-4 text-amber-400" />
                        1-Clip 4-Layer Timeline · {(selectedProjectId || projectDetail.head.project_id).replace(/_/g, " ")}
                      </h3>
                      <p className="text-xs text-zinc-400 mt-0.5">
                        A 30s reel uses the exact same 4-layer stack as a full music video — click any track to open its Captain.
                      </p>
                    </div>
                    <span className="font-mono text-xs text-zinc-400">
                      {(projectDetail.head.window_start_ms / 1000).toFixed(1)}s → {(projectDetail.head.window_end_ms / 1000).toFixed(1)}s
                    </span>
                  </div>

                  <div className="space-y-2.5">
                    {[
                      {
                        layer: "Layer 4 · Captions",
                        dept: "captions",
                        accent: "border-emerald-500/40 bg-emerald-500/10 text-emerald-200",
                        detail: String(finalSnap?.params?.caption_style_name || "occ_freedom_charter"),
                      },
                      {
                        layer: "Layer 3 · Color DI",
                        dept: "color_grade",
                        accent: "border-amber-500/40 bg-amber-500/10 text-amber-200",
                        detail: String(nodePreviews?.active_recipe?.color_preset || "french_nocturne_35mm"),
                      },
                      {
                        layer: "Layer 2 · 3D Set & Matte",
                        dept: "3d_set_world",
                        accent: "border-violet-500/40 bg-violet-500/10 text-violet-200",
                        detail: String(nodePreviews?.active_recipe?.set_id || "active_set"),
                      },
                      {
                        layer: "Layer 1 · Base Take (Raw)",
                        dept: "base_take",
                        accent: "border-sky-500/40 bg-sky-500/10 text-sky-200",
                        detail: String(baseTakeSnap?.params?.clip_id || "selected_take"),
                      },
                    ].map((tr) => (
                      <button
                        key={tr.layer}
                        type="button"
                        onClick={() => openDepartment(tr.dept)}
                        className="w-full grid grid-cols-12 items-center gap-3 rounded-xl border border-zinc-800 bg-zinc-950/85 p-3 text-left hover:border-amber-400/50 transition"
                      >
                        <span className="col-span-4 md:col-span-3 text-xs font-semibold text-zinc-300">
                          {tr.layer}
                        </span>
                        <div className={`col-span-8 md:col-span-9 rounded-lg border px-3 py-2 text-xs font-mono flex items-center justify-between ${tr.accent}`}>
                          <span>{tr.detail}</span>
                          <span className="text-[10px] opacity-80">Open Captain →</span>
                        </div>
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>
          ) : (
            <div className="rounded-2xl border border-zinc-800 bg-zinc-900/50 p-16 text-center text-sm text-zinc-400">
              No active project selected. Click <strong>New Video</strong> to start your first cut.
            </div>
          )
        ) : room === "pipeline" ? (
          <PipelineRoom
            projects={projects}
            selectedProjectId={selectedProjectId}
            initialNodeId={pipelineNodeId}
            dagEvidence={dagEvidence}
            loadingEvidence={loadingEvidence}
            onSelectProject={selectProject}
            onOpenDepartment={openDepartment}
            onEvidenceAndProjectUpdated={(ev, proj) => {
              setDagEvidence(ev);
              if (proj) {
                setProjectDetail(proj);
                if (selectedProjectId) {
                  void api.nodePreviews(selectedProjectId).then(setNodePreviews).catch(() => null);
                }
              }
            }}
            onRefreshEvidence={async () => {
              if (selectedProjectId) {
                setLoadingEvidence(true);
                try {
                  setDagEvidence(await api.dagEvidence(selectedProjectId));
                } finally {
                  setLoadingEvidence(false);
                }
              }
            }}
          />
        ) : room === "training" ? (
          <TrainingRoom footage={footage} />
        ) : (
          <DepartmentsRoom
            activeDepartment={activeDept}
            onSelectDepartment={setActiveDept}
            projects={projects}
            selectedProjectId={selectedProjectId}
            onSelectProject={selectProject}
            projectDetail={projectDetail}
            nodePreviews={nodePreviews}
            dagEvidence={dagEvidence}
            songs={songs}
            footage={footage}
            brain={brain}
            onBrainUpdated={setBrain}
            composingLabel={composingLabel}
            exporting1080p={exporting1080p}
            onExport1080p={handleExport1080p}
            onCompose={handleComposeDag}
            onGenerateSet={handleGenerateSet}
            onSaveCurrentLook={handleSaveCurrentLook}
            onApplyCameraEffect={handleApplyCameraEffect}
            onRefreshAll={loadAll}
            onRefreshProject={async () => {
              if (selectedProjectId) await refreshProjectAndPreviews(selectedProjectId);
            }}
            onOpenPipeline={() => setRoom("pipeline")}
          />
        )}
      </main>
    </div>
  );
}
