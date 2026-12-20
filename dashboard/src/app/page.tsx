"use client";

import React, { useCallback, useEffect, useState } from "react";
import { Clapperboard, Layers, Brain, GitBranch, Network, Plus, Sparkles, Loader2, X, Download, Scissors, ArrowRight } from "lucide-react";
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
import { NodeCaptainHub, NodeWorkspaceId } from "@/components/NodeCaptainHub";
import { InteractiveTimelinePanel } from "@/components/InteractiveTimelinePanel";
import { ShowdownLadderPanel } from "@/components/ShowdownLadderPanel";
import { DagEvidenceTab } from "@/components/DagEvidenceTab";
import { PipelineLineageTab } from "@/components/PipelineLineageTab";
import { BrainTab } from "@/components/BrainTab";

export default function StudioPage() {
  const [tab, setTab] = useState<"studio" | "lineage" | "nodes" | "evidence" | "brain">("studio");
  const [studioView, setStudioView] = useState<"ladder" | "timeline" | "single_take">("ladder");
  const [activeNodeWorkspace, setActiveNodeWorkspace] = useState<NodeWorkspaceId>("creative_edit");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [exportBanner, setExportBanner] = useState<{ url: string; label: string } | null>(null);

  const [songs, setSongs] = useState<SongManifest[]>([]);
  const [footage, setFootage] = useState<FootageItem[]>([]);
  const [projects, setProjects] = useState<ProjectHead[]>([]);
  const [presets, setPresets] = useState<PresetsResponse | null>(null);
  const [brain, setBrain] = useState<BrainSummary | null>(null);
  const [effects, setEffects] = useState<EffectRecipeItem[]>([]);

  const [selectedProjectId, setSelectedProjectId] = useState<string | null>(null);
  const [projectDetail, setProjectDetail] = useState<ProjectDetail | null>(null);
  const [nodePreviews, setNodePreviews] = useState<NodePreviewsResponse | null>(null);
  const [dagEvidence, setDagEvidence] = useState<DagEvidenceResponse | null>(null);
  const [loadingEvidence, setLoadingEvidence] = useState(false);
  const [focusedNode, setFocusedNode] = useState<DagNodeKey>("set_background");
  const [composingLabel, setComposingLabel] = useState<string | null>(null);
  const [jobProgressPct, setJobProgressPct] = useState<number>(0);
  const [exporting1080p, setExporting1080p] = useState(false);

  const [showNewForm, setShowNewForm] = useState(false);
  const [newSongId, setNewSongId] = useState("");
  const [newWindow, setNewWindow] = useState("");
  const [newPrompt, setNewPrompt] = useState(
    "Clean continuous single take, elusive high-fashion vibe, exact timestamp linger until next word"
  );
  const [newColorA, setNewColorA] = useState("french_nocturne_35mm");
  const [newFadeOut, setNewFadeOut] = useState(1200);
  const [runningEdit, setRunningEdit] = useState(false);

  const refreshProjectAndPreviews = useCallback(async (pid: string) => {
    setLoadingEvidence(true);
    try {
      const [detail, prev, ev] = await Promise.all([
        api.projectDetail(pid),
        api.nodePreviews(pid).catch(() => null),
        api.dagEvidence(pid).catch(() => null),
      ]);
      setProjectDetail(detail);
      setNodePreviews(prev);
      setDagEvidence(ev);
    } finally {
      setLoadingEvidence(false);
    }
  }, []);

  const loadAll = useCallback(async () => {
    try {
      setError(null);
      const [s, f, p, pr, br, fx] = await Promise.all([
        api.songs(),
        api.footage(),
        api.projects(),
        api.presets(),
        api.brain(),
        api.effects().catch(() => [] as EffectRecipeItem[]),
      ]);
      const sortedProjects = [...p].sort((a, b) => a.project_id.localeCompare(b.project_id));
      setSongs(s);
      setFootage(f);
      setProjects(sortedProjects);
      setPresets(pr);
      setBrain(br);
      setEffects(fx);

      const defaultSong =
        s.find((x) => x.title.toLowerCase().includes("little history")) || s[0];
      if (defaultSong && !newSongId) {
        setNewSongId(defaultSong.song_id);
        setNewWindow(defaultSong.reel_windows[0]?.label || "reel_1");
      }

      if (sortedProjects.length > 0) {
        const pid =
          selectedProjectId ||
          sortedProjects.find((x) => x.project_id === "little_history_reel_3")?.project_id ||
          sortedProjects[0].project_id;
        setSelectedProjectId(pid);
        await refreshProjectAndPreviews(pid);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to connect to OCC API on :8000");
    } finally {
      setLoading(false);
    }
  }, [selectedProjectId, newSongId, refreshProjectAndPreviews]);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  const selectProject = async (pid: string) => {
    setSelectedProjectId(pid);
    setExportBanner(null);
    setNodePreviews(null);
    await refreshProjectAndPreviews(pid);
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
      setShowNewForm(false);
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
    if (!selectedProjectId) return;
    setError(null);
    setExportBanner(null);
    setComposingLabel(statusLabel);
    setJobProgressPct(8);
    try {
      const submitted = await api.composeDagAsync(selectedProjectId, payload);
      let detail: ProjectDetail | null = null;
      for (let i = 0; i < 420; i++) {
        await new Promise((r) => setTimeout(r, 800));
        const st = await api.getJob(submitted.job_id);
        setJobProgressPct(st.progress_pct);
        setComposingLabel(st.stage_message || statusLabel);
        if (st.status === "completed") {
          detail = st.result || (await api.projectDetail(selectedProjectId));
          break;
        }
        if (st.status === "failed") {
          throw new Error(st.error || "Background compose job failed");
        }
      }
      if (detail) setProjectDetail(detail);
      const [prev, ev, updatedProjects] = await Promise.all([
        api.nodePreviews(selectedProjectId).catch(() => null),
        api.dagEvidence(selectedProjectId).catch(() => null),
        api.projects(),
      ]);
      setNodePreviews(prev);
      setDagEvidence(ev);
      setProjects(updatedProjects.sort((a, b) => a.project_id.localeCompare(b.project_id)));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to compose DAG node");
    } finally {
      setComposingLabel(null);
      setJobProgressPct(0);
    }
  };

  const handleExport1080p = async () => {
    if (!selectedProjectId) return;
    setExporting1080p(true);
    setError(null);
    setExportBanner(null);
    try {
      const res = await api.export1080p(selectedProjectId);
      const fullUrl = mediaUrl(res.download_url);
      if (fullUrl) {
        const dlFilename = `${selectedProjectId}_1080p_v${res.stage6_version}.mp4`;
        setExportBanner({
          url: fullUrl,
          label: `${dlFilename} (${res.resolution})`,
        });
        // Auto-trigger immediate browser download so the MP4 lands directly in Downloads!
        const link = document.createElement("a");
        link.href = fullUrl;
        link.download = dlFilename;
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
      }
      await refreshProjectAndPreviews(selectedProjectId);
    } catch (err) {
      setError(err instanceof Error ? err.message : "1080p export failed");
    } finally {
      setExporting1080p(false);
    }
  };

  const handleGenerateSet = async (label: string, prompt: string, mode: "2d" | "3d" = "3d") => {
    if (!selectedProjectId) return;
    setError(null);
    try {
      if (mode === "3d") {
        await api.generateBlender3DSet({ label, prompt });
      } else {
        await api.generateSet({ label, prompt, subtle_motion: true, light_wrap_strength: 0.22 });
      }
      const prev = await api.nodePreviews(selectedProjectId).catch(() => null);
      setNodePreviews(prev);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Set generation failed");
    }
  };

  const handleSaveCurrentLook = async (name: string) => {
    if (!selectedProjectId) return;
    setError(null);
    try {
      const res = await api.saveBrainLook({
        name,
        project_id: selectedProjectId,
        preset_name: nodePreviews?.active_recipe.color_preset || "french_nocturne_35mm",
      });
      setBrain(res.brain);
      const prev = await api.nodePreviews(selectedProjectId).catch(() => null);
      setNodePreviews(prev);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save House LUT");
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
    if (!selectedProjectId) return null;
    // Route Review Studio feedback (+ optional circled frame PNG) through Overall Feedback Orchestrator
    const res = await api.distillFeedback(selectedProjectId, {
      human_feedback: payload.human_note,
      default_scope: null,
      auto_rerun: true,
      annotated_frame_b64: payload.annotated_frame_b64 ?? null,
      timestamp_sec: payload.timestamp_sec ?? null,
    });
    setDagEvidence(res.evidence);
    setProjectDetail(res.project);
    const [prev, br] = await Promise.all([
      api.nodePreviews(selectedProjectId).catch(() => null),
      api.brain().catch(() => null),
    ]);
    if (prev) setNodePreviews(prev);
    if (br) setBrain(br);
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

  const openNodeWorkspace = (nodeId: string) => {
    setActiveNodeWorkspace(nodeId as NodeWorkspaceId);
    setTab("nodes");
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

  return (
    <div className="min-h-screen flex flex-col bg-zinc-950">
      <header className="sticky top-0 z-20 border-b border-zinc-800/90 bg-zinc-950/95 backdrop-blur">
        <div className="mx-auto flex max-w-[1520px] items-center justify-between px-6 py-3.5">
          <div className="flex items-center gap-3.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-amber-400 text-zinc-950 font-black text-sm">
              OCC
            </div>
            <div>
              <h1 className="text-sm font-bold tracking-tight text-zinc-100">
                One Creed Collective — AI Video Editor
              </h1>
              <p className="text-xs text-zinc-400">
                v5.2 · Real 4-Stage dbt Video Layer DAG · Closed Blind Critic Loop · Real 3D Blender Arch · OCC Brain v{brain?.profile.version ?? 1}
              </p>
            </div>
          </div>

          <nav className="flex items-center gap-1 rounded-xl border border-zinc-800 bg-zinc-900 p-1">
            {[
              { id: "studio", label: "Review Studio", icon: Clapperboard },
              { id: "lineage", label: "Pipeline Lineage", icon: Network },
              { id: "nodes", label: "Node Workspaces (10)", icon: Layers },
              { id: "evidence", label: "DAG & Evidence", icon: GitBranch },
              { id: "brain", label: "OCC Brain", icon: Brain },
            ].map((item) => {
              const Icon = item.icon;
              const active = tab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setTab(item.id as "studio" | "lineage" | "nodes" | "evidence" | "brain")}
                  className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                    active
                      ? "bg-amber-400 text-zinc-950 font-semibold"
                      : "text-zinc-400 hover:text-zinc-100"
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  {item.label}
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      <main className="mx-auto w-full max-w-[1520px] flex-1 px-6 py-6 space-y-6">
        {error && (
          <div className="rounded-xl border border-red-500/40 bg-red-500/10 px-4 py-3 text-xs text-red-200">
            {error}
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
            <span>Full-resolution 1080p master ready: <strong>{exportBanner.label}</strong></span>
            <a
              href={exportBanner.url}
              download={exportBanner.label.split(" ")[0]}
              className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-400 px-3 py-1.5 font-bold text-zinc-950 hover:bg-emerald-300"
            >
              <Download className="h-3.5 w-3.5" /> Download 1080p MP4
            </a>
          </div>
        )}

        {loading ? (
          <div className="flex items-center justify-center py-28 text-zinc-400 gap-2 text-sm">
            <Loader2 className="h-4 w-4 animate-spin text-amber-400" /> Loading OCC Studio v5.1...
          </div>
        ) : tab === "studio" ? (
          <div className="space-y-6">
            {/* Horizontal Reel Selector Strip */}
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-zinc-800 bg-zinc-900/50 px-4 py-3">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-xs font-semibold uppercase tracking-wider text-zinc-500 mr-1">
                  Reels:
                </span>
                {projects.map((p) => {
                  const active = p.project_id === selectedProjectId;
                  return (
                    <button
                      key={p.project_id}
                      type="button"
                      onClick={() => void selectProject(p.project_id)}
                      className={`inline-flex items-center gap-2 rounded-xl border px-3.5 py-2 text-xs transition ${
                        active
                          ? "border-amber-400 bg-amber-400/15 text-amber-200 font-semibold"
                          : "border-zinc-800 bg-zinc-950 text-zinc-300 hover:border-zinc-700"
                      }`}
                    >
                      <span>{p.project_id.replace(/_/g, " ")}</span>
                      <span className="font-mono text-[11px] text-zinc-400">
                        {(p.window_start_ms / 1000).toFixed(1)}s–{(p.window_end_ms / 1000).toFixed(1)}s
                      </span>
                    </button>
                  );
                })}
              </div>

              <button
                type="button"
                onClick={() => setShowNewForm((v) => !v)}
                className="inline-flex items-center gap-1.5 rounded-xl bg-amber-400 px-4 py-2 text-xs font-bold text-zinc-950 hover:bg-amber-300 transition"
              >
                {showNewForm ? <X className="h-3.5 w-3.5" /> : <Plus className="h-3.5 w-3.5" />}
                {showNewForm ? "Close" : "New Reel Edit"}
              </button>
            </div>

            {showNewForm && (
              <form
                onSubmit={handleRunNewEdit}
                className="rounded-2xl border border-amber-500/40 bg-zinc-900/80 p-5 grid grid-cols-1 md:grid-cols-12 gap-4 text-xs"
              >
                <div className="md:col-span-3 space-y-1.5">
                  <label className="block text-[11px] text-zinc-400">Song</label>
                  <select
                    value={newSongId}
                    onChange={(e) => setNewSongId(e.target.value)}
                    className="w-full rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2"
                  >
                    {songs.map((s) => (
                      <option key={s.song_id} value={s.song_id}>
                        {s.title}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="md:col-span-3 space-y-1.5">
                  <label className="block text-[11px] text-zinc-400">Reel Window / Exact Timestamps</label>
                  <input
                    type="text"
                    value={newWindow}
                    onChange={(e) => setNewWindow(e.target.value)}
                    placeholder="reel_1 or 00:20-00:48.5"
                    className="w-full rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2"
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
                <div className="md:col-span-4 space-y-1.5">
                  <label className="block text-[11px] text-zinc-400">Creative Brief</label>
                  <input
                    type="text"
                    value={newPrompt}
                    onChange={(e) => setNewPrompt(e.target.value)}
                    className="w-full rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2"
                  />
                </div>
                <div className="md:col-span-2 flex flex-col justify-end">
                  <button
                    type="submit"
                    disabled={runningEdit}
                    className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-amber-400 py-2.5 font-bold text-zinc-950 hover:bg-amber-300 disabled:opacity-40"
                  >
                    {runningEdit ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Sparkles className="h-3.5 w-3.5" />}
                    {runningEdit ? "Rendering..." : "Generate Reel"}
                  </button>
                </div>
                <div className="md:col-span-12 flex flex-wrap gap-4 pt-1 border-t border-zinc-800">
                  <div className="flex items-center gap-2">
                    <span className="text-zinc-400">Starting Color Look:</span>
                    <select
                      value={newColorA}
                      onChange={(e) => setNewColorA(e.target.value)}
                      className="rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1"
                    >
                      {(presets?.color_presets || ["occ_high_fashion_elusive"]).map((p) => (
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
                      className="w-20 rounded-lg border border-zinc-700 bg-zinc-950 px-2 py-1 font-mono"
                    />
                  </div>
                </div>
              </form>
            )}

            {/* Studio Workspace Mode Switcher: Multi-Track Studio Timeline (Primary) vs Single-Take Quick DAG */}
            {projectDetail ? (
              <div className="space-y-5">
                <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-zinc-800/90 bg-zinc-900/55 backdrop-blur-sm px-4 py-3">
                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      onClick={() => setStudioView("ladder")}
                      className={`inline-flex items-center gap-1.5 rounded-xl px-4 py-2 text-xs font-bold transition ${
                        studioView === "ladder"
                          ? "bg-amber-400 text-zinc-950 shadow-md shadow-amber-500/20"
                          : "border border-zinc-800 bg-zinc-950 text-zinc-300 hover:border-zinc-700"
                      }`}
                    >
                      <Sparkles className="h-3.5 w-3.5" /> Differentiation Ladder &amp; VFX Showdown (L0–L4)
                    </button>
                    <button
                      type="button"
                      onClick={() => setStudioView("timeline")}
                      className={`inline-flex items-center gap-1.5 rounded-xl px-4 py-2 text-xs font-bold transition ${
                        studioView === "timeline"
                          ? "bg-amber-400 text-zinc-950 shadow-md shadow-amber-500/20"
                          : "border border-zinc-800 bg-zinc-950 text-zinc-300 hover:border-zinc-700"
                      }`}
                    >
                      <Layers className="h-3.5 w-3.5" /> Multi-Track Studio Timeline (78 Raw Clips)
                    </button>
                    <button
                      type="button"
                      onClick={() => setStudioView("single_take")}
                      className={`inline-flex items-center gap-1.5 rounded-xl px-4 py-2 text-xs font-bold transition ${
                        studioView === "single_take"
                          ? "bg-amber-400 text-zinc-950 shadow-md shadow-amber-500/20"
                          : "border border-zinc-800 bg-zinc-950 text-zinc-300 hover:border-zinc-700"
                      }`}
                    >
                      <GitBranch className="h-3.5 w-3.5" /> Single-Take Composable DAG
                    </button>
                  </div>
                  <div className="text-[11px] text-zinc-400">
                    All 9 Captains (<span className="text-zinc-200">Edit · Set · Matte · Color · Captions · Grand Critic</span>) share this unified Studio.
                  </div>
                </div>

                {studioView === "ladder" ? (
                  <ShowdownLadderPanel projectId={projectDetail.head.project_id} />
                ) : studioView === "timeline" ? (
                  <InteractiveTimelinePanel
                    projectId={projectDetail.head.project_id}
                    onOpenNodeWorkspace={(nid) => openNodeWorkspace(nid as NodeWorkspaceId)}
                  />
                ) : (
                  <div className="space-y-6">
                    <DagRecipeBar
                      project={projectDetail}
                      nodePreviews={nodePreviews}
                      focusedNode={focusedNode}
                      onFocusNode={setFocusedNode}
                      composingLabel={composingLabel}
                      exporting1080p={exporting1080p}
                      onExport1080p={handleExport1080p}
                      onCompose={handleComposeDag}
                      dagEvidence={dagEvidence}
                      onOpenEvidence={() => setTab("evidence")}
                      onOpenNodeWorkspace={openNodeWorkspace}
                    />
                    <ABVideoPlayer
                      projectId={projectDetail.head.project_id}
                      snapshot={finalSnap || null}
                      onSubmitFeedback={handleFeedback}
                      onOpenEvidence={() => setTab("evidence")}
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
                )}

                {/* Sleek jump card into the dedicated Node 5 Creative Edit Concept Catalog */}
                <div className="rounded-2xl border border-amber-500/25 bg-zinc-900/50 px-5 py-4 flex flex-wrap items-center justify-between gap-4">
                  <div className="flex items-center gap-3">
                    <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-amber-400/15 border border-amber-400/30 text-amber-300">
                      <Scissors className="h-4 w-4" />
                    </span>
                    <div>
                      <div className="text-xs font-bold text-zinc-100">
                        Node 5 · Creative Edit Concept Catalog &amp; Isolated Tool Demos
                      </div>
                      <div className="text-[11px] text-zinc-400">
                        Browse all 8 editing techniques, preview 2-second loops, or test isolated Cloud Run tool demos.
                      </div>
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => openNodeWorkspace("creative_edit")}
                    className="inline-flex items-center gap-1.5 rounded-xl bg-amber-400 px-4 py-2 text-xs font-bold text-zinc-950 hover:bg-amber-300 transition"
                  >
                    Open 5. Creative Edit Tab <ArrowRight className="h-3.5 w-3.5" />
                  </button>
                </div>

                {/* Opt-In Camera & Edit Rhythm Effects Bar (Pure Single Take locked default) */}
                {effects.length > 0 && (
                  <div className="rounded-2xl border border-zinc-800 bg-zinc-900/45 p-4 space-y-2.5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-zinc-300">
                        <Sparkles className="h-3.5 w-3.5 text-amber-400" />
                        Opt-In Camera &amp; Edit Rhythm Effects (Foundation)
                      </div>
                      <span className="text-[11px] text-zinc-500">
                        Default stays locked on Clean Single Take — opt in to test motion / rhythm polish
                      </span>
                    </div>
                    <div className="flex flex-wrap gap-2">
                      {effects.map((fx) => {
                        const activeFx = String(finalSnap?.params?.effect_id || "none") === fx.effect_id;
                        return (
                          <button
                            key={fx.effect_id}
                            type="button"
                            disabled={composingLabel !== null}
                            onClick={() => void handleApplyCameraEffect(fx)}
                            title={fx.description}
                            className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs transition disabled:opacity-40 ${
                              activeFx
                                ? "border-amber-400 bg-amber-400/15 text-amber-200 font-semibold"
                                : "border-zinc-800 bg-zinc-950 text-zinc-300 hover:border-zinc-700"
                            }`}
                          >
                            <span>{fx.label}</span>
                            <span className="rounded bg-zinc-800 px-1.5 py-0.5 text-[9px] font-mono text-zinc-400">
                              {fx.category}
                            </span>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}
              </div>
            ) : (
              <div className="rounded-2xl border border-zinc-800 bg-zinc-900/50 p-16 text-center text-sm text-zinc-400">
                No active project selected. Click <strong>New Reel Edit</strong> to render your first cut.
              </div>
            )}
          </div>
        ) : tab === "lineage" ? (
          <PipelineLineageTab
            projects={projects}
            selectedProjectId={selectedProjectId}
            onSelectProject={selectProject}
            onOpenNodeWorkspace={openNodeWorkspace}
          />
        ) : tab === "evidence" ? (
          <DagEvidenceTab
            projects={projects}
            selectedProjectId={selectedProjectId}
            evidence={dagEvidence}
            loadingEvidence={loadingEvidence}
            onSelectProject={selectProject}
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
                  const ev = await api.dagEvidence(selectedProjectId);
                  setDagEvidence(ev);
                } finally {
                  setLoadingEvidence(false);
                }
              }
            }}
          />
        ) : tab === "nodes" ? (
          <NodeCaptainHub
            activeNode={activeNodeWorkspace}
            onSelectNode={setActiveNodeWorkspace}
            projects={projects}
            selectedProjectId={selectedProjectId}
            onSelectProject={selectProject}
            projectDetail={projectDetail}
            nodePreviews={nodePreviews}
            dagEvidence={dagEvidence}
            songs={songs}
            footage={footage}
            brain={brain}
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
            onOpenBrain={() => setTab("brain")}
            onOpenEvidence={() => setTab("evidence")}
          />
        ) : (
          <BrainTab brain={brain} onBrainUpdated={setBrain} />
        )}
      </main>
    </div>
  );
}
