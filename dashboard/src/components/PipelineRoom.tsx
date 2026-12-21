"use client";

import React, { useCallback, useEffect, useState } from "react";
import {
  ArrowRight,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Eye,
  Film,
  Layers,
  Loader2,
  Play,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  Sparkles,
  TrendingUp,
  Wrench,
} from "lucide-react";
import {
  api,
  DagEvidenceResponse,
  LineageStageArtifact,
  mediaUrl,
  ProjectDetail,
  ProjectHead,
  ProjectLineageResponse,
  ShotLineageRun,
} from "@/lib/api";
import { DagEvidenceTab } from "@/components/DagEvidenceTab";

interface PipelineRoomProps {
  projects: ProjectHead[];
  selectedProjectId: string | null;
  dagEvidence: DagEvidenceResponse | null;
  loadingEvidence: boolean;
  onSelectProject: (projectId: string) => Promise<void>;
  onOpenDepartment: (deptId: string) => void;
  onEvidenceAndProjectUpdated: (ev: DagEvidenceResponse, proj?: ProjectDetail) => void;
  onRefreshEvidence: () => Promise<void>;
}

const LAYER_STYLES: Record<
  LineageStageArtifact["stage_id"],
  { badge: string; border: string; label: string }
> = {
  stg_raw_assembly: {
    badge: "bg-sky-500/15 text-sky-300 border-sky-500/30",
    border: "border-sky-500/30",
    label: "Layer 1 · Assembly",
  },
  int_vfx_foundry: {
    badge: "bg-violet-500/15 text-violet-300 border-violet-500/30",
    border: "border-violet-500/30",
    label: "Layer 2 · VFX & 3D",
  },
  int_color_di: {
    badge: "bg-amber-500/15 text-amber-300 border-amber-500/30",
    border: "border-amber-500/30",
    label: "Layer 3 · Color DI",
  },
  mart_captions_qc: {
    badge: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
    border: "border-emerald-500/30",
    label: "Layer 4 · Captions",
  },
  mart_blind_critic: {
    badge: "bg-rose-500/15 text-rose-300 border-rose-500/30",
    border: "border-rose-500/30",
    label: "Layer 5 · Blind Critic",
  },
};

function scoreBadge(score: number): string {
  if (score >= 7.5) return "border-emerald-500/40 bg-emerald-500/15 text-emerald-300";
  if (score >= 5.5) return "border-amber-500/40 bg-amber-500/15 text-amber-300";
  return "border-rose-500/40 bg-rose-500/15 text-rose-300";
}

function fmtMetric(v: unknown): string {
  if (typeof v === "boolean") return v ? "yes" : "no";
  if (typeof v === "number") return Number.isInteger(v) ? String(v) : v.toFixed(3).replace(/0+$/, "").replace(/\.$/, "");
  if (v === null || v === undefined) return "—";
  return String(v);
}

export function PipelineRoom({
  projects,
  selectedProjectId,
  dagEvidence,
  loadingEvidence,
  onSelectProject,
  onOpenDepartment,
  onEvidenceAndProjectUpdated,
  onRefreshEvidence,
}: PipelineRoomProps) {
  const [data, setData] = useState<ProjectLineageResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [activeShotId, setActiveShotId] = useState<string | null>(null);
  const [playingStageId, setPlayingStageId] = useState<string | null>(null);
  const [showProofStrip, setShowProofStrip] = useState(true);
  const [showAdvancedReceipts, setShowAdvancedReceipts] = useState(false);
  const [showFilteredPasses, setShowFilteredPasses] = useState(false);
  const [selectingPass, setSelectingPass] = useState<number | null>(null);

  const handleSelectPass = async (shotId: string, attempt: number) => {
    setSelectingPass(attempt);
    try {
      const updated = await api.selectLineagePass(pid, shotId, attempt);
      setData(updated);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not select pass");
    } finally {
      setSelectingPass(null);
    }
  };

  const pid = selectedProjectId || "little_history_reel_3";

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.getLineage(pid);
      setData(res);
      if (res.runs.length > 0) {
        setActiveShotId((prev) => (prev && res.runs.some((r) => r.shot_id === prev) ? prev : res.runs[0].shot_id));
      } else {
        setActiveShotId(null);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load pipeline view");
    } finally {
      setLoading(false);
    }
  }, [pid]);

  useEffect(() => {
    void load();
  }, [load]);

  const activeRun: ShotLineageRun | null =
    data?.runs.find((r) => r.shot_id === activeShotId) || data?.runs[0] || null;

  return (
    <div className="space-y-6">
      {/* 1. PRODUCTION FLOW MAP (Plain-English 4-Layer Architecture) */}
      <section className="rounded-2xl border border-zinc-800 bg-gradient-to-br from-zinc-900/90 via-zinc-950 to-zinc-950 p-5 space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-1 max-w-3xl">
            <div className="flex items-center gap-2 text-[11px] font-semibold uppercase tracking-wider text-amber-300">
              <Layers className="h-3.5 w-3.5" />
              Production Pipeline · Single Source of Truth
              {data?.is_single_take_synthesized && (
                <span className="rounded-full border border-sky-500/35 bg-sky-500/15 px-2 py-0.5 text-[10px] text-sky-300">
                  30s Single-Take Mode (Same 4 Layers)
                </span>
              )}
            </div>
            <h2 className="text-lg font-bold tracking-tight text-zinc-100">
              How Every Video Moves Through the Studio
            </h2>
            <p className="text-xs leading-relaxed text-zinc-400">
              Whether assembling a 30-second single-take reel or a 3-minute multi-clip video, every shot moves strictly left-to-right:
              <strong className="text-zinc-200"> 1. Raw Assembly</strong> → <strong className="text-zinc-200">2. VFX &amp; 3D World</strong> →{" "}
              <strong className="text-zinc-200">3. Color DI</strong> → <strong className="text-zinc-200">4. Captions &amp; Blind Critic</strong>.
              Click any Captain box to open their dedicated workspace.
            </p>
          </div>
          <button
            type="button"
            onClick={() => void load()}
            disabled={loading}
            className="inline-flex items-center gap-1.5 rounded-xl border border-zinc-800 bg-zinc-900 px-3 py-2 text-xs font-medium text-zinc-200 hover:border-amber-400/50 transition disabled:opacity-50"
          >
            {loading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <RefreshCw className="h-3.5 w-3.5" />}
            Refresh Pipeline
          </button>
        </div>

        {data && data.macro_dag_layers.length > 0 && (
          <div className="grid grid-cols-1 gap-3 xl:grid-cols-5">
            {data.macro_dag_layers.map((layer, idx) => {
              const cardAccent =
                idx === 0
                  ? "border-zinc-700 bg-zinc-950/90"
                  : idx === 1
                    ? "border-sky-500/35 bg-sky-950/15"
                    : idx === 2
                      ? "border-violet-500/35 bg-violet-950/15"
                      : idx === 3
                        ? "border-amber-500/35 bg-amber-950/15"
                        : "border-emerald-500/35 bg-emerald-950/15";

              return (
                <div key={layer.layer_id} className="relative flex flex-col">
                  <div className={`flex-1 rounded-xl border p-3.5 space-y-2.5 ${cardAccent}`}>
                    <div className="text-[11px] font-bold uppercase tracking-wider text-zinc-200">
                      {layer.title}
                    </div>
                    <div className="space-y-2">
                      {layer.nodes.map((node) => (
                        <button
                          key={node.id}
                          type="button"
                          onClick={() => onOpenDepartment(node.id)}
                          className="w-full rounded-lg border border-zinc-800/90 bg-zinc-950/85 p-2.5 text-left hover:border-amber-400/60 transition group"
                        >
                          <div className="flex items-center justify-between gap-1">
                            <span className="text-xs font-semibold text-zinc-100 group-hover:text-amber-300">
                              {node.label}
                            </span>
                            <ArrowRight className="h-3 w-3 text-zinc-500 group-hover:text-amber-400" />
                          </div>
                          <p className="mt-1 text-[11px] leading-snug text-zinc-400">{node.role}</p>
                        </button>
                      ))}
                    </div>
                  </div>
                  {idx < data.macro_dag_layers.length - 1 && (
                    <div className="hidden xl:flex absolute -right-2.5 top-1/2 -translate-y-1/2 z-10 h-5 w-5 items-center justify-center rounded-full border border-zinc-700 bg-zinc-950 text-amber-400 shadow">
                      <ArrowRight className="h-3 w-3" />
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}

        <div className="flex flex-wrap items-center gap-2 rounded-xl border border-amber-500/25 bg-amber-500/5 px-3.5 py-2 text-[11px] text-amber-200/90">
          <RotateCcw className="h-3.5 w-3.5 text-amber-400 shrink-0" />
          <span>
            <strong>Tend-Towards-10 Critic Loop:</strong> After Layer 4 finishes, our Blind Critic scores the pixels without seeing prompts.
            Concrete defects loop back to Layers 2 &amp; 3 for up to 5 passes — filtering out only weak/broken passes while keeping every strong contender selectable for you.
          </span>
        </div>
      </section>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">{error}</div>
      )}

      {/* 2. MATERIALIZED SHOT / REEL SELECTOR + LIVE 4-LAYER WORKINGS OUT */}
      {loading && !data ? (
        <div className="flex items-center justify-center gap-2 rounded-2xl border border-zinc-800 bg-zinc-900/40 p-16 text-xs text-zinc-400">
          <Loader2 className="h-4 w-4 animate-spin text-amber-400" />
          Loading real materialized layers from GCS...
        </div>
      ) : !data || data.runs.length === 0 ? (
        <div className="rounded-2xl border border-zinc-800 bg-zinc-900/40 p-12 text-center space-y-2">
          <p className="text-sm font-semibold text-zinc-200">No rendered layers recorded for {pid} yet.</p>
          <p className="text-xs text-zinc-400">Run a cut or VFX set piece and its real 4-layer handoffs will appear here automatically.</p>
        </div>
      ) : (
        <>
          <div className="space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-xs font-bold uppercase tracking-wider text-zinc-300">
                Inspectable Layer Runs ({data.runs.length})
              </h3>
              <span className="text-[11px] text-zinc-500">
                Pick any shot or reel below to inspect every layer&apos;s actual frames, videos &amp; Critic loop
              </span>
            </div>

            <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
              {data.runs.map((run) => {
                const selected = activeRun?.shot_id === run.shot_id;
                const traj = run.score_trajectory && run.score_trajectory.length > 0
                  ? run.score_trajectory
                  : run.critic_loop.map((c) => c.blind_artistic_score);
                const firstSc = traj[0] ?? run.final_score;
                const gain = run.final_score - firstSc;
                return (
                  <button
                    key={run.shot_id}
                    type="button"
                    onClick={() => {
                      setActiveShotId(run.shot_id);
                      setPlayingStageId(null);
                    }}
                    className={`rounded-xl border p-3.5 text-left transition ${
                      selected
                        ? "border-amber-400 bg-amber-400/10 shadow-[0_0_0_1px_rgba(251,191,36,0.3)]"
                        : "border-zinc-800 bg-zinc-900/55 hover:border-zinc-700"
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <span className="font-mono text-[10px] text-zinc-400">
                        {run.window_start_s.toFixed(1)}s – {run.window_end_s.toFixed(1)}s
                      </span>
                      <span className={`rounded-lg border px-2 py-0.5 font-mono text-[11px] font-bold ${scoreBadge(run.final_score)}`}>
                        Best {run.final_score.toFixed(1)}/10
                      </span>
                    </div>
                    <p className="mt-1.5 text-xs font-semibold text-zinc-100 leading-snug">{run.label}</p>
                    <div className="mt-2.5 flex flex-wrap items-center gap-1.5 text-[10px]">
                      <span className="rounded bg-zinc-950 border border-zinc-800 px-2 py-0.5 text-zinc-300">
                        {run.stages.length} layers
                      </span>
                      <span className="rounded bg-zinc-950 border border-zinc-800 px-2 py-0.5 text-zinc-300">
                        {run.critic_loop.length} {run.critic_loop.length === 1 ? "pass" : "passes"}
                      </span>
                      {gain > 0.05 && (
                        <span className="inline-flex items-center gap-1 rounded bg-emerald-500/15 border border-emerald-500/30 px-2 py-0.5 text-emerald-300 font-semibold">
                          <TrendingUp className="h-3 w-3" />+{gain.toFixed(1)} loop gain
                        </span>
                      )}
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          {activeRun && (
            <div className="space-y-6">
              {/* 4-LAYER WORKINGS OUT */}
              <section className="rounded-2xl border border-zinc-800 bg-zinc-900/45 p-5 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-800 pb-3.5">
                  <div>
                    <div className="flex flex-wrap items-center gap-2">
                      <Film className="h-4 w-4 text-amber-400" />
                      <h3 className="text-sm font-bold text-zinc-100">{activeRun.label}</h3>
                      {activeRun.plateau_reason && (
                        <span className="rounded-full border border-zinc-700 bg-zinc-950 px-2.5 py-0.5 text-[10px] text-zinc-300">
                          {activeRun.plateau_reason}
                        </span>
                      )}
                    </div>
                    {activeRun.score_trajectory && activeRun.score_trajectory.length > 0 && (
                      <div className="mt-2 flex flex-wrap items-center gap-1.5 text-[11px]">
                        <span className="text-zinc-500">Tend-Towards-10 Trajectory:</span>
                        {activeRun.score_trajectory.map((sc, i) => {
                          const isBest = (activeRun.best_attempt || 1) === i + 1;
                          return (
                            <React.Fragment key={i}>
                              {i > 0 && <span className="text-zinc-600">→</span>}
                              <span
                                className={`rounded-md border px-2 py-0.5 font-mono text-[10px] font-semibold ${
                                  isBest
                                    ? "border-amber-400 bg-amber-400/15 text-amber-200"
                                    : "border-zinc-800 bg-zinc-950 text-zinc-400"
                                }`}
                              >
                                P{i + 1}: {sc.toFixed(1)} {isBest ? "★" : ""}
                              </span>
                            </React.Fragment>
                          );
                        })}
                      </div>
                    )}
                  </div>

                  <div className="flex items-center gap-2">
                    {activeRun.proof_strip_url && (
                      <button
                        type="button"
                        onClick={() => setShowProofStrip((v) => !v)}
                        className="inline-flex items-center gap-1.5 rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs font-medium text-zinc-200 hover:border-amber-400/50"
                      >
                        <Eye className="h-3.5 w-3.5 text-amber-400" />
                        {showProofStrip ? "Hide" : "Show"} Strip
                      </button>
                    )}
                    <span className={`rounded-xl border px-3 py-1.5 font-mono text-xs font-bold ${scoreBadge(activeRun.final_score)}`}>
                      Winner: {activeRun.final_score.toFixed(1)}/10
                    </span>
                  </div>
                </div>

                {/* 4 or 5 Layer Cards */}
                <div className={`grid grid-cols-1 gap-4 lg:grid-cols-2 ${activeRun.stages.length >= 5 ? "2xl:grid-cols-5" : "2xl:grid-cols-4"}`}>
                  {activeRun.stages.map((stage, idx) => {
                    const st = LAYER_STYLES[stage.stage_id] ?? LAYER_STYLES.mart_captions_qc;
                    const isPlaying = playingStageId === `${activeRun.shot_id}:${stage.stage_id}`;
                    const img = mediaUrl(stage.frame_url);
                    const vid = mediaUrl(stage.video_url);
                    const metricEntries = Object.entries(stage.metrics || {}).slice(0, 6);

                    return (
                      <div key={stage.stage_id} className="relative flex flex-col">
                        <div className={`flex-1 flex flex-col rounded-2xl border bg-zinc-950/90 overflow-hidden ${st.border}`}>
                          <div className="flex items-center justify-between gap-2 border-b border-zinc-800/90 bg-zinc-900/70 px-3.5 py-2.5">
                            <span className={`rounded-md border px-2 py-0.5 text-[10px] font-bold ${st.badge}`}>
                              {st.label}
                            </span>
                            <button
                              type="button"
                              onClick={() => onOpenDepartment(stage.node_owner)}
                              className="font-mono text-[10px] text-zinc-400 hover:text-amber-300"
                            >
                              {stage.node_owner} ↗
                            </button>
                          </div>

                          <div className="relative aspect-video w-full bg-black border-b border-zinc-800/80">
                            {isPlaying && vid ? (
                              <video key={vid} src={vid} controls autoPlay playsInline className="h-full w-full object-contain bg-black" />
                            ) : img ? (
                              <img src={img} alt={stage.title} className="h-full w-full object-cover" />
                            ) : vid ? (
                              <video src={vid} controls playsInline className="h-full w-full object-contain bg-black" />
                            ) : (
                              <div className="flex h-full items-center justify-center text-xs text-zinc-500">No preview</div>
                            )}

                            {vid && img && (
                              <button
                                type="button"
                                onClick={() => setPlayingStageId(isPlaying ? null : `${activeRun.shot_id}:${stage.stage_id}`)}
                                className="absolute bottom-2 right-2 inline-flex items-center gap-1 rounded-lg border border-zinc-700/90 bg-zinc-950/90 px-2.5 py-1 text-[11px] font-semibold text-amber-300 backdrop-blur hover:border-amber-400"
                              >
                                <Play className="h-3 w-3 fill-current" />
                                {isPlaying ? "Show Still" : "Play Layer"}
                              </button>
                            )}
                          </div>

                          <div className="flex-1 p-3.5 space-y-3 text-xs">
                            <h4 className="font-semibold text-zinc-100">{stage.title}</h4>

                            <ul className="space-y-1">
                              {stage.contract_assertions.map((a, i) => (
                                <li key={i} className="flex items-start gap-1.5 text-[11px] text-emerald-300/95">
                                  <CheckCircle2 className="h-3.5 w-3.5 shrink-0 mt-0.5 text-emerald-400" />
                                  <span className="leading-snug">{a}</span>
                                </li>
                              ))}
                            </ul>

                            {metricEntries.length > 0 && (
                              <div className="grid grid-cols-2 gap-1.5">
                                {metricEntries.map(([k, v]) => (
                                  <div key={k} className="rounded-lg border border-zinc-800 bg-zinc-900/70 px-2 py-1">
                                    <div className="truncate font-mono text-[9px] text-zinc-500">{k}</div>
                                    <div className="truncate font-mono text-[11px] font-semibold text-zinc-200">{fmtMetric(v)}</div>
                                  </div>
                                ))}
                              </div>
                            )}

                            {stage.handoff_note && (
                              <div className="rounded-lg border border-zinc-800 bg-zinc-900/50 p-2.5 text-[11px] text-zinc-300 leading-snug">
                                <span className="font-semibold text-amber-300">Handoff: </span>
                                {stage.handoff_note}
                              </div>
                            )}
                          </div>
                        </div>

                        {idx < activeRun.stages.length - 1 && (
                          <div className="hidden 2xl:flex absolute -right-3 top-28 z-10 h-6 w-6 items-center justify-center rounded-full border border-amber-400/50 bg-zinc-950 text-amber-400 shadow-lg">
                            <ArrowRight className="h-3.5 w-3.5" />
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>

                {showProofStrip && activeRun.proof_strip_url && (
                  <div className="rounded-xl border border-zinc-800 bg-zinc-950 p-3 space-y-2">
                    <div className="flex items-center justify-between text-[11px] text-zinc-400">
                      <span className="font-semibold uppercase tracking-wider text-zinc-300">
                        4-Layer Side-by-Side Proof Strip
                      </span>
                      <a
                        href={mediaUrl(activeRun.proof_strip_url) || undefined}
                        target="_blank"
                        rel="noreferrer"
                        className="text-amber-300 hover:underline"
                      >
                        Open Full Resolution ↗
                      </a>
                    </div>
                    <img
                      src={mediaUrl(activeRun.proof_strip_url) || undefined}
                      alt={`${activeRun.label} proof strip`}
                      className="w-full min-h-[120px] rounded-lg border border-zinc-800 bg-black object-contain"
                    />
                  </div>
                )}
              </section>

              {/* 3. BLIND CRITIC TEND-TOWARDS-10 PASS LOG (Keeps ALL strong contenders, hides dogshit in collapsed toggle!) */}
              <section className="rounded-2xl border border-zinc-800 bg-zinc-900/45 p-5 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <ShieldAlert className="h-4 w-4 text-amber-400" />
                    <h3 className="text-xs font-bold uppercase tracking-wider text-zinc-200">
                      Kept Contenders &amp; Critic Passes (
                      {activeRun.critic_loop.filter((a) => a.kept_as_contender !== false).length} kept /{" "}
                      {activeRun.critic_loop.length} total)
                    </h3>
                  </div>
                  <div className="flex items-center gap-3">
                    <span className="text-[11px] text-zinc-400">
                      Weak passes filtered automatically — pick any kept contender below as active.
                    </span>
                    {activeRun.critic_loop.some((a) => a.kept_as_contender === false) && (
                      <button
                        type="button"
                        onClick={() => setShowFilteredPasses((v) => !v)}
                        className="rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1 text-[11px] text-zinc-300 hover:border-zinc-500"
                      >
                        {showFilteredPasses ? "Hide" : "Show"} Filtered Out (
                        {activeRun.critic_loop.filter((a) => a.kept_as_contender === false).length})
                      </button>
                    )}
                  </div>
                </div>

                <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                  {activeRun.critic_loop
                    .filter((att) => showFilteredPasses || att.kept_as_contender !== false)
                    .map((att) => {
                      const isActive = (activeRun.best_attempt || 1) === att.attempt;
                      const isKept = att.kept_as_contender !== false;
                      return (
                        <div
                          key={att.attempt}
                          className={`rounded-xl border bg-zinc-950/90 overflow-hidden flex flex-col ${
                            isActive ? "border-amber-400/60" : isKept ? "border-emerald-500/30" : "border-zinc-800 opacity-70"
                          }`}
                        >
                          <div className="flex items-center justify-between border-b border-zinc-800 bg-zinc-900/70 px-4 py-2.5 gap-2">
                            <span className="inline-flex items-center gap-1.5 font-mono text-xs font-bold text-zinc-100">
                              <Sparkles className="h-3.5 w-3.5 text-amber-400" />
                              Pass #{att.attempt}
                              {isActive ? (
                                <span className="rounded bg-amber-400/20 px-1.5 py-0.5 text-[10px] text-amber-300">ACTIVE</span>
                              ) : isKept ? (
                                <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] text-emerald-300">CONTENDER</span>
                              ) : (
                                <span className="rounded bg-rose-500/15 px-1.5 py-0.5 text-[10px] text-rose-300">FILTERED</span>
                              )}
                            </span>
                            <div className="flex items-center gap-2">
                              {!isActive && (
                                <button
                                  type="button"
                                  disabled={selectingPass !== null}
                                  onClick={() => void handleSelectPass(activeRun.shot_id, att.attempt)}
                                  className="rounded-lg border border-amber-400/40 bg-amber-400/10 px-2 py-0.5 text-[10px] font-semibold text-amber-200 hover:bg-amber-400/20 disabled:opacity-40"
                                >
                                  {selectingPass === att.attempt ? "Selecting..." : "Use This Pass"}
                                </button>
                              )}
                              <span className={`rounded-lg border px-2.5 py-0.5 font-mono text-xs font-bold ${scoreBadge(att.blind_artistic_score)}`}>
                                {att.blind_artistic_score.toFixed(1)}/10
                              </span>
                            </div>
                          </div>

                        {att.video_url ? (
                          <video
                            src={mediaUrl(att.video_url) || undefined}
                            poster={att.frame_url ? mediaUrl(att.frame_url) || undefined : undefined}
                            controls
                            playsInline
                            className="aspect-video w-full bg-black border-b border-zinc-800"
                          />
                        ) : att.frame_url ? (
                          <img
                            src={mediaUrl(att.frame_url) || undefined}
                            alt={`Pass ${att.attempt}`}
                            className="aspect-video w-full object-cover border-b border-zinc-800"
                          />
                        ) : null}

                        <div className="p-4 space-y-3 text-xs flex-1">
                          {att.artistic_verdict && (
                            <p className="text-zinc-200 leading-relaxed">
                              <span className="font-semibold text-amber-300">Blind Verdict: </span>
                              {att.artistic_verdict}
                            </p>
                          )}

                          {att.defects_found.length > 0 && (
                            <ul className="space-y-1 list-disc list-inside text-[11px] text-rose-200/90">
                              {att.defects_found.map((d, di) => (
                                <li key={di}>{d}</li>
                              ))}
                            </ul>
                          )}

                          {att.captain_adjustment_applied && (
                            <div className="rounded-lg border border-amber-500/35 bg-amber-500/10 p-2.5 text-[11px] text-amber-200 flex items-start gap-2">
                              <Wrench className="h-3.5 w-3.5 shrink-0 mt-0.5 text-amber-400" />
                              <div>
                                <span className="font-bold">Captain Adjustment → Pass #{att.attempt + 1}: </span>
                                <span>{att.captain_adjustment_applied}</span>
                              </div>
                            </div>
                          )}
                        </div>
                      </div>
                    );
                  })}
                </div>
              </section>
            </div>
          )}
        </>
      )}

      {/* 4. COLLAPSIBLE ADVANCED DRAWER: Historical Node Receipts & Version Swap (Absorbs old DAG & Evidence tab cleanly!) */}
      <section className="rounded-2xl border border-zinc-800 bg-zinc-900/35 overflow-hidden">
        <button
          type="button"
          onClick={() => setShowAdvancedReceipts((v) => !v)}
          className="flex w-full items-center justify-between px-5 py-3.5 text-left hover:bg-zinc-900/60 transition"
        >
          <div className="flex items-center gap-2 text-xs font-semibold text-zinc-300">
            {showAdvancedReceipts ? <ChevronDown className="h-4 w-4 text-amber-400" /> : <ChevronRight className="h-4 w-4 text-zinc-500" />}
            Advanced · Node QC Receipts, Historical Version Swaps &amp; Cross-Node Audit
          </div>
          <span className="text-[11px] text-zinc-500">{showAdvancedReceipts ? "Hide" : "Expand"}</span>
        </button>
        {showAdvancedReceipts && (
          <div className="border-t border-zinc-800 p-5">
            <DagEvidenceTab
              projects={projects}
              selectedProjectId={selectedProjectId}
              evidence={dagEvidence}
              loadingEvidence={loadingEvidence}
              onSelectProject={onSelectProject}
              onEvidenceAndProjectUpdated={onEvidenceAndProjectUpdated}
              onRefreshEvidence={onRefreshEvidence}
            />
          </div>
        )}
      </section>
    </div>
  );
}
