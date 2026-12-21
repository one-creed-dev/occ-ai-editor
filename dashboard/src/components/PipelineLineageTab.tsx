"use client";

import React, { useCallback, useEffect, useState } from "react";
import {
  ArrowRight,
  CheckCircle2,
  Database,
  Eye,
  Film,
  GitBranch,
  Layers,
  Loader2,
  Play,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  Sparkles,
  Wrench,
} from "lucide-react";
import {
  api,
  LineageStageArtifact,
  mediaUrl,
  ProjectHead,
  ProjectLineageResponse,
  ShotLineageRun,
} from "@/lib/api";

interface PipelineLineageTabProps {
  projects: ProjectHead[];
  selectedProjectId: string | null;
  onSelectProject: (projectId: string) => void;
  onOpenNodeWorkspace?: (nodeId: string) => void;
}

const STAGE_ACCENTS: Record<
  LineageStageArtifact["stage_id"],
  { badge: string; border: string; pill: string; dbtLabel: string }
> = {
  stg_raw_assembly: {
    badge: "bg-sky-500/15 text-sky-300 border-sky-500/30",
    border: "border-sky-500/30",
    pill: "bg-sky-500/10 text-sky-300",
    dbtLabel: "stg_raw_assembly",
  },
  int_vfx_foundry: {
    badge: "bg-violet-500/15 text-violet-300 border-violet-500/30",
    border: "border-violet-500/30",
    pill: "bg-violet-500/10 text-violet-300",
    dbtLabel: "int_vfx_foundry",
  },
  int_color_di: {
    badge: "bg-amber-500/15 text-amber-300 border-amber-500/30",
    border: "border-amber-500/30",
    pill: "bg-amber-500/10 text-amber-300",
    dbtLabel: "int_color_di",
  },
  mart_captions_qc: {
    badge: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
    border: "border-emerald-500/30",
    pill: "bg-emerald-500/10 text-emerald-300",
    dbtLabel: "mart_captions_qc",
  },
  mart_blind_critic: {
    badge: "bg-rose-500/15 text-rose-300 border-rose-500/30",
    border: "border-rose-500/30",
    pill: "bg-rose-500/10 text-rose-300",
    dbtLabel: "mart_blind_critic",
  },
};

function scoreBadgeClass(score: number): string {
  if (score >= 7.0) return "border-emerald-500/40 bg-emerald-500/15 text-emerald-300";
  if (score >= 5.5) return "border-amber-500/40 bg-amber-500/15 text-amber-300";
  return "border-rose-500/40 bg-rose-500/15 text-rose-300";
}

function formatMetricVal(v: unknown): string {
  if (typeof v === "boolean") return v ? "true" : "false";
  if (typeof v === "number") return Number.isInteger(v) ? String(v) : v.toFixed(3).replace(/0+$/, "").replace(/\.$/, "");
  if (v === null || v === undefined) return "—";
  return String(v);
}

export function PipelineLineageTab({
  projects,
  selectedProjectId,
  onSelectProject,
  onOpenNodeWorkspace,
}: PipelineLineageTabProps) {
  const [data, setData] = useState<ProjectLineageResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [activeShotId, setActiveShotId] = useState<string | null>(null);
  const [playingStageId, setPlayingStageId] = useState<string | null>(null);
  const [showProofStrip, setShowProofStrip] = useState(true);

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
      setError(err instanceof Error ? err.message : "Failed to load pipeline lineage");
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
      {/* Header Banner */}
      <div className="rounded-2xl border border-zinc-800 bg-gradient-to-br from-zinc-900 via-zinc-950 to-zinc-950 p-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-1.5 max-w-3xl">
            <div className="inline-flex items-center gap-2 rounded-full border border-amber-400/30 bg-amber-400/10 px-3 py-0.5 text-[11px] font-semibold uppercase tracking-wider text-amber-300">
              <GitBranch className="h-3.5 w-3.5" />
              Executable dbt-Style Video Layer DAG · Proof in the Workings Out
            </div>
            <h2 className="text-lg font-bold tracking-tight text-zinc-100">
              Pipeline Lineage &amp; Materialized Layer Handoffs
            </h2>
            <p className="text-xs leading-relaxed text-zinc-400">
              No fake layering and no static LUTs baked inside VFX scripts. Every shot below executes strictly through{" "}
              <span className="font-mono text-sky-300">stg_raw_assembly</span> →{" "}
              <span className="font-mono text-violet-300">int_vfx_foundry</span> →{" "}
              <span className="font-mono text-amber-300">int_color_di</span> →{" "}
              <span className="font-mono text-emerald-300">mart_captions_qc</span>, materializing real frames, playable stage
              videos, contract assertions, and closed Blind Critic iteration loops at every edge.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <select
              value={pid}
              onChange={(e) => onSelectProject(e.target.value)}
              className="rounded-xl border border-zinc-800 bg-zinc-900 px-3 py-2 text-xs text-zinc-200 focus:border-amber-400 focus:outline-none"
            >
              {projects.map((p) => (
                <option key={p.project_id} value={p.project_id}>
                  {p.project_id}
                </option>
              ))}
            </select>
            <button
              type="button"
              onClick={() => void load()}
              disabled={loading}
              className="inline-flex items-center gap-1.5 rounded-xl border border-zinc-800 bg-zinc-900 px-3 py-2 text-xs font-medium text-zinc-200 hover:border-amber-400/50 transition disabled:opacity-50"
            >
              {loading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <RefreshCw className="h-3.5 w-3.5" />}
              Refresh Lineage
            </button>
          </div>
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
          {error}
        </div>
      )}

      {/* Macro 10-Node Vertical/Horizontal Architecture Graph */}
      {data && data.macro_dag_layers.length > 0 && (
        <section className="rounded-2xl border border-zinc-800 bg-zinc-900/40 p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Database className="h-4 w-4 text-amber-400" />
              <h3 className="text-xs font-bold uppercase tracking-wider text-zinc-200">
                1. Full Studio Layer Contract (Sources → Staging → Intermediate → Mart + Feedback Loop)
              </h3>
            </div>
            <span className="rounded-lg border border-zinc-800 bg-zinc-950 px-2.5 py-1 font-mono text-[10px] text-zinc-400">
              {data.architecture_version}
            </span>
          </div>

          <div className="grid grid-cols-1 gap-3 xl:grid-cols-5">
            {data.macro_dag_layers.map((layer, idx) => {
              const kindStyle =
                layer.dbt_kind === "source"
                  ? "border-zinc-700 bg-zinc-950/90"
                  : layer.dbt_kind === "staging"
                    ? "border-sky-500/35 bg-sky-950/15"
                    : layer.dbt_kind === "intermediate"
                      ? layer.layer_id === "int_vfx_foundry"
                        ? "border-violet-500/35 bg-violet-950/15"
                        : "border-amber-500/35 bg-amber-950/15"
                      : "border-emerald-500/35 bg-emerald-950/15";

              return (
                <div key={layer.layer_id} className="relative flex flex-col">
                  <div className={`flex-1 rounded-xl border p-3.5 space-y-2.5 ${kindStyle}`}>
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-[10px] font-bold uppercase tracking-wider text-zinc-300">
                        {layer.title}
                      </span>
                      <span className="rounded bg-zinc-900 px-1.5 py-0.5 font-mono text-[9px] uppercase text-zinc-400 border border-zinc-800">
                        {layer.dbt_kind}
                      </span>
                    </div>

                    <div className="space-y-2">
                      {layer.nodes.map((node) => (
                        <button
                          key={node.id}
                          type="button"
                          onClick={() => onOpenNodeWorkspace?.(node.id)}
                          className="w-full rounded-lg border border-zinc-800/90 bg-zinc-950/85 p-2.5 text-left hover:border-amber-400/50 transition group"
                        >
                          <div className="flex items-center justify-between gap-1">
                            <span className="text-xs font-semibold text-zinc-100 group-hover:text-amber-300">
                              {node.label}
                            </span>
                            <Layers className="h-3 w-3 text-zinc-500 group-hover:text-amber-400" />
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

          <div className="flex flex-wrap items-center gap-2 rounded-xl border border-amber-500/25 bg-amber-500/5 px-3.5 py-2 text-[11px] text-amber-200/90">
            <RotateCcw className="h-3.5 w-3.5 text-amber-400 shrink-0" />
            <span>
              <strong>Closed Blind Critic Loop:</strong> When <span className="font-mono">mart_captions_qc</span> scores{" "}
              <span className="font-mono">&lt; 7.0/10</span>, the Blind Critic returns concrete visual defects directly to{" "}
              <span className="font-mono">int_color_di</span> / <span className="font-mono">int_vfx_foundry</span>, triggering an
              automatic Pass 2 re-materialization with logged parameter deltas.
            </span>
          </div>
        </section>
      )}

      {/* Materialized Shot Selector */}
      {loading && !data ? (
        <div className="flex items-center justify-center gap-2 rounded-2xl border border-zinc-800 bg-zinc-900/40 p-16 text-xs text-zinc-400">
          <Loader2 className="h-4 w-4 animate-spin text-amber-400" />
          Loading materialized dbt lineage runs from GCS...
        </div>
      ) : !data || data.runs.length === 0 ? (
        <div className="rounded-2xl border border-zinc-800 bg-zinc-900/40 p-12 text-center space-y-2">
          <p className="text-sm font-semibold text-zinc-200">No materialized 4-stage lineage runs for {pid} yet.</p>
          <p className="text-xs text-zinc-400">
            Run <span className="font-mono text-amber-300">core/layer_pipeline.py</span> on a shot to emit real Stage 1–4
            intermediate frames, videos, assertions, and Blind Critic loop receipts.
          </p>
        </div>
      ) : (
        <>
          {/* Shot Selector Bar */}
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-bold uppercase tracking-wider text-zinc-300">
                2. Live Materialized Shot Lineage Runs ({data.runs.length})
              </h3>
              <span className="text-[11px] text-zinc-500">
                Click any shot to inspect every intermediate pixel handoff &amp; critic iteration
              </span>
            </div>
            <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
              {data.runs.map((run) => {
                const selected = activeRun?.shot_id === run.shot_id;
                const passCount = run.critic_loop.length;
                const firstScore = run.critic_loop[0]?.blind_artistic_score ?? run.final_score;
                const improved = run.final_score > firstScore;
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
                      <span className="font-mono text-[10px] uppercase tracking-wider text-zinc-400">
                        {run.shot_id} · {run.window_start_s.toFixed(1)}s–{run.window_end_s.toFixed(1)}s
                      </span>
                      <span
                        className={`rounded-lg border px-2 py-0.5 font-mono text-[11px] font-bold ${scoreBadgeClass(
                          run.final_score
                        )}`}
                      >
                        {run.final_score.toFixed(1)}/10
                      </span>
                    </div>
                    <p className="mt-1.5 text-xs font-semibold text-zinc-100 leading-snug">{run.label}</p>
                    <div className="mt-2.5 flex flex-wrap items-center gap-1.5 text-[10px]">
                      <span className="rounded bg-zinc-950 border border-zinc-800 px-2 py-0.5 text-zinc-300">
                        {run.stages.length} dbt stages
                      </span>
                      <span className="rounded bg-zinc-950 border border-zinc-800 px-2 py-0.5 text-zinc-300">
                        {passCount} critic {passCount === 1 ? "pass" : "passes"}
                      </span>
                      {improved && (
                        <span className="rounded bg-emerald-500/15 border border-emerald-500/30 px-2 py-0.5 text-emerald-300 font-semibold">
                          +{ (run.final_score - firstScore).toFixed(1) } self-fix gain
                        </span>
                      )}
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Active Shot 4-Stage Materialized DAG Graph */}
          {activeRun && (
            <div className="space-y-6">
              <section className="rounded-2xl border border-zinc-800 bg-zinc-900/45 p-5 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-800 pb-3.5">
                  <div>
                    <div className="flex items-center gap-2">
                      <Film className="h-4 w-4 text-amber-400" />
                      <h3 className="text-sm font-bold text-zinc-100">{activeRun.label}</h3>
                    </div>
                    <p className="mt-0.5 text-xs text-zinc-400">
                      Window <span className="font-mono text-zinc-200">{activeRun.window_start_s.toFixed(2)}s → {activeRun.window_end_s.toFixed(2)}s</span>{" "}
                      · Every card below is a real materialized artifact saved to GCS before the next node executed.
                    </p>
                  </div>
                  <div className="flex items-center gap-2">
                    {activeRun.proof_strip_url && (
                      <button
                        type="button"
                        onClick={() => setShowProofStrip((v) => !v)}
                        className="inline-flex items-center gap-1.5 rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs font-medium text-zinc-200 hover:border-amber-400/50"
                      >
                        <Eye className="h-3.5 w-3.5 text-amber-400" />
                        {showProofStrip ? "Hide" : "Show"} 4-Column Proof Strip
                      </button>
                    )}
                    <span
                      className={`rounded-xl border px-3 py-1.5 font-mono text-xs font-bold ${scoreBadgeClass(
                        activeRun.final_score
                      )}`}
                    >
                      Blind Critic Final: {activeRun.final_score.toFixed(1)}/10
                    </span>
                  </div>
                </div>

                {/* 4-Stage Horizontal Materialized Cards with Directional Edges */}
                <div className="grid grid-cols-1 gap-4 lg:grid-cols-2 2xl:grid-cols-4">
                  {activeRun.stages.map((stage, idx) => {
                    const accent = STAGE_ACCENTS[stage.stage_id] ?? STAGE_ACCENTS.mart_captions_qc;
                    const isPlaying = playingStageId === `${activeRun.shot_id}:${stage.stage_id}`;
                    const stageImg = mediaUrl(stage.frame_url);
                    const stageVid = mediaUrl(stage.video_url);
                    const metricEntries = Object.entries(stage.metrics || {});

                    return (
                      <div key={stage.stage_id} className="relative flex flex-col">
                        <div className={`flex-1 flex flex-col rounded-2xl border bg-zinc-950/90 overflow-hidden ${accent.border}`}>
                          {/* Card Top Header */}
                          <div className="flex items-center justify-between gap-2 border-b border-zinc-800/90 bg-zinc-900/70 px-3.5 py-2.5">
                            <span className={`rounded-md border px-2 py-0.5 font-mono text-[10px] font-bold ${accent.badge}`}>
                              {accent.dbtLabel}
                            </span>
                            <span className="font-mono text-[10px] text-zinc-400">
                              owner: <strong className="text-zinc-200">{stage.node_owner}</strong> · {stage.duration_s.toFixed(1)}s
                            </span>
                          </div>

                          {/* Actual Materialized Frame OR Playable Video */}
                          <div className="relative aspect-video w-full bg-black border-b border-zinc-800/80">
                            {isPlaying && stageVid ? (
                              <video
                                key={stageVid}
                                src={stageVid}
                                controls
                                autoPlay
                                playsInline
                                className="h-full w-full object-contain bg-black"
                              />
                            ) : stageImg ? (
                              <img
                                src={stageImg}
                                alt={stage.title}
                                className="h-full w-full object-cover"
                              />
                            ) : (
                              <div className="flex h-full items-center justify-center text-xs text-zinc-500">
                                No frame materialized
                              </div>
                            )}

                            {stageVid && (
                              <button
                                type="button"
                                onClick={() =>
                                  setPlayingStageId(isPlaying ? null : `${activeRun.shot_id}:${stage.stage_id}`)
                                }
                                className="absolute bottom-2 right-2 inline-flex items-center gap-1 rounded-lg border border-zinc-700/90 bg-zinc-950/90 px-2.5 py-1 text-[11px] font-semibold text-amber-300 backdrop-blur hover:border-amber-400"
                              >
                                <Play className="h-3 w-3 fill-current" />
                                {isPlaying ? "Show Still Frame" : "Play Stage Video"}
                              </button>
                            )}
                          </div>

                          {/* Card Body: Title, Assertions, Metrics, Handoff */}
                          <div className="flex-1 p-3.5 space-y-3 text-xs">
                            <div>
                              <h4 className="font-semibold text-zinc-100">{stage.title}</h4>
                              {stage.upstream_stage && (
                                <p className="mt-0.5 font-mono text-[10px] text-zinc-500">
                                  upstream ← {stage.upstream_stage}
                                </p>
                              )}
                            </div>

                            {/* dbt Contract Assertions */}
                            <div className="space-y-1">
                              <p className="text-[10px] font-bold uppercase tracking-wider text-zinc-400">
                                Contract Assertions (dbt tests)
                              </p>
                              <ul className="space-y-1">
                                {stage.contract_assertions.map((a, i) => (
                                  <li key={i} className="flex items-start gap-1.5 text-[11px] text-emerald-300/95">
                                    <CheckCircle2 className="h-3.5 w-3.5 shrink-0 mt-0.5 text-emerald-400" />
                                    <span className="font-mono leading-snug">{a}</span>
                                  </li>
                                ))}
                              </ul>
                            </div>

                            {/* Measured Pixel / Telemetry Metrics */}
                            {metricEntries.length > 0 && (
                              <div className="space-y-1">
                                <p className="text-[10px] font-bold uppercase tracking-wider text-zinc-400">
                                  Measured Handoff Telemetry
                                </p>
                                <div className="grid grid-cols-2 gap-1.5">
                                  {metricEntries.map(([k, v]) => (
                                    <div
                                      key={k}
                                      className="rounded-lg border border-zinc-800 bg-zinc-900/70 px-2 py-1"
                                    >
                                      <div className="truncate font-mono text-[9px] text-zinc-500">{k}</div>
                                      <div className="truncate font-mono text-[11px] font-semibold text-zinc-200">
                                        {formatMetricVal(v)}
                                      </div>
                                    </div>
                                  ))}
                                </div>
                              </div>
                            )}

                            {/* Handoff Note */}
                            {stage.handoff_note && (
                              <div className="rounded-lg border border-zinc-800 bg-zinc-900/50 p-2.5 text-[11px] text-zinc-300 leading-snug">
                                <span className="font-semibold text-amber-300">Handoff: </span>
                                {stage.handoff_note}
                              </div>
                            )}
                          </div>
                        </div>

                        {/* Flow Arrow on 2xl */}
                        {idx < activeRun.stages.length - 1 && (
                          <div className="hidden 2xl:flex absolute -right-3 top-28 z-10 h-6 w-6 items-center justify-center rounded-full border border-amber-400/50 bg-zinc-950 text-amber-400 shadow-lg">
                            <ArrowRight className="h-3.5 w-3.5" />
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>

                {/* 4-Column Full Proof Strip */}
                {showProofStrip && activeRun.proof_strip_url && (
                  <div className="rounded-xl border border-zinc-800 bg-zinc-950 p-3 space-y-2">
                    <div className="flex items-center justify-between text-[11px] text-zinc-400">
                      <span className="font-semibold uppercase tracking-wider text-zinc-300">
                        Side-by-Side 4-Stage Visual Proof Strip (Stage 1 → Stage 2 → Stage 3 → Stage 4)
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
                      alt={`${activeRun.label} 4-stage proof strip`}
                      className="w-full rounded-lg border border-zinc-800"
                    />
                  </div>
                )}
              </section>

              {/* Closed Blind Defect-First Critic Loop Drawer */}
              <section className="rounded-2xl border border-zinc-800 bg-zinc-900/45 p-5 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <ShieldAlert className="h-4 w-4 text-amber-400" />
                    <h3 className="text-xs font-bold uppercase tracking-wider text-zinc-200">
                      3. Closed Blind Defect-First Critic Loop ({activeRun.critic_loop.length}{" "}
                      {activeRun.critic_loop.length === 1 ? "Pass" : "Passes"})
                    </h3>
                  </div>
                  <span className="text-[11px] text-zinc-400">
                    The critic never sees technical prompts — it hunts visual defects first, then forces the Captain to adjust &amp;
                    re-run.
                  </span>
                </div>

                <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                  {activeRun.critic_loop.map((att) => (
                    <div
                      key={att.attempt}
                      className="rounded-xl border border-zinc-800 bg-zinc-950/90 overflow-hidden flex flex-col"
                    >
                      <div className="flex items-center justify-between border-b border-zinc-800 bg-zinc-900/70 px-4 py-2.5">
                        <span className="inline-flex items-center gap-1.5 font-mono text-xs font-bold text-zinc-100">
                          <Sparkles className="h-3.5 w-3.5 text-amber-400" />
                          Pass #{att.attempt}
                        </span>
                        <span
                          className={`rounded-lg border px-2.5 py-0.5 font-mono text-xs font-bold ${scoreBadgeClass(
                            att.blind_artistic_score
                          )}`}
                        >
                          {att.blind_artistic_score.toFixed(1)}/10
                        </span>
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
                          <div className="space-y-1">
                            <p className="text-[10px] font-bold uppercase tracking-wider text-rose-300">
                              Defects Flagged by Blind Critic
                            </p>
                            <ul className="space-y-1 list-disc list-inside text-[11px] text-rose-200/90">
                              {att.defects_found.map((d, di) => (
                                <li key={di}>{d}</li>
                              ))}
                            </ul>
                          </div>
                        )}

                        {att.tech_post_mortem && (
                          <div className="rounded-lg border border-zinc-800 bg-zinc-900/60 p-2.5 text-[11px] text-zinc-400">
                            <span className="font-semibold text-zinc-300">Internal Tech Post-Mortem: </span>
                            {att.tech_post_mortem}
                          </div>
                        )}

                        {att.captain_adjustment_applied && (
                          <div className="rounded-lg border border-amber-500/35 bg-amber-500/10 p-2.5 text-[11px] text-amber-200 flex items-start gap-2">
                            <Wrench className="h-3.5 w-3.5 shrink-0 mt-0.5 text-amber-400" />
                            <div>
                              <span className="font-bold">Captain Adjustment → Next Pass: </span>
                              <span className="font-mono">{att.captain_adjustment_applied}</span>
                            </div>
                          </div>
                        )}
                      </div>
                    </div>
                  ))}
                </div>
              </section>
            </div>
          )}
        </>
      )}
    </div>
  );
}
