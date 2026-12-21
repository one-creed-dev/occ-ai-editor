"use client";

import React, { useCallback, useEffect, useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  BookOpen,
  CalendarCheck2,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Compass,
  ExternalLink,
  Film,
  Layers,
  Loader2,
  MessageSquare,
  Play,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
  Sparkles,
  Wrench,
} from "lucide-react";
import {
  api,
  ConstitutionRule,
  DagEvidenceResponse,
  DepartmentProfile,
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

function toolStatusBadge(status: "active" | "needs_upgrade" | "deprecated"): string {
  if (status === "needs_upgrade") return "border-amber-500/40 bg-amber-500/15 text-amber-300";
  if (status === "deprecated") return "border-rose-500/40 bg-rose-500/15 text-rose-300";
  return "border-emerald-500/35 bg-emerald-500/10 text-emerald-300";
}

function runStatusBadge(status: string): string {
  if (status === "clean") return "border-emerald-500/40 bg-emerald-500/15 text-emerald-300";
  if (status === "friction") return "border-amber-500/40 bg-amber-500/15 text-amber-300";
  return "border-sky-500/40 bg-sky-500/15 text-sky-300";
}

function scoreBadge(score: number): string {
  if (score >= 7.5) return "border-emerald-500/40 bg-emerald-500/15 text-emerald-300";
  if (score >= 5.5) return "border-amber-500/40 bg-amber-500/15 text-amber-300";
  return "border-rose-500/40 bg-rose-500/15 text-rose-300";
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
  const [constitution, setConstitution] = useState<ConstitutionRule[]>([]);
  const [departments, setDepartments] = useState<DepartmentProfile[]>([]);
  const [selectedNodeId, setSelectedNodeId] = useState<string>("3d_set_world");
  const [loading, setLoading] = useState(false);
  const [auditingNode, setAuditingNode] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [showConstitution, setShowConstitution] = useState(true);
  const [showTechnicalRuns, setShowTechnicalRuns] = useState(false);
  const [showAdvancedReceipts, setShowAdvancedReceipts] = useState(false);
  const [activeShotId, setActiveShotId] = useState<string | null>(null);
  const [playingStageId, setPlayingStageId] = useState<string | null>(null);

  const pid = selectedProjectId || "little_history_reel_3";

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [linRes, studioRes] = await Promise.all([
        api.getLineage(pid),
        api.getStudioDepartments(),
      ]);
      setData(linRes);
      setConstitution(studioRes.constitution || []);
      setDepartments(studioRes.departments || []);
      if (linRes.runs.length > 0) {
        setActiveShotId((prev) =>
          prev && linRes.runs.some((r) => r.shot_id === prev) ? prev : linRes.runs[0].shot_id
        );
      } else {
        setActiveShotId(null);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load studio pipeline");
    } finally {
      setLoading(false);
    }
  }, [pid]);

  useEffect(() => {
    void load();
  }, [load]);

  const handleAudit = async (nodeId?: string) => {
    setAuditingNode(nodeId || "__all__");
    setError(null);
    try {
      await api.runDepartmentAudit(nodeId);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Department audit failed");
    } finally {
      setAuditingNode(null);
    }
  };

  const deptById = new Map(departments.map((d) => [d.node_id, d]));
  const selectedDept: DepartmentProfile | null =
    deptById.get(selectedNodeId) || departments[0] || null;

  const activeRun: ShotLineageRun | null =
    data?.runs.find((r) => r.shot_id === activeShotId) || data?.runs[0] || null;

  return (
    <div className="space-y-6">
      {/* 1. STUDIO FLOW MAP — EVERY CAPTAIN + BLIND CRITIC */}
      <section className="rounded-2xl border border-zinc-800 bg-gradient-to-br from-zinc-900/90 via-zinc-950 to-zinc-950 p-5 space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-1 max-w-3xl">
            <div className="flex items-center gap-2 text-[11px] font-semibold uppercase tracking-wider text-amber-300">
              <Layers className="h-3.5 w-3.5" />
              Studio Command · Captains &amp; Rulebook
            </div>
            <h2 className="text-lg font-bold tracking-tight text-zinc-100">
              How Every Video Moves Through the Studio
            </h2>
            <p className="text-xs leading-relaxed text-zinc-400">
              Every department is led by an autonomous <strong className="text-zinc-200">Captain</strong> operating under the Studio Constitution,
              ending with the independent <strong className="text-zinc-200">In-Context Blind Critic</strong>.
              Click any Captain below to read their live department briefing, tools, learnings, and feedback for you.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => setShowConstitution((v) => !v)}
              className="inline-flex items-center gap-1.5 rounded-xl border border-zinc-800 bg-zinc-900 px-3 py-2 text-xs font-medium text-zinc-200 hover:border-amber-400/50 transition"
            >
              <ShieldCheck className="h-3.5 w-3.5 text-amber-400" />
              Constitution ({constitution.length})
              {showConstitution ? <ChevronDown className="h-3.5 w-3.5 text-zinc-500" /> : <ChevronRight className="h-3.5 w-3.5 text-zinc-500" />}
            </button>
            <button
              type="button"
              onClick={() => void handleAudit()}
              disabled={auditingNode !== null}
              className="inline-flex items-center gap-1.5 rounded-xl border border-amber-500/35 bg-amber-500/10 px-3 py-2 text-xs font-medium text-amber-200 hover:bg-amber-500/20 transition disabled:opacity-50"
            >
              {auditingNode === "__all__" ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Compass className="h-3.5 w-3.5" />
              )}
              Audit All Departments
            </button>
            <button
              type="button"
              onClick={() => void load()}
              disabled={loading}
              className="inline-flex items-center gap-1.5 rounded-xl border border-zinc-800 bg-zinc-900 px-3 py-2 text-xs font-medium text-zinc-200 hover:border-amber-400/50 transition disabled:opacity-50"
            >
              {loading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <RefreshCw className="h-3.5 w-3.5" />}
              Refresh
            </button>
          </div>
        </div>

        {/* GLOBAL STUDIO CONSTITUTION (TIER 1) */}
        {showConstitution && constitution.length > 0 && (
          <div className="rounded-xl border border-amber-500/25 bg-amber-500/[0.04] p-4 space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-[11px] font-bold uppercase tracking-wider text-amber-300">
                <ShieldCheck className="h-3.5 w-3.5" />
                Studio Constitution · Global Rules for Every Captain
              </div>
              <span className="text-[10px] text-zinc-500">
                Tier 1 Global Principles · Captains own Tier 2 department craft
              </span>
            </div>
            <div className="grid grid-cols-1 gap-2 md:grid-cols-2 xl:grid-cols-5">
              {constitution.map((rule) => (
                <div
                  key={rule.rule_id}
                  className="rounded-lg border border-zinc-800/90 bg-zinc-950/80 p-2.5 space-y-1"
                  title={rule.directive}
                >
                  <div className="text-[11px] font-semibold text-zinc-100 leading-snug">
                    {rule.title}
                  </div>
                  <p className="text-[11px] leading-snug text-zinc-400">{rule.summary}</p>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* LEFT-TO-RIGHT CAPTAIN FLOW MAP */}
        {data && data.macro_dag_layers.length > 0 && (
          <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-6">
            {data.macro_dag_layers.map((layer, idx) => {
              const cardAccent =
                idx === 0
                  ? "border-zinc-700/80 bg-zinc-950/90"
                  : idx === 1
                    ? "border-sky-500/30 bg-sky-950/10"
                    : idx === 2
                      ? "border-violet-500/30 bg-violet-950/10"
                      : idx === 3
                        ? "border-amber-500/30 bg-amber-950/10"
                        : idx === 4
                          ? "border-emerald-500/30 bg-emerald-950/10"
                          : "border-rose-500/30 bg-rose-950/10";

              return (
                <div key={layer.layer_id} className="relative flex flex-col">
                  <div className={`flex-1 rounded-xl border p-3 space-y-2 ${cardAccent}`}>
                    <div className="text-[10px] font-bold uppercase tracking-wider text-zinc-300">
                      {layer.title}
                    </div>
                    <div className="space-y-2">
                      {layer.nodes.map((node) => {
                        const prof = deptById.get(node.id);
                        const isSelected = selectedDept?.node_id === node.id;
                        const needsUpgradeCount = (prof?.tools_and_capabilities || []).filter(
                          (t) => t.status === "needs_upgrade"
                        ).length;
                        const fbCount = prof?.feedback_for_director?.length || 0;
                        return (
                          <button
                            key={node.id}
                            type="button"
                            onClick={() => setSelectedNodeId(node.id)}
                            className={`w-full rounded-lg border p-2.5 text-left transition group ${
                              isSelected
                                ? "border-amber-400 bg-amber-400/10 shadow-[0_0_0_1px_rgba(251,191,36,0.28)]"
                                : "border-zinc-800/90 bg-zinc-950/85 hover:border-zinc-600"
                            }`}
                          >
                            <div className="flex items-start justify-between gap-1.5">
                              <span
                                className={`text-xs font-semibold leading-snug ${
                                  isSelected ? "text-amber-200" : "text-zinc-100 group-hover:text-amber-300"
                                }`}
                              >
                                {node.label}
                              </span>
                              {needsUpgradeCount > 0 ? (
                                <span
                                  title={`${needsUpgradeCount} tool(s) flagged for upgrade`}
                                  className="mt-0.5 h-2 w-2 shrink-0 rounded-full bg-amber-400"
                                />
                              ) : prof?.last_tech_check_date ? (
                                <span
                                  title="Department audited & up to date"
                                  className="mt-0.5 h-2 w-2 shrink-0 rounded-full bg-emerald-400"
                                />
                              ) : null}
                            </div>
                            <p className="mt-1 text-[11px] leading-snug text-zinc-400">{node.role}</p>
                            {prof && (
                              <div className="mt-2 flex flex-wrap items-center gap-1.5 text-[10px] text-zinc-500">
                                <span>{prof.tools_and_capabilities.length} tools</span>
                                {fbCount > 0 && (
                                  <>
                                    <span>·</span>
                                    <span className="text-amber-300/90">{fbCount} notes</span>
                                  </>
                                )}
                              </div>
                            )}
                          </button>
                        );
                      })}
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
      </section>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
          {error}
        </div>
      )}

      {/* 2. CAPTAIN DEPARTMENT BRIEFING (LIVE, CAPTAIN-AUTHORED, 4 CLEAN SECTIONS) */}
      {selectedDept && (
        <section className="rounded-2xl border border-zinc-800 bg-zinc-900/50 p-5 space-y-5">
          {/* Header */}
          <div className="flex flex-wrap items-start justify-between gap-4 border-b border-zinc-800 pb-4">
            <div className="space-y-1.5 max-w-3xl">
              <div className="flex flex-wrap items-center gap-2">
                <span className="rounded-md border border-zinc-700 bg-zinc-950 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-zinc-300">
                  {selectedDept.layer_title}
                </span>
                <span
                  className={`rounded-md border px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider ${runStatusBadge(
                    selectedDept.last_run_debrief?.run_status || "audited"
                  )}`}
                >
                  {selectedDept.last_run_debrief?.run_status || "audited"}
                </span>
                {selectedDept.last_tech_check_date && (
                  <span className="inline-flex items-center gap-1 rounded-md border border-zinc-800 bg-zinc-950 px-2 py-0.5 text-[10px] text-zinc-400">
                    <CalendarCheck2 className="h-3 w-3 text-emerald-400" />
                    Weekly Tech Check: {selectedDept.last_tech_check_date}
                  </span>
                )}
              </div>
              <h3 className="text-lg font-bold text-zinc-100">{selectedDept.captain_title}</h3>
              <p className="text-xs text-zinc-400 leading-relaxed">{selectedDept.mission}</p>
              {selectedDept.audit_summary && (
                <p className="text-xs text-zinc-200 leading-relaxed pt-1">{selectedDept.audit_summary}</p>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => void handleAudit(selectedDept.node_id)}
                disabled={auditingNode !== null}
                className="inline-flex items-center gap-1.5 rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2 text-xs font-medium text-zinc-200 hover:border-amber-400/50 transition disabled:opacity-50"
              >
                {auditingNode === selectedDept.node_id ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin text-amber-400" />
                ) : (
                  <RotateCcw className="h-3.5 w-3.5 text-amber-400" />
                )}
                Re-Audit Captain
              </button>
              <button
                type="button"
                onClick={() => onOpenDepartment(selectedDept.node_id)}
                className="inline-flex items-center gap-1.5 rounded-xl border border-zinc-800 bg-zinc-900 px-3 py-2 text-xs font-medium text-zinc-300 hover:border-zinc-600 transition"
              >
                Deep Workspace
                <ExternalLink className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>

          {/* 4 Clean Plain-English Sections */}
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            {/* Card 1: Tools, Capabilities & Weekly Tech Check */}
            <div className="rounded-xl border border-zinc-800 bg-zinc-950/75 p-4 space-y-3">
              <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-zinc-200">
                <Wrench className="h-3.5 w-3.5 text-amber-400" />
                1. Tools &amp; Capabilities (Owned by This Captain)
              </div>
              {selectedDept.tech_check_summary && (
                <div className="rounded-lg border border-sky-500/20 bg-sky-500/[0.06] px-3 py-2 text-xs text-sky-100/90 leading-relaxed">
                  <span className="font-semibold text-sky-300">Latest Tech Check: </span>
                  {selectedDept.tech_check_summary}
                </div>
              )}
              <div className="space-y-2">
                {selectedDept.tools_and_capabilities.length === 0 ? (
                  <p className="text-xs text-zinc-500">No tools cataloged yet — run an audit.</p>
                ) : (
                  selectedDept.tools_and_capabilities.map((t, idx) => (
                    <div
                      key={`${t.name}-${idx}`}
                      className="rounded-lg border border-zinc-800/80 bg-zinc-900/55 px-3 py-2 space-y-1"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="text-xs font-semibold text-zinc-100">{t.name}</span>
                        <div className="flex items-center gap-1.5">
                          <span className="rounded bg-zinc-950 px-1.5 py-0.5 text-[10px] text-zinc-400">
                            {t.kind}
                          </span>
                          <span
                            className={`rounded border px-1.5 py-0.5 text-[10px] font-semibold uppercase ${toolStatusBadge(
                              t.status
                            )}`}
                          >
                            {t.status.replace("_", " ")}
                          </span>
                        </div>
                      </div>
                      {t.summary && <p className="text-[11px] text-zinc-400 leading-snug">{t.summary}</p>}
                    </div>
                  ))
                )}
              </div>
              {selectedDept.techniques.length > 0 && (
                <div className="pt-1 space-y-1.5">
                  <div className="text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
                    Techniques Known
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {selectedDept.techniques.map((tech, idx) => (
                      <span
                        key={idx}
                        className="rounded-md border border-zinc-800 bg-zinc-900 px-2 py-0.5 text-[11px] text-zinc-300"
                      >
                        {tech}
                      </span>
                    ))}
                  </div>
                </div>
              )}
            </div>

            {/* Card 2: Department Principles & Cumulative Learnings */}
            <div className="rounded-xl border border-zinc-800 bg-zinc-950/75 p-4 space-y-3">
              <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-zinc-200">
                <BookOpen className="h-3.5 w-3.5 text-emerald-400" />
                2. Principles &amp; Learnings (Cumulative Playbook)
              </div>
              {selectedDept.principles_and_learnings.length === 0 ? (
                <p className="text-xs text-zinc-500">No department learnings recorded yet.</p>
              ) : (
                <ul className="space-y-2">
                  {selectedDept.principles_and_learnings.map((item, idx) => (
                    <li
                      key={idx}
                      className="flex items-start gap-2 rounded-lg border border-zinc-800/70 bg-zinc-900/40 px-3 py-2 text-xs text-zinc-200 leading-relaxed"
                    >
                      <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400 shrink-0 mt-0.5" />
                      <span>{item}</span>
                    </li>
                  ))}
                </ul>
              )}
            </div>

            {/* Card 3: Last Run Debrief ("How We Got Here") */}
            <div className="rounded-xl border border-zinc-800 bg-zinc-950/75 p-4 space-y-3">
              <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-zinc-200">
                <Sparkles className="h-3.5 w-3.5 text-violet-400" />
                3. Last Run Debrief · How We Got Here
              </div>
              {selectedDept.last_run_debrief?.how_we_got_here ? (
                <p className="text-xs text-zinc-200 leading-relaxed">
                  {selectedDept.last_run_debrief.how_we_got_here}
                </p>
              ) : (
                <p className="text-xs text-zinc-500">No run debrief logged yet.</p>
              )}
              {selectedDept.last_run_debrief?.winning_take_summary && (
                <div className="rounded-lg border border-zinc-800 bg-zinc-900/60 p-3 space-y-1">
                  <div className="text-[10px] font-bold uppercase tracking-wider text-zinc-400">
                    Current Winning State
                  </div>
                  <p className="text-xs text-zinc-300 leading-relaxed">
                    {selectedDept.last_run_debrief.winning_take_summary}
                  </p>
                </div>
              )}
              {selectedDept.last_run_debrief?.genai_justification && (
                <div className="rounded-lg border border-amber-500/35 bg-amber-500/10 p-3 space-y-1">
                  <div className="flex items-center gap-1.5 text-[10px] font-bold uppercase tracking-wider text-amber-300">
                    <AlertTriangle className="h-3.5 w-3.5" />
                    Generative AI Justification Report
                  </div>
                  <p className="text-xs text-amber-100/90 leading-relaxed">
                    {selectedDept.last_run_debrief.genai_justification}
                  </p>
                </div>
              )}
            </div>

            {/* Card 4: Honest Feedback for the Director */}
            <div className="rounded-xl border border-amber-500/25 bg-zinc-950/85 p-4 space-y-3">
              <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-amber-300">
                <MessageSquare className="h-3.5 w-3.5" />
                4. Feedback for You (The Director)
              </div>
              {selectedDept.feedback_for_director.length === 0 ? (
                <p className="text-xs text-zinc-500">No open feedback from this Captain right now.</p>
              ) : (
                <ul className="space-y-2">
                  {selectedDept.feedback_for_director.map((fb, idx) => (
                    <li
                      key={idx}
                      className="rounded-lg border border-amber-500/20 bg-amber-500/[0.04] px-3 py-2.5 text-xs text-zinc-100 leading-relaxed"
                    >
                      {fb}
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </div>
        </section>
      )}

      {/* 3. OPTIONAL TECHNICAL LAYER INSPECTOR (COLLAPSED BY DEFAULT — ZERO CLUTTER!) */}
      <section className="rounded-2xl border border-zinc-800/80 bg-zinc-950/60 overflow-hidden">
        <button
          type="button"
          onClick={() => setShowTechnicalRuns((v) => !v)}
          className="w-full flex items-center justify-between gap-3 px-5 py-3.5 text-left hover:bg-zinc-900/50 transition"
        >
          <div className="flex items-center gap-2">
            {showTechnicalRuns ? (
              <ChevronDown className="h-4 w-4 text-zinc-400" />
            ) : (
              <ChevronRight className="h-4 w-4 text-zinc-400" />
            )}
            <Film className="h-4 w-4 text-zinc-400" />
            <span className="text-xs font-semibold text-zinc-300">
              Technical Layer Inspector ({data?.runs.length ?? 0} rendered shot runs)
            </span>
          </div>
          <span className="text-[11px] text-zinc-500">
            Optional frame-by-frame layer handoffs &amp; raw receipts
          </span>
        </button>

        {showTechnicalRuns && (
          <div className="border-t border-zinc-800 p-5 space-y-5">
            {!data || data.runs.length === 0 ? (
              <p className="text-xs text-zinc-500">No rendered shot runs recorded for {pid} yet.</p>
            ) : (
              <>
                <div className="flex flex-wrap gap-2">
                  {data.runs.map((run) => {
                    const sel = activeRun?.shot_id === run.shot_id;
                    return (
                      <button
                        key={run.shot_id}
                        type="button"
                        onClick={() => {
                          setActiveShotId(run.shot_id);
                          setPlayingStageId(null);
                        }}
                        className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                          sel
                            ? "border-amber-400 bg-amber-400/15 text-amber-200"
                            : "border-zinc-800 bg-zinc-900 text-zinc-300 hover:border-zinc-700"
                        }`}
                      >
                        {run.label} ·{" "}
                        <span className="font-mono">{run.final_score.toFixed(1)}/10</span>
                      </button>
                    );
                  })}
                </div>

                {activeRun && (
                  <div className="grid grid-cols-1 gap-3 lg:grid-cols-2 2xl:grid-cols-5">
                    {activeRun.stages.map((stage) => {
                      const st = LAYER_STYLES[stage.stage_id] ?? LAYER_STYLES.mart_captions_qc;
                      const isPlaying = playingStageId === `${activeRun.shot_id}:${stage.stage_id}`;
                      const img = mediaUrl(stage.frame_url);
                      const vid = mediaUrl(stage.video_url);
                      return (
                        <div
                          key={stage.stage_id}
                          className={`rounded-xl border bg-zinc-950 overflow-hidden ${st.border}`}
                        >
                          <div className="flex items-center justify-between gap-2 border-b border-zinc-800 bg-zinc-900/70 px-3 py-2">
                            <span className={`rounded border px-2 py-0.5 text-[10px] font-bold ${st.badge}`}>
                              {st.label}
                            </span>
                            {stage.stage_id === "mart_blind_critic" && (
                              <span
                                className={`rounded border px-1.5 py-0.5 font-mono text-[10px] font-bold ${scoreBadge(
                                  activeRun.final_score
                                )}`}
                              >
                                {activeRun.final_score.toFixed(1)}/10
                              </span>
                            )}
                          </div>
                          <div className="relative aspect-video bg-black">
                            {isPlaying && vid ? (
                              <video src={vid} controls autoPlay playsInline className="h-full w-full object-contain" />
                            ) : img ? (
                              <img src={img} alt={stage.title} className="h-full w-full object-contain" />
                            ) : (
                              <div className="flex h-full items-center justify-center text-[11px] text-zinc-600">
                                No preview
                              </div>
                            )}
                            {vid && !isPlaying && (
                              <button
                                type="button"
                                onClick={() => setPlayingStageId(`${activeRun.shot_id}:${stage.stage_id}`)}
                                className="absolute bottom-2 right-2 inline-flex items-center gap-1 rounded-lg bg-black/80 border border-zinc-700 px-2 py-1 text-[10px] font-semibold text-white hover:border-amber-400"
                              >
                                <Play className="h-3 w-3 text-amber-400" />
                                Play
                              </button>
                            )}
                          </div>
                          <div className="p-2.5 text-[11px] text-zinc-400 leading-snug">
                            {stage.handoff_note || stage.title}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </>
            )}

            <div className="pt-2 border-t border-zinc-800/80">
              <button
                type="button"
                onClick={() => setShowAdvancedReceipts((v) => !v)}
                className="inline-flex items-center gap-1.5 text-[11px] font-medium text-zinc-400 hover:text-zinc-200"
              >
                {showAdvancedReceipts ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
                Show Raw DAG Evidence &amp; Proposals
              </button>
              {showAdvancedReceipts && (
                <div className="mt-4">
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
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
