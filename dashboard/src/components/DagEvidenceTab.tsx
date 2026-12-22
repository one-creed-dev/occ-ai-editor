"use client";

import React, { useEffect, useState } from "react";
import {
  AlertTriangle,
  BookOpen,
  Box,
  Brain,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Cpu,
  Eye,
  Film,
  GitBranch,
  Layers,
  Loader2,
  Music,
  Palette,
  RefreshCw,
  Scissors,
  Send,
  ShieldCheck,
  Sparkles,
  Trash2,
  Type,
  Wrench,
  Zap,
} from "lucide-react";
import {
  api,
  CaptainsReviewSessionResponse,
  CaptainsRosterResponse,
  DagEvidenceResponse,
  DagNodeEvidence,
  DagNodeId,
  mediaUrl,
  ProjectDetail,
  ProjectHead,
  RuleScope,
} from "@/lib/api";
import { VoiceMicButton } from "@/components/VoiceMicButton";

interface DagEvidenceTabProps {
  projects: ProjectHead[];
  selectedProjectId: string | null;
  evidence: DagEvidenceResponse | null;
  loadingEvidence: boolean;
  onSelectProject: (projectId: string) => Promise<void>;
  onEvidenceAndProjectUpdated: (evidence: DagEvidenceResponse, project?: ProjectDetail) => void;
  onRefreshEvidence: () => Promise<void>;
}

const NODE_ICONS: Record<DagNodeId, React.ElementType> = {
  studio_pm: BookOpen,
  catalog_manager: Film,
  sync_audio: Music,
  base_take: Film,
  "3d_set_world": Box,
  set_matte: Layers,
  creative_edit: Scissors,
  vfx_foundry: Sparkles,
  color_grade: Palette,
  captions: Type,
  final_composite: ShieldCheck,
};

function statusBadge(status: string | undefined) {
  switch (status) {
    case "passed":
      return {
        label: "Passed",
        cls: "border-emerald-500/40 bg-emerald-500/15 text-emerald-300",
        Icon: CheckCircle2,
      };
    case "auto_fixed":
      return {
        label: "Auto-Fixed",
        cls: "border-sky-500/40 bg-sky-500/15 text-sky-300",
        Icon: Wrench,
      };
    case "escalated_passed":
      return {
        label: "Escalated · Passed",
        cls: "border-amber-500/40 bg-amber-500/15 text-amber-200",
        Icon: Zap,
      };
    case "skipped":
      return {
        label: "Optional · Skipped",
        cls: "border-zinc-700 bg-zinc-900 text-zinc-400",
        Icon: Box,
      };
    default:
      return {
        label: "Needs Attention",
        cls: "border-red-500/40 bg-red-500/15 text-red-300",
        Icon: AlertTriangle,
      };
  }
}

const SCOPE_LABELS: Record<RuleScope, { label: string; activeCls: string }> = {
  one_off: {
    label: "One-Off",
    activeCls: "bg-zinc-200 text-zinc-950 font-bold",
  },
  brain_preference: {
    label: "Preference",
    activeCls: "bg-amber-400 text-zinc-950 font-bold",
  },
  hard_rule: {
    label: "Hard Rule",
    activeCls: "bg-emerald-400 text-zinc-950 font-bold",
  },
};

export function DagEvidenceTab({
  projects,
  selectedProjectId,
  evidence,
  loadingEvidence,
  onSelectProject,
  onEvidenceAndProjectUpdated,
  onRefreshEvidence,
}: DagEvidenceTabProps) {
  const [expandedNodes, setExpandedNodes] = useState<Record<string, boolean>>({
    set_matte: false,
    color_grade: true,
  });
  const [swappingNode, setSwappingNode] = useState<string | null>(null);
  const [feedbackText, setFeedbackText] = useState("");
  const [feedbackScope, setFeedbackScope] = useState<RuleScope | "auto">("auto");
  const [distilling, setDistilling] = useState(false);
  const [distillMessage, setDistillMessage] = useState<string | null>(null);
  const [busyRuleId, setBusyRuleId] = useState<string | null>(null);
  const [localError, setLocalError] = useState<string | null>(null);
  const [lightboxUrl, setLightboxUrl] = useState<string | null>(null);
  const [roster, setRoster] = useState<CaptainsRosterResponse | null>(null);
  const [runningCouncil, setRunningCouncil] = useState(false);
  const [councilReport, setCouncilReport] = useState<CaptainsReviewSessionResponse | null>(null);

  useEffect(() => {
    void api
      .captainsRoster(selectedProjectId)
      .then((res) => setRoster(res))
      .catch(() => {});
  }, [selectedProjectId, evidence?.process_proposals?.length]);

  const handleRunCouncil = async () => {
    setRunningCouncil(true);
    setLocalError(null);
    try {
      const res = await api.runCaptainsReviewSession(selectedProjectId);
      setCouncilReport(res);
      await onRefreshEvidence();
      const refreshedRoster = await api.captainsRoster(selectedProjectId);
      setRoster(refreshedRoster);
    } catch (err) {
      setLocalError(err instanceof Error ? err.message : "Captains Review Session failed");
    } finally {
      setRunningCouncil(false);
    }
  };

  const toggleDrawer = (nodeId: string) => {
    setExpandedNodes((prev) => ({ ...prev, [nodeId]: !prev[nodeId] }));
  };

  const handleSwapVersion = async (nodeId: DagNodeId, version: number) => {
    if (!selectedProjectId) return;
    setLocalError(null);
    setSwappingNode(`${nodeId}:v${version}`);
    try {
      const res = await api.swapDagNode(selectedProjectId, nodeId, version);
      onEvidenceAndProjectUpdated(res.evidence, res.project);
    } catch (err) {
      setLocalError(err instanceof Error ? err.message : "Failed to swap node version");
    } finally {
      setSwappingNode(null);
    }
  };

  const handleDistillFeedback = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedProjectId || !feedbackText.trim()) return;
    setDistilling(true);
    setLocalError(null);
    setDistillMessage(null);
    try {
      const res = await api.distillFeedback(selectedProjectId, {
        human_feedback: feedbackText.trim(),
        default_scope: feedbackScope === "auto" ? null : feedbackScope,
        auto_rerun: true,
      });
      onEvidenceAndProjectUpdated(res.evidence, res.project);
      setDistillMessage(
        `${res.event.overall_rationale} Saved ${res.created_rules.length} rule(s) to OCC Brain.`
      );
      setFeedbackText("");
      // Auto-expand the affected node(s) so Alex can immediately inspect what updated
      const nextExp: Record<string, boolean> = { ...expandedNodes };
      for (const d of res.event.directives) {
        nextExp[d.node_id] = true;
      }
      setExpandedNodes(nextExp);
    } catch (err) {
      setLocalError(err instanceof Error ? err.message : "Feedback distillation failed");
    } finally {
      setDistilling(false);
    }
  };

  const handleChangeRuleScope = async (ruleId: string, scope: RuleScope) => {
    setBusyRuleId(ruleId);
    setLocalError(null);
    try {
      await api.updateBrainRule(ruleId, {
        scope,
        project_id: scope === "one_off" ? selectedProjectId : null,
      });
      await onRefreshEvidence();
    } catch (err) {
      setLocalError(err instanceof Error ? err.message : "Failed to update rule scope");
    } finally {
      setBusyRuleId(null);
    }
  };

  const handleDeleteRule = async (ruleId: string) => {
    setBusyRuleId(ruleId);
    setLocalError(null);
    try {
      await api.deleteBrainRule(ruleId);
      await onRefreshEvidence();
    } catch (err) {
      setLocalError(err instanceof Error ? err.message : "Failed to delete rule");
    } finally {
      setBusyRuleId(null);
    }
  };

  return (
    <div className="space-y-6">
      {/* Reel selector bar + overall health header */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-zinc-800 bg-zinc-900/50 px-4 py-3">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-semibold uppercase tracking-wider text-zinc-500 mr-1">
            Inspect Reel DAG:
          </span>
          {projects.map((p) => {
            const active = p.project_id === selectedProjectId;
            return (
              <button
                key={p.project_id}
                type="button"
                onClick={() => void onSelectProject(p.project_id)}
                className={`inline-flex items-center gap-2 rounded-xl border px-3.5 py-2 text-xs transition ${
                  active
                    ? "border-amber-400 bg-amber-400/15 text-amber-200 font-semibold"
                    : "border-zinc-800 bg-zinc-950 text-zinc-300 hover:border-zinc-700"
                }`}
              >
                <span>{p.project_id.replace(/_/g, " ")}</span>
              </button>
            );
          })}
        </div>

        <button
          type="button"
          onClick={() => void onRefreshEvidence()}
          disabled={loadingEvidence}
          className="inline-flex items-center gap-1.5 rounded-xl border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs text-zinc-200 hover:border-zinc-500 transition disabled:opacity-40"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loadingEvidence ? "animate-spin" : ""}`} />
          Refresh Audit
        </button>
      </div>

      {localError && (
        <div className="rounded-xl border border-red-500/40 bg-red-500/10 px-4 py-3 text-xs text-red-200">
          {localError}
        </div>
      )}

      {loadingEvidence && !evidence ? (
        <div className="flex items-center justify-center py-24 text-zinc-400 gap-2 text-sm">
          <Loader2 className="h-4 w-4 animate-spin text-amber-400" />
          Auditing 6-node DAG lineage & QC receipts...
        </div>
      ) : !evidence ? (
        <div className="rounded-2xl border border-zinc-800 bg-zinc-900/50 p-12 text-center text-sm text-zinc-400">
          Select a reel above to inspect its 6-node DAG lineage, QC receipts, and OCC Brain rules.
        </div>
      ) : (
        <>
          {/* Overall Composite Status + 1-Step Broad Human Feedback Distiller */}
          <div className="rounded-2xl border border-zinc-800 bg-zinc-900/60 p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="space-y-1">
                <div className="flex items-center gap-2">
                  <GitBranch className="h-4 w-4 text-amber-400" />
                  <h2 className="text-sm font-bold text-zinc-100">
                    Composite v{evidence.active_manifest.composite_version} · {evidence.song_title} (
                    {evidence.window_label})
                  </h2>
                  <span
                    className={`rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${
                      evidence.active_manifest.overall_passed
                        ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                        : "border-red-500/40 bg-red-500/15 text-red-300"
                    }`}
                  >
                    {evidence.active_manifest.overall_passed ? "All Nodes Verified" : "Attention Needed"} ·{" "}
                    {evidence.active_manifest.overall_score.toFixed(1)}/10
                  </span>
                </div>
                <p className="text-xs text-zinc-400">{evidence.active_manifest.overall_summary}</p>
              </div>

              <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono text-zinc-400">
                <span className="rounded-lg border border-zinc-800 bg-zinc-950 px-2.5 py-1">
                  Matte: {evidence.engine_versions.matte_engine}
                </span>
                {evidence.engine_versions.color_engine && (
                  <span className="rounded-lg border border-purple-500/35 bg-purple-500/10 px-2.5 py-1 text-purple-200">
                    Color DI: {evidence.engine_versions.color_engine}
                  </span>
                )}
                <span className="rounded-lg border border-zinc-800 bg-zinc-950 px-2.5 py-1">
                  Captions: {evidence.engine_versions.caption_engine}
                </span>
                <span className="rounded-lg border border-zinc-800 bg-zinc-950 px-2.5 py-1">
                  {evidence.composite_history.length} composite rev(s)
                </span>
              </div>
            </div>

            {/* 1-Step Broad Feedback Form */}
            <form
              onSubmit={handleDistillFeedback}
              className="rounded-xl border border-zinc-800 bg-zinc-950/80 p-3.5 space-y-2.5"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 text-xs font-semibold text-amber-300">
                  <Sparkles className="h-3.5 w-3.5" />
                  Overall Feedback Orchestrator (1-Step Distill → Route to Nodes → Update OCC Brain)
                </div>
                <div className="flex items-center gap-1 text-[11px]">
                  <span className="text-zinc-500 mr-1">Default scope:</span>
                  {(["auto", "one_off", "brain_preference", "hard_rule"] as const).map((sc) => (
                    <button
                      key={sc}
                      type="button"
                      onClick={() => setFeedbackScope(sc)}
                      className={`rounded-md px-2 py-0.5 transition ${
                        feedbackScope === sc
                          ? "bg-amber-400 text-zinc-950 font-semibold"
                          : "bg-zinc-900 text-zinc-400 hover:text-zinc-200"
                      }`}
                    >
                      {sc === "auto" ? "Auto" : SCOPE_LABELS[sc].label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="flex flex-col sm:flex-row items-stretch sm:items-center gap-2">
                <VoiceMicButton
                  disabled={distilling}
                  onTranscript={(spoken) =>
                    setFeedbackText((prev) => (prev ? `${prev} ${spoken}` : spoken))
                  }
                />
                <input
                  type="text"
                  value={feedbackText}
                  onChange={(e) => setFeedbackText(e.target.value)}
                  placeholder="Speak or type broad feedback on the reel (e.g., 'switch to Hard Silver B&W, lift jacket shadows, keep captions tighter')..."
                  className="flex-1 rounded-xl border border-zinc-800 bg-zinc-900 px-3.5 py-2 text-xs text-zinc-100 placeholder:text-zinc-500 focus:border-amber-400 focus:outline-none"
                />
                <button
                  type="submit"
                  disabled={distilling || !feedbackText.trim()}
                  className="inline-flex items-center justify-center gap-1.5 rounded-xl bg-amber-400 px-4 py-2 text-xs font-bold text-zinc-950 hover:bg-amber-300 transition disabled:opacity-40 shrink-0"
                >
                  {distilling ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Send className="h-3.5 w-3.5" />}
                  {distilling ? "Distilling & Applying..." : "Distill & Apply"}
                </button>
              </div>

              {distillMessage && (
                <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-200">
                  {distillMessage}
                </div>
              )}
            </form>
          </div>

          {/* Interactive 7-Node DAG Flow Strip (including Optional 3D World node!) */}
          <div className="rounded-2xl border border-zinc-800 bg-zinc-900/40 p-4">
            <div className="grid grid-cols-2 sm:grid-cols-4 xl:grid-cols-7 gap-2.5">
              {evidence.nodes.map((node, idx) => {
                const Icon = NODE_ICONS[node.node_id];
                const badge = statusBadge(node.receipt?.status);
                const isExpanded = !!expandedNodes[node.node_id];
                return (
                  <button
                    key={node.node_id}
                    type="button"
                    onClick={() => toggleDrawer(node.node_id)}
                    className={`text-left rounded-xl border p-3 transition space-y-1.5 ${
                      isExpanded
                        ? "border-amber-400 bg-amber-500/10"
                        : "border-zinc-800 bg-zinc-950/70 hover:border-zinc-700"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-1">
                      <span className="inline-flex items-center gap-1.5 text-[10px] font-bold uppercase tracking-wider text-zinc-400 truncate">
                        <Icon className="h-3.5 w-3.5 text-amber-400 shrink-0" />
                        <span className="truncate">
                          {idx + 1}. {node.label}
                        </span>
                      </span>
                      <span className="font-mono text-[10px] text-amber-300 shrink-0">v{node.active_version}</span>
                    </div>
                    <div className="flex items-center justify-between gap-1">
                      <span className={`inline-flex items-center gap-1 rounded-md border px-1.5 py-0.5 text-[10px] whitespace-nowrap ${badge.cls}`}>
                        <badge.Icon className="h-2.5 w-2.5 shrink-0" />
                        {badge.label}
                      </span>
                      <span className="text-[10px] font-mono text-zinc-400">
                        {(node.receipt?.score ?? 0).toFixed(1)}
                      </span>
                    </div>
                    <div className="text-[10px] text-zinc-500 truncate font-mono" title={node.receipt?.active_tool || "default"}>
                      {node.receipt?.active_tool || "default"}
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* 6 Domain Node QC Receipt Cards + Expandable Proof Drawers */}
          <div className="space-y-3">
            {evidence.nodes.map((node: DagNodeEvidence, idx) => {
              const Icon = NODE_ICONS[node.node_id];
              const rcpt = node.receipt;
              const badge = statusBadge(rcpt?.status);
              const isOpen = !!expandedNodes[node.node_id];
              const contactSheetUrl = rcpt?.evidence_urls?.qc_contact_sheet
                ? mediaUrl(rcpt.evidence_urls.qc_contact_sheet)
                : null;
              const world3dSheetUrl = rcpt?.evidence_urls?.world_3d_qc_sheet
                ? mediaUrl(rcpt.evidence_urls.world_3d_qc_sheet)
                : null;
              const blender3dSheetUrl = rcpt?.evidence_urls?.blender_3d_qc_sheet
                ? mediaUrl(rcpt.evidence_urls.blender_3d_qc_sheet)
                : null;
              const colorContactSheetUrl = rcpt?.evidence_urls?.color_qc_contact_sheet
                ? mediaUrl(rcpt.evidence_urls.color_qc_contact_sheet)
                : null;
              const captionContactSheetUrl = rcpt?.evidence_urls?.caption_qc_contact_sheet
                ? mediaUrl(rcpt.evidence_urls.caption_qc_contact_sheet)
                : null;
              const finalCoherenceSheetUrl = rcpt?.evidence_urls?.final_coherence_sheet
                ? mediaUrl(rcpt.evidence_urls.final_coherence_sheet)
                : null;

              return (
                <div
                  key={node.node_id}
                  className={`rounded-2xl border transition ${
                    isOpen
                      ? "border-amber-400/50 bg-zinc-900/75"
                      : "border-zinc-800 bg-zinc-900/45 hover:border-zinc-700"
                  }`}
                >
                  {/* Default Clean Summary Row */}
                  <div className="flex flex-wrap items-center justify-between gap-3 p-4">
                    <div
                      onClick={() => toggleDrawer(node.node_id)}
                      className="flex items-start gap-3 flex-1 min-w-[260px] cursor-pointer"
                    >
                      <span className="mt-0.5 inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-zinc-800 text-amber-400">
                        <Icon className="h-4 w-4" />
                      </span>
                      <div className="space-y-1 min-w-0">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="text-sm font-bold text-zinc-100">
                            Node {idx + 1} · {node.label}
                          </span>
                          <span
                            className={`rounded-md px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider ${
                              node.node_kind === "taste"
                                ? "bg-purple-500/15 text-purple-300 border border-purple-500/30"
                                : "bg-zinc-800 text-zinc-300 border border-zinc-700"
                            }`}
                          >
                            {node.node_kind}
                          </span>
                          <span className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-medium ${badge.cls}`}>
                            <badge.Icon className="h-3 w-3" />
                            {badge.label}
                          </span>
                          <span className="rounded-md bg-zinc-950 border border-zinc-800 px-2 py-0.5 text-[11px] font-mono text-zinc-300">
                            <Cpu className="inline h-3 w-3 mr-1 text-zinc-500" />
                            {rcpt?.active_tool || "engine"}
                          </span>
                          {(rcpt?.retry_count ?? 0) > 0 && (
                            <span className="rounded-md bg-sky-500/15 px-2 py-0.5 text-[10px] font-mono text-sky-300">
                              {rcpt?.retry_count} retry(s)
                            </span>
                          )}
                          <span className="text-xs font-mono text-amber-300 font-semibold">
                            {(rcpt?.score ?? 0).toFixed(1)}/10
                          </span>
                        </div>
                        <p className="text-xs text-zinc-300 leading-relaxed">
                          {rcpt?.plain_english_summary || "No receipt recorded yet."}
                        </p>
                      </div>
                    </div>

                    {/* Version Switcher + Expand Proof Drawer Button */}
                    <div className="flex flex-wrap items-center gap-2">
                      {node.versions.length > 1 && (
                        <div className="flex items-center gap-1 rounded-xl border border-zinc-800 bg-zinc-950 p-1">
                          {node.versions.slice(-5).map((v) => {
                            const swappingThis = swappingNode === `${node.node_id}:v${v.version}`;
                            return (
                              <button
                                key={v.version}
                                type="button"
                                disabled={swappingNode !== null}
                                title={`${v.label} (score ${v.score})`}
                                onClick={() => {
                                  if (!v.active) void handleSwapVersion(node.node_id, v.version);
                                }}
                                className={`rounded-lg px-2 py-1 text-[11px] font-mono transition disabled:opacity-40 ${
                                  v.active
                                    ? "bg-amber-400 text-zinc-950 font-bold"
                                    : "text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200"
                                }`}
                              >
                                {swappingThis ? (
                                  <Loader2 className="h-3 w-3 animate-spin" />
                                ) : (
                                  `v${v.version}`
                                )}
                              </button>
                            );
                          })}
                        </div>
                      )}

                      <button
                        type="button"
                        onClick={() => toggleDrawer(node.node_id)}
                        className="inline-flex items-center gap-1.5 rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs text-zinc-200 hover:border-amber-400/60 transition"
                      >
                        <Eye className="h-3.5 w-3.5 text-amber-400" />
                        {isOpen ? "Hide Proof" : "Inspect Proof & Rules"}
                        {isOpen ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
                      </button>
                    </div>
                  </div>

                  {/* Expandable Proof Drawer (Full Transparency On Demand) */}
                  {isOpen && (
                    <div className="border-t border-zinc-800/90 p-4 grid grid-cols-1 lg:grid-cols-2 gap-4 bg-zinc-950/40 rounded-b-2xl">
                      {/* LEFT COLUMN: Metrics, Params, Attempts, Tool Switches & Visual Proof */}
                      <div className="space-y-4">
                        {/* Hard Metrics & Active Parameters */}
                        <div className="rounded-xl border border-zinc-800 bg-zinc-950/80 p-3.5 space-y-2.5">
                          <div className="text-[11px] font-bold uppercase tracking-wider text-zinc-400">
                            QC Metrics & Active Parameters
                          </div>
                          <div className="flex flex-wrap gap-1.5">
                            {Object.entries(rcpt?.metrics || {}).map(([k, v]) => (
                              <span
                                key={k}
                                className="rounded-lg border border-zinc-800 bg-zinc-900 px-2.5 py-1 text-[11px] font-mono text-zinc-200"
                              >
                                <span className="text-zinc-500">{k}:</span>{" "}
                                <span className="text-amber-200">{String(v)}</span>
                              </span>
                            ))}
                          </div>
                          {rcpt?.params_used && Object.keys(rcpt.params_used).length > 0 && (
                            <div className="pt-2 border-t border-zinc-800/70 flex flex-wrap gap-1.5">
                              {Object.entries(rcpt.params_used).map(([k, v]) => (
                                <span
                                  key={k}
                                  className="rounded-md bg-zinc-900/80 px-2 py-0.5 text-[10px] font-mono text-zinc-400"
                                >
                                  {k}={typeof v === "object" ? JSON.stringify(v) : String(v)}
                                </span>
                              ))}
                            </div>
                          )}
                        </div>

                        {/* Tool Switch Audit Log */}
                        {rcpt && rcpt.tool_switches.length > 0 && (
                          <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-3.5 space-y-2">
                            <div className="flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-wider text-amber-300">
                              <Zap className="h-3.5 w-3.5" /> Tool Escalation Log
                            </div>
                            {rcpt.tool_switches.map((sw, i) => (
                              <div key={i} className="text-xs text-amber-100 space-y-0.5">
                                <div className="font-mono">
                                  {sw.from_tool} → <strong>{sw.to_tool}</strong>{" "}
                                  <span className="text-amber-300">({sw.trigger_metric})</span>
                                </div>
                                <p className="text-[11px] text-amber-200/80">{sw.reason}</p>
                              </div>
                            ))}
                          </div>
                        )}

                        {/* Taste Translation Lessons (Color Grade) & Cross-Node Constraints */}
                        {rcpt && rcpt.translation_lessons.length > 0 && (
                          <div className="rounded-xl border border-purple-500/30 bg-purple-500/10 p-3.5 space-y-1.5">
                            <div className="text-[11px] font-bold uppercase tracking-wider text-purple-300">
                              Taste Translation Lessons
                            </div>
                            {rcpt.translation_lessons.map((ln, i) => (
                              <p key={i} className="text-xs text-purple-100/90">
                                • {ln}
                              </p>
                            ))}
                          </div>
                        )}

                        {rcpt && rcpt.cross_node_constraints_applied.length > 0 && (
                          <div className="rounded-xl border border-sky-500/30 bg-sky-500/10 p-3.5 space-y-1.5">
                            <div className="text-[11px] font-bold uppercase tracking-wider text-sky-300">
                              Cross-Node Constraints Handled
                            </div>
                            {rcpt.cross_node_constraints_applied.map((c) => (
                              <div key={c.constraint_id} className="text-xs text-sky-100">
                                <span className="font-mono text-sky-300">
                                  [{c.from_node} → {c.to_node}] {c.clash_type}:
                                </span>{" "}
                                {c.directive} ({c.resolved ? "Resolved" : "Pending"})
                              </div>
                            ))}
                          </div>
                        )}

                        {/* Attempt History */}
                        {rcpt && rcpt.attempts.length > 0 && (
                          <div className="rounded-xl border border-zinc-800 bg-zinc-950/80 p-3.5 space-y-2">
                            <div className="text-[11px] font-bold uppercase tracking-wider text-zinc-400">
                              QC Attempt History ({rcpt.attempts.length})
                            </div>
                            <div className="space-y-1.5">
                              {rcpt.attempts.map((a) => (
                                <div
                                  key={a.attempt}
                                  className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-zinc-800/80 bg-zinc-900/60 px-2.5 py-1.5 text-[11px]"
                                >
                                  <div className="flex items-center gap-2">
                                    <span className="font-mono text-zinc-400">#{a.attempt}</span>
                                    <span className="font-mono text-zinc-200">{a.tool_name}</span>
                                    <span
                                      className={a.passed ? "text-emerald-400 font-semibold" : "text-red-400 font-semibold"}
                                    >
                                      {a.passed ? "PASS" : "FAIL"} ({a.score.toFixed(1)})
                                    </span>
                                  </div>
                                  {(a.failure_reason || a.adjustment_made) && (
                                    <span className="text-zinc-400 truncate max-w-full">
                                      {a.failure_reason} {a.adjustment_made ? `→ ${a.adjustment_made}` : ""}
                                    </span>
                                  )}
                                </div>
                              ))}
                            </div>
                          </div>
                        )}

                        {/* Embedded 6-Frame VFX Contact Sheet (Node 3) */}
                        {contactSheetUrl && (
                          <div className="rounded-xl border border-zinc-800 bg-zinc-950/80 p-3.5 space-y-2">
                            <div className="flex items-center justify-between">
                              <span className="text-[11px] font-bold uppercase tracking-wider text-zinc-400">
                                6-Frame VFX Check-Plate Contact Sheet
                              </span>
                              <button
                                type="button"
                                onClick={() => setLightboxUrl(contactSheetUrl)}
                                className="text-[11px] text-amber-300 hover:underline"
                              >
                                Expand Full Size
                              </button>
                            </div>
                            <img
                              src={contactSheetUrl}
                              alt="6-frame VFX contact sheet"
                              onClick={() => setLightboxUrl(contactSheetUrl)}
                              className="w-full rounded-lg border border-zinc-800 cursor-zoom-in"
                            />
                          </div>
                        )}

                        {/* Embedded 3D World Raw Architecture Progression Sheet (Optional Node 3) */}
                        {world3dSheetUrl && (
                          <div className="rounded-xl border border-cyan-400/40 bg-zinc-950/80 p-3.5 space-y-2">
                            <div className="flex items-center justify-between">
                              <span className="text-[11px] font-bold uppercase tracking-wider text-cyan-300">
                                3D World Raw Architecture Progression Sheet (EEVEE → Cycles Critic)
                              </span>
                              <button
                                type="button"
                                onClick={() => setLightboxUrl(world3dSheetUrl)}
                                className="text-[11px] text-amber-300 hover:underline"
                              >
                                Expand Full Size
                              </button>
                            </div>
                            <img
                              src={world3dSheetUrl}
                              alt="3D World raw architecture progression contact sheet"
                              onClick={() => setLightboxUrl(world3dSheetUrl)}
                              className="w-full rounded-lg border border-zinc-800 cursor-zoom-in"
                            />
                          </div>
                        )}

                        {/* Embedded Blender 3D Set Lighting & Relighting QC Sheet (Node 3) */}
                        {blender3dSheetUrl && (
                          <div className="rounded-xl border border-cyan-500/35 bg-zinc-950/80 p-3.5 space-y-2">
                            <div className="flex items-center justify-between">
                              <span className="text-[11px] font-bold uppercase tracking-wider text-cyan-300">
                                Blender 3D Cinema Set &amp; Relighting QC Sheet (Node 3)
                              </span>
                              <button
                                type="button"
                                onClick={() => setLightboxUrl(blender3dSheetUrl)}
                                className="text-[11px] text-amber-300 hover:underline"
                              >
                                Expand Full Size
                              </button>
                            </div>
                            <img
                              src={blender3dSheetUrl}
                              alt="Blender 3D set lighting and relighting QC contact sheet"
                              onClick={() => setLightboxUrl(blender3dSheetUrl)}
                              className="w-full rounded-lg border border-zinc-800 cursor-zoom-in"
                            />
                          </div>
                        )}

                        {/* Embedded 4-Frame Before/After DI Colorist Fiend Contact Sheet (Node 4) */}
                        {colorContactSheetUrl && (
                          <div className="rounded-xl border border-purple-500/35 bg-zinc-950/80 p-3.5 space-y-2">
                            <div className="flex items-center justify-between">
                              <span className="text-[11px] font-bold uppercase tracking-wider text-purple-300">
                                4-Frame Before / After Cinema DI Contact Sheet (Colorist Fiend)
                              </span>
                              <button
                                type="button"
                                onClick={() => setLightboxUrl(colorContactSheetUrl)}
                                className="text-[11px] text-amber-300 hover:underline"
                              >
                                Expand Full Size
                              </button>
                            </div>
                            <img
                              src={colorContactSheetUrl}
                              alt="4-frame Before/After Cinema DI colorist contact sheet"
                              onClick={() => setLightboxUrl(colorContactSheetUrl)}
                              className="w-full rounded-lg border border-zinc-800 cursor-zoom-in"
                            />
                          </div>
                        )}

                        {/* Embedded 4-Frame Caption Visual QC Proof Sheet (Node 5) */}
                        {captionContactSheetUrl && (
                          <div className="rounded-xl border border-amber-500/35 bg-zinc-950/80 p-3.5 space-y-2">
                            <div className="flex items-center justify-between">
                              <span className="text-[11px] font-bold uppercase tracking-wider text-amber-300">
                                4-Frame Caption Typography &amp; Legibility Proof Sheet (Node 5)
                              </span>
                              <button
                                type="button"
                                onClick={() => setLightboxUrl(captionContactSheetUrl)}
                                className="text-[11px] text-amber-300 hover:underline"
                              >
                                Expand Full Size
                              </button>
                            </div>
                            <img
                              src={captionContactSheetUrl}
                              alt="4-frame caption visual QC proof sheet"
                              onClick={() => setLightboxUrl(captionContactSheetUrl)}
                              className="w-full rounded-lg border border-zinc-800 cursor-zoom-in"
                            />
                          </div>
                        )}

                        {/* Embedded 6-Frame Final-Cut Visual Coherence Sheet (Node 6) */}
                        {finalCoherenceSheetUrl && (
                          <div className="rounded-xl border border-emerald-500/35 bg-zinc-950/80 p-3.5 space-y-2">
                            <div className="flex items-center justify-between">
                              <span className="text-[11px] font-bold uppercase tracking-wider text-emerald-300">
                                6-Frame Final-Cut Cross-Node Coherence Audit (Node 6)
                              </span>
                              <button
                                type="button"
                                onClick={() => setLightboxUrl(finalCoherenceSheetUrl)}
                                className="text-[11px] text-amber-300 hover:underline"
                              >
                                Expand Full Size
                              </button>
                            </div>
                            <img
                              src={finalCoherenceSheetUrl}
                              alt="6-frame final cut coherence proof sheet"
                              onClick={() => setLightboxUrl(finalCoherenceSheetUrl)}
                              className="w-full rounded-lg border border-zinc-800 cursor-zoom-in"
                            />
                          </div>
                        )}
                      </div>

                      {/* RIGHT COLUMN: What This Node Sees (OCC Brain Rules, Ops Memory & Learnings) */}
                      <div className="space-y-4">
                        <div className="rounded-xl border border-zinc-800 bg-zinc-950/80 p-3.5 space-y-3">
                          <div className="flex items-center justify-between">
                            <div className="flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-wider text-amber-300">
                              <Brain className="h-3.5 w-3.5" />
                              What This Node Sees · Saved Rules ({node.brain_memory.rules.length})
                            </div>
                            <span className="text-[10px] text-zinc-500">Click scope to promote/demote</span>
                          </div>

                          {node.brain_memory.rules.length === 0 ? (
                            <p className="text-xs text-zinc-500">No saved rules for this node yet.</p>
                          ) : (
                            <div className="space-y-2">
                              {node.brain_memory.rules.map((rule) => (
                                <div
                                  key={rule.rule_id}
                                  className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-3 space-y-2"
                                >
                                  <div className="flex items-start justify-between gap-2">
                                    <div className="min-w-0">
                                      <div className="text-xs font-semibold text-zinc-100">{rule.title}</div>
                                      <p className="text-[11px] text-zinc-400 mt-0.5">{rule.directive}</p>
                                    </div>
                                    <button
                                      type="button"
                                      disabled={busyRuleId === rule.rule_id}
                                      onClick={() => void handleDeleteRule(rule.rule_id)}
                                      title="Remove rule"
                                      className="text-zinc-500 hover:text-red-400 p-1 transition disabled:opacity-40"
                                    >
                                      <Trash2 className="h-3.5 w-3.5" />
                                    </button>
                                  </div>
                                  <div className="flex flex-wrap items-center justify-between gap-2">
                                    <div className="inline-flex items-center gap-1 rounded-lg bg-zinc-950 p-0.5 border border-zinc-800">
                                      {(["one_off", "brain_preference", "hard_rule"] as RuleScope[]).map((sc) => (
                                        <button
                                          key={sc}
                                          type="button"
                                          disabled={busyRuleId === rule.rule_id}
                                          onClick={() => {
                                            if (rule.scope !== sc) void handleChangeRuleScope(rule.rule_id, sc);
                                          }}
                                          className={`rounded-md px-2 py-0.5 text-[10px] transition disabled:opacity-40 ${
                                            rule.scope === sc
                                              ? SCOPE_LABELS[sc].activeCls
                                              : "text-zinc-400 hover:text-zinc-200"
                                          }`}
                                        >
                                          {SCOPE_LABELS[sc].label}
                                        </button>
                                      ))}
                                    </div>
                                    <span className="text-[10px] font-mono text-zinc-500">
                                      source: {rule.source}
                                    </span>
                                  </div>
                                </div>
                              ))}
                            </div>
                          )}
                        </div>

                        {/* Operational Tool Memory */}
                        {node.brain_memory.ops_memory.length > 0 && (
                          <div className="rounded-xl border border-zinc-800 bg-zinc-950/80 p-3.5 space-y-2">
                            <div className="text-[11px] font-bold uppercase tracking-wider text-zinc-400">
                              Persistent Operational Tool Memory
                            </div>
                            {node.brain_memory.ops_memory.map((pol) => (
                              <div
                                key={pol.policy_id}
                                className="rounded-lg border border-zinc-800/80 bg-zinc-900/60 p-2.5 text-xs space-y-1"
                              >
                                <div className="flex items-center justify-between gap-2">
                                  <span className="font-mono font-semibold text-emerald-300">
                                    {pol.preferred_tool}
                                  </span>
                                  <span className="rounded bg-zinc-800 px-1.5 py-0.5 text-[10px] font-mono text-zinc-300">
                                    {pol.win_count} win(s)
                                  </span>
                                </div>
                                <p className="text-[11px] text-zinc-400">{pol.reason}</p>
                                <div className="text-[10px] font-mono text-zinc-500">
                                  context: {JSON.stringify(pol.context_match)}
                                </div>
                              </div>
                            ))}
                          </div>
                        )}

                        {/* Node Learnings */}
                        {node.brain_memory.learnings.length > 0 && (
                          <div className="rounded-xl border border-zinc-800 bg-zinc-950/80 p-3.5 space-y-2">
                            <div className="text-[11px] font-bold uppercase tracking-wider text-zinc-400">
                              Recorded Agent Learnings ({node.brain_memory.learnings.length})
                            </div>
                            <div className="space-y-1.5 max-h-44 overflow-y-auto">
                              {node.brain_memory.learnings.map((ln) => (
                                <div key={ln.learning_id} className="text-xs text-zinc-300 border-l-2 border-amber-400/50 pl-2.5 py-0.5">
                                  <div className="font-medium">{ln.summary}</div>
                                  {ln.what_clashed && (
                                    <div className="text-[11px] text-zinc-500">Clashed: {ln.what_clashed}</div>
                                  )}
                                </div>
                              ))}
                            </div>
                          </div>
                        )}
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>

          {/* 8-Node Captains Roster & Capability Routing */}
          {roster && (
            <div className="rounded-2xl border border-amber-500/25 bg-zinc-900/55 p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="space-y-0.5">
                  <div className="flex items-center gap-2">
                    <Cpu className="h-4 w-4 text-amber-400" />
                    <h3 className="text-xs font-bold uppercase tracking-wider text-amber-300">
                      All {roster.total_captains} Node Captains &amp; Capability Model Routing
                    </h3>
                  </div>
                  <p className="text-[11px] text-zinc-400">
                    1 Captain per domain node (Tool Bench + Hard Gates + Brain Rules + Pro Self-Reflection) — zero conversational sub-agent bloat.
                  </p>
                </div>
                <button
                  type="button"
                  disabled={runningCouncil}
                  onClick={() => void handleRunCouncil()}
                  className="inline-flex items-center gap-2 rounded-xl bg-amber-400 px-4 py-2 text-xs font-bold text-zinc-950 hover:bg-amber-300 transition disabled:opacity-50"
                >
                  {runningCouncil ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Sparkles className="h-3.5 w-3.5" />
                  )}
                  {runningCouncil ? "Auditing all 8 Captains..." : "Run All-Captains Review Session"}
                </button>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5">
                {roster.captains.map((cap) => (
                  <div
                    key={cap.node_id}
                    className="rounded-xl border border-zinc-800 bg-zinc-950/75 p-3 space-y-1.5"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-[11px] font-bold text-zinc-100">
                        {cap.order}. {cap.node_id}
                      </span>
                      <span
                        className={`rounded-md px-1.5 py-0.5 text-[9px] font-semibold uppercase ${
                          cap.node_kind === "taste"
                            ? "bg-purple-500/20 text-purple-200 border border-purple-500/30"
                            : cap.node_kind === "orchestrator"
                              ? "bg-amber-500/20 text-amber-200 border border-amber-500/30"
                              : "bg-emerald-500/15 text-emerald-200 border border-emerald-500/30"
                        }`}
                      >
                        {cap.node_kind}
                      </span>
                    </div>
                    <div className="text-[11px] font-medium text-zinc-300 leading-snug">{cap.title}</div>
                    <div className="text-[10px] text-zinc-500 leading-snug">{cap.primary_engine}</div>
                    <div className="flex flex-wrap gap-1 pt-1 text-[10px] font-mono">
                      <span className="rounded bg-zinc-900 border border-zinc-800 px-1.5 py-0.5 text-zinc-300">
                        Critic: {cap.critic_model.replace("gemini-", "").replace("-preview", "")}
                      </span>
                      <span className="rounded bg-zinc-900 border border-zinc-800 px-1.5 py-0.5 text-cyan-300">
                        {cap.active_rules_count} rules · {cap.open_proposals_count} open
                      </span>
                    </div>
                  </div>
                ))}
              </div>

              {councilReport && (
                <div className="border-t border-zinc-800 pt-3.5 space-y-2.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-xs font-semibold text-emerald-300">
                      Latest All-Captains Audit ({councilReport.reviews.length}/8 Captains via {councilReport.model_used})
                    </span>
                    <span className="text-[10px] font-mono text-zinc-500">
                      Project: {councilReport.project_id}
                    </span>
                  </div>
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
                    {councilReport.reviews.map((rev) => (
                      <div
                        key={rev.node_id}
                        className="rounded-xl border border-zinc-800 bg-zinc-950/90 p-3 space-y-1 text-xs"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-mono font-bold text-zinc-100">{rev.node_id}</span>
                          <div className="flex items-center gap-1.5">
                            {rev.quick_win && (
                              <span className="rounded bg-emerald-500/15 border border-emerald-500/30 px-1.5 py-0.5 text-[10px] text-emerald-300">
                                Quick Win
                              </span>
                            )}
                            <span className="rounded bg-amber-400/20 px-1.5 py-0.5 font-mono text-[10px] font-bold text-amber-200">
                              Grade {rev.health_grade}
                            </span>
                          </div>
                        </div>
                        <p className="text-[11px] text-zinc-400">
                          <strong className="text-zinc-300">Bottleneck:</strong> {rev.biggest_bottleneck}
                        </p>
                        {rev.proposed_upgrade && (
                          <p className="text-[11px] text-cyan-200">
                            <strong className="text-cyan-300">Proposal:</strong> {rev.proposed_upgrade}
                          </p>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Agent Self-Reflection & Process Improvement Proposals Inbox */}
          <div className="rounded-2xl border border-cyan-500/30 bg-zinc-900/55 p-5 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Sparkles className="h-4 w-4 text-cyan-400" />
                <h3 className="text-xs font-bold uppercase tracking-wider text-cyan-300">
                  Agent Process Improvement Proposals ({(evidence.process_proposals || []).filter((p) => p.status === "open").length} open)
                </h3>
              </div>
              <span className="text-[11px] text-zinc-400">
                Every node QC critic reflects after running and escalates process, shader, tool &amp; pipeline upgrades here
              </span>
            </div>
            {(evidence.process_proposals || []).length === 0 ? (
              <p className="text-xs text-zinc-500">
                No open agent process proposals yet — proposals appear automatically after 3D World, Resolve DI, Caption, and Final Coherence QC runs.
              </p>
            ) : (
              <div className="space-y-2.5">
                {(evidence.process_proposals || []).slice(0, 12).map((prop) => {
                  const sevCls =
                    prop.severity === "architectural"
                      ? "border-red-500/40 bg-red-500/15 text-red-200"
                      : prop.severity === "high"
                        ? "border-amber-500/40 bg-amber-500/15 text-amber-200"
                        : "border-zinc-700 bg-zinc-800 text-zinc-300";
                  return (
                    <div
                      key={prop.proposal_id}
                      className={`rounded-xl border p-3.5 space-y-1.5 ${
                        prop.status === "open"
                          ? "border-zinc-800 bg-zinc-950/80"
                          : "border-zinc-800/50 bg-zinc-950/35 opacity-60"
                      }`}
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                          <span className="rounded-md bg-cyan-500/15 border border-cyan-500/30 px-2 py-0.5 font-mono font-semibold text-cyan-200">
                            from: {prop.from_node}
                          </span>
                          <span className="rounded-md bg-zinc-900 border border-zinc-800 px-2 py-0.5 font-mono text-zinc-300">
                            target: {prop.target_scope}
                          </span>
                          <span className={`rounded-md border px-2 py-0.5 text-[10px] font-semibold uppercase ${sevCls}`}>
                            {prop.severity}
                          </span>
                          <span className="text-[10px] font-mono text-zinc-500 uppercase">
                            [{prop.status}]
                          </span>
                        </div>
                        {prop.status === "open" && (
                          <div className="flex items-center gap-1.5 text-[11px]">
                            <button
                              type="button"
                              onClick={async () => {
                                await api.createBrainRule({
                                  node_id: prop.from_node,
                                  scope: "brain_preference",
                                  title: prop.proposed_upgrade.slice(0, 64),
                                  directive: prop.proposed_upgrade,
                                });
                                await api.updateProposalStatus(prop.proposal_id, "applied");
                                await onRefreshEvidence();
                              }}
                              className="rounded-lg bg-amber-400/20 border border-amber-400/40 px-2.5 py-1 text-amber-200 hover:bg-amber-400/30 transition font-medium"
                            >
                              Pin as Rule
                            </button>
                            <button
                              type="button"
                              onClick={async () => {
                                await api.updateProposalStatus(prop.proposal_id, "applied");
                                await onRefreshEvidence();
                              }}
                              className="rounded-lg bg-emerald-500/15 border border-emerald-500/35 px-2.5 py-1 text-emerald-200 hover:bg-emerald-500/25 transition"
                            >
                              Mark Applied
                            </button>
                            <button
                              type="button"
                              onClick={async () => {
                                await api.updateProposalStatus(prop.proposal_id, "dismissed");
                                await onRefreshEvidence();
                              }}
                              className="rounded-lg bg-zinc-900 border border-zinc-800 px-2 py-1 text-zinc-400 hover:text-zinc-200 transition"
                            >
                              Dismiss
                            </button>
                          </div>
                        )}
                      </div>
                      <p className="text-xs font-semibold text-zinc-100">{prop.proposed_upgrade}</p>
                      <p className="text-[11px] text-zinc-400">{prop.observation}</p>
                    </div>
                  );
                })}
              </div>
            )}
          </div>

          {/* Human Feedback & Distillation Audit Trail */}
          <div className="rounded-2xl border border-zinc-800 bg-zinc-900/50 p-5 space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-bold uppercase tracking-wider text-zinc-400">
                Feedback & Rule Distillation Audit Trail ({evidence.distillation_history.length})
              </h3>
              <span className="text-[11px] text-zinc-500">
                Shows how broad human feedback routed into specific DAG nodes
              </span>
            </div>
            {evidence.distillation_history.length === 0 ? (
              <p className="text-xs text-zinc-500">
                No broad feedback distilled for this reel yet — use the Overall Feedback bar above to route a note directly to the responsible node(s).
              </p>
            ) : (
              <div className="space-y-2.5">
                {evidence.distillation_history.map((ev) => (
                  <div
                    key={ev.distill_id}
                    className="rounded-xl border border-zinc-800 bg-zinc-950/70 p-3.5 space-y-2"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="text-xs font-semibold text-zinc-100">
                        &ldquo;{ev.human_feedback}&rdquo;
                      </span>
                      <span className="text-[10px] font-mono text-zinc-500">
                        Brain v{ev.brain_version_after}
                        {ev.resulting_composite_version ? ` · Composite v${ev.resulting_composite_version}` : ""}
                      </span>
                    </div>
                    <p className="text-[11px] text-zinc-400">{ev.overall_rationale}</p>
                    <div className="flex flex-wrap gap-2">
                      {ev.directives.map((d, i) => (
                        <span
                          key={i}
                          className="rounded-lg border border-zinc-800 bg-zinc-900 px-2.5 py-1 text-[11px] text-zinc-200"
                        >
                          <strong className="text-amber-300 font-mono">{d.node_id}</strong>: {d.action_summary}{" "}
                          <span className="text-zinc-500">({SCOPE_LABELS[d.scope].label})</span>
                        </span>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </>
      )}

      {/* Full-size Contact Sheet Lightbox */}
      {lightboxUrl && (
        <div
          onClick={() => setLightboxUrl(null)}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/85 p-6 cursor-zoom-out"
        >
          <img
            src={lightboxUrl}
            alt="Full-size VFX contact sheet"
            className="max-h-[92vh] max-w-[94vw] rounded-xl border border-zinc-700 shadow-2xl"
          />
        </div>
      )}
    </div>
  );
}
