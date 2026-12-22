"use client";

import React, { useCallback, useEffect, useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  BookOpen,
  CalendarCheck2,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Clock,
  Compass,
  ExternalLink,
  Film,
  Handshake,
  Layers,
  Loader2,
  MessageSquare,
  Play,
  RefreshCw,
  Rocket,
  RotateCcw,
  Send,
  ShieldCheck,
  Sparkles,
  Wrench,
  X,
  Zap,
} from "lucide-react";
import {
  api,
  ConstitutionRule,
  DagEvidenceResponse,
  DepartmentProfile,
  DirectorFeedbackItem,
  LineageStageArtifact,
  mediaUrl,
  ProjectDetail,
  ProjectHead,
  ProjectLineageResponse,
  ProvingGroundResponse,
  ShotLineageRun,
  StudioBrief,
  StudioLiveActivity,
  StudioSprintStatus,
  StudioStandupReport,
} from "@/lib/api";
import { DagEvidenceTab } from "@/components/DagEvidenceTab";
import { VoiceMicButton } from "@/components/VoiceMicButton";

interface PipelineRoomProps {
  projects: ProjectHead[];
  selectedProjectId: string | null;
  initialNodeId?: string;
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

function fbStatusBadge(status: DirectorFeedbackItem["status"]): string {
  switch (status) {
    case "approved":
      return "border-amber-400/50 bg-amber-400/15 text-amber-200";
    case "completed":
      return "border-emerald-500/40 bg-emerald-500/15 text-emerald-300";
    case "parked":
      return "border-zinc-700 bg-zinc-900 text-zinc-400";
    case "pushed_back":
      return "border-rose-500/40 bg-rose-500/15 text-rose-300";
    default:
      return "border-sky-500/35 bg-sky-500/10 text-sky-300";
  }
}

function scoreBadge(score: number): string {
  if (score >= 7.5) return "border-emerald-500/40 bg-emerald-500/15 text-emerald-300";
  if (score >= 5.5) return "border-amber-500/40 bg-amber-500/15 text-amber-300";
  return "border-rose-500/40 bg-rose-500/15 text-rose-300";
}

export function PipelineRoom({
  projects,
  selectedProjectId,
  initialNodeId,
  dagEvidence,
  loadingEvidence,
  onSelectProject,
  onOpenDepartment,
  onEvidenceAndProjectUpdated,
  onRefreshEvidence,
}: PipelineRoomProps) {
  const [data, setData] = useState<ProjectLineageResponse | null>(null);
  const [constitution, setConstitution] = useState<ConstitutionRule[]>([]);
  const [standup, setStandup] = useState<StudioStandupReport | null>(null);
  const [provingGround, setProvingGround] = useState<ProvingGroundResponse | null>(null);
  const [showProvingGround, setShowProvingGround] = useState(false);
  const [activeBrief, setActiveBrief] = useState<StudioBrief | null>(null);
  const [showBriefDesk, setShowBriefDesk] = useState(true);
  const [rawBriefInput, setRawBriefInput] = useState("");
  const [draftingBrief, setDraftingBrief] = useState(false);
  const [savingBrief, setSavingBrief] = useState(false);
  const [dispatchingSprint, setDispatchingSprint] = useState(false);
  const [sprintQueued, setSprintQueued] = useState(false);
  const [sprintStatus, setSprintStatus] = useState<StudioSprintStatus | null>(null);
  const [liveActivity, setLiveActivity] = useState<StudioLiveActivity | null>(null);
  const [sprintBanner, setSprintBanner] = useState<string | null>(null);
  const [editingBrief, setEditingBrief] = useState(false);
  const [briefDraft, setBriefDraft] = useState<Partial<StudioBrief>>({});
  const [departments, setDepartments] = useState<DepartmentProfile[]>([]);
  const [selectedNodeId, setSelectedNodeId] = useState<string>(initialNodeId || "studio_pm");

  useEffect(() => {
    if (initialNodeId) setSelectedNodeId(initialNodeId);
  }, [initialNodeId]);
  const [loading, setLoading] = useState(false);
  const [auditingNode, setAuditingNode] = useState<string | null>(null);
  const [runningStandup, setRunningStandup] = useState(false);
  const [decidingItemId, setDecidingItemId] = useState<string | null>(null);
  const [noteDrafts, setNoteDrafts] = useState<Record<string, string>>({});
  const [directInput, setDirectInput] = useState("");
  const [sendingDirect, setSendingDirect] = useState(false);
  const [captainReply, setCaptainReply] = useState<string | null>(null);
  const [executingOrders, setExecutingOrders] = useState(false);
  const [executingAll, setExecutingAll] = useState(false);
  const [execBanner, setExecBanner] = useState<string | null>(null);
  const [globalExecBanner, setGlobalExecBanner] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [showConstitution, setShowConstitution] = useState(true);
  const [showStandup, setShowStandup] = useState(false);
  const [showTechnicalRuns, setShowTechnicalRuns] = useState(false);
  const [showAdvancedReceipts, setShowAdvancedReceipts] = useState(false);
  const [activeShotId, setActiveShotId] = useState<string | null>(null);
  const [playingStageId, setPlayingStageId] = useState<string | null>(null);

  const pid = selectedProjectId || "little_history_reel_3";

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [linRes, studioRes, pgRes, brRes, spRes] = await Promise.all([
        api.getLineage(pid),
        api.getStudioDepartments(),
        api.getStudioProvingGround().catch(() => null),
        api.getActiveBrief(pid).catch(() => ({ brief: null })),
        api.getStudioSprintStatus(pid).catch(() => null),
      ]);
      setData(linRes);
      setConstitution(studioRes.constitution || []);
      setStandup(studioRes.standup || null);
      setProvingGround(pgRes);
      setActiveBrief(brRes?.brief || null);
      setSprintStatus(spRes);
      if (spRes?.activity) {
        setLiveActivity(spRes.activity);
      }
      if (brRes?.brief) {
        setBriefDraft(brRes.brief);
      }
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

  useEffect(() => {
    const busy =
      sprintStatus?.state === "running" ||
      liveActivity?.status === "running" ||
      executingAll ||
      executingOrders ||
      runningStandup;
    if (!busy) return;
    const pollFast = async () => {
      try {
        const act = await api.getStudioLiveActivity();
        setLiveActivity(act);
      } catch {
        // ignore transient poll errors
      }
    };
    const pollSprint = async () => {
      try {
        const st = await api.getStudioSprintStatus(pid);
        setSprintStatus(st);
        if (st.activity) setLiveActivity(st.activity);
        if (st.state === "succeeded" || st.state === "failed") {
          void load();
        }
      } catch {
        // ignore transient poll errors
      }
    };
    void pollFast();
    const tFast = setInterval(pollFast, 3500);
    const tSprint = setInterval(pollSprint, 15000);
    return () => {
      clearInterval(tFast);
      clearInterval(tSprint);
    };
  }, [sprintStatus?.state, liveActivity?.status, executingAll, executingOrders, runningStandup, pid, load]);

  const updateLocalProfile = (updated: DepartmentProfile) => {
    setDepartments((prev) => prev.map((d) => (d.node_id === updated.node_id ? updated : d)));
  };

  const handleDraftBrief = async (overrideText?: string) => {
    const txt = (overrideText ?? rawBriefInput).trim();
    if (!txt) return;
    setDraftingBrief(true);
    setError(null);
    try {
      const res = await api.draftBriefWithPM(pid, {
        shot_id: activeBrief?.shot_id || "proof_242_outro_sky",
        director_raw_input: txt,
      });
      setActiveBrief(res.brief);
      setBriefDraft(res.brief);
      setRawBriefInput("");
      setEditingBrief(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : "PM brief draft failed");
    } finally {
      setDraftingBrief(false);
    }
  };

  const handleSaveBrief = async (newStatus?: "draft" | "approved") => {
    if (!activeBrief) return;
    setSavingBrief(true);
    setError(null);
    try {
      const res = await api.updateActiveBrief(pid, {
        ...briefDraft,
        status: newStatus || activeBrief.status,
      });
      setActiveBrief(res.brief);
      setBriefDraft(res.brief);
      setEditingBrief(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save brief");
    } finally {
      setSavingBrief(false);
    }
  };

  const handleRunSprint = useCallback(async () => {
    if (!activeBrief) return;
    setDispatchingSprint(true);
    setSprintQueued(false);
    setSprintBanner(null);
    setError(null);
    try {
      const res = await api.runStudioSprint(pid, { max_critic_passes: 2, max_previz_passes: 3 });
      setActiveBrief(res.brief);
      setBriefDraft(res.brief);
      setSprintStatus({
        has_execution: true,
        execution_name: res.execution_name || (res.auto_deploying ? "auto-deploying" : ""),
        region: res.region,
        state: "running",
        dispatched_at: res.brief.last_dispatched_at,
        undeployed_captain_files: res.undeployed_captain_files,
      });
      setSprintBanner(
        res.auto_deploying
          ? `Auto-deploying ${res.undeployed_captain_files.length} upgraded Captain file(s) to Cloud Run NVIDIA L4 GPU (~75s), then launching your Sprint automatically!`
          : `Sprint launched on Cloud Run NVIDIA L4 GPU (${res.execution_name || res.region}, 0% laptop load).`
      );
      const act = await api.getStudioLiveActivity().catch(() => null);
      if (act) setLiveActivity(act);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to launch Cloud GPU Sprint");
    } finally {
      setDispatchingSprint(false);
    }
  }, [activeBrief, pid]);

  // If the Director queued Sprint while Standup or Execute Approved was running, fire it automatically when done!
  useEffect(() => {
    if (!sprintQueued) return;
    if (executingAll || executingOrders || runningStandup || dispatchingSprint) return;
    if (!activeBrief || (activeBrief.status !== "approved" && activeBrief.status !== "dispatched")) return;
    void handleRunSprint();
  }, [sprintQueued, executingAll, executingOrders, runningStandup, dispatchingSprint, activeBrief, handleRunSprint]);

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

  const handleStandup = async () => {
    setRunningStandup(true);
    setError(null);
    try {
      const rep = await api.runCaptainsStandup();
      setStandup(rep);
      setShowStandup(true);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Captains standup failed");
    } finally {
      setRunningStandup(false);
    }
  };

  const handleDecide = async (
    nodeId: string,
    itemId: string,
    status: "approved" | "parked" | "pushed_back" | "open"
  ) => {
    setDecidingItemId(itemId);
    setError(null);
    try {
      const res = await api.decideDirectorFeedback(nodeId, itemId, {
        status,
        director_note: noteDrafts[itemId] || "",
      });
      updateLocalProfile(res.profile);
      setNoteDrafts((prev) => {
        const nxt = { ...prev };
        delete nxt[itemId];
        return nxt;
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not save decision");
    } finally {
      setDecidingItemId(null);
    }
  };

  const handleSendDirect = async (nodeId: string) => {
    const txt = directInput.trim();
    if (!txt) return;
    setSendingDirect(true);
    setCaptainReply(null);
    setError(null);
    try {
      const res = await api.instructCaptain(nodeId, txt);
      updateLocalProfile(res.profile);
      setDirectInput("");
      setCaptainReply(res.reply);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to send instruction");
    } finally {
      setSendingDirect(false);
    }
  };

  const handleExecuteOrders = async (nodeId: string) => {
    setExecutingOrders(true);
    setExecBanner(null);
    setError(null);
    try {
      const res = await api.executeCaptainWorkOrders(nodeId);
      updateLocalProfile(res.profile);
      setExecBanner(
        `Completed ${res.executed} work order(s).` +
          (res.applied_edits.length > 0 ? ` Updated files: ${res.applied_edits.join(", ")}.` : "")
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Work order execution failed");
    } finally {
      setExecutingOrders(false);
    }
  };

  const handleExecuteAll = async () => {
    setExecutingAll(true);
    setGlobalExecBanner(null);
    setError(null);
    try {
      const res = await api.executeAllApprovedWorkOrders();
      const edited = res.results.flatMap((r) => r.applied_edits || []);
      setGlobalExecBanner(
        `Executed ${res.total_executed} approved work order(s) across ${res.captains_run} Captain(s).` +
          (edited.length > 0 ? ` Files updated by Captains: ${edited.join(", ")}.` : "")
      );
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Execute-all work orders failed");
    } finally {
      setExecutingAll(false);
    }
  };

  const deptById = new Map(departments.map((d) => [d.node_id, d]));
  const totalApprovedAcrossStudio = departments.reduce(
    (sum, d) => sum + (d.director_feedback || []).filter((f) => f.status === "approved").length,
    0
  );
  const selectedDept: DepartmentProfile | null =
    deptById.get(selectedNodeId) || departments[0] || null;
  const activeRun: ShotLineageRun | null =
    data?.runs.find((r) => r.shot_id === activeShotId) || data?.runs[0] || null;

  const selectedFeedbackItems: DirectorFeedbackItem[] =
    selectedDept?.director_feedback && selectedDept.director_feedback.length > 0
      ? selectedDept.director_feedback
      : (selectedDept?.feedback_for_director || []).map((txt, idx) => ({
          item_id: `legacy_${idx}`,
          text: txt,
          category: "upgrade" as const,
          status: "open" as const,
          director_note: "",
          resolution_summary: "",
          updated_at: selectedDept?.updated_at || "",
        }));

  const approvedCount = selectedFeedbackItems.filter((f) => f.status === "approved").length;

  return (
    <div className="space-y-6">
      {/* 1. STUDIO FLOW MAP — STRICTLY SEPARATED CAPTAINS + CONSTITUTION + STANDUP */}
      <section className="rounded-2xl border border-zinc-800 bg-gradient-to-br from-zinc-900/90 via-zinc-950 to-zinc-950 p-5 space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-1 max-w-3xl">
            <div className="flex items-center gap-2 text-[11px] font-semibold uppercase tracking-wider text-amber-300">
              <Layers className="h-3.5 w-3.5" />
              Studio Command · Zero-Overlap Captains &amp; Two-Lane Feedback
            </div>
            <h2 className="text-lg font-bold tracking-tight text-zinc-100">
              How Every Video Moves Through the Studio
            </h2>
            <p className="text-xs leading-relaxed text-zinc-400">
              Every department has one exclusive lane with zero overlap. Technical handoffs resolve automatically in the{" "}
              <strong className="text-zinc-200">Captains&apos; Standup</strong> (Lane A); only real Director calls appear for your{" "}
              <strong className="text-zinc-200">Approve / Park / Push-Back</strong> decision (Lane B).
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => setShowBriefDesk((v) => !v)}
              className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-2 text-xs font-semibold transition ${
                activeBrief?.status === "approved"
                  ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-200 hover:bg-emerald-500/25"
                  : "border-violet-500/40 bg-violet-500/15 text-violet-200 hover:bg-violet-500/25"
              }`}
            >
              <BookOpen className="h-3.5 w-3.5" />
              PM Brief ({activeBrief ? activeBrief.status.toUpperCase() : "None"})
              {showBriefDesk ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
            </button>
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
              onClick={() => setShowProvingGround((v) => !v)}
              className="inline-flex items-center gap-1.5 rounded-xl border border-cyan-500/35 bg-cyan-500/10 px-3 py-2 text-xs font-medium text-cyan-200 hover:bg-cyan-500/20 transition"
            >
              <Wrench className="h-3.5 w-3.5 text-cyan-400" />
              Workshop ({provingGround && provingGround.total_count > 0 ? `${provingGround.passed_count}/${provingGround.total_count} Verified` : "Not Run"})
              {showProvingGround ? <ChevronDown className="h-3.5 w-3.5 text-cyan-400" /> : <ChevronRight className="h-3.5 w-3.5 text-cyan-400" />}
            </button>
            <button
              type="button"
              onClick={() => setShowStandup((v) => !v)}
              className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-3 py-2 text-xs font-medium text-emerald-200 hover:bg-emerald-500/20 transition"
            >
              <Handshake className="h-3.5 w-3.5 text-emerald-400" />
              Standup ({standup ? `${standup.agreed_count}/${standup.total_handoffs} Agreed` : "0"})
              {showStandup ? <ChevronDown className="h-3.5 w-3.5 text-emerald-400" /> : <ChevronRight className="h-3.5 w-3.5 text-emerald-400" />}
            </button>
            <button
              type="button"
              onClick={() => void handleStandup()}
              disabled={runningStandup}
              className="inline-flex items-center gap-1.5 rounded-xl border border-zinc-800 bg-zinc-900 px-3 py-2 text-xs font-medium text-zinc-200 hover:border-emerald-400/50 transition disabled:opacity-50"
            >
              {runningStandup ? <Loader2 className="h-3.5 w-3.5 animate-spin text-emerald-400" /> : <Handshake className="h-3.5 w-3.5 text-emerald-400" />}
              Run Standup
            </button>
            <button
              type="button"
              onClick={() => void handleExecuteAll()}
              disabled={executingAll || totalApprovedAcrossStudio === 0}
              className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-2 text-xs font-semibold transition disabled:opacity-45 ${
                totalApprovedAcrossStudio > 0
                  ? "border-amber-400 bg-amber-400/20 text-amber-100 hover:bg-amber-400/30 shadow-[0_0_12px_rgba(251,191,36,0.2)]"
                  : "border-zinc-800 bg-zinc-900 text-zinc-400"
              }`}
            >
              {executingAll ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Zap className="h-3.5 w-3.5 text-amber-300" />}
              Execute All Approved ({totalApprovedAcrossStudio})
            </button>
            <button
              type="button"
              onClick={() => void handleAudit()}
              disabled={auditingNode !== null}
              className="inline-flex items-center gap-1.5 rounded-xl border border-amber-500/35 bg-amber-500/10 px-3 py-2 text-xs font-medium text-amber-200 hover:bg-amber-500/20 transition disabled:opacity-50"
            >
              {auditingNode === "__all__" ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Compass className="h-3.5 w-3.5" />}
              Audit All
            </button>
            <button
              type="button"
              onClick={() => void load()}
              disabled={loading}
              className="inline-flex items-center gap-1.5 rounded-xl border border-zinc-800 bg-zinc-900 px-3 py-2 text-xs font-medium text-zinc-200 hover:border-amber-400/50 transition disabled:opacity-50"
            >
              {loading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <RefreshCw className="h-3.5 w-3.5" />}
            </button>
          </div>
        </div>

        {/* STUDIO PROJECT MANAGER (PM) · VISIBLE ACTIVE BRIEF DESK */}
        {showBriefDesk && (
          <div className="rounded-xl border border-violet-500/35 bg-violet-500/[0.05] p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <BookOpen className="h-4 w-4 text-violet-300" />
                <span className="text-xs font-bold uppercase tracking-wider text-violet-200">
                  Studio PM · Active Shot Brief (Exact Text Sent to All Captains &amp; Blind Critic)
                </span>
                {activeBrief && (
                  <span
                    className={`rounded-md border px-2 py-0.5 font-mono text-[10px] font-bold uppercase ${
                      activeBrief.status === "approved"
                        ? "border-emerald-500/40 bg-emerald-500/20 text-emerald-200"
                        : "border-amber-500/40 bg-amber-500/20 text-amber-200"
                    }`}
                  >
                    {activeBrief.status}
                  </span>
                )}
              </div>
              {activeBrief && (
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setEditingBrief((v) => !v)}
                    className="rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-[11px] font-medium text-zinc-200 hover:border-violet-400"
                  >
                    {editingBrief ? "Cancel Edit" : "Edit Brief"}
                  </button>
                  {editingBrief ? (
                    <button
                      type="button"
                      disabled={savingBrief}
                      onClick={() => void handleSaveBrief()}
                      className="inline-flex items-center gap-1 rounded-lg border border-violet-400 bg-violet-500/25 px-3 py-1 text-[11px] font-semibold text-violet-100 hover:bg-violet-500/35 disabled:opacity-50"
                    >
                      {savingBrief ? <Loader2 className="h-3 w-3 animate-spin" /> : <Check className="h-3 w-3" />}
                      Save Edits
                    </button>
                  ) : null}
                  <button
                    type="button"
                    disabled={savingBrief}
                    onClick={() => void handleSaveBrief("approved")}
                    className="inline-flex items-center gap-1 rounded-lg border border-emerald-400/60 bg-emerald-500/20 px-3 py-1 text-[11px] font-semibold text-emerald-100 hover:bg-emerald-500/30 disabled:opacity-50"
                  >
                    {savingBrief ? <Loader2 className="h-3 w-3 animate-spin" /> : <CheckCircle2 className="h-3 w-3" />}
                    {activeBrief.status === "approved" || activeBrief.status === "dispatched"
                      ? "Approved & Locked"
                      : "Approve Brief for Captains"}
                  </button>
                  <button
                    type="button"
                    disabled={
                      dispatchingSprint ||
                      sprintStatus?.state === "running" ||
                      (activeBrief.status !== "approved" && activeBrief.status !== "dispatched")
                    }
                    onClick={() => {
                      if (executingAll || executingOrders || runningStandup) {
                        setSprintQueued((q) => !q);
                      } else {
                        void handleRunSprint();
                      }
                    }}
                    className={`inline-flex items-center gap-1.5 rounded-lg border px-3.5 py-1 text-[11px] font-bold transition disabled:opacity-45 ${
                      sprintQueued
                        ? "border-amber-400 bg-amber-400 text-zinc-950 hover:bg-amber-300 shadow-[0_0_14px_rgba(251,191,36,0.35)]"
                        : activeBrief.status === "approved" || activeBrief.status === "dispatched"
                        ? "border-emerald-400 bg-emerald-500 text-zinc-950 hover:bg-emerald-400 shadow-[0_0_14px_rgba(16,185,129,0.35)]"
                        : "border-zinc-700 bg-zinc-900 text-zinc-500"
                    }`}
                  >
                    {dispatchingSprint || sprintStatus?.state === "running" ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Rocket className="h-3.5 w-3.5" />
                    )}
                    {dispatchingSprint
                      ? "Launching..."
                      : sprintQueued
                      ? "Sprint Queued (Auto-Run Next)"
                      : sprintStatus?.state === "running"
                      ? `Sprint Running (${sprintStatus.execution_name || "Cloud GPU"})`
                      : executingAll || executingOrders || runningStandup
                      ? "Queue Sprint (Auto-Run Next)"
                      : "Run Sprint (Cloud GPU)"}
                  </button>
                </div>
              )}
            </div>

            {/* 1 -> 2 -> 3 STUDIO LAUNCH ORDER STRIP */}
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-zinc-800/90 bg-zinc-950/70 px-3 py-2 text-[11px]">
              <div className="flex flex-wrap items-center gap-2 text-zinc-400">
                <span className="font-bold uppercase tracking-wider text-zinc-300">Studio Launch Order:</span>
                <button
                  type="button"
                  onClick={() => void handleStandup()}
                  disabled={runningStandup}
                  className="inline-flex items-center gap-1 rounded-md border border-emerald-500/35 bg-emerald-500/10 px-2 py-0.5 font-semibold text-emerald-200 hover:bg-emerald-500/20 disabled:opacity-50"
                >
                  <span className="font-mono text-[10px] text-emerald-400">1.</span>
                  {runningStandup ? "Running Standup..." : "Run Standup"}
                </button>
                <ArrowRight className="h-3 w-3 text-zinc-600" />
                <button
                  type="button"
                  onClick={() => void handleExecuteAll()}
                  disabled={executingAll || totalApprovedAcrossStudio === 0}
                  className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 font-semibold transition disabled:opacity-45 ${
                    totalApprovedAcrossStudio > 0
                      ? "border-amber-400/50 bg-amber-500/15 text-amber-200 hover:bg-amber-500/25"
                      : "border-zinc-800 bg-zinc-900 text-zinc-500"
                  }`}
                >
                  <span className="font-mono text-[10px]">2.</span>
                  {executingAll
                    ? "Executing..."
                    : totalApprovedAcrossStudio > 0
                    ? `Execute Approved (${totalApprovedAcrossStudio})`
                    : "Execute Approved (0 · Skip)"}
                </button>
                <ArrowRight className="h-3 w-3 text-zinc-600" />
                <button
                  type="button"
                  disabled={
                    dispatchingSprint ||
                    sprintStatus?.state === "running" ||
                    !activeBrief ||
                    (activeBrief.status !== "approved" && activeBrief.status !== "dispatched")
                  }
                  onClick={() => void handleRunSprint()}
                  className="inline-flex items-center gap-1 rounded-md border border-emerald-400/60 bg-emerald-500/20 px-2 py-0.5 font-semibold text-emerald-100 hover:bg-emerald-500/30 disabled:opacity-45"
                >
                  <span className="font-mono text-[10px] text-emerald-300">3.</span>
                  {sprintStatus?.state === "running" ? "Sprint Running..." : "Run Sprint (Cloud GPU)"}
                </button>
              </div>
              {sprintStatus?.has_execution && (
                <div className="flex items-center gap-1.5 font-mono text-[10px]">
                  <span
                    className={`rounded border px-1.5 py-0.5 font-bold uppercase ${
                      sprintStatus.state === "running"
                        ? "border-sky-400/50 bg-sky-500/15 text-sky-200"
                        : sprintStatus.state === "succeeded"
                        ? "border-emerald-400/50 bg-emerald-500/15 text-emerald-200"
                        : sprintStatus.state === "failed"
                        ? "border-rose-400/50 bg-rose-500/15 text-rose-200"
                        : "border-zinc-700 bg-zinc-900 text-zinc-400"
                    }`}
                  >
                    {sprintStatus.state}
                  </span>
                  <span className="text-zinc-400">{sprintStatus.execution_name}</span>
                </div>
              )}
            </div>
            {sprintBanner && (
              <div className="rounded-lg border border-emerald-500/35 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-200">
                {sprintBanner}
              </div>
            )}

            {/* LIVE STUDIO ACTIVITY FEED (PHASE-BY-PHASE PROGRESS INSTEAD OF BLIND SPINNERS!) */}
            {liveActivity && (liveActivity.status !== "idle" || (liveActivity.events && liveActivity.events.length > 0)) && (
              <div className="rounded-lg border border-sky-500/30 bg-zinc-950/90 p-3 space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2 text-[11px] font-bold uppercase tracking-wider text-sky-300">
                    {liveActivity.status === "running" ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin text-sky-400" />
                    ) : liveActivity.status === "succeeded" ? (
                      <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                    ) : (
                      <AlertTriangle className="h-3.5 w-3.5 text-rose-400" />
                    )}
                    <span>Live Studio Feed · {liveActivity.active_phase}</span>
                  </div>
                  <div className="flex items-center gap-2 font-mono text-[10px] text-zinc-400">
                    {liveActivity.active_node_id && (
                      <span className="rounded border border-amber-500/40 bg-amber-500/15 px-1.5 py-0.5 text-amber-200">
                        Active: {liveActivity.active_node_id}
                      </span>
                    )}
                    {liveActivity.execution_name && <span>{liveActivity.execution_name}</span>}
                  </div>
                </div>
                <p className="text-xs text-zinc-100 leading-snug">{liveActivity.active_detail}</p>
                {liveActivity.events && liveActivity.events.length > 1 && (
                  <div className="max-h-36 overflow-y-auto space-y-1 border-t border-zinc-800/80 pt-2">
                    {[...liveActivity.events].reverse().slice(0, 10).map((ev, idx) => (
                      <div key={idx} className="flex items-start gap-2 text-[11px] leading-snug">
                        <span className="shrink-0 font-mono text-[10px] text-zinc-500">
                          {ev.ts ? new Date(ev.ts).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }) : ""}
                        </span>
                        <span className="shrink-0 rounded border border-zinc-800 bg-zinc-900 px-1.5 py-0 text-[10px] font-semibold text-sky-300">
                          {ev.phase}
                        </span>
                        <span className="text-zinc-300">{ev.message}</span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}

            {/* Raw Director Direction -> Studio PM Draft Bar (Voice + Text) */}
            <div className="flex flex-col sm:flex-row items-stretch sm:items-center gap-2">
              <VoiceMicButton
                disabled={draftingBrief}
                onTranscript={(spoken) => {
                  const combined = rawBriefInput.trim() ? `${rawBriefInput.trim()} ${spoken}` : spoken;
                  setRawBriefInput(combined);
                  void handleDraftBrief(combined);
                }}
              />
              <input
                type="text"
                value={rawBriefInput}
                onChange={(e) => setRawBriefInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !draftingBrief) void handleDraftBrief();
                }}
                placeholder="Click Speak or type straight to the Studio PM — stopping the mic auto-drafts your brief..."
                className="flex-1 rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-xs text-zinc-100 placeholder:text-zinc-500 focus:border-violet-400 focus:outline-none"
              />
              <button
                type="button"
                disabled={draftingBrief || !rawBriefInput.trim()}
                onClick={() => void handleDraftBrief()}
                className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-violet-400/60 bg-violet-500/20 px-3.5 py-2 text-xs font-semibold text-violet-100 hover:bg-violet-500/30 disabled:opacity-45"
              >
                {draftingBrief ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Send className="h-3.5 w-3.5" />}
                {draftingBrief ? "PM Drafting..." : "PM: Draft Clean Brief"}
              </button>
            </div>

            {activeBrief && (
              <div className="space-y-3 rounded-lg border border-zinc-800/90 bg-zinc-950/80 p-3.5">
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800 pb-2">
                  <div>
                    <div className="text-sm font-bold text-zinc-100">{activeBrief.title}</div>
                    <div className="text-[11px] text-zinc-400 italic mt-0.5">
                      Director&apos;s words: &ldquo;{activeBrief.director_raw_input}&rdquo;
                    </div>
                  </div>
                  <span className="font-mono text-[10px] text-zinc-500">
                    {activeBrief.shot_id} · {activeBrief.brief_id}
                  </span>
                </div>

                {editingBrief ? (
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
                    <label className="space-y-1">
                      <span className="text-[10px] font-bold uppercase text-violet-300">Creative Intent</span>
                      <textarea
                        rows={2}
                        value={briefDraft.creative_intent || ""}
                        onChange={(e) => setBriefDraft((p) => ({ ...p, creative_intent: e.target.value }))}
                        className="w-full rounded-lg border border-zinc-700 bg-zinc-900 p-2 text-xs text-zinc-100"
                      />
                    </label>
                    <label className="space-y-1">
                      <span className="text-[10px] font-bold uppercase text-violet-300">What a Real Camera Sees</span>
                      <textarea
                        rows={2}
                        value={briefDraft.visual_reality || ""}
                        onChange={(e) => setBriefDraft((p) => ({ ...p, visual_reality: e.target.value }))}
                        className="w-full rounded-lg border border-zinc-700 bg-zinc-900 p-2 text-xs text-zinc-100"
                      />
                    </label>
                    <label className="space-y-1">
                      <span className="text-[10px] font-bold uppercase text-sky-300">Timing &amp; Motion</span>
                      <textarea
                        rows={2}
                        value={briefDraft.timing_and_motion || ""}
                        onChange={(e) => setBriefDraft((p) => ({ ...p, timing_and_motion: e.target.value }))}
                        className="w-full rounded-lg border border-zinc-700 bg-zinc-900 p-2 text-xs text-zinc-100"
                      />
                    </label>
                    <label className="space-y-1">
                      <span className="text-[10px] font-bold uppercase text-rose-300">Blind Critic Rubric</span>
                      <textarea
                        rows={2}
                        value={briefDraft.blind_critic_rubric || ""}
                        onChange={(e) => setBriefDraft((p) => ({ ...p, blind_critic_rubric: e.target.value }))}
                        className="w-full rounded-lg border border-zinc-700 bg-zinc-900 p-2 text-xs text-zinc-100"
                      />
                    </label>
                  </div>
                ) : (
                  <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-3 text-xs">
                    <div className="rounded-lg border border-zinc-800/80 bg-zinc-900/50 p-2.5 space-y-1">
                      <div className="text-[10px] font-bold uppercase text-violet-300">Creative Intent</div>
                      <p className="text-zinc-200 leading-relaxed">{activeBrief.creative_intent}</p>
                    </div>
                    <div className="rounded-lg border border-zinc-800/80 bg-zinc-900/50 p-2.5 space-y-1">
                      <div className="text-[10px] font-bold uppercase text-cyan-300">Visual Reality</div>
                      <p className="text-zinc-200 leading-relaxed">{activeBrief.visual_reality}</p>
                    </div>
                    <div className="rounded-lg border border-zinc-800/80 bg-zinc-900/50 p-2.5 space-y-1">
                      <div className="text-[10px] font-bold uppercase text-sky-300">Timing &amp; Motion</div>
                      <p className="text-zinc-200 leading-relaxed">{activeBrief.timing_and_motion}</p>
                    </div>
                    <div className="rounded-lg border border-rose-500/25 bg-rose-500/[0.04] p-2.5 space-y-1">
                      <div className="text-[10px] font-bold uppercase text-rose-300">Do NOT Do</div>
                      <ul className="space-y-0.5 text-[11px] text-zinc-300 list-disc pl-3.5">
                        {(activeBrief.do_not_do || []).map((x, i) => (
                          <li key={i}>{x}</li>
                        ))}
                      </ul>
                    </div>
                  </div>
                )}

                {/* Per-Department Exact Assignments + Blind Critic Rubric */}
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-2.5 pt-1">
                  <div className="rounded-lg border border-zinc-800/80 bg-zinc-900/40 p-2.5 space-y-1.5">
                    <div className="text-[10px] font-bold uppercase text-zinc-400">Exact Captain Assignments</div>
                    <div className="space-y-1 text-[11px]">
                      {Object.entries(activeBrief.department_briefs || {}).map(([k, v]) => (
                        <div key={k} className="text-zinc-300">
                          <span className="font-mono text-amber-300">{k}:</span> {v}
                        </div>
                      ))}
                    </div>
                  </div>
                  <div className="rounded-lg border border-amber-500/25 bg-amber-500/[0.04] p-2.5 space-y-1.5">
                    <div className="text-[10px] font-bold uppercase text-amber-300">Blind Critic Grading Rubric</div>
                    <p className="text-[11px] text-zinc-200 leading-relaxed">{activeBrief.blind_critic_rubric}</p>
                    {activeBrief.pm_clarifying_note && (
                      <p className="text-[11px] text-violet-300 pt-1">
                        <strong>PM Check-In:</strong> {activeBrief.pm_clarifying_note}
                      </p>
                    )}
                  </div>
                </div>
              </div>
            )}
          </div>
        )}

        {/* VERIFIED WORKSHOP CAPABILITIES & PROVING GROUND */}
        {showProvingGround && provingGround && provingGround.tests.length > 0 && (
          <div className="rounded-xl border border-cyan-500/30 bg-cyan-500/[0.04] p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-[11px] font-bold uppercase tracking-wider text-cyan-300">
                <Wrench className="h-3.5 w-3.5" />
                Hollywood 2024 Cloud GPU Workshop · Verified Proving Ground ({provingGround.passed_count}/{provingGround.total_count} Passed)
              </div>
              <div className="flex flex-wrap gap-2 text-[10px] font-mono text-zinc-400">
                <span>VDBs: {Object.keys(provingGround.workshop_manifest?.vdbs || {}).length}</span>
                <span>· HDRIs: {Object.keys(provingGround.workshop_manifest?.hdris || {}).length}</span>
                <span>· PBRs: {Object.keys(provingGround.workshop_manifest?.pbr_materials || {}).length}</span>
                {provingGround.elapsed_s ? <span>· Total: {provingGround.elapsed_s}s on L4 GPU</span> : null}
              </div>
            </div>
            <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2 xl:grid-cols-3">
              {provingGround.tests.map((t) => (
                <div
                  key={t.test_id}
                  className={`rounded-lg border p-3 space-y-2 ${
                    t.status === "passed"
                      ? "border-emerald-500/25 bg-zinc-950/80"
                      : "border-rose-500/35 bg-rose-950/20"
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <div className="text-[10px] font-mono uppercase text-zinc-500">{t.node_id}</div>
                      <div className="text-xs font-semibold text-zinc-100">{t.title}</div>
                    </div>
                    <span
                      className={`shrink-0 rounded-md border px-1.5 py-0.5 font-mono text-[10px] font-bold ${
                        t.status === "passed"
                          ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                          : "border-rose-500/40 bg-rose-500/15 text-rose-300"
                      }`}
                    >
                      {t.status === "passed" ? "PASS" : "FAIL"}
                      {typeof t.critic_score === "number" ? ` · ${t.critic_score.toFixed(1)}/10` : ""} · {t.elapsed_s}s
                    </span>
                  </div>
                  {t.proof_url && (
                    <img
                      src={mediaUrl(t.proof_url) || undefined}
                      alt={t.title}
                      className="w-full h-36 object-cover rounded-md border border-zinc-800 bg-black"
                    />
                  )}
                  {t.captain_notes && (
                    <p className="text-[11px] text-zinc-300 leading-snug">
                      <span className="font-semibold text-cyan-300">Captain:</span> {t.captain_notes}
                    </p>
                  )}
                  <p className="text-[11px] text-zinc-400 leading-snug">
                    <span className="font-semibold text-amber-300">Blind Critic:</span> {t.critic_verdict || t.details}
                  </p>
                </div>
              ))}
            </div>
          </div>
        )}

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
                  <div className="text-[11px] font-semibold text-zinc-100 leading-snug">{rule.title}</div>
                  <p className="text-[11px] leading-snug text-zinc-400">{rule.summary}</p>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* LANE A: CAPTAINS' STANDUP SUMMARY (PEER HANDOFFS RESOLVED WITHOUT BOTHERING ALEX) */}
        {showStandup && standup && (
          <div className="rounded-xl border border-emerald-500/25 bg-emerald-500/[0.04] p-4 space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-[11px] font-bold uppercase tracking-wider text-emerald-300">
                <Handshake className="h-3.5 w-3.5" />
                Lane A · Captains&apos; Standup ({standup.agreed_count}/{standup.total_handoffs} Peer Handoffs Agreed
                {standup.blocked_count > 0 ? ` · ${standup.blocked_count} Blocked` : ""})
              </div>
              <span className="text-[10px] text-zinc-500">
                Resolved directly Captain ↔ Captain so you don&apos;t have to play telephone
              </span>
            </div>
            {standup.summary_lines.length === 0 ? (
              <p className="text-xs text-zinc-400">No open peer handoff requests right now.</p>
            ) : (
              <ul className="grid grid-cols-1 gap-1.5 md:grid-cols-2">
                {standup.summary_lines.map((line, i) => (
                  <li
                    key={i}
                    className="rounded-lg border border-emerald-500/20 bg-zinc-950/80 px-3 py-2 text-[11px] text-zinc-200 leading-snug"
                  >
                    {line}
                  </li>
                ))}
              </ul>
            )}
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
                        const isLiveActive =
                          liveActivity?.status === "running" && liveActivity.active_node_id === node.id;
                        const needsUpgradeCount = (prof?.tools_and_capabilities || []).filter(
                          (t) => t.status === "needs_upgrade"
                        ).length;
                        const openDecisions = (prof?.director_feedback || []).filter(
                          (f) => f.status === "open"
                        ).length;
                        const approvedOrders = (prof?.director_feedback || []).filter(
                          (f) => f.status === "approved"
                        ).length;
                        return (
                          <button
                            key={node.id}
                            type="button"
                            onClick={() => {
                              setSelectedNodeId(node.id);
                              setCaptainReply(null);
                              setExecBanner(null);
                            }}
                            className={`w-full rounded-lg border p-2.5 text-left transition group ${
                              isLiveActive
                                ? "border-sky-400 bg-sky-500/15 shadow-[0_0_12px_rgba(56,189,248,0.3)]"
                                : isSelected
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
                                {openDecisions > 0 && (
                                  <>
                                    <span>·</span>
                                    <span className="text-sky-300">{openDecisions} to decide</span>
                                  </>
                                )}
                                {approvedOrders > 0 && (
                                  <>
                                    <span>·</span>
                                    <span className="text-amber-300 font-semibold">{approvedOrders} queued</span>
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

      {globalExecBanner && (
        <div className="rounded-xl border border-emerald-500/40 bg-emerald-500/10 px-4 py-3 text-xs text-emerald-200">
          {globalExecBanner}
        </div>
      )}

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
          {error}
        </div>
      )}

      {/* 2. CAPTAIN DEPARTMENT BRIEFING (LIVE, STRICTLY SEPARATED, INTERACTIVE WORK ORDERS) */}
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
              <p className="text-xs text-zinc-300 leading-relaxed">{selectedDept.mission}</p>
              {selectedDept.out_of_scope && (
                <p className="text-[11px] text-zinc-500 leading-relaxed">
                  <strong className="text-zinc-400">Boundary (Out of Scope):</strong> {selectedDept.out_of_scope}
                </p>
              )}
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
            {/* Card 1: Exclusively Owned Tools & Weekly Tech Check */}
            <div className="rounded-xl border border-zinc-800 bg-zinc-950/75 p-4 space-y-3">
              <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-zinc-200">
                <Wrench className="h-3.5 w-3.5 text-amber-400" />
                1. Tools &amp; Capabilities (Exclusively Owned)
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

            {/* Card 2: Principles, Learnings & Lane A Peer Handoff Contracts */}
            <div className="rounded-xl border border-zinc-800 bg-zinc-950/75 p-4 space-y-4">
              <div className="space-y-2.5">
                <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-zinc-200">
                  <BookOpen className="h-3.5 w-3.5 text-emerald-400" />
                  2. Principles &amp; Learnings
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

              {/* Lane A Peer Handoff Contracts */}
              {(selectedDept.peer_handoff_contracts || []).length > 0 && (
                <div className="border-t border-zinc-800/80 pt-3 space-y-2">
                  <div className="flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-wider text-emerald-300">
                    <Handshake className="h-3.5 w-3.5" />
                    Agreed Peer Handoff Contracts (Lane A)
                  </div>
                  <div className="space-y-1.5">
                    {(selectedDept.peer_handoff_contracts || []).map((c) => (
                      <div
                        key={c.handoff_id}
                        className="rounded-lg border border-emerald-500/20 bg-emerald-500/[0.04] px-3 py-2 text-[11px] space-y-0.5"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-semibold text-emerald-200">
                            {deptById.get(c.from_node)?.captain_title || c.from_node} →{" "}
                            {deptById.get(c.to_node)?.captain_title || c.to_node}
                          </span>
                          <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[9px] font-bold uppercase text-emerald-300">
                            {c.status}
                          </span>
                        </div>
                        <p className="text-zinc-300 leading-snug">{c.agreed_contract || c.request}</p>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>

            {/* Card 3: Last Run Debrief ("How We Got Here") */}
            <div className="rounded-xl border border-zinc-800 bg-zinc-950/75 p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-zinc-200">
                  <Sparkles className="h-3.5 w-3.5 text-violet-400" />
                  3. Last Run Debrief · How We Got Here
                </div>
                {selectedDept.last_run_debrief?.updated_at && (
                  <span className="font-mono text-[10px] text-zinc-500">
                    Updated{" "}
                    {new Date(selectedDept.last_run_debrief.updated_at).toLocaleString([], {
                      month: "short",
                      day: "numeric",
                      hour: "2-digit",
                      minute: "2-digit",
                    })}
                  </span>
                )}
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

            {/* Card 4: Lane B — Interactive Director Decisions, Work Orders & Direct Note to Captain */}
            <div className="rounded-xl border border-amber-500/25 bg-zinc-950/85 p-4 space-y-3.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-amber-300">
                  <MessageSquare className="h-3.5 w-3.5" />
                  4. Director Decisions &amp; Work Orders (Lane B)
                </div>
                {approvedCount > 0 && (
                  <button
                    type="button"
                    onClick={() => void handleExecuteOrders(selectedDept.node_id)}
                    disabled={executingOrders}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-amber-400/60 bg-amber-400/15 px-2.5 py-1 text-[11px] font-semibold text-amber-200 hover:bg-amber-400/25 transition disabled:opacity-50"
                  >
                    {executingOrders ? <Loader2 className="h-3 w-3 animate-spin" /> : <Zap className="h-3 w-3" />}
                    Execute Approved ({approvedCount})
                  </button>
                )}
              </div>

              {execBanner && (
                <div className="rounded-lg border border-emerald-500/35 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-200">
                  {execBanner}
                </div>
              )}

              {selectedFeedbackItems.length === 0 ? (
                <p className="text-xs text-zinc-500">No Director-level decisions pending from this Captain.</p>
              ) : (
                <div className="space-y-2.5">
                  {selectedFeedbackItems.map((item) => {
                    const busy = decidingItemId === item.item_id;
                    return (
                      <div
                        key={item.item_id}
                        className="rounded-lg border border-zinc-800 bg-zinc-900/55 p-3 space-y-2"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className="rounded bg-zinc-950 px-1.5 py-0.5 text-[9px] font-bold uppercase tracking-wider text-zinc-400">
                            {item.category}
                          </span>
                          <span
                            className={`rounded border px-1.5 py-0.5 text-[9px] font-bold uppercase tracking-wider ${fbStatusBadge(
                              item.status
                            )}`}
                          >
                            {item.status.replace("_", " ")}
                          </span>
                        </div>
                        <p className="text-xs text-zinc-100 leading-relaxed">{item.text}</p>
                        {item.director_note && (
                          <p className="text-[11px] text-amber-200/90">
                            <strong>Your note:</strong> {item.director_note}
                          </p>
                        )}
                        {item.resolution_summary && (
                          <p className="text-[11px] text-emerald-300">
                            <strong>Completed:</strong> {item.resolution_summary}
                          </p>
                        )}
                        {item.status !== "completed" && (
                          <div className="space-y-1.5 pt-1">
                            <input
                              type="text"
                              value={noteDrafts[item.item_id] || ""}
                              onChange={(e) =>
                                setNoteDrafts((prev) => ({ ...prev, [item.item_id]: e.target.value }))
                              }
                              placeholder="Optional 1-line note or clarification..."
                              className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 text-[11px] text-zinc-200 placeholder:text-zinc-600 focus:border-amber-400/50 focus:outline-none"
                            />
                            <div className="flex flex-wrap items-center gap-1.5">
                              <button
                                type="button"
                                disabled={busy}
                                onClick={() => void handleDecide(selectedDept.node_id, item.item_id, "approved")}
                                className="inline-flex items-center gap-1 rounded-md border border-emerald-500/40 bg-emerald-500/15 px-2.5 py-1 text-[11px] font-semibold text-emerald-200 hover:bg-emerald-500/25 disabled:opacity-50"
                              >
                                <Check className="h-3 w-3" />
                                Approve → Work Order
                              </button>
                              <button
                                type="button"
                                disabled={busy}
                                onClick={() => void handleDecide(selectedDept.node_id, item.item_id, "parked")}
                                className="inline-flex items-center gap-1 rounded-md border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-[11px] font-medium text-zinc-300 hover:border-zinc-500 disabled:opacity-50"
                              >
                                <Clock className="h-3 w-3" />
                                Park
                              </button>
                              <button
                                type="button"
                                disabled={busy}
                                onClick={() => void handleDecide(selectedDept.node_id, item.item_id, "pushed_back")}
                                className="inline-flex items-center gap-1 rounded-md border border-rose-500/35 bg-rose-500/10 px-2.5 py-1 text-[11px] font-medium text-rose-200 hover:bg-rose-500/20 disabled:opacity-50"
                              >
                                <X className="h-3 w-3" />
                                Push Back
                              </button>
                            </div>
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}

              {/* Direct Note to Captain */}
              <div className="border-t border-zinc-800/80 pt-3 space-y-2">
                <div className="text-[10px] font-bold uppercase tracking-wider text-zinc-400">
                  Direct Instruction to {selectedDept.captain_title}
                </div>
                <div className="flex items-center gap-2">
                  <input
                    type="text"
                    value={directInput}
                    onChange={(e) => setDirectInput(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") void handleSendDirect(selectedDept.node_id);
                    }}
                    placeholder={`Give ${selectedDept.captain_title} a direct instruction or boundary...`}
                    className="flex-1 rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 text-xs text-zinc-100 placeholder:text-zinc-600 focus:border-amber-400/50 focus:outline-none"
                  />
                  <button
                    type="button"
                    disabled={sendingDirect || !directInput.trim()}
                    onClick={() => void handleSendDirect(selectedDept.node_id)}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-amber-500/40 bg-amber-500/15 px-3 py-2 text-xs font-semibold text-amber-200 hover:bg-amber-500/25 disabled:opacity-50"
                  >
                    {sendingDirect ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Send className="h-3.5 w-3.5" />}
                    Send
                  </button>
                </div>
                {captainReply && (
                  <div className="rounded-lg border border-sky-500/30 bg-sky-500/10 px-3 py-2 text-xs text-sky-100">
                    <strong>{selectedDept.captain_title}:</strong> {captainReply}
                  </div>
                )}
              </div>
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
            {showTechnicalRuns ? <ChevronDown className="h-4 w-4 text-zinc-400" /> : <ChevronRight className="h-4 w-4 text-zinc-400" />}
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
                        {run.label} · <span className="font-mono">{run.final_score.toFixed(1)}/10</span>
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
                        <div key={stage.stage_id} className={`rounded-xl border bg-zinc-950 overflow-hidden ${st.border}`}>
                          <div className="flex items-center justify-between gap-2 border-b border-zinc-800 bg-zinc-900/70 px-3 py-2">
                            <span className={`rounded border px-2 py-0.5 text-[10px] font-bold ${st.badge}`}>
                              {st.label}
                            </span>
                            {stage.stage_id === "mart_blind_critic" && (
                              <span className={`rounded border px-1.5 py-0.5 font-mono text-[10px] font-bold ${scoreBadge(activeRun.final_score)}`}>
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
