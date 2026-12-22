"use client";

import React, { useCallback, useEffect, useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Clapperboard,
  Clock,
  Film,
  Loader2,
  Play,
  RefreshCw,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import {
  api,
  DepartmentProfile,
  mediaUrl,
  ProjectLineageResponse,
  ShotLineageRun,
  StudioBrief,
  StudioSprintStatus,
} from "@/lib/api";
import { ShowdownLadderPanel } from "@/components/ShowdownLadderPanel";
import { VoiceMicButton } from "@/components/VoiceMicButton";

const SCALE_LABELS: Record<number, string> = {
  1: "Broken",
  2: "Broken",
  3: "Amateur",
  4: "Below Alex",
  5: "Alex / GRM",
  6: "Decent UK Vid",
  7: "Cinematographer",
  8: "Serious Craft",
  9: "Feature Film",
  10: "Grammy",
};

interface SprintReviewStudioProps {
  projectId: string;
  onOpenPipeline: (nodeId?: string) => void;
}

function scoreColor(score: number): string {
  if (score >= 7.5) return "border-emerald-500/45 bg-emerald-500/15 text-emerald-300";
  if (score >= 5.5) return "border-amber-500/45 bg-amber-500/15 text-amber-200";
  return "border-rose-500/45 bg-rose-500/15 text-rose-300";
}

function formatShortTime(iso?: string): string {
  if (!iso) return "";
  try {
    const d = new Date(iso);
    return d.toLocaleString([], {
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return iso.slice(0, 16);
  }
}

export function SprintReviewStudio({ projectId, onOpenPipeline }: SprintReviewStudioProps) {
  const [brief, setBrief] = useState<StudioBrief | null>(null);
  const [lineage, setLineage] = useState<ProjectLineageResponse | null>(null);
  const [departments, setDepartments] = useState<DepartmentProfile[]>([]);
  const [sprintStatus, setSprintStatus] = useState<StudioSprintStatus | null>(null);
  const [selectedShotId, setSelectedShotId] = useState<string>("");
  const [selectedAttempt, setSelectedAttempt] = useState<number>(1);
  const [promoting, setPromoting] = useState(false);
  const [promoteBanner, setPromoteBanner] = useState<string | null>(null);
  const [calScore, setCalScore] = useState<number>(6.5);
  const [calNote, setCalNote] = useState<string>("");
  const [calibrating, setCalibrating] = useState(false);
  const [calBanner, setCalBanner] = useState<string | null>(null);
  const [showLegacyArchive, setShowLegacyArchive] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [brRes, linRes, deptRes, spRes] = await Promise.all([
        api.getActiveBrief(projectId).catch(() => ({ brief: null })),
        api.getLineage(projectId),
        api.getStudioDepartments(),
        api.getStudioSprintStatus(projectId).catch(() => null),
      ]);
      setBrief(brRes?.brief || null);
      setLineage(linRes);
      setDepartments(deptRes.departments || []);
      setSprintStatus(spRes);

      const targetShotId =
        brRes?.brief?.shot_id && linRes.runs.some((r) => r.shot_id === brRes.brief?.shot_id)
          ? brRes.brief.shot_id
          : linRes.runs[0]?.shot_id || "";
      setSelectedShotId((prev) =>
        prev && linRes.runs.some((r) => r.shot_id === prev) ? prev : targetShotId
      );
      const chosenRun =
        linRes.runs.find((r) => r.shot_id === targetShotId) || linRes.runs[0] || null;
      if (chosenRun) {
        setSelectedAttempt(chosenRun.best_attempt || 1);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load Sprint Review");
    } finally {
      setLoading(false);
    }
  }, [projectId]);

  useEffect(() => {
    void load();
  }, [load]);

  const activeRun: ShotLineageRun | null =
    lineage?.runs.find((r) => r.shot_id === selectedShotId) || lineage?.runs[0] || null;

  const activeAttemptObj =
    activeRun?.critic_loop.find((a) => a.attempt === selectedAttempt) ||
    activeRun?.critic_loop.find((a) => a.attempt === activeRun.best_attempt) ||
    activeRun?.critic_loop[0] ||
    null;

  const deptById = new Map(departments.map((d) => [d.node_id, d]));
  const pmDept = deptById.get("studio_pm") || null;

  const participatingIds: string[] = Array.from(
    new Set([
      "studio_pm",
      ...Object.keys(brief?.department_briefs || {}),
      "final_composite",
    ])
  ).filter((id) => deptById.has(id));

  const participatingDepts = participatingIds
    .map((id) => deptById.get(id)!)
    .filter(Boolean);

  // Open items across participating Captains that Alex should actually glance at
  const itemsToCheck = participatingDepts.flatMap((d) =>
    (d.director_feedback || [])
      .filter((f) => f.status === "open")
      .map((f) => ({
        node_id: d.node_id,
        captain_title: d.captain_title,
        category: f.category,
        text: f.text,
      }))
  );

  const handleCalibrateCritic = async (overrideNote?: string) => {
    if (!activeRun || !activeAttemptObj) return;
    setCalibrating(true);
    setCalBanner(null);
    setError(null);
    try {
      const res = await api.calibrateBlindCritic(projectId, activeRun.shot_id, {
        attempt: activeAttemptObj.attempt,
        director_score: calScore,
        director_note: (overrideNote ?? calNote).trim(),
      });
      setCalNote("");
      setCalBanner(
        `Critic calibrated (${res.old_score.toFixed(1)} → ${res.director_score.toFixed(1)}/10). ` +
          `Learned permanently: "${res.learned_principle}"`
      );
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to calibrate Blind Critic");
    } finally {
      setCalibrating(false);
    }
  };

  const handlePromotePass = async () => {
    if (!activeRun || !activeAttemptObj) return;
    setPromoting(true);
    setPromoteBanner(null);
    setError(null);
    try {
      const updated = await api.selectLineagePass(
        projectId,
        activeRun.shot_id,
        activeAttemptObj.attempt
      );
      setLineage(updated);
      setPromoteBanner(
        `Promoted Pass #${activeAttemptObj.attempt} (${activeAttemptObj.blind_artistic_score.toFixed(1)}/10) into the Full Master Cut!`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to promote take to Master");
    } finally {
      setPromoting(false);
    }
  };

  if (loading && !lineage) {
    return (
      <div className="flex items-center justify-center rounded-2xl border border-zinc-800 bg-zinc-900/40 p-12 text-xs text-zinc-400 gap-2">
        <Loader2 className="h-4 w-4 animate-spin text-amber-400" />
        Loading Sprint Review Studio...
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
          {error}
        </div>
      )}
      {promoteBanner && (
        <div className="rounded-xl border border-emerald-500/40 bg-emerald-500/10 px-4 py-3 text-xs text-emerald-200 flex items-center gap-2">
          <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
          {promoteBanner}
        </div>
      )}

      {/* 1. PM SPRINT DELIVERY REPORT */}
      <section className="rounded-2xl border border-zinc-800 bg-gradient-to-br from-zinc-900/95 via-zinc-950 to-zinc-950 p-5 space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="space-y-1 max-w-3xl">
            <div className="flex flex-wrap items-center gap-2 text-[11px] font-semibold uppercase tracking-wider text-violet-300">
              <Clapperboard className="h-3.5 w-3.5" />
              Sprint Review Studio · PM Delivery Report
              {sprintStatus?.execution_name && (
                <span className="rounded border border-zinc-700 bg-zinc-900 px-1.5 py-0.5 font-mono text-[10px] text-zinc-400">
                  {sprintStatus.execution_name}
                </span>
              )}
              {activeRun?.updated_at && (
                <span className="inline-flex items-center gap-1 font-mono text-[10px] text-zinc-500">
                  <Clock className="h-3 w-3" />
                  {formatShortTime(activeRun.updated_at)}
                </span>
              )}
            </div>
            <h2 className="text-xl font-bold tracking-tight text-zinc-100">
              {brief?.title || activeRun?.label || "Latest Sprint Delivery"}
            </h2>
            {brief?.creative_intent && (
              <p className="text-xs text-zinc-400 leading-relaxed">
                <strong className="text-zinc-200">Approved Brief:</strong> {brief.creative_intent}
              </p>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {activeRun && (
              <span
                className={`rounded-xl border px-3 py-1.5 font-mono text-xs font-bold ${scoreColor(
                  activeRun.final_score
                )}`}
              >
                Best Take: Pass #{activeRun.best_attempt} · {activeRun.final_score.toFixed(1)}/10
              </span>
            )}
            <button
              type="button"
              onClick={() => onOpenPipeline("studio_pm")}
              className="inline-flex items-center gap-1.5 rounded-xl border border-violet-500/40 bg-violet-500/15 px-3 py-1.5 text-xs font-semibold text-violet-200 hover:bg-violet-500/25 transition"
            >
              <BookOpen className="h-3.5 w-3.5" />
              Next Brief in Pipeline
            </button>
            <button
              type="button"
              onClick={() => void load()}
              disabled={loading}
              className="inline-flex items-center gap-1.5 rounded-xl border border-zinc-800 bg-zinc-900 px-2.5 py-1.5 text-xs text-zinc-300 hover:border-amber-400/50 transition"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            </button>
          </div>
        </div>

        {/* PM Delivery Summary + What to Check Up On */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          <div className="lg:col-span-7 rounded-xl border border-violet-500/30 bg-violet-500/[0.04] p-4 space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-[11px] font-bold uppercase tracking-wider text-violet-300">
                <Sparkles className="h-3.5 w-3.5" />
                Studio PM · How We Delivered
              </div>
              {pmDept?.last_run_debrief?.updated_at && (
                <span className="font-mono text-[10px] text-zinc-500">
                  Debriefed {formatShortTime(pmDept.last_run_debrief.updated_at)}
                </span>
              )}
            </div>
            <p className="text-xs text-zinc-100 leading-relaxed">
              {pmDept?.last_run_debrief?.how_we_got_here ||
                "No PM sprint debrief recorded yet — run a Sprint to populate this delivery report."}
            </p>
            {pmDept?.last_run_debrief?.winning_take_summary && (
              <div className="rounded-lg border border-zinc-800/90 bg-zinc-950/70 px-3 py-2 text-xs text-zinc-300">
                <span className="font-semibold text-emerald-300">Delivery Call: </span>
                {pmDept.last_run_debrief.winning_take_summary}
              </div>
            )}
          </div>

          <div className="lg:col-span-5 rounded-xl border border-zinc-800 bg-zinc-950/70 p-4 space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-[11px] font-bold uppercase tracking-wider text-amber-300">
                <AlertTriangle className="h-3.5 w-3.5" />
                Anything to Check Up On ({itemsToCheck.length})
              </div>
              <button
                type="button"
                onClick={() => onOpenPipeline()}
                className="text-[11px] text-zinc-400 hover:text-amber-300 inline-flex items-center gap-1"
              >
                Pipeline <ArrowRight className="h-3 w-3" />
              </button>
            </div>
            {itemsToCheck.length === 0 ? (
              <div className="flex items-center gap-2 rounded-lg border border-emerald-500/25 bg-emerald-500/10 px-3 py-2.5 text-xs text-emerald-200">
                <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
                All clear — no open Captain escalations waiting on you.
              </div>
            ) : (
              <div className="space-y-2 max-h-40 overflow-y-auto pr-1">
                {itemsToCheck.slice(0, 4).map((item, i) => (
                  <button
                    key={i}
                    type="button"
                    onClick={() => onOpenPipeline(item.node_id)}
                    className="w-full text-left rounded-lg border border-zinc-800 bg-zinc-900/70 p-2.5 hover:border-amber-400/50 transition space-y-1"
                  >
                    <div className="flex items-center justify-between gap-2 text-[10px]">
                      <span className="font-bold text-amber-300">{item.captain_title}</span>
                      <span className="uppercase font-mono text-zinc-500">{item.category}</span>
                    </div>
                    <p className="text-[11px] text-zinc-300 leading-snug line-clamp-2">{item.text}</p>
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>

        {/* 2. COMPACT PIPELINE FEEDBACK STRIP (PARTICIPATING CAPTAINS ONLY) */}
        {participatingDepts.length > 0 && (
          <div className="space-y-2 pt-1">
            <div className="flex items-center justify-between text-[10px] font-bold uppercase tracking-wider text-zinc-400">
              <span>Pipeline Debrief Snapshot · Participating Crew ({participatingDepts.length})</span>
              <span className="font-normal text-zinc-500">Click any Captain to inspect full tools &amp; notes</span>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-5 gap-2.5">
              {participatingDepts.map((dept) => {
                const st = dept.last_run_debrief?.run_status || "audited";
                const stCls =
                  st === "clean"
                    ? "border-emerald-500/35 text-emerald-300 bg-emerald-500/10"
                    : st === "friction"
                    ? "border-amber-500/35 text-amber-300 bg-amber-500/10"
                    : "border-sky-500/35 text-sky-300 bg-sky-500/10";
                return (
                  <button
                    key={dept.node_id}
                    type="button"
                    onClick={() => onOpenPipeline(dept.node_id)}
                    className="rounded-xl border border-zinc-800/90 bg-zinc-950/80 p-3 text-left hover:border-amber-400/50 transition space-y-1.5"
                  >
                    <div className="flex items-center justify-between gap-1.5">
                      <span className="text-xs font-semibold text-zinc-100 truncate">
                        {dept.captain_title}
                      </span>
                      <span className={`shrink-0 rounded border px-1.5 py-0.5 text-[9px] font-bold uppercase ${stCls}`}>
                        {st}
                      </span>
                    </div>
                    <p className="text-[11px] text-zinc-400 leading-snug line-clamp-3">
                      {dept.last_run_debrief?.how_we_got_here || dept.audit_summary || "No debrief yet."}
                    </p>
                    {dept.last_run_debrief?.updated_at && (
                      <div className="text-[10px] font-mono text-zinc-500">
                        {formatShortTime(dept.last_run_debrief.updated_at)}
                      </div>
                    )}
                  </button>
                );
              })}
            </div>
          </div>
        )}
      </section>

      {/* 3. SPRINT OUTPUTS PLAYER + BLIND CRITIC VERDICT + PROMOTE TO MASTER */}
      {activeRun && (
        <section className="rounded-2xl border border-zinc-800 bg-zinc-900/50 p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="space-y-0.5">
              <div className="flex items-center gap-2 text-[11px] font-bold uppercase tracking-wider text-amber-300">
                <Play className="h-3.5 w-3.5" />
                Sprint Output · Watch &amp; Approve
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <h3 className="text-base font-bold text-zinc-100">{activeRun.label}</h3>
                {lineage && lineage.runs.length > 1 && (
                  <select
                    aria-label="Select sprint shot"
                    value={activeRun.shot_id}
                    onChange={(e) => {
                      const nextId = e.target.value;
                      setSelectedShotId(nextId);
                      const nxt = lineage.runs.find((r) => r.shot_id === nextId);
                      if (nxt) setSelectedAttempt(nxt.best_attempt || 1);
                    }}
                    className="rounded-lg border border-zinc-700 bg-zinc-950 px-2 py-1 text-xs text-zinc-200"
                  >
                    {lineage.runs.map((r) => (
                      <option key={r.shot_id} value={r.shot_id}>
                        {r.label} ({r.final_score.toFixed(1)}/10)
                      </option>
                    ))}
                  </select>
                )}
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {activeRun.critic_loop.map((att) => {
                const isSel = att.attempt === activeAttemptObj?.attempt;
                return (
                  <button
                    key={att.attempt}
                    type="button"
                    onClick={() => setSelectedAttempt(att.attempt)}
                    className={`rounded-xl border px-3 py-1.5 text-xs font-semibold transition ${
                      isSel
                        ? "border-amber-400 bg-amber-400/20 text-amber-100"
                        : "border-zinc-800 bg-zinc-950 text-zinc-300 hover:border-zinc-600"
                    }`}
                  >
                    Pass #{att.attempt} · {att.blind_artistic_score.toFixed(1)}/10
                    {att.attempt === activeRun.best_attempt ? " ★" : ""}
                  </button>
                );
              })}
              {activeAttemptObj && (
                <button
                  type="button"
                  disabled={promoting}
                  onClick={() => void handlePromotePass()}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-500 px-3.5 py-1.5 text-xs font-bold text-zinc-950 hover:bg-emerald-400 transition disabled:opacity-50"
                >
                  {promoting ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <CheckCircle2 className="h-3.5 w-3.5" />
                  )}
                  {promoting ? "Promoting..." : `Approve & Promote Pass #${activeAttemptObj.attempt} to Master`}
                </button>
              )}
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
            {/* Video Player */}
            <div className="lg:col-span-8 space-y-2">
              <div className="overflow-hidden rounded-xl border border-zinc-800 bg-black">
                {activeAttemptObj?.video_url ? (
                  <video
                    key={activeAttemptObj.video_url}
                    src={mediaUrl(activeAttemptObj.video_url) || undefined}
                    controls
                    playsInline
                    className="w-full aspect-video bg-black"
                  />
                ) : activeRun.final_video_url ? (
                  <video
                    key={activeRun.final_video_url}
                    src={mediaUrl(activeRun.final_video_url) || undefined}
                    controls
                    playsInline
                    className="w-full aspect-video bg-black"
                  />
                ) : (
                  <div className="flex aspect-video items-center justify-center text-xs text-zinc-500">
                    No rendered video for this pass yet.
                  </div>
                )}
              </div>
            </div>

            {/* Brief-Aligned Blind Critic Verdict */}
            <div className="lg:col-span-4 rounded-xl border border-zinc-800 bg-zinc-950/80 p-4 space-y-3">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2 text-[11px] font-bold uppercase tracking-wider text-rose-300">
                  <ShieldCheck className="h-3.5 w-3.5" />
                  Blind Critic Verdict
                </div>
                {activeAttemptObj && (
                  <span
                    className={`rounded-md border px-2 py-0.5 font-mono text-xs font-bold ${scoreColor(
                      activeAttemptObj.blind_artistic_score
                    )}`}
                  >
                    {activeAttemptObj.blind_artistic_score.toFixed(1)}/10
                  </span>
                )}
              </div>
              <p className="text-xs text-zinc-200 leading-relaxed">
                {activeAttemptObj?.artistic_verdict || "No critic verdict yet."}
              </p>
              {activeAttemptObj?.tech_post_mortem && (
                <div className="rounded-lg border border-amber-500/25 bg-amber-500/[0.05] p-2.5 text-[11px] text-amber-200/90 leading-snug">
                  <strong>Craft Note:</strong> {activeAttemptObj.tech_post_mortem}
                </div>
              )}
              {activeAttemptObj?.defects_found && activeAttemptObj.defects_found.length > 0 && (
                <div className="space-y-1">
                  <div className="text-[10px] font-bold uppercase text-zinc-500">Flagged Details</div>
                  <ul className="list-disc pl-4 space-y-0.5 text-[11px] text-zinc-400">
                    {activeAttemptObj.defects_found.slice(0, 4).map((d, i) => (
                      <li key={i}>{d}</li>
                    ))}
                  </ul>
                </div>
              )}

              {/* DIRECTOR VOICE CALIBRATION & TASTE TEACHING BAR */}
              {activeAttemptObj && (
                <div className="border-t border-zinc-800 pt-3 space-y-2.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[10px] font-bold uppercase tracking-wider text-amber-300">
                      Calibrate Critic · Teach Your Taste
                    </span>
                    <span className="font-mono text-[11px] font-bold text-zinc-200">
                      {calScore.toFixed(1)}/10 · {SCALE_LABELS[Math.round(calScore)] || ""}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={1}
                    max={10}
                    step={0.5}
                    value={calScore}
                    onChange={(e) => setCalScore(parseFloat(e.target.value))}
                    className="w-full accent-amber-400 cursor-pointer"
                  />
                  <div className="flex justify-between text-[9px] font-mono text-zinc-500">
                    <span>1 Broken</span>
                    <span>5 Alex/GRM</span>
                    <span>6 UK Vid</span>
                    <span>7 Cine</span>
                    <span>9 Film</span>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <VoiceMicButton
                      disabled={calibrating}
                      onTranscript={(spoken) => {
                        const combined = calNote.trim() ? `${calNote.trim()} ${spoken}` : spoken;
                        setCalNote(combined);
                      }}
                    />
                    <input
                      type="text"
                      value={calNote}
                      onChange={(e) => setCalNote(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" && !calibrating) void handleCalibrateCritic();
                      }}
                      placeholder="Speak or type why this is a 6.5/10..."
                      className="flex-1 min-w-0 rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-[11px] text-zinc-100 placeholder:text-zinc-500 focus:border-amber-400 focus:outline-none"
                    />
                  </div>
                  <button
                    type="button"
                    disabled={calibrating}
                    onClick={() => void handleCalibrateCritic()}
                    className="w-full inline-flex items-center justify-center gap-1.5 rounded-lg border border-amber-400/60 bg-amber-400/15 px-3 py-1.5 text-[11px] font-semibold text-amber-200 hover:bg-amber-400/25 disabled:opacity-50 transition"
                  >
                    {calibrating ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Sparkles className="h-3.5 w-3.5" />}
                    {calibrating ? "Calibrating Critic & Updating PM..." : `Calibrate Critic to ${calScore.toFixed(1)}/10`}
                  </button>
                  {calBanner && (
                    <div className="rounded-lg border border-emerald-500/35 bg-emerald-500/10 p-2 text-[11px] text-emerald-200 leading-snug">
                      {calBanner}
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        </section>
      )}

      {/* 4. COLLAPSIBLE FULL 3:01 MASTER CUT & EARLIER ARCHIVE */}
      <section className="rounded-2xl border border-zinc-800/80 bg-zinc-900/30">
        <button
          type="button"
          onClick={() => setShowLegacyArchive((v) => !v)}
          className="w-full flex items-center justify-between gap-3 px-5 py-3.5 text-left hover:bg-zinc-900/60 transition rounded-2xl"
        >
          <div className="flex items-center gap-2 text-xs font-semibold text-zinc-300">
            <Film className="h-4 w-4 text-zinc-400" />
            Full 3:01 Master Cut &amp; Earlier Set-Piece Archive (Legacy L0–L2)
          </div>
          {showLegacyArchive ? (
            <ChevronDown className="h-4 w-4 text-zinc-400" />
          ) : (
            <ChevronRight className="h-4 w-4 text-zinc-400" />
          )}
        </button>
        {showLegacyArchive && (
          <div className="border-t border-zinc-800 p-5">
            <ShowdownLadderPanel projectId={projectId} />
          </div>
        )}
      </section>
    </div>
  );
}
