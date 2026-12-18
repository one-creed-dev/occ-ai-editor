"use client";

import React, { useEffect, useState } from "react";
import {
  Cloud,
  FileUp,
  Loader2,
  Music,
  RefreshCw,
  Scissors,
  Shield,
  Sparkles,
  CheckCircle2,
} from "lucide-react";
import {
  api,
  CreativeEditPlan,
  CreativeEditPlansResponse,
  mediaUrl,
  SongDramaMap,
} from "@/lib/api";

interface CreativeEditWorkbenchProps {
  projectId: string;
  songId: string;
  songTitle: string;
  onRefreshProject?: () => Promise<void>;
}

export function CreativeEditWorkbench({
  projectId,
  songId,
  songTitle,
  onRefreshProject,
}: CreativeEditWorkbenchProps) {
  const [data, setData] = useState<CreativeEditPlansResponse | null>(null);
  const [dramaMap, setDramaMap] = useState<SongDramaMap | null>(null);
  const [acousticOnly, setAcousticOnly] = useState(false);
  const [runningSongIntel, setRunningSongIntel] = useState(false);

  const [modeTab, setModeTab] = useState<"from_scratch" | "davinci">("from_scratch");
  const [selectedStyle, setSelectedStyle] = useState("archival_wire_flicker");
  const [brief, setBrief] = useState("");
  const [allowGenai, setAllowGenai] = useState(false);
  const [planning, setPlanning] = useState(false);

  const [xmlFile, setXmlFile] = useState<File | null>(null);
  const [polishBrief, setPolishBrief] = useState(
    "Keep the core edit backbone, polish weak transitions with 35mm flashes/whip-pans, and finish the intro & outro using the 520-clip archive."
  );
  const [importNote, setImportNote] = useState<string | null>(null);

  const [dispatchingPlanId, setDispatchingPlanId] = useState<string | null>(null);
  const [cloudBanner, setCloudBanner] = useState<string | null>(null);
  const [errMsg, setErrMsg] = useState<string | null>(null);

  const loadPlans = async () => {
    try {
      const res = await api.listCreativeEditPlans(projectId);
      setData(res);
    } catch (e) {
      setErrMsg(e instanceof Error ? e.message : "Could not load creative edit plans.");
    }
  };

  useEffect(() => {
    void loadPlans();
  }, [projectId]);

  const handleAnalyzeSong = async () => {
    setRunningSongIntel(true);
    setErrMsg(null);
    try {
      const res = await api.computeSongDramaMap(songId, {
        privacy_mode: acousticOnly ? "acoustic_only" : "vertex_private",
        force: true,
      });
      setDramaMap(res.drama_map);
      await loadPlans();
    } catch (e) {
      setErrMsg(e instanceof Error ? e.message : "Song Intel analysis failed.");
    } finally {
      setRunningSongIntel(false);
    }
  };

  const handleAuthorPlan = async (e: React.FormEvent) => {
    e.preventDefault();
    setPlanning(true);
    setErrMsg(null);
    setCloudBanner(null);
    try {
      await api.createCreativeEditPlan(projectId, {
        style_name: selectedStyle,
        brief,
        allow_genai: allowGenai,
      });
      await loadPlans();
      if (onRefreshProject) await onRefreshProject();
    } catch (e) {
      setErrMsg(e instanceof Error ? e.message : "Failed to author Creative Edit EDL.");
    } finally {
      setPlanning(false);
    }
  };

  const handleImportDavinci = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!xmlFile) return;
    setPlanning(true);
    setErrMsg(null);
    setImportNote(null);
    try {
      const res = await api.importDavinciFcpxml(projectId, xmlFile, polishBrief, allowGenai);
      setImportNote(
        `Matched ${res.import_summary.resolved_count}/${res.import_summary.total_video_clips} raw clips from "${res.import_summary.timeline_name}" in your GCS catalog.`
      );
      setXmlFile(null);
      await loadPlans();
    } catch (e) {
      setErrMsg(e instanceof Error ? e.message : "DaVinci FCPXML import failed.");
    } finally {
      setPlanning(false);
    }
  };

  const handleRenderCloud = async (plan: CreativeEditPlan) => {
    setDispatchingPlanId(plan.plan_id);
    setErrMsg(null);
    setCloudBanner(null);
    try {
      const res = await api.renderCreativeEditCloud(projectId, plan.plan_id, 720);
      setCloudBanner(
        `Dispatched ${plan.plan_id} to Google Cloud Run (${res.region}, 0% laptop CPU). Click Refresh in ~45s to watch the rendered edit & Transition Contact Sheet!`
      );
    } catch (e) {
      setErrMsg(e instanceof Error ? e.message : "Cloud Run dispatch failed.");
    } finally {
      setDispatchingPlanId(null);
    }
  };

  const safeCount = (data?.handoff_markers || []).filter((m) => m.kind === "safe_broll_cutaway").length;
  const holdCount = (data?.handoff_markers || []).filter((m) => m.kind !== "safe_broll_cutaway").length;

  return (
    <div className="rounded-2xl border border-amber-500/30 bg-zinc-900/60 p-5 space-y-5">
      {/* Header + Node 1 Song Intel Strip */}
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-zinc-800 pb-4">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <Scissors className="h-4 w-4 text-amber-400" />
            <h3 className="text-sm font-bold text-zinc-100">
              Node 5 · Creative Edit Captain (B-Roll, Transitions &amp; DaVinci Polish)
            </h3>
            <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 text-[10px] font-medium text-emerald-300">
              <Cloud className="inline h-3 w-3 mr-1" />
              Cloud Run europe-west2 · 0% Laptop CPU
            </span>
          </div>
          <p className="text-xs text-zinc-400">
            Reads Node 1 <strong className="text-zinc-200">Song Intel</strong> + Node 2{" "}
            <strong className="text-zinc-200">B-Roll Handoff Markers</strong> ({safeCount} safe cutaways · {holdCount} punchline face holds) and passes{" "}
            <span className="font-mono text-amber-300">DownstreamColorHint</span> → Color Grade &amp;{" "}
            <span className="font-mono text-amber-300">cut_timestamps_s</span> → Captions.
          </p>
        </div>

        {/* Song Intel Quick Action */}
        <div className="flex flex-wrap items-center gap-2">
          <label className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 text-[11px] text-zinc-300 cursor-pointer">
            <input
              type="checkbox"
              checked={acousticOnly}
              onChange={(e) => setAcousticOnly(e.target.checked)}
              className="accent-amber-400"
            />
            <Shield className="h-3 w-3 text-emerald-400" />
            Acoustic-Only (100% Local)
          </label>
          <button
            type="button"
            disabled={runningSongIntel}
            onClick={() => void handleAnalyzeSong()}
            className="inline-flex items-center gap-1.5 rounded-xl border border-cyan-500/40 bg-cyan-500/15 px-3 py-1.5 text-xs font-semibold text-cyan-200 hover:bg-cyan-500/25 transition disabled:opacity-40"
          >
            {runningSongIntel ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Music className="h-3.5 w-3.5" />}
            {data?.has_drama_map ? "Refresh Song Intel" : `Read Song: ${songTitle}`}
          </button>
        </div>
      </div>

      {/* Song Drama Map Summary Banner */}
      {dramaMap && (
        <div className="rounded-xl border border-cyan-500/30 bg-cyan-950/20 p-3.5 space-y-1.5 text-xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="font-semibold text-cyan-200">
              Song Drama Map Ready ({dramaMap.bpm.toFixed(0)} BPM · {dramaMap.snare_timestamps_ms.length} snares · {dramaMap.beat_dropouts.length} beat dropouts · {dramaMap.phrases.length} editorial phrases)
            </span>
            <span className="font-mono text-[10px] text-zinc-400 uppercase">{dramaMap.privacy_mode}</span>
          </div>
          <p className="text-[11px] text-zinc-300">{dramaMap.drama_summary}</p>
          {dramaMap.solo_impact_words.length > 0 && (
            <div className="flex flex-wrap items-center gap-1 pt-1">
              <span className="text-[10px] text-zinc-400 mr-1">Solo 1-Word Caption Hits:</span>
              {dramaMap.solo_impact_words.slice(0, 10).map((w, i) => (
                <span key={i} className="rounded bg-amber-400/20 border border-amber-400/35 px-1.5 py-0.5 text-[10px] font-bold text-amber-200">
                  {w}
                </span>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Mode Switcher: Mode A (From Scratch) vs Mode B (DaVinci Resolve .fcpxml Polish) */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="inline-flex rounded-xl border border-zinc-800 bg-zinc-950 p-1 text-xs">
          <button
            type="button"
            onClick={() => setModeTab("from_scratch")}
            className={`rounded-lg px-3.5 py-1.5 font-medium transition ${
              modeTab === "from_scratch" ? "bg-amber-400 text-zinc-950 font-bold" : "text-zinc-400 hover:text-zinc-100"
            }`}
          >
            Mode A · From Scratch / Brief
          </button>
          <button
            type="button"
            onClick={() => setModeTab("davinci")}
            className={`rounded-lg px-3.5 py-1.5 font-medium transition ${
              modeTab === "davinci" ? "bg-amber-400 text-zinc-950 font-bold" : "text-zinc-400 hover:text-zinc-100"
            }`}
          >
            Mode B · DaVinci Resolve .fcpxml Polish
          </button>
        </div>

        <label className="inline-flex items-center gap-1.5 text-[11px] text-zinc-400 cursor-pointer">
          <input
            type="checkbox"
            checked={allowGenai}
            onChange={(e) => setAllowGenai(e.target.checked)}
            className="accent-amber-400"
          />
          Allow opt-in Veo GenAI flashes (strictly ≤1.5s, never spammed)
        </label>
      </div>

      {modeTab === "from_scratch" ? (
        <form onSubmit={handleAuthorPlan} className="space-y-3">
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2">
            {Object.entries(data?.styles || {})
              .filter(([k]) => k !== "davinci_polish")
              .map(([key, info]) => (
                <button
                  key={key}
                  type="button"
                  onClick={() => setSelectedStyle(key)}
                  className={`rounded-xl border p-3 text-left transition ${
                    selectedStyle === key
                      ? "border-amber-400 bg-amber-400/15"
                      : "border-zinc-800 bg-zinc-950/70 hover:border-zinc-700"
                  }`}
                >
                  <div className="text-xs font-bold text-zinc-100">{info.label}</div>
                  <div className="text-[11px] text-zinc-400 mt-0.5 leading-snug">{info.description}</div>
                </button>
              ))}
          </div>
          <div className="flex flex-col sm:flex-row gap-2">
            <input
              type="text"
              value={brief}
              onChange={(e) => setBrief(e.target.value)}
              placeholder='Optional brief (e.g. "Nighttime Wire-style flickers on snares, driving lights behind Tex on the hook")'
              className="flex-1 rounded-xl border border-zinc-700 bg-zinc-950 px-3.5 py-2 text-xs text-zinc-100 placeholder:text-zinc-500"
            />
            <button
              type="submit"
              disabled={planning}
              className="inline-flex items-center justify-center gap-2 rounded-xl bg-amber-400 px-5 py-2 text-xs font-bold text-zinc-950 hover:bg-amber-300 disabled:opacity-40 shrink-0"
            >
              {planning ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Sparkles className="h-3.5 w-3.5" />}
              {planning ? "Drafting EDL..." : "Author Edit Plan (Pro)"}
            </button>
          </div>
        </form>
      ) : (
        <form onSubmit={handleImportDavinci} className="space-y-3 rounded-xl border border-zinc-800 bg-zinc-950/60 p-4">
          <p className="text-xs text-zinc-300">
            In DaVinci Resolve: <span className="font-mono text-amber-300">File → Export → Timeline... → FCPXML 1.10 (.fcpxml)</span>. Upload it here — we auto-match every clip to your raw 4K masters in <span className="font-mono">gs://occ-raw-footage</span>!
          </p>
          <div className="flex flex-col sm:flex-row gap-2.5">
            <label className="inline-flex items-center gap-2 rounded-xl border border-dashed border-zinc-700 bg-zinc-900 px-4 py-2 text-xs text-zinc-200 hover:border-amber-400 cursor-pointer shrink-0">
              <FileUp className="h-4 w-4 text-amber-400" />
              <span>{xmlFile ? xmlFile.name : "Choose .fcpxml file"}</span>
              <input
                type="file"
                accept=".fcpxml,.xml"
                className="hidden"
                onChange={(e) => setXmlFile(e.target.files?.[0] || null)}
              />
            </label>
            <input
              type="text"
              value={polishBrief}
              onChange={(e) => setPolishBrief(e.target.value)}
              className="flex-1 rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2 text-xs text-zinc-100"
            />
            <button
              type="submit"
              disabled={planning || !xmlFile}
              className="inline-flex items-center justify-center gap-2 rounded-xl bg-amber-400 px-5 py-2 text-xs font-bold text-zinc-950 hover:bg-amber-300 disabled:opacity-40 shrink-0"
            >
              {planning ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Sparkles className="h-3.5 w-3.5" />}
              {planning ? "Importing..." : "Import & Polish"}
            </button>
          </div>
          {importNote && (
            <div className="text-xs text-emerald-300 flex items-center gap-1.5">
              <CheckCircle2 className="h-3.5 w-3.5" /> {importNote}
            </div>
          )}
        </form>
      )}

      {errMsg && (
        <div className="rounded-xl border border-red-500/40 bg-red-500/10 px-4 py-2 text-xs text-red-200">{errMsg}</div>
      )}
      {cloudBanner && (
        <div className="rounded-xl border border-emerald-500/40 bg-emerald-500/10 px-4 py-2 text-xs text-emerald-200 flex items-center justify-between gap-2">
          <span>{cloudBanner}</span>
          <button
            type="button"
            onClick={() => void loadPlans()}
            className="inline-flex items-center gap-1 rounded-lg bg-emerald-500/20 px-2.5 py-1 text-[11px] font-semibold text-emerald-100 hover:bg-emerald-500/30"
          >
            <RefreshCw className="h-3 w-3" /> Refresh
          </button>
        </div>
      )}

      {/* Saved Edit Plans & Cloud Renders */}
      {(data?.plans || []).length > 0 && (
        <div className="space-y-3 border-t border-zinc-800 pt-4">
          <div className="flex items-center justify-between">
            <span className="text-xs font-bold uppercase tracking-wider text-zinc-400">
              Authored Creative Edit Plans ({data?.plans.length})
            </span>
            <button
              type="button"
              onClick={() => void loadPlans()}
              className="inline-flex items-center gap-1 text-[11px] text-zinc-400 hover:text-zinc-200"
            >
              <RefreshCw className="h-3 w-3" /> Refresh
            </button>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            {(data?.plans || []).slice(0, 6).map((plan) => {
              const vidUrl = mediaUrl(plan.rendered_video_url);
              const sheetUrl = mediaUrl(plan.transition_contact_sheet_url);
              return (
                <div
                  key={plan.plan_id}
                  className="rounded-xl border border-zinc-800 bg-zinc-950/80 p-4 space-y-3"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <div className="flex items-center gap-2">
                        <span className="font-mono text-xs font-bold text-amber-300">{plan.style_name}</span>
                        <span className="rounded bg-zinc-800 px-1.5 py-0.5 text-[10px] font-mono text-zinc-300">
                          {plan.events.length} moves · {plan.cut_timestamps_s.length} cuts
                        </span>
                        <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] font-mono text-emerald-300">
                          {plan.critic_score.toFixed(1)}/10
                        </span>
                      </div>
                      <p className="text-[11px] text-zinc-400 mt-0.5">{plan.critic_summary}</p>
                    </div>
                    <button
                      type="button"
                      disabled={dispatchingPlanId === plan.plan_id}
                      onClick={() => void handleRenderCloud(plan)}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-amber-400/40 bg-amber-400/15 px-3 py-1.5 text-[11px] font-semibold text-amber-200 hover:bg-amber-400/25 disabled:opacity-40"
                    >
                      {dispatchingPlanId === plan.plan_id ? (
                        <Loader2 className="h-3 w-3 animate-spin" />
                      ) : (
                        <Cloud className="h-3 w-3" />
                      )}
                      {vidUrl ? "Re-render in Cloud" : "Render in Cloud"}
                    </button>
                  </div>

                  {/* Downstream Color Hint */}
                  {plan.color_hint?.broll_shot_match_note && (
                    <div className="rounded-lg border border-zinc-800 bg-zinc-900/60 px-2.5 py-1.5 text-[10px] text-zinc-300">
                      <strong className="text-amber-300">→ Color Grade Hint ({plan.color_hint.recommended_preset}):</strong>{" "}
                      {plan.color_hint.broll_shot_match_note}
                    </div>
                  )}

                  {/* Event timeline pills */}
                  {plan.events.length > 0 && (
                    <div className="flex flex-wrap gap-1">
                      {plan.events.slice(0, 8).map((ev) => (
                        <span
                          key={ev.event_id}
                          title={ev.rationale}
                          className="rounded border border-zinc-800 bg-zinc-900 px-1.5 py-0.5 font-mono text-[10px] text-zinc-300"
                        >
                          {(ev.timeline_start_ms / 1000).toFixed(1)}s {ev.tool.replace(/_/g, " ")}
                          {ev.clip_filenames[0] ? ` (${ev.clip_filenames[0]})` : ""}
                        </span>
                      ))}
                    </div>
                  )}

                  {/* Rendered Preview + Transition Contact Sheet */}
                  {(vidUrl || sheetUrl) && (
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-1">
                      {vidUrl && (
                        <video
                          src={vidUrl}
                          controls
                          playsInline
                          className="w-full max-h-64 rounded-lg border border-zinc-800 bg-black object-contain"
                        />
                      )}
                      {sheetUrl && (
                        <div className="space-y-1">
                          <div className="text-[10px] font-mono text-zinc-400">Transition Contact Sheet [PRE | CUT | POST]</div>
                          <img
                            src={sheetUrl}
                            alt={`${plan.plan_id} transition contact sheet`}
                            className="w-full max-h-60 rounded-lg border border-zinc-800 object-contain bg-black"
                          />
                        </div>
                      )}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
