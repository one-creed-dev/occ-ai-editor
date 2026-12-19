"use client";

import React, { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Cloud,
  FileUp,
  Film,
  Layers,
  Loader2,
  RefreshCw,
  Send,
  ShieldCheck,
  Sparkles,
  Wrench,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import {
  api,
  DagNodeId,
  mediaUrl,
  OCCTimelineData,
  TimelineClipItem,
  TimelineTitleItem,
  TimelineTransitionItem,
} from "@/lib/api";

interface InteractiveTimelinePanelProps {
  projectId: string;
  onOpenNodeWorkspace?: (nodeId: DagNodeId) => void;
}

type SelectedItem =
  | { kind: "clip"; id: string }
  | { kind: "transition"; id: string }
  | { kind: "title"; id: string }
  | null;

export function InteractiveTimelinePanel({ projectId, onOpenNodeWorkspace }: InteractiveTimelinePanelProps) {
  const [tl, setTl] = useState<OCCTimelineData | null>(null);
  const [loading, setLoading] = useState(true);
  const [pxPerSec, setPxPerSec] = useState(28);
  const [selected, setSelected] = useState<SelectedItem>(null);
  const [showCrewDetails, setShowCrewDetails] = useState(true);
  const [maxPasses, setMaxPasses] = useState(3);

  const [segStart, setSegStart] = useState(0);
  const [segEnd, setSegEnd] = useState(11);
  const [segLabel, setSegLabel] = useState("Intro 0:00–0:11 (Masking & Title Reveal)");
  const [gradeMode, setGradeMode] = useState<"bw_cinema_high_contrast" | "french_nocturne_35mm" | "raw">(
    "bw_cinema_high_contrast"
  );

  const [blockNote, setBlockNote] = useState("");
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [banner, setBanner] = useState<string | null>(null);
  const [errMsg, setErrMsg] = useState<string | null>(null);

  const [xmlFile, setXmlFile] = useState<File | null>(null);
  const [importing, setImporting] = useState(false);

  const loadTimeline = async () => {
    setLoading(true);
    setErrMsg(null);
    try {
      const res = await api.getProjectTimeline(projectId);
      setTl(res.timeline);
      if (res.timeline && !selected && res.timeline.clips.length > 0) {
        const rvmClip = res.timeline.clips.find((c) => c.matte_mode === "rvm_person");
        setSelected({ kind: "clip", id: (rvmClip || res.timeline.clips[0]).clip_uid });
      }
    } catch (e) {
      setErrMsg(e instanceof Error ? e.message : "Could not load multi-track timeline.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadTimeline();
  }, [projectId]);

  const lanes = useMemo(() => {
    if (!tl) return [];
    const set = new Set<number>();
    for (const c of tl.clips) set.add(c.lane);
    return Array.from(set).sort((a, b) => b - a);
  }, [tl]);

  const totalSec = Math.max(15, Math.ceil((tl?.duration_ms ?? 190000) / 1000));
  const trackWidthPx = Math.max(900, Math.round(totalSec * pxPerSec));

  const selectedClip: TimelineClipItem | null =
    selected?.kind === "clip" && tl ? tl.clips.find((c) => c.clip_uid === selected.id) || null : null;
  const selectedTransition: TimelineTransitionItem | null =
    selected?.kind === "transition" && tl
      ? tl.transitions.find((t) => t.transition_uid === selected.id) || null
      : null;
  const selectedTitle: TimelineTitleItem | null =
    selected?.kind === "title" && tl ? tl.titles.find((t) => t.title_uid === selected.id) || null : null;

  const selectPreset = (label: string, s: number, e: number) => {
    setSegLabel(label);
    setSegStart(s);
    setSegEnd(e);
  };

  const handleImportFcpxml = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!xmlFile) return;
    setImporting(true);
    setErrMsg(null);
    try {
      const res = await api.importTimelineFcpxml(projectId, xmlFile);
      setTl(res.timeline);
      setXmlFile(null);
      setBanner(
        `Imported "${res.timeline.name}" faithfully (${res.timeline.resolved_clips}/${res.timeline.total_clips} raw assets linked, 0 invented clips).`
      );
    } catch (err) {
      setErrMsg(err instanceof Error ? err.message : "FCPXML import failed.");
    } finally {
      setImporting(false);
    }
  };

  const handlePatchClip = async (clipUid: string, updates: Record<string, unknown>) => {
    setBusyAction("Saving clip...");
    setErrMsg(null);
    try {
      const res = await api.patchTimelineClip(projectId, clipUid, updates);
      setTl(res.timeline);
      setBanner("Clip updated — click 'Rebuild Segment from Raw (Cloud)' to render the updated slice.");
    } catch (err) {
      setErrMsg(err instanceof Error ? err.message : "Failed to update clip.");
    } finally {
      setBusyAction(null);
    }
  };

  const handlePatchTransition = async (trUid: string, updates: Record<string, unknown>) => {
    setBusyAction("Saving transition...");
    setErrMsg(null);
    try {
      const res = await api.patchTimelineTransition(projectId, trUid, updates);
      setTl(res.timeline);
      setBanner("Transition upgraded — click 'Rebuild Segment from Raw (Cloud)' to render.");
    } catch (err) {
      setErrMsg(err instanceof Error ? err.message : "Failed to update transition.");
    } finally {
      setBusyAction(null);
    }
  };

  const handleBlockFeedback = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!blockNote.trim() || !selected) return;
    setBusyAction("Applying note to selected block...");
    setErrMsg(null);
    try {
      const res = await api.timelineBlockFeedback(projectId, {
        human_note: blockNote.trim(),
        clip_uid: selected.kind === "clip" ? selected.id : null,
        transition_uid: selected.kind === "transition" ? selected.id : null,
        title_uid: selected.kind === "title" ? selected.id : null,
      });
      setTl(res.timeline);
      setBlockNote("");
      setSegStart(res.recommended_segment_start_s);
      setSegEnd(res.recommended_segment_end_s);
      setBanner(`${res.action_summary} (Segment window set to ${res.recommended_segment_start_s}s–${res.recommended_segment_end_s}s)`);
    } catch (err) {
      setErrMsg(err instanceof Error ? err.message : "Could not apply block note.");
    } finally {
      setBusyAction(null);
    }
  };

  const handleRenderSegment = async () => {
    setBusyAction("Dispatching segment rebuild to Cloud Run...");
    setErrMsg(null);
    setBanner(null);
    try {
      const res = await api.renderTimelineSegmentCloud(projectId, {
        start_s: segStart,
        end_s: segEnd,
        label: segLabel || `Segment ${segStart}s–${segEnd}s`,
        grade_mode: gradeMode,
        target_height: 720,
        max_passes: maxPasses,
      });
      setBanner(
        `Dispatched "${res.label}" (${segStart}s–${segEnd}s, up to ${maxPasses} autonomous Crew passes) to Cloud Run (${res.region}, 0% laptop CPU) — click Refresh in ~90s to inspect full Crew Sign-Off & Before vs After!`
      );
    } catch (err) {
      setErrMsg(err instanceof Error ? err.message : "Cloud Run segment render failed.");
    } finally {
      setBusyAction(null);
    }
  };

  const latestSeg = tl?.segment_renders?.[0] || null;

  return (
    <section className="rounded-2xl border border-amber-500/35 bg-zinc-900/65 p-5 space-y-5">
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-zinc-800 pb-4">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <Film className="h-4 w-4 text-amber-400" />
            <h3 className="text-sm font-bold text-zinc-100">
              First-Principles Multi-Track Timeline {tl ? `· ${tl.name}` : ""}
            </h3>
            {tl && (
              <span className="rounded-full border border-emerald-500/35 bg-emerald-500/15 px-2.5 py-0.5 text-[10px] font-mono font-semibold text-emerald-200">
                <CheckCircle2 className="inline h-3 w-3 mr-1" />
                {tl.resolved_clips}/{tl.total_clips} Raw GCS Masters Linked · 0 Invented Clips
              </span>
            )}
            <span className="rounded-full border border-cyan-500/30 bg-cyan-500/10 px-2 py-0.5 text-[10px] font-mono text-cyan-200">
              <Cloud className="inline h-3 w-3 mr-1" />
              Cloud Run RVM + Raw Rebuild · 0% Laptop CPU
            </span>
          </div>
          <p className="text-xs text-zinc-400">
            Click any clip, transition, or title block below to inspect it, tweak matting/transitions, give targeted feedback on{" "}
            <strong className="text-zinc-200">just that moment</strong>, and rebuild strictly from raw 4K masters.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setPxPerSec((v) => Math.max(10, Math.round(v * 0.7)))}
            className="rounded-lg border border-zinc-800 bg-zinc-950 p-1.5 text-zinc-300 hover:border-zinc-700"
            title="Zoom Out Timeline"
          >
            <ZoomOut className="h-3.5 w-3.5" />
          </button>
          <span className="font-mono text-[10px] text-zinc-400">{pxPerSec}px/s</span>
          <button
            type="button"
            onClick={() => setPxPerSec((v) => Math.min(120, Math.round(v * 1.4)))}
            className="rounded-lg border border-zinc-800 bg-zinc-950 p-1.5 text-zinc-300 hover:border-zinc-700"
            title="Zoom In Timeline"
          >
            <ZoomIn className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => void loadTimeline()}
            className="inline-flex items-center gap-1 rounded-lg border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 text-[11px] text-zinc-300 hover:border-zinc-700"
          >
            <RefreshCw className={`h-3 w-3 ${loading ? "animate-spin" : ""}`} /> Refresh
          </button>
        </div>
      </div>

      {errMsg && (
        <div className="rounded-xl border border-red-500/40 bg-red-500/10 px-4 py-2.5 text-xs text-red-200">{errMsg}</div>
      )}
      {banner && (
        <div className="rounded-xl border border-emerald-500/40 bg-emerald-500/10 px-4 py-2.5 text-xs text-emerald-200 flex items-center justify-between gap-2">
          <span>{banner}</span>
          <button type="button" onClick={() => void loadTimeline()} className="underline text-emerald-100 shrink-0">
            Refresh
          </button>
        </div>
      )}

      {!tl ? (
        <form onSubmit={handleImportFcpxml} className="rounded-xl border border-dashed border-zinc-700 bg-zinc-950/60 p-6 space-y-3">
          <div className="text-xs text-zinc-300">
            Import your DaVinci Resolve <span className="font-mono text-amber-300">Info.fcpxml</span> (inside your{" "}
            <span className="font-mono">.fcpxmld</span> folder) to reconstruct a clean, editable multi-track timeline straight from raw GCS masters.
          </div>
          <div className="flex flex-wrap items-center gap-2.5">
            <label className="inline-flex items-center gap-2 rounded-xl border border-zinc-700 bg-zinc-900 px-4 py-2 text-xs text-zinc-200 hover:border-amber-400 cursor-pointer">
              <FileUp className="h-4 w-4 text-amber-400" />
              <span>{xmlFile ? xmlFile.name : "Choose Info.fcpxml"}</span>
              <input
                type="file"
                accept=".fcpxml,.xml"
                className="hidden"
                onChange={(e) => setXmlFile(e.target.files?.[0] || null)}
              />
            </label>
            <button
              type="submit"
              disabled={!xmlFile || importing}
              className="inline-flex items-center gap-1.5 rounded-xl bg-amber-400 px-4 py-2 text-xs font-bold text-zinc-950 hover:bg-amber-300 disabled:opacity-40"
            >
              {importing ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Layers className="h-3.5 w-3.5" />}
              Import Clean Timeline
            </button>
          </div>
        </form>
      ) : (
        <div className="space-y-5">
          {/* Quick Segment Jump Presets */}
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-[10px] uppercase tracking-wider text-zinc-500 mr-1">Segment Presets:</span>
              {[
                { label: "Intro 0:00–0:11 (Masking & Title)", s: 0, e: 11 },
                { label: "Verse 1 0:11–0:26", s: 11, e: 26 },
                { label: "Mid 1:05–1:22", s: 65, e: 82 },
                { label: "Outro Pushes 2:40–3:05", s: 160, e: 185 },
              ].map((pr) => (
                <button
                  key={pr.label}
                  type="button"
                  onClick={() => selectPreset(pr.label, pr.s, pr.e)}
                  className={`rounded-lg border px-2.5 py-1 text-[11px] transition ${
                    segStart === pr.s && segEnd === pr.e
                      ? "border-amber-400 bg-amber-400/20 text-amber-200 font-semibold"
                      : "border-zinc-800 bg-zinc-950 text-zinc-400 hover:text-zinc-200"
                  }`}
                >
                  {pr.label}
                </button>
              ))}
            </div>
            <div className="flex items-center gap-2 text-[10px] font-mono">
              <span className="inline-flex items-center gap-1 text-amber-300">
                <span className="h-2 w-2 rounded-sm bg-amber-400" /> Performance
              </span>
              <span className="inline-flex items-center gap-1 text-cyan-300">
                <span className="h-2 w-2 rounded-sm bg-cyan-400" /> B-Roll
              </span>
              <span className="inline-flex items-center gap-1 text-purple-300">
                <span className="h-2 w-2 rounded-sm bg-purple-400" /> Runway GFX
              </span>
              <span className="inline-flex items-center gap-1 text-emerald-300">
                <span className="h-2 w-2 rounded-sm bg-emerald-400" /> RVM / Star Matte
              </span>
            </div>
          </div>

          {/* INTERACTIVE HORIZONTAL MULTI-TRACK TIMELINE */}
          <div className="rounded-xl border border-zinc-800 bg-zinc-950 overflow-x-auto">
            <div style={{ width: `${trackWidthPx + 90}px` }} className="relative select-none">
              {/* Highlighted Active Rebuild Window Overlay */}
              <div
                style={{
                  left: `${90 + segStart * pxPerSec}px`,
                  width: `${Math.max(12, (segEnd - segStart) * pxPerSec)}px`,
                }}
                className="pointer-events-none absolute top-0 bottom-0 bg-amber-400/[0.06] border-x border-amber-400/40 z-0"
              />

              {/* Time Ruler */}
              <div className="flex border-b border-zinc-800 bg-zinc-900/90 h-7 items-center sticky top-0 z-10">
                <div className="w-[90px] shrink-0 px-2.5 font-mono text-[10px] text-zinc-500 border-r border-zinc-800">
                  {tl.fps}fps
                </div>
                <div className="relative flex-1 h-full">
                  {Array.from({ length: Math.ceil(totalSec / 5) + 1 }).map((_, idx) => {
                    const sec = idx * 5;
                    const mm = Math.floor(sec / 60);
                    const ss = sec % 60;
                    return (
                      <div
                        key={sec}
                        style={{ left: `${sec * pxPerSec}px` }}
                        className="absolute top-0 bottom-0 border-l border-zinc-800 pl-1 flex items-center font-mono text-[9px] text-zinc-500"
                      >
                        {mm}:{String(ss).padStart(2, "0")}
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* Video Track Lanes (Highest lane on top, matching DaVinci!) */}
              {lanes.map((laneNum) => {
                const laneClips = tl.clips.filter((c) => c.lane === laneNum);
                return (
                  <div key={laneNum} className="flex border-b border-zinc-800/70 h-10 items-center relative z-10">
                    <div className="w-[90px] shrink-0 px-2.5 font-mono text-[10px] font-bold text-zinc-400 border-r border-zinc-800 bg-zinc-950/90 h-full flex items-center">
                      V{laneNum}
                    </div>
                    <div className="relative flex-1 h-full">
                      {laneClips.map((c) => {
                        const left = (c.timeline_start_ms / 1000) * pxPerSec;
                        const w = Math.max(10, ((c.timeline_end_ms - c.timeline_start_ms) / 1000) * pxPerSec);
                        const isSel = selected?.kind === "clip" && selected.id === c.clip_uid;
                        const tone =
                          c.role === "runway_gfx" || c.is_still
                            ? "bg-purple-500/25 border-purple-400/50 text-purple-100"
                            : c.role === "performance_lipsync"
                              ? "bg-amber-500/25 border-amber-400/50 text-amber-100"
                              : "bg-cyan-500/20 border-cyan-400/45 text-cyan-100";
                        return (
                          <button
                            key={c.clip_uid}
                            type="button"
                            onClick={() => {
                              setSelected({ kind: "clip", id: c.clip_uid });
                              const cs = Math.max(0, Math.floor(c.timeline_start_ms / 1000) - 1);
                              const ce = Math.min(totalSec, Math.ceil(c.timeline_end_ms / 1000) + 1);
                              setSegStart(cs);
                              setSegEnd(Math.max(cs + 3, ce));
                              setSegLabel(`${c.filename} (${cs}s–${Math.max(cs + 3, ce)}s)`);
                            }}
                            style={{ left: `${left}px`, width: `${w}px` }}
                            title={`${c.filename} (${(c.timeline_start_ms / 1000).toFixed(2)}s–${(c.timeline_end_ms / 1000).toFixed(2)}s)`}
                            className={`absolute top-1 bottom-1 rounded-md border px-1.5 text-left overflow-hidden flex items-center gap-1 transition ${tone} ${
                              isSel ? "ring-2 ring-amber-300 z-20 brightness-125" : "hover:brightness-115"
                            } ${!c.enabled ? "opacity-35 line-through" : ""}`}
                          >
                            {c.matte_mode !== "none" && (
                              <span className="rounded bg-emerald-400 text-zinc-950 px-1 text-[8px] font-black shrink-0">
                                {c.matte_mode === "rvm_person" ? "RVM" : "STARS"}
                              </span>
                            )}
                            <span className="truncate font-mono text-[9px] font-semibold">
                              {c.filename.replace("Runway_Gemini_3_Pro_", "RW_")}
                            </span>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                );
              })}

              {/* Transitions Track */}
              {tl.transitions.length > 0 && (
                <div className="flex border-b border-zinc-800/70 h-8 items-center relative z-10 bg-zinc-900/30">
                  <div className="w-[90px] shrink-0 px-2.5 font-mono text-[10px] text-emerald-300 border-r border-zinc-800 h-full flex items-center">
                    FX / TR
                  </div>
                  <div className="relative flex-1 h-full">
                    {tl.transitions.map((tr) => {
                      const left = (tr.timeline_start_ms / 1000) * pxPerSec;
                      const w = Math.max(22, (tr.duration_ms / 1000) * pxPerSec);
                      const isSel = selected?.kind === "transition" && selected.id === tr.transition_uid;
                      return (
                        <button
                          key={tr.transition_uid}
                          type="button"
                          onClick={() => {
                            setSelected({ kind: "transition", id: tr.transition_uid });
                            const cs = Math.max(0, Math.floor(tr.timeline_start_ms / 1000) - 2);
                            const ce = Math.min(totalSec, cs + 6);
                            setSegStart(cs);
                            setSegEnd(ce);
                            setSegLabel(`Transition: ${tr.original_name} (${cs}s–${ce}s)`);
                          }}
                          style={{ left: `${left}px`, width: `${w}px` }}
                          className={`absolute top-1 bottom-1 rounded border border-emerald-400/60 bg-emerald-500/25 px-1 text-[9px] font-mono text-emerald-100 truncate ${
                            isSel ? "ring-2 ring-amber-300 z-20" : ""
                          }`}
                        >
                          {tr.upgrade_style}
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* Titles Track */}
              {tl.titles.length > 0 && (
                <div className="flex h-8 items-center relative z-10 bg-zinc-900/20">
                  <div className="w-[90px] shrink-0 px-2.5 font-mono text-[10px] text-amber-300 border-r border-zinc-800 h-full flex items-center">
                    TITLES ({tl.titles.length})
                  </div>
                  <div className="relative flex-1 h-full">
                    {tl.titles.slice(0, 80).map((tt) => {
                      const left = (tt.timeline_start_ms / 1000) * pxPerSec;
                      const w = Math.max(8, ((tt.timeline_end_ms - tt.timeline_start_ms) / 1000) * pxPerSec);
                      const isSel = selected?.kind === "title" && selected.id === tt.title_uid;
                      return (
                        <button
                          key={tt.title_uid}
                          type="button"
                          onClick={() => setSelected({ kind: "title", id: tt.title_uid })}
                          style={{ left: `${left}px`, width: `${w}px` }}
                          title={tt.text}
                          className={`absolute top-1.5 bottom-1.5 rounded border border-amber-400/35 bg-amber-400/15 px-1 text-[8px] font-mono text-amber-200 truncate ${
                            isSel ? "ring-2 ring-amber-300 z-20" : ""
                          } ${!tt.enabled ? "opacity-30" : ""}`}
                        >
                          {tt.text}
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* SELECTED BLOCK INSPECTOR + SEGMENT REBUILD CONTROLS */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
            {/* Left: Selected Block Inspector + Direct Block Feedback */}
            <div className="lg:col-span-6 rounded-xl border border-zinc-800 bg-zinc-950/80 p-4 space-y-3">
              <div className="text-xs font-bold uppercase tracking-wider text-zinc-400">
                Selected Timeline Block Inspector
              </div>

              {selectedClip && (
                <div className="space-y-3 text-xs">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="font-mono font-bold text-amber-300">{selectedClip.filename}</span>
                        {selectedClip.owner_node && (
                          <button
                            type="button"
                            onClick={() => onOpenNodeWorkspace?.(selectedClip.owner_node!)}
                            className="rounded-full border border-indigo-500/40 bg-indigo-500/15 px-2 py-0.5 text-[9px] font-mono text-indigo-200 hover:bg-indigo-500/25"
                          >
                            Owner: {selectedClip.owner_node}
                          </button>
                        )}
                      </div>
                      <div className="text-[11px] text-zinc-400 font-mono">
                        Lane V{selectedClip.lane} · {(selectedClip.timeline_start_ms / 1000).toFixed(2)}s →{" "}
                        {(selectedClip.timeline_end_ms / 1000).toFixed(2)}s · Raw Seek{" "}
                        {(selectedClip.source_in_ms / 1000).toFixed(2)}s
                      </div>
                    </div>
                    <button
                      type="button"
                      disabled={busyAction !== null}
                      onClick={() => void handlePatchClip(selectedClip.clip_uid, { enabled: !selectedClip.enabled })}
                      className={`rounded-lg border px-2.5 py-1 text-[11px] font-semibold ${
                        selectedClip.enabled
                          ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-200"
                          : "border-zinc-700 bg-zinc-900 text-zinc-400"
                      }`}
                    >
                      {selectedClip.enabled ? "Enabled" : "Muted"}
                    </button>
                  </div>

                  <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
                    <div className="space-y-1">
                      <label className="text-[10px] text-zinc-500 uppercase">Matte / Keying</label>
                      <select
                        value={selectedClip.matte_mode}
                        disabled={busyAction !== null}
                        onChange={(e) => void handlePatchClip(selectedClip.clip_uid, { matte_mode: e.target.value })}
                        className="w-full rounded-lg border border-zinc-700 bg-zinc-900 px-2 py-1.5 text-xs text-zinc-100"
                      >
                        <option value="none">None (Full Frame)</option>
                        <option value="rvm_person">RVM Neural Person Mask</option>
                        <option value="luma_stars">Star-Dust Alpha Key</option>
                      </select>
                    </div>
                    <div className="space-y-1">
                      <label className="text-[10px] text-zinc-500 uppercase">Blend Mode</label>
                      <select
                        value={selectedClip.blend_mode}
                        disabled={busyAction !== null}
                        onChange={(e) => void handlePatchClip(selectedClip.clip_uid, { blend_mode: e.target.value })}
                        className="w-full rounded-lg border border-zinc-700 bg-zinc-900 px-2 py-1.5 text-xs text-zinc-100"
                      >
                        <option value="normal">Normal</option>
                        <option value="screen">Screen</option>
                        <option value="lighten">Lighten</option>
                        <option value="add">Add</option>
                      </select>
                    </div>
                    <div className="space-y-1">
                      <label className="text-[10px] text-zinc-500 uppercase">Fade In (ms)</label>
                      <input
                        type="number"
                        step={50}
                        min={0}
                        max={2000}
                        defaultValue={selectedClip.fade_in_ms}
                        onBlur={(e) =>
                          void handlePatchClip(selectedClip.clip_uid, { fade_in_ms: Number(e.target.value) || 0 })
                        }
                        className="w-full rounded-lg border border-zinc-700 bg-zinc-900 px-2 py-1.5 font-mono text-xs text-zinc-100"
                      />
                    </div>
                  </div>
                  {selectedClip.matte_mode === "rvm_person" && (
                    <div className="space-y-1">
                      <label className="text-[10px] text-zinc-500 uppercase">Matte Captain Engine Tier</label>
                      <select
                        value={selectedClip.matte_tier || "auto"}
                        disabled={busyAction !== null}
                        onChange={(e) => void handlePatchClip(selectedClip.clip_uid, { matte_tier: e.target.value })}
                        className="w-full rounded-lg border border-emerald-500/40 bg-zinc-900 px-2 py-1.5 text-xs text-emerald-200"
                      >
                        <option value="auto">Auto (Tier 1 RVM ResNet50 → Tier 2 ISNet Fusion on QC Fail)</option>
                        <option value="tier1_rvm_resnet50">Tier 1 · RVM ResNet50 + CLAHE Dual Pass</option>
                        <option value="tier2_isnet_fused">Tier 2 · ISNet (1024px) + RVM ResNet50 Fusion</option>
                      </select>
                    </div>
                  )}
                  {selectedClip.notes && (
                    <div className="rounded-lg border border-zinc-800 bg-zinc-900/60 px-2.5 py-1.5 text-[11px] text-zinc-300">
                      {selectedClip.notes}
                    </div>
                  )}
                </div>
              )}

              {selectedTransition && (
                <div className="space-y-3 text-xs">
                  <div className="font-mono font-bold text-emerald-300">
                    Transition: {selectedTransition.original_name} @ {(selectedTransition.timeline_start_ms / 1000).toFixed(2)}s (V{selectedTransition.lane})
                  </div>
                  <div className="space-y-1">
                    <label className="text-[10px] text-zinc-500 uppercase">Upgraded Execution Style</label>
                    <select
                      value={selectedTransition.upgrade_style}
                      disabled={busyAction !== null}
                      onChange={(e) =>
                        void handlePatchTransition(selectedTransition.transition_uid, { upgrade_style: e.target.value })
                      }
                      className="w-full rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-xs text-zinc-100"
                    >
                      <option value="luma_bleed_dissolve">35mm Luma-Bleed Ink Dissolve</option>
                      <option value="silver_halation_fade">35mm Silver-Halide Halation Fade</option>
                      <option value="eased_cinema_push">Cubic-Eased Cinema Push</option>
                      <option value="shutter_flash_cut">Mechanical Shutter Flash Cut</option>
                      <option value="luma_dissolve">Smooth Cinema Dissolve</option>
                      <option value="film_flash_bw">35mm B&amp;W Silver Exposure Flash</option>
                      <option value="whip_pan">Whip-Pan Optical Blur</option>
                      <option value="original_dissolve">Original Cross Dissolve</option>
                      <option value="hard_cut">Clean Hard Cut</option>
                    </select>
                  </div>
                </div>
              )}

              {selectedTitle && (
                <div className="space-y-2 text-xs">
                  <div className="font-mono font-bold text-amber-300">
                    Title @ {(selectedTitle.timeline_start_ms / 1000).toFixed(2)}s → {(selectedTitle.timeline_end_ms / 1000).toFixed(2)}s
                  </div>
                  <div className="rounded-lg border border-zinc-800 bg-zinc-900 px-3 py-2 text-zinc-100 font-semibold">
                    {selectedTitle.text}
                  </div>
                </div>
              )}

              {/* Direct Block Natural-Language Feedback */}
              {selected && (
                <form onSubmit={handleBlockFeedback} className="pt-2 border-t border-zinc-800 flex gap-2">
                  <input
                    type="text"
                    value={blockNote}
                    onChange={(e) => setBlockNote(e.target.value)}
                    placeholder='Direct Captain on THIS block (e.g. "Make the fade-in smoother" or "Enable RVM clean mask")'
                    className="flex-1 rounded-xl border border-zinc-700 bg-zinc-900 px-3 py-2 text-xs text-zinc-100 placeholder:text-zinc-500"
                  />
                  <button
                    type="submit"
                    disabled={busyAction !== null || !blockNote.trim()}
                    className="inline-flex items-center gap-1.5 rounded-xl bg-zinc-800 border border-zinc-700 px-3.5 py-2 text-xs font-semibold text-zinc-100 hover:border-amber-400 disabled:opacity-40"
                  >
                    <Send className="h-3 w-3 text-amber-400" /> Apply
                  </button>
                </form>
              )}
            </div>

            {/* Right: Segment Rebuild Launcher */}
            <div className="lg:col-span-6 rounded-xl border border-zinc-800 bg-zinc-950/80 p-4 space-y-3">
              <div className="text-xs font-bold uppercase tracking-wider text-zinc-400">
                Rebuild Selected Segment from Raw GCS Masters
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs">
                <div className="space-y-1">
                  <label className="text-[10px] text-zinc-500 uppercase">Start (s)</label>
                  <input
                    type="number"
                    step={0.5}
                    min={0}
                    max={totalSec}
                    value={segStart}
                    onChange={(e) => setSegStart(Number(e.target.value))}
                    className="w-full rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 font-mono text-zinc-100"
                  />
                </div>
                <div className="space-y-1">
                  <label className="text-[10px] text-zinc-500 uppercase">End (s)</label>
                  <input
                    type="number"
                    step={0.5}
                    min={1}
                    max={totalSec}
                    value={segEnd}
                    onChange={(e) => setSegEnd(Number(e.target.value))}
                    className="w-full rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 font-mono text-zinc-100"
                  />
                </div>
                <div className="space-y-1">
                  <label className="text-[10px] text-zinc-500 uppercase">Unified Look</label>
                  <select
                    value={gradeMode}
                    onChange={(e) => setGradeMode(e.target.value as typeof gradeMode)}
                    className="w-full rounded-lg border border-zinc-700 bg-zinc-900 px-2 py-1.5 text-xs text-zinc-100"
                  >
                    <option value="bw_cinema_high_contrast">B&amp;W Noir 35mm</option>
                    <option value="raw">Raw Ungraded</option>
                  </select>
                </div>
                <div className="space-y-1">
                  <label className="text-[10px] text-zinc-500 uppercase">Crew Passes</label>
                  <select
                    value={maxPasses}
                    onChange={(e) => setMaxPasses(Number(e.target.value))}
                    className="w-full rounded-lg border border-zinc-700 bg-zinc-900 px-2 py-1.5 font-mono text-xs text-zinc-100"
                  >
                    <option value={1}>1 Pass (Fast)</option>
                    <option value={2}>Up to 2 Passes</option>
                    <option value={3}>Up to 3 Passes (Auto-Converge)</option>
                  </select>
                </div>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <input
                  type="text"
                  value={segLabel}
                  onChange={(e) => setSegLabel(e.target.value)}
                  className="flex-1 rounded-xl border border-zinc-700 bg-zinc-900 px-3 py-2 text-xs text-zinc-100"
                />
                <button
                  type="button"
                  disabled={busyAction !== null}
                  onClick={() => void handleRenderSegment()}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-amber-400 px-4 py-2 text-xs font-bold text-zinc-950 hover:bg-amber-300 disabled:opacity-40 shrink-0"
                >
                  {busyAction ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Sparkles className="h-3.5 w-3.5" />}
                  {busyAction || "Run Autonomous Crew (Cloud)"}
                </button>
              </div>
            </div>
          </div>

          {/* LATEST BEFORE-VS-AFTER SEGMENT REBUILD COMPARISON */}
          {latestSeg && (
            <div className="rounded-xl border border-emerald-500/30 bg-zinc-950/90 p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-xs font-bold text-emerald-300">
                      First-Principles Raw Rebuild · {latestSeg.label}
                    </span>
                    <span className="rounded bg-zinc-800 px-2 py-0.5 font-mono text-[10px] text-zinc-300">
                      {(latestSeg.start_ms / 1000).toFixed(1)}s → {(latestSeg.end_ms / 1000).toFixed(1)}s
                    </span>
                    <span className="rounded bg-emerald-500/15 px-2 py-0.5 font-mono text-[10px] font-bold text-emerald-200">
                      Execution QC {latestSeg.critic_score.toFixed(1)}/10
                    </span>
                  </div>
                  <p className="text-xs text-zinc-300 mt-1">{latestSeg.critic_summary}</p>
                </div>
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-3 gap-3">
                {mediaUrl(latestSeg.original_slice_url) && (
                  <div className="space-y-1">
                    <div className="text-[10px] font-mono uppercase text-zinc-400">
                      Before · Your Original DaVinci Cut
                    </div>
                    <video
                      src={mediaUrl(latestSeg.original_slice_url) || undefined}
                      controls
                      loop
                      playsInline
                      className="w-full max-h-[340px] rounded-xl border border-zinc-800 bg-black object-contain"
                    />
                  </div>
                )}
                {mediaUrl(latestSeg.rebuilt_video_url) && (
                  <div className="space-y-1">
                    <div className="text-[10px] font-mono uppercase text-amber-300">
                      After · OCC Raw Rebuild (RVM + Clean Star Alpha + B&amp;W DI)
                    </div>
                    <video
                      src={mediaUrl(latestSeg.rebuilt_video_url) || undefined}
                      controls
                      loop
                      playsInline
                      className="w-full max-h-[340px] rounded-xl border border-amber-500/40 bg-black object-contain"
                    />
                  </div>
                )}
                {mediaUrl(latestSeg.before_after_sheet_url) && (
                  <div className="space-y-1">
                    <div className="text-[10px] font-mono uppercase text-zinc-400">
                      Dense Full-Frame Sheet [ORIG | REBUILT]
                    </div>
                    <img
                      src={mediaUrl(latestSeg.before_after_sheet_url) || undefined}
                      alt="Before vs After sheet"
                      className="w-full max-h-[340px] rounded-xl border border-zinc-800 bg-black object-contain"
                    />
                  </div>
                )}
              </div>

              {/* CROSS-NODE CREW SIGN-OFF STRIP & GAP-TO-10 EVIDENCE DRAWER */}
              {latestSeg.crew_report && (
                <div className="mt-3 rounded-xl border border-zinc-800 bg-zinc-900/70 p-3.5 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <ShieldCheck className="h-4 w-4 text-emerald-400" />
                      <span className="text-xs font-bold text-zinc-100">
                        Cross-Node Crew Sign-Off ({latestSeg.crew_report.passes_run} Pass
                        {latestSeg.crew_report.passes_run > 1 ? "es" : ""})
                      </span>
                      {latestSeg.crew_report.watched_full_video && (
                        <span className="rounded-full border border-cyan-500/35 bg-cyan-500/15 px-2 py-0.5 font-mono text-[10px] text-cyan-200">
                          Watched Full MP4 Natively
                        </span>
                      )}
                      {latestSeg.crew_report.score_trajectory.length > 0 && (
                        <span className="rounded bg-zinc-800 px-2 py-0.5 font-mono text-[10px] text-amber-200">
                          Trajectory: {latestSeg.crew_report.score_trajectory.map((s) => s.toFixed(1)).join(" → ")} / 10
                        </span>
                      )}
                      <span className="rounded bg-zinc-800 px-2 py-0.5 font-mono text-[10px] text-zinc-300">
                        Stop: {latestSeg.crew_report.stop_reason.replace(/_/g, " ")}
                      </span>
                    </div>
                    <button
                      type="button"
                      onClick={() => setShowCrewDetails((v) => !v)}
                      className="inline-flex items-center gap-1 rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1 text-[11px] text-zinc-300 hover:border-amber-400"
                    >
                      {showCrewDetails ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
                      {showCrewDetails ? "Hide Crew Evidence" : "Show Crew Evidence"}
                    </button>
                  </div>

                  {/* Per-Captain Sign-Off Strip */}
                  <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2">
                    {latestSeg.crew_report.captain_signoffs.map((cs, idx) => {
                      const ok = cs.status === "converged" || cs.status === "passed" || cs.status === "taste_locked";
                      return (
                        <button
                          key={`${cs.node_id}-${idx}`}
                          type="button"
                          onClick={() => onOpenNodeWorkspace?.(cs.node_id)}
                          title={cs.summary}
                          className={`text-left rounded-lg border p-2 transition hover:border-amber-400/60 ${
                            ok
                              ? "border-emerald-500/30 bg-emerald-500/10"
                              : cs.status === "ceiling_hit"
                                ? "border-amber-500/35 bg-amber-500/10"
                                : "border-rose-500/35 bg-rose-500/10"
                          }`}
                        >
                          <div className="flex items-center justify-between gap-1">
                            <span className="font-mono text-[10px] font-bold text-zinc-200 truncate">
                              {cs.node_id.replace(/_/g, " ")}
                            </span>
                            <span className="font-mono text-[10px] font-bold text-amber-300">
                              {cs.score.toFixed(1)}
                            </span>
                          </div>
                          <div className="text-[9px] font-mono text-zinc-400 truncate mt-0.5">
                            {cs.engine_used || cs.status}
                          </div>
                        </button>
                      );
                    })}
                  </div>

                  {/* Zero-Tolerance Binary Defect Gates */}
                  {latestSeg.crew_report.binary_gates.length > 0 && (
                    <div className="flex flex-wrap gap-1.5">
                      {latestSeg.crew_report.binary_gates.map((g) => (
                        <span
                          key={g.gate_id}
                          className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[10px] font-mono ${
                            g.passed
                              ? "border-emerald-500/35 bg-emerald-500/10 text-emerald-200"
                              : "border-rose-500/45 bg-rose-500/15 text-rose-200"
                          }`}
                        >
                          {g.passed ? (
                            <CheckCircle2 className="h-3 w-3 text-emerald-400" />
                          ) : (
                            <AlertTriangle className="h-3 w-3 text-rose-400" />
                          )}
                          {g.label}: {g.measured}
                        </span>
                      ))}
                    </div>
                  )}

                  {showCrewDetails && (
                    <div className="grid grid-cols-1 lg:grid-cols-2 gap-3 pt-2 border-t border-zinc-800">
                      {/* Cross-Node Work Orders & Captain Visual Proof */}
                      <div className="space-y-2">
                        <div className="text-[10px] font-mono uppercase tracking-wider text-zinc-400">
                          Cross-Node Work Orders ({latestSeg.crew_report.work_orders.length})
                        </div>
                        {latestSeg.crew_report.work_orders.length === 0 ? (
                          <div className="text-[11px] text-zinc-500">No cross-node repairs required.</div>
                        ) : (
                          latestSeg.crew_report.work_orders.map((wo) => (
                            <div
                              key={wo.order_id}
                              className="rounded-lg border border-zinc-800 bg-zinc-950/70 p-2.5 text-[11px] space-y-1"
                            >
                              <div className="flex items-center justify-between gap-2 font-mono text-[10px]">
                                <span className="text-amber-300">
                                  Pass {wo.pass_index} · {wo.from_node} → {wo.to_node}
                                  {wo.clip_uid ? ` (${wo.clip_uid})` : ""}
                                </span>
                                <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-emerald-300">
                                  {wo.status}
                                </span>
                              </div>
                              <div className="text-zinc-300">{wo.directive}</div>
                              {wo.result_note && <div className="text-zinc-500">{wo.result_note}</div>}
                            </div>
                          ))
                        )}

                        {/* Captain Proof Plates (Seamless Set Plate + Magenta Matte Checkplate) */}
                        <div className="flex flex-wrap gap-2 pt-1">
                          {latestSeg.crew_report.captain_signoffs.flatMap((cs) =>
                            Object.entries(cs.evidence_urls || {}).map(([ek, eu]) =>
                              ek === "rebuilt_video" || ek === "before_after_sheet" ? null : (
                                <a
                                  key={`${cs.node_id}-${ek}`}
                                  href={mediaUrl(eu) || "#"}
                                  target="_blank"
                                  rel="noreferrer"
                                  className="block rounded-lg border border-zinc-700 bg-zinc-950 p-1.5 hover:border-amber-400"
                                >
                                  <div className="text-[9px] font-mono text-zinc-400 mb-1">
                                    {cs.node_id} · {ek.replace(/_/g, " ")}
                                  </div>
                                  <img
                                    src={mediaUrl(eu) || undefined}
                                    alt={ek}
                                    className="h-24 rounded object-contain bg-black"
                                  />
                                </a>
                              )
                            )
                          )}
                        </div>
                      </div>

                      {/* Gap-to-10 Diagnosis */}
                      <div className="space-y-2">
                        <div className="text-[10px] font-mono uppercase tracking-wider text-zinc-400">
                          Gap-to-10 Diagnosis ({latestSeg.crew_report.gaps_to_ten.length})
                        </div>
                        {latestSeg.crew_report.gaps_to_ten.length === 0 ? (
                          <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 p-2.5 text-[11px] text-emerald-200">
                            All binary gates cleared with zero technical gaps remaining.
                          </div>
                        ) : (
                          latestSeg.crew_report.gaps_to_ten.map((gap) => (
                            <div
                              key={gap.gap_id}
                              className="rounded-lg border border-zinc-800 bg-zinc-950/70 p-2.5 text-[11px] space-y-1"
                            >
                              <div className="flex flex-wrap items-center gap-1.5 font-mono text-[10px]">
                                <span
                                  className={`rounded px-1.5 py-0.5 font-bold ${
                                    gap.classification === "FIXABLE_NOW"
                                      ? "bg-amber-500/20 text-amber-200"
                                      : gap.classification === "TOOL_CEILING"
                                        ? "bg-rose-500/20 text-rose-200"
                                        : "bg-sky-500/20 text-sky-200"
                                  }`}
                                >
                                  {gap.classification}
                                </span>
                                <span className="text-zinc-400">→ {gap.target_node}</span>
                                {gap.timestamp_s != null && (
                                  <span className="text-zinc-500">@ {gap.timestamp_s.toFixed(2)}s</span>
                                )}
                              </div>
                              <div className="text-zinc-200">{gap.description}</div>
                              {gap.fix_action && (
                                <div className="text-zinc-400 flex items-start gap-1">
                                  <Wrench className="h-3 w-3 shrink-0 mt-0.5 text-amber-400" />
                                  <span>{gap.fix_action}</span>
                                </div>
                              )}
                              {gap.missing_capability && (
                                <div className="text-rose-300 font-mono text-[10px]">
                                  Tool Upgrade Needed: {gap.missing_capability}
                                </div>
                              )}
                            </div>
                          ))
                        )}
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </section>
  );
}
