"use client";

import React, { useEffect, useRef, useState } from "react";
import { Play, Pause, RotateCcw, Volume2, VolumeX, Sparkles, Check, Clock, GitBranch, Loader2, Pencil, Eraser } from "lucide-react";
import { FeedbackDistillationEvent, mediaUrl, StageSnapshot } from "@/lib/api";
import { VoiceMicButton } from "@/components/VoiceMicButton";

interface ABVideoPlayerProps {
  projectId: string;
  snapshot: StageSnapshot | null;
  onSubmitFeedback: (payload: {
    winner_variant: "A" | "B" | "single";
    human_note: string;
    option_a_params?: Record<string, unknown>;
    option_b_params?: Record<string, unknown>;
    annotated_frame_b64?: string | null;
    timestamp_sec?: number | null;
  }) => Promise<FeedbackDistillationEvent | null>;
  onOpenEvidence?: () => void;
}

export function ABVideoPlayer({
  projectId,
  snapshot,
  onSubmitFeedback,
  onOpenEvidence,
}: ABVideoPlayerProps) {
  const videoARef = useRef<HTMLVideoElement | null>(null);
  const videoBRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const drawingRef = useRef(false);

  const [playing, setPlaying] = useState(false);
  const [audioSource, setAudioSource] = useState<"A" | "B">("A");
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);

  const [annotateMode, setAnnotateMode] = useState(false);
  const [annotatedFrameB64, setAnnotatedFrameB64] = useState<string | null>(null);
  const [annotatedStamp, setAnnotatedStamp] = useState<number | null>(null);

  const [winner, setWinner] = useState<"A" | "B" | "single">("single");
  const [note, setNote] = useState("");
  const [saving, setSaving] = useState(false);
  const [lastReceipt, setLastReceipt] = useState<FeedbackDistillationEvent | null>(null);
  const [savedMsg, setSavedMsg] = useState<string | null>(null);

  const startAnnotating = () => {
    const vid = videoARef.current;
    if (vid && !vid.paused) {
      vid.pause();
      videoBRef.current?.pause();
      setPlaying(false);
    }
    setAnnotateMode((prev) => {
      const next = !prev;
      if (next && canvasRef.current && vid) {
        const rect = vid.getBoundingClientRect();
        canvasRef.current.width = Math.max(160, Math.round(rect.width));
        canvasRef.current.height = Math.max(200, Math.round(rect.height));
      }
      return next;
    });
  };

  const clearAnnotation = () => {
    const c = canvasRef.current;
    if (c) {
      const ctx = c.getContext("2d");
      ctx?.clearRect(0, 0, c.width, c.height);
    }
    setAnnotatedFrameB64(null);
    setAnnotatedStamp(null);
  };

  const captureAnnotatedComposite = () => {
    const vid = videoARef.current;
    const drawCanvas = canvasRef.current;
    if (!vid || !drawCanvas) return;
    const off = document.createElement("canvas");
    off.width = drawCanvas.width;
    off.height = drawCanvas.height;
    const ctx = off.getContext("2d");
    if (!ctx) return;
    try {
      ctx.drawImage(vid, 0, 0, off.width, off.height);
    } catch {
      ctx.fillStyle = "#09090b";
      ctx.fillRect(0, 0, off.width, off.height);
    }
    ctx.drawImage(drawCanvas, 0, 0, off.width, off.height);
    const b64 = off.toDataURL("image/png");
    setAnnotatedFrameB64(b64);
    setAnnotatedStamp(vid.currentTime);
    const stamp = `[at ${formatTimestamp(vid.currentTime)}]`;
    setNote((prev) => (prev.includes(stamp) ? prev : prev ? `${stamp} ${prev}` : `${stamp} `));
  };

  const handleCanvasPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const c = canvasRef.current;
    if (!c) return;
    const rect = c.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * c.width;
    const y = ((e.clientY - rect.top) / rect.height) * c.height;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    drawingRef.current = true;
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 4;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.shadowColor = "#ef4444";
    ctx.shadowBlur = 6;
    ctx.beginPath();
    ctx.moveTo(x, y);
  };

  const handleCanvasPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!drawingRef.current || !canvasRef.current) return;
    const c = canvasRef.current;
    const rect = c.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * c.width;
    const y = ((e.clientY - rect.top) / rect.height) * c.height;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    ctx.lineTo(x, y);
    ctx.stroke();
  };

  const handleCanvasPointerUp = () => {
    if (!drawingRef.current) return;
    drawingRef.current = false;
    captureAnnotatedComposite();
  };

  const formatTimestamp = (sec: number) => {
    const mins = Math.floor(sec / 60);
    const rem = (sec % 60).toFixed(1).padStart(4, "0");
    return `${mins}:${rem}`;
  };

  const handlePinTimestamp = () => {
    const stamp = `[at ${formatTimestamp(currentTime)}]`;
    setNote((prev) => (prev.includes(stamp) ? prev : prev ? `${stamp} ${prev}` : `${stamp} `));
  };

  const urlA = mediaUrl(snapshot?.final_clean_url || snapshot?.preview_url);
  // Only offer B comparison when Stage 3 or Stage 5 explicitly produced a distinct variant B (never fake cut-SFX B on single-take Stage 6)
  const rawUrlB =
    snapshot?.stage === "stage6_captions" ? null : mediaUrl(snapshot?.variant_b_preview_url);
  const hasDistinctAB = Boolean(rawUrlB) && Boolean(snapshot?.decision_trail?.has_distinct_ab);
  const [forceCompare, setForceCompare] = useState(false);
  const hasB = hasDistinctAB || (forceCompare && Boolean(rawUrlB));
  const urlB = hasB ? rawUrlB : null;

  const baseName =
    snapshot?.base_take_filename ||
    String(snapshot?.params?.primary_filename || "Base Take");

  const labelA =
    snapshot?.stage === "stage6_captions"
      ? `Final Reel — ${baseName} (Clean Single Take)`
      : snapshot?.stage === "stage5_color"
      ? `Color Grade — ${baseName} · ${String(snapshot.params?.preset_name || "Selected Grade").replace("occ_", "").replace(/_/g, " ")}`
      : `Base Single Take — ${baseName}`;

  const labelB =
    snapshot?.stage === "stage6_captions"
      ? "Option B — Master + Subtle Cut SFX"
      : snapshot?.stage === "stage5_color"
      ? `Alternate Look — ${String(
          (snapshot.params?.variant_b_params as Record<string, unknown> | undefined)?.preset_name ||
            "Alternate Look"
        ).replace("occ_", "").replace(/_/g, " ")}`
      : `Option B — ${String(snapshot?.params?.variant_b_filename || "Alternate Take")} (${String(
          snapshot?.params?.variant_b_vibe || snapshot?.params?.variant_b_cut_style || "distinct vibe"
        ).replace(/_/g, " ")})`;

  const quickFeedbackChips = [
    "More French 35mm Nocturne richness",
    "Try Hard Silver B&W",
    "Lift shadow toe slightly",
    "Warmer amber halation on highlights",
    "Color feels right — lock this",
    "Tighter caption phrasing",
  ];

  useEffect(() => {
    setPlaying(false);
    setCurrentTime(0);
    setAudioSource("A");
    setSavedMsg(null);
  }, [urlA, urlB, projectId]);

  useEffect(() => {
    if (videoARef.current) videoARef.current.muted = audioSource !== "A";
    if (videoBRef.current) videoBRef.current.muted = audioSource !== "B";
  }, [audioSource, urlA, urlB]);

  const togglePlay = async () => {
    const a = videoARef.current;
    const b = videoBRef.current;
    if (!a) return;
    if (playing) {
      a.pause();
      b?.pause();
      setPlaying(false);
    } else {
      if (b) b.currentTime = a.currentTime;
      try {
        await Promise.all([a.play(), b ? b.play() : Promise.resolve()]);
        setPlaying(true);
      } catch {
        setPlaying(false);
      }
    }
  };

  const handleRestart = () => {
    const a = videoARef.current;
    const b = videoBRef.current;
    if (a) a.currentTime = 0;
    if (b) b.currentTime = 0;
    setCurrentTime(0);
  };

  const handleSeek = (e: React.ChangeEvent<HTMLInputElement>) => {
    const t = parseFloat(e.target.value);
    if (videoARef.current) videoARef.current.currentTime = t;
    if (videoBRef.current) videoBRef.current.currentTime = t;
    setCurrentTime(t);
  };

  const handleLogFeedback = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!note.trim() && winner === "single") return;
    setSaving(true);
    setSavedMsg(null);
    try {
      const optAParams = snapshot?.params || {};
      const optBParams =
        (snapshot?.params?.variant_b_params as Record<string, unknown> | undefined) || {};
      const receipt = await onSubmitFeedback({
        winner_variant: winner,
        human_note: note.trim() || `Preferred Option ${winner}`,
        option_a_params: optAParams,
        option_b_params: optBParams,
        annotated_frame_b64: annotatedFrameB64,
        timestamp_sec: annotatedStamp ?? currentTime,
      });
      setNote("");
      clearAnnotation();
      setAnnotateMode(false);
      setLastReceipt(receipt);
      setSavedMsg(receipt ? null : "Logged to OCC Brain — taste profile updated!");
    } finally {
      setSaving(false);
    }
  };

  if (!snapshot || !urlA) {
    return (
      <div className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-10 text-center text-zinc-400">
        Select a project stage or generate a new reel edit to preview renders here.
      </div>
    );
  }

  return (
    <div className="space-y-4">
      {/* Side-by-side monitors */}
      <div className={`grid gap-4 ${hasB ? "grid-cols-1 md:grid-cols-2" : "grid-cols-1 max-w-md mx-auto"}`}>
        {/* Monitor A */}
        <div
          className={`rounded-xl border p-3 transition ${
            winner === "A"
              ? "border-amber-400 bg-amber-500/5"
              : "border-zinc-800 bg-zinc-900/70"
          }`}
        >
          <div className="mb-2 flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wide text-zinc-200">
              {labelA}
            </span>
            <button
              type="button"
              onClick={() => setAudioSource("A")}
              className={`inline-flex items-center gap-1 rounded px-2 py-0.5 text-xs ${
                audioSource === "A"
                  ? "bg-amber-400 text-zinc-950 font-semibold"
                  : "bg-zinc-800 text-zinc-400 hover:text-zinc-200"
              }`}
            >
              {audioSource === "A" ? <Volume2 className="h-3 w-3" /> : <VolumeX className="h-3 w-3" />}
              Audio A
            </button>
          </div>
          <div className="relative flex justify-center overflow-hidden rounded-lg bg-black">
            <div className="relative inline-block">
              <video
                ref={videoARef}
                src={urlA}
                crossOrigin="anonymous"
                playsInline
                onLoadedMetadata={(e) => setDuration(e.currentTarget.duration || 0)}
                onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
                onEnded={() => setPlaying(false)}
                className="max-h-[460px] w-auto object-contain block"
              />
              {annotateMode && (
                <canvas
                  ref={canvasRef}
                  onPointerDown={handleCanvasPointerDown}
                  onPointerMove={handleCanvasPointerMove}
                  onPointerUp={handleCanvasPointerUp}
                  onPointerLeave={handleCanvasPointerUp}
                  className="absolute inset-0 h-full w-full cursor-crosshair touch-none z-10"
                />
              )}
              {annotateMode && (
                <div className="pointer-events-none absolute top-2 left-2 z-20 rounded-md bg-amber-400/90 px-2 py-0.5 text-[10px] font-bold text-zinc-950 shadow">
                  Draw circle / box directly on frame
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Monitor B */}
        {hasB && urlB && (
          <div
            className={`rounded-xl border p-3 transition ${
              winner === "B"
                ? "border-amber-400 bg-amber-500/5"
                : "border-zinc-800 bg-zinc-900/70"
            }`}
          >
            <div className="mb-2 flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wide text-zinc-200">
                {labelB}
              </span>
              <button
                type="button"
                onClick={() => setAudioSource("B")}
                className={`inline-flex items-center gap-1 rounded px-2 py-0.5 text-xs ${
                  audioSource === "B"
                    ? "bg-amber-400 text-zinc-950 font-semibold"
                    : "bg-zinc-800 text-zinc-400 hover:text-zinc-200"
                }`}
              >
                {audioSource === "B" ? (
                  <Volume2 className="h-3 w-3" />
                ) : (
                  <VolumeX className="h-3 w-3" />
                )}
                Audio B
              </button>
            </div>
            <div className="relative flex justify-center overflow-hidden rounded-lg bg-black">
              <video
                ref={videoBRef}
                src={urlB}
                playsInline
                muted
                className="max-h-[460px] w-auto object-contain"
              />
            </div>
          </div>
        )}
      </div>

      {/* Lockstep transport bar */}
      <div className="flex items-center gap-3 rounded-xl border border-zinc-800 bg-zinc-900/80 px-4 py-2.5">
        <button
          type="button"
          onClick={togglePlay}
          className="inline-flex h-9 w-9 items-center justify-center rounded-lg bg-amber-400 text-zinc-950 hover:bg-amber-300 transition"
          title={playing ? "Pause" : "Play synced"}
        >
          {playing ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4 ml-0.5" />}
        </button>
        <button
          type="button"
          onClick={handleRestart}
          className="inline-flex h-9 w-9 items-center justify-center rounded-lg bg-zinc-800 text-zinc-300 hover:bg-zinc-700"
          title="Restart"
        >
          <RotateCcw className="h-4 w-4" />
        </button>
        <input
          type="range"
          min={0}
          max={duration || 1}
          step={0.04}
          value={currentTime}
          onChange={handleSeek}
          className="flex-1 accent-amber-400 cursor-pointer"
        />
        <span className="font-mono text-xs text-zinc-400 tabular-nums w-24 text-right">
          {currentTime.toFixed(1)}s / {duration.toFixed(1)}s
        </span>
        {rawUrlB && !hasDistinctAB && (
          <button
            type="button"
            onClick={() => setForceCompare((v) => !v)}
            className="rounded-lg border border-zinc-700 bg-zinc-800 px-2.5 py-1 text-[11px] text-zinc-300 hover:text-zinc-100"
          >
            {forceCompare ? "Single View" : "Compare Alternate"}
          </button>
        )}
      </div>

      {/* Overall Feedback Bar with 1-Click Timestamp Pin + Inline Action Receipt */}
      <form
        onSubmit={handleLogFeedback}
        className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4 space-y-3"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-sm font-medium text-zinc-200">
            <Sparkles className="h-4 w-4 text-amber-400" />
            <span>Feedback → Overall Orchestrator &amp; OCC Brain</span>
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              onClick={startAnnotating}
              className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs font-semibold transition ${
                annotateMode
                  ? "border-red-400 bg-red-500/20 text-red-200"
                  : "border-zinc-700 bg-zinc-800 text-zinc-200 hover:border-amber-400/60 hover:text-amber-200"
              }`}
              title="Pause and circle a specific area on the video frame for Gemini Vision to fix"
            >
              <Pencil className="h-3.5 w-3.5 text-amber-400" />
              {annotateMode ? "Done Drawing" : "Circle Frame"}
            </button>
            {annotatedFrameB64 && (
              <button
                type="button"
                onClick={clearAnnotation}
                className="inline-flex items-center gap-1 rounded-lg border border-amber-400/40 bg-amber-400/15 px-2 py-1 text-[11px] text-amber-200 hover:bg-red-500/20 hover:text-red-200"
                title="Clear circled frame attachment"
              >
                <Eraser className="h-3 w-3" />
                Circled @ {formatTimestamp(annotatedStamp ?? currentTime)} ×
              </button>
            )}
            <VoiceMicButton
              disabled={saving}
              onTranscript={(spoken) =>
                setNote((prev) => (prev ? `${prev} ${spoken}` : spoken))
              }
            />
            <button
              type="button"
              onClick={handlePinTimestamp}
              className="inline-flex items-center gap-1.5 rounded-lg border border-amber-400/40 bg-amber-400/10 px-2.5 py-1 text-xs font-mono font-semibold text-amber-200 hover:bg-amber-400/20 transition"
              title="Pin the current playhead timestamp into your feedback note"
            >
              <Clock className="h-3.5 w-3.5" />
              Pin {formatTimestamp(currentTime)}
            </button>
            {(["A", "B", "single"] as const).map((choice) => {
              if (choice === "B" && !hasB) return null;
              const active = winner === choice;
              return (
                <button
                  key={choice}
                  type="button"
                  onClick={() => setWinner(choice)}
                  className={`rounded-lg px-3 py-1 text-xs font-medium transition ${
                    active
                      ? "bg-amber-400 text-zinc-950"
                      : "bg-zinc-800 text-zinc-300 hover:bg-zinc-700"
                  }`}
                >
                  {choice === "single" ? "Reel Note" : `Option ${choice} Wins`}
                </button>
              );
            })}
          </div>
        </div>
        <div className="flex flex-wrap gap-1.5">
          {quickFeedbackChips.map((chip) => (
            <button
              key={chip}
              type="button"
              onClick={() => setNote((prev) => (prev ? `${prev}; ${chip}` : chip))}
              className="rounded-full border border-zinc-700 bg-zinc-950 px-2.5 py-1 text-[11px] text-zinc-300 hover:border-amber-400/60 hover:text-amber-200 transition"
            >
              + {chip}
            </button>
          ))}
        </div>
        <div className="flex flex-col sm:flex-row gap-2">
          <input
            type="text"
            value={note}
            onChange={(e) => setNote(e.target.value)}
            placeholder='Pause on a moment, click "Pin" above, and describe what to fix (auto-routes to the right node & updates OCC Brain)'
            className="flex-1 rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-zinc-100 placeholder:text-zinc-500 focus:border-amber-400 focus:outline-none"
          />
          <button
            type="submit"
            disabled={saving || (!note.trim() && winner === "single")}
            className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-amber-400 px-4 py-2 text-sm font-semibold text-zinc-950 hover:bg-amber-300 disabled:opacity-40 transition shrink-0"
          >
            {saving ? <Loader2 className="h-4 w-4 animate-spin" /> : <Check className="h-4 w-4" />}
            {saving ? "Routing & Applying..." : "Apply & Save"}
          </button>
        </div>

        {/* Inline Action Receipt: tells you EXACTLY what happened with your feedback */}
        {lastReceipt && (
          <div className="rounded-xl border border-emerald-500/35 bg-emerald-500/10 p-3 space-y-2 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-semibold text-emerald-200">
                ✓ {lastReceipt.overall_rationale}
                {lastReceipt.resulting_composite_version
                  ? ` · Re-rendered Composite v${lastReceipt.resulting_composite_version}`
                  : " · Saved to OCC Brain"}
              </span>
              {onOpenEvidence && (
                <button
                  type="button"
                  onClick={onOpenEvidence}
                  className="inline-flex items-center gap-1 rounded-lg border border-emerald-400/40 bg-zinc-950/80 px-2.5 py-1 text-[11px] font-semibold text-emerald-200 hover:bg-emerald-400 hover:text-zinc-950 transition"
                >
                  <GitBranch className="h-3 w-3" />
                  Inspect &amp; Edit Rules in DAG &amp; Evidence →
                </button>
              )}
            </div>
            <div className="flex flex-wrap gap-1.5">
              {lastReceipt.directives.map((d, idx) => (
                <span
                  key={idx}
                  className="rounded-lg border border-emerald-500/30 bg-zinc-950/70 px-2.5 py-1 text-[11px] text-zinc-200"
                >
                  <strong className="font-mono text-amber-300">{d.node_id}</strong>: {d.action_summary}{" "}
                  <span className="text-zinc-400">({d.scope.replace("_", " ")})</span>
                </span>
              ))}
            </div>
          </div>
        )}
        {savedMsg && <p className="text-xs text-emerald-400">{savedMsg}</p>}
      </form>
    </div>
  );
}
