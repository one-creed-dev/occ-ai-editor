"use client";

import React, { useEffect, useId, useRef, useState } from "react";
import { Play, Pause, Check, ChevronDown, ChevronUp, Sparkles, Trash2 } from "lucide-react";
import { mediaUrl } from "@/lib/api";

const PLAY_EVENT = "occ-inline-video-play";

interface InlineVideoCardProps {
  clipId: string;
  title: string;
  subtitle?: string;
  posterUrl?: string | null;
  videoUrl: string;
  badgeText?: string;
  badgeTone?: "emerald" | "amber" | "red" | "zinc";
  vibe?: string;
  lipSyncScore?: number | null;
  score?: number | null;
  rationale?: string;
  isSelected?: boolean;
  onPromote?: () => Promise<void> | void;
  promoteLabel?: string;
  onLogNote?: (note: string) => Promise<void>;
  onDelete?: () => Promise<void>;
  extraDetails?: React.ReactNode;
}

export function InlineVideoCard({
  clipId,
  title,
  subtitle,
  posterUrl,
  videoUrl,
  badgeText,
  badgeTone = "zinc",
  vibe,
  lipSyncScore,
  score,
  rationale,
  isSelected = false,
  onPromote,
  promoteLabel = "Make #1",
  onLogNote,
  onDelete,
  extraDetails,
}: InlineVideoCardProps) {
  const playerId = useId();
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [activated, setActivated] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [loadingVideo, setLoadingVideo] = useState(false);
  const [expanded, setExpanded] = useState(false);
  const [promoting, setPromoting] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [note, setNote] = useState("");
  const [noteSaved, setNoteSaved] = useState(false);

  // Auto-pause this mini-player whenever another mini-player starts playing
  useEffect(() => {
    const handler = (ev: Event) => {
      const ce = ev as CustomEvent<string>;
      if (ce.detail !== playerId && videoRef.current && !videoRef.current.paused) {
        videoRef.current.pause();
        setPlaying(false);
      }
    };
    window.addEventListener(PLAY_EVENT, handler);
    return () => window.removeEventListener(PLAY_EVENT, handler);
  }, [playerId]);

  const startOrTogglePlay = async () => {
    if (!activated) {
      setActivated(true);
      setLoadingVideo(true);
      window.dispatchEvent(new CustomEvent(PLAY_EVENT, { detail: playerId }));
      return;
    }
    const v = videoRef.current;
    if (!v) return;
    if (v.paused) {
      window.dispatchEvent(new CustomEvent(PLAY_EVENT, { detail: playerId }));
      try {
        await v.play();
        setPlaying(true);
      } catch {
        setPlaying(false);
      }
    } else {
      v.pause();
      setPlaying(false);
    }
  };

  const handlePromote = async () => {
    if (!onPromote) return;
    setPromoting(true);
    try {
      await onPromote();
    } finally {
      setPromoting(false);
    }
  };

  const handleNoteSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!onLogNote || !note.trim()) return;
    await onLogNote(note.trim());
    setNote("");
    setNoteSaved(true);
    setTimeout(() => setNoteSaved(false), 3000);
  };

  const badgeColors = {
    emerald: "bg-emerald-500/90 text-zinc-950",
    amber: "bg-amber-400 text-zinc-950",
    red: "bg-red-500/90 text-white",
    zinc: "bg-zinc-800/90 text-zinc-200",
  }[badgeTone];

  const resolvedVideo = mediaUrl(videoUrl) || "";
  const resolvedPoster = mediaUrl(posterUrl) || undefined;

  return (
    <div
      className={`rounded-2xl border overflow-hidden flex flex-col transition ${
        isSelected
          ? "border-amber-400 bg-amber-500/[0.06] shadow-lg shadow-amber-500/5"
          : "border-zinc-800 bg-zinc-900/70 hover:border-zinc-700"
      }`}
    >
      {/* Real Inline 9:16 Mini-Player Viewport (ZERO pop-ups!) */}
      <div className="relative aspect-[9/14] w-full bg-black overflow-hidden flex items-center justify-center">
        {activated ? (
          <video
            key={clipId}
            ref={videoRef}
            src={resolvedVideo}
            poster={resolvedPoster}
            controls
            autoPlay
            playsInline
            onCanPlay={() => {
              setLoadingVideo(false);
              setPlaying(true);
            }}
            onPlay={() => {
              window.dispatchEvent(new CustomEvent(PLAY_EVENT, { detail: playerId }));
              setPlaying(true);
              setLoadingVideo(false);
            }}
            onPause={() => setPlaying(false)}
            onEnded={() => setPlaying(false)}
            className="h-full w-full object-contain bg-black"
          />
        ) : (
          <button
            type="button"
            onClick={() => void startOrTogglePlay()}
            className="group relative h-full w-full flex items-center justify-center cursor-pointer"
          >
            {resolvedPoster ? (
              <img
                src={resolvedPoster}
                alt={title}
                className="h-full w-full object-cover group-hover:scale-[1.03] transition duration-300"
              />
            ) : (
              <div className="text-xs text-zinc-600">Click to play</div>
            )}
            <div className="absolute inset-0 bg-black/20 group-hover:bg-black/35 flex items-center justify-center transition">
              <div className="h-12 w-12 rounded-full bg-amber-400 text-zinc-950 flex items-center justify-center shadow-xl group-hover:scale-110 transition">
                <Play className="h-6 w-6 ml-0.5" />
              </div>
            </div>
          </button>
        )}

        {/* Top badges */}
        <div className="pointer-events-none absolute top-2.5 left-2.5 right-2.5 flex items-center justify-between gap-2">
          <div className="flex flex-wrap gap-1.5">
            {isSelected && (
              <span className="inline-flex items-center gap-1 rounded-md bg-amber-400 px-2 py-0.5 text-[10px] font-bold text-zinc-950 shadow">
                <Check className="h-3 w-3" /> CHOSEN #1
              </span>
            )}
            {badgeText && (
              <span className={`rounded-md px-2 py-0.5 text-[10px] font-semibold uppercase shadow ${badgeColors}`}>
                {badgeText}
              </span>
            )}
          </div>
          {loadingVideo && (
            <span className="rounded-md bg-black/80 px-2 py-0.5 text-[10px] text-amber-300 font-mono">
              Loading...
            </span>
          )}
        </div>

        {/* Quick pause button overlay if playing */}
        {activated && playing && (
          <button
            type="button"
            onClick={() => void startOrTogglePlay()}
            title="Pause"
            className="absolute top-2.5 right-2.5 rounded-full bg-black/70 p-1.5 text-zinc-200 hover:bg-black"
          >
            <Pause className="h-3.5 w-3.5" />
          </button>
        )}
      </div>

      {/* Card Body */}
      <div className="p-4 space-y-2.5 flex-1 flex flex-col">
        <div className="flex items-start justify-between gap-2">
          <div className="min-w-0">
            <div className="text-sm font-semibold text-zinc-100 truncate">{title}</div>
            {subtitle && <div className="text-xs text-zinc-400 font-mono mt-0.5">{subtitle}</div>}
          </div>
          {score !== null && score !== undefined && (
            <span className="rounded-lg bg-zinc-800 px-2 py-0.5 font-mono text-xs font-semibold text-zinc-100 shrink-0">
              {score.toFixed(1)}
            </span>
          )}
        </div>

        {/* Primary Metric: Lip-Sync % for this exact job (plus neutral vibe tag) */}
        <div className="flex flex-wrap gap-1.5 text-[11px] font-mono">
          {lipSyncScore !== null && lipSyncScore !== undefined && (
            <span
              className={`rounded-md px-2.5 py-0.5 font-semibold ${
                lipSyncScore >= 0.85
                  ? "bg-emerald-500/15 text-emerald-300 border border-emerald-500/30"
                  : lipSyncScore >= 0.70
                  ? "bg-amber-500/15 text-amber-300 border border-amber-500/30"
                  : "bg-red-500/15 text-red-300 border border-red-500/30"
              }`}
            >
              Lip-Sync {Math.round(lipSyncScore * 100)}%
            </span>
          )}
          {vibe && vibe !== "unknown" && (
            <span className="rounded-md bg-zinc-800 px-2 py-0.5 text-zinc-300">
              {vibe.replace(/_/g, " ")}
            </span>
          )}
        </div>

        {rationale && <p className="text-xs text-zinc-400 leading-relaxed">{rationale}</p>}

        {/* Actions */}
        <div className="mt-auto pt-2 flex items-center justify-between gap-2">
          {onPromote && !isSelected ? (
            <button
              type="button"
              disabled={promoting}
              onClick={() => void handlePromote()}
              className="flex-1 rounded-lg bg-amber-400 px-3 py-2 text-xs font-bold text-zinc-950 hover:bg-amber-300 disabled:opacity-40 transition"
            >
              {promoting ? "Switching..." : promoteLabel}
            </button>
          ) : (
            <div />
          )}
          <div className="flex items-center gap-1.5">
            {onDelete && (
              confirmDelete ? (
                <div className="inline-flex items-center gap-1">
                  <button
                    type="button"
                    disabled={deleting}
                    onClick={async () => {
                      setDeleting(true);
                      try {
                        await onDelete();
                      } finally {
                        setDeleting(false);
                        setConfirmDelete(false);
                      }
                    }}
                    className="rounded-lg bg-red-600 px-2.5 py-2 text-[11px] font-semibold text-white hover:bg-red-500 disabled:opacity-50 transition"
                  >
                    {deleting ? "Removing..." : "Remove"}
                  </button>
                  <button
                    type="button"
                    disabled={deleting}
                    onClick={() => setConfirmDelete(false)}
                    className="rounded-lg border border-zinc-700 bg-zinc-900 px-2 py-2 text-[11px] text-zinc-400 hover:text-zinc-200"
                  >
                    Cancel
                  </button>
                </div>
              ) : (
                <button
                  type="button"
                  onClick={() => setConfirmDelete(true)}
                  title="Delete clip from catalog (keeps raw GCS backup safe)"
                  className="inline-flex items-center gap-1 rounded-lg border border-zinc-800 bg-zinc-950 px-2 py-2 text-[11px] text-zinc-500 hover:border-red-500/40 hover:text-red-300 transition"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              )
            )}
            {(onLogNote || extraDetails) && (
              <button
                type="button"
                onClick={() => setExpanded((v) => !v)}
                className="inline-flex items-center gap-1 rounded-lg border border-zinc-800 bg-zinc-950 px-2.5 py-2 text-[11px] text-zinc-400 hover:text-zinc-200"
              >
                {expanded ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
                Notes
              </button>
            )}
          </div>
        </div>

        {/* Inline expandable details & OCC Brain note (zero pop-ups!) */}
        {expanded && (
          <div className="border-t border-zinc-800 pt-3 space-y-2.5 text-xs">
            {extraDetails}
            {onLogNote && (
              <form onSubmit={handleNoteSubmit} className="space-y-1.5">
                <div className="flex items-center gap-1 text-[11px] text-amber-300 font-medium">
                  <Sparkles className="h-3 w-3" /> Log take note → OCC Brain
                </div>
                <div className="flex gap-1.5">
                  <input
                    type="text"
                    value={note}
                    onChange={(e) => setNote(e.target.value)}
                    placeholder='e.g. "Best stoic take" or "Bin - talking"'
                    className="flex-1 rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100"
                  />
                  <button
                    type="submit"
                    disabled={!note.trim()}
                    className="rounded-lg bg-zinc-800 px-3 py-1.5 text-xs font-medium text-zinc-100 hover:bg-zinc-700 disabled:opacity-40"
                  >
                    Save
                  </button>
                </div>
                {noteSaved && <p className="text-[11px] text-emerald-400">Saved to OCC Brain!</p>}
              </form>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
