"use client";

import React, { useState } from "react";
import { Film, Check, ChevronDown, ChevronRight, Trash2, ArrowUpRight, Loader2, Sparkles } from "lucide-react";
import { DecisionOption, FootageItem, StageSnapshot } from "@/lib/api";
import { InlineVideoCard } from "@/components/InlineVideoCard";

interface DecisionTrailPanelProps {
  /** Always pass the active Stage 3 snapshot so the 95% Base Take Choices are ALWAYS visible */
  baseTakeSnapshot: StageSnapshot | null;
  /** Currently viewed stage snapshot (if Stage 5 or Stage 6, also shows optional 2% polish choices below) */
  activeSnapshot: StageSnapshot | null;
  footage: FootageItem[];
  onPromoteOption: (stage: string, opt: DecisionOption) => Promise<void>;
  onLogClipNote?: (clipId: string, filename: string, note: string) => Promise<void>;
}

export function DecisionTrailPanel({
  baseTakeSnapshot,
  activeSnapshot,
  footage,
  onPromoteOption,
  onLogClipNote,
}: DecisionTrailPanelProps) {
  const [showFiltered, setShowFiltered] = useState(false);
  const [promotingId, setPromotingId] = useState<string | null>(null);

  const baseTrail = baseTakeSnapshot?.decision_trail;
  const polishTrail =
    activeSnapshot && activeSnapshot.stage !== "stage3_rough"
      ? activeSnapshot.decision_trail
      : null;

  if (!baseTrail && !polishTrail) return null;

  const footageById = new Map(footage.map((f) => [f.clip_id, f]));

  const handlePromote = async (stage: string, opt: DecisionOption) => {
    setPromotingId(opt.option_id);
    try {
      await onPromoteOption(stage, opt);
    } finally {
      setPromotingId(null);
    }
  };

  return (
    <div className="space-y-6">
      {/* ALWAYS VISIBLE: The 95% Core Choice — Clean Single-Take Candidates */}
      {baseTrail && baseTakeSnapshot && (
        <div className="rounded-2xl border border-amber-500/30 bg-zinc-900/60 p-6 space-y-5">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div className="space-y-1">
              <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-amber-300">
                <Film className="h-4 w-4" />
                Base Take Choices — The 95% Decision (Clean Single Takes)
              </div>
              <h3 className="text-base font-semibold text-zinc-100">
                {baseTrail.considered_options.length} clean lip-synced single takes available for this reel
              </h3>
              <p className="text-sm text-zinc-400">
                Play any take inline starting on word 1 of this passage. Click{" "}
                <strong className="text-zinc-200">Use This Take</strong> to switch the base performance and
                re-render the full graded + captioned reel in one click.
              </p>
            </div>

            <div className="flex items-center gap-2 text-xs font-mono text-zinc-400">
              <span className="rounded-lg bg-emerald-500/15 border border-emerald-500/25 px-3 py-1 text-emerald-300">
                Clean Takes: {baseTrail.considered_options.length}
              </span>
              {baseTrail.filtered_out_count > 0 && (
                <span className="rounded-lg bg-zinc-800 px-3 py-1 text-zinc-400">
                  Binned: {baseTrail.filtered_out_count}
                </span>
              )}
            </div>
          </div>

          {promotingId && (
            <div className="flex items-center gap-2.5 rounded-xl border border-amber-400/40 bg-amber-500/10 px-4 py-3 text-xs text-amber-200">
              <Loader2 className="h-4 w-4 animate-spin text-amber-400 shrink-0" />
              Switching base take and rendering full graded + captioned reel... (takes ~30–45s)
            </div>
          )}

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-5">
            {baseTrail.considered_options.map((opt) => {
              const clip = opt.clip_id ? footageById.get(opt.clip_id) : undefined;
              const poster = clip?.keyframe_urls?.[1] || clip?.keyframe_urls?.[0] || null;
              return (
                <InlineVideoCard
                  key={opt.option_id}
                  clipId={opt.clip_id || opt.option_id}
                  title={clip?.filename || opt.label}
                  subtitle={
                    opt.passage_clip_url
                      ? "Trimmed to exact reel window"
                      : clip?.sync.covered_start_ms !== null && clip?.sync.covered_start_ms !== undefined
                      ? `${(clip.sync.covered_start_ms / 1000).toFixed(1)}s–${((clip.sync.covered_end_ms || 0) / 1000).toFixed(1)}s`
                      : undefined
                  }
                  posterUrl={poster}
                  videoUrl={opt.passage_clip_url || `/api/footage/${opt.clip_id}/video`}
                  vibe={opt.category}
                  lipSyncScore={opt.lip_sync_score ?? clip?.overall_lip_sync_score}
                  score={null}
                  rationale={opt.rationale}
                  isSelected={opt.selected}
                  promoteLabel={
                    promotingId === opt.option_id
                      ? "Rendering Reel..."
                      : "Use This Take (Re-render Reel)"
                  }
                  onPromote={() => handlePromote("stage3_rough", opt)}
                  onLogNote={
                    onLogClipNote && opt.clip_id
                      ? (note) => onLogClipNote(opt.clip_id!, clip?.filename || opt.label, note)
                      : undefined
                  }
                />
              );
            })}
          </div>

          {baseTrail.filtered_out_summary.length > 0 && (
            <div className="border-t border-zinc-800 pt-3">
              <button
                type="button"
                onClick={() => setShowFiltered((v) => !v)}
                className="inline-flex items-center gap-2 text-xs text-zinc-400 hover:text-zinc-200"
              >
                {showFiltered ? <ChevronDown className="h-4 w-4" /> : <ChevronRight className="h-4 w-4" />}
                <Trash2 className="h-3.5 w-3.5 text-red-400" />
                Inspect {baseTrail.filtered_out_count} binned takes (missed lip-sync or incomplete coverage)
              </button>
              {showFiltered && (
                <ul className="mt-3 space-y-1.5 pl-6 text-xs text-zinc-400 list-disc">
                  {baseTrail.filtered_out_summary.map((reason, idx) => (
                    <li key={idx}>{reason}</li>
                  ))}
                </ul>
              )}
            </div>
          )}
        </div>
      )}

      {/* SECONDARY: Stage 5 Color or Stage 6 Caption Polish Options (clearly separated from Base Take) */}
      {polishTrail && activeSnapshot && polishTrail.considered_options.length > 1 && (
        <div className="rounded-2xl border border-zinc-800 bg-zinc-900/40 p-5 space-y-4">
          <div className="flex items-center justify-between gap-3">
            <div>
              <div className="flex items-center gap-2 text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
                <Sparkles className="h-3.5 w-3.5 text-zinc-400" />
                {activeSnapshot.stage === "stage5_color"
                  ? "Optional Polish — Color Looks"
                  : "Optional Polish — Caption Styles"}
              </div>
              <p className="text-xs text-zinc-500 mt-0.5">{polishTrail.why_selected}</p>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
            {polishTrail.considered_options.map((opt) => (
              <div
                key={opt.option_id}
                className={`rounded-xl border p-3.5 text-xs space-y-2 transition ${
                  opt.selected
                    ? "border-amber-400/60 bg-amber-500/10"
                    : "border-zinc-800 bg-zinc-950/60 hover:border-zinc-700"
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold text-zinc-100">{opt.label}</span>
                  {opt.selected && (
                    <span className="inline-flex items-center gap-1 rounded bg-amber-400 px-1.5 py-0.5 text-[10px] font-bold text-zinc-950">
                      <Check className="h-3 w-3" /> ACTIVE
                    </span>
                  )}
                </div>
                <p className="text-[11px] text-zinc-400 leading-relaxed">{opt.rationale}</p>
                {!opt.selected && (
                  <button
                    type="button"
                    disabled={promotingId !== null}
                    onClick={() => void handlePromote(activeSnapshot.stage, opt)}
                    className="w-full inline-flex items-center justify-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs font-medium text-zinc-200 hover:border-amber-400/40 hover:text-amber-200 disabled:opacity-40"
                  >
                    <ArrowUpRight className="h-3.5 w-3.5" />
                    {promotingId === opt.option_id ? "Applying..." : "Apply"}
                  </button>
                )}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
