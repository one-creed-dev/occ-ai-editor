"use client";

import React from "react";
import { Brain, Sparkles, BookOpen, History } from "lucide-react";
import { BrainSummary } from "@/lib/api";

interface BrainTabProps {
  brain: BrainSummary | null;
}

export function BrainTab({ brain }: BrainTabProps) {
  if (!brain) {
    return <div className="text-sm text-zinc-400">Loading OCC Brain...</div>;
  }

  return (
    <div className="space-y-6">
      {/* Top profile overview */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div className="rounded-xl border border-amber-500/30 bg-zinc-900/70 p-4 space-y-2">
          <div className="flex items-center justify-between">
            <span className="inline-flex items-center gap-2 text-sm font-semibold text-amber-300">
              <Brain className="h-4 w-4" /> OCC Taste Profile
            </span>
            <span className="rounded bg-amber-400/15 px-2 py-0.5 font-mono text-xs text-amber-300">
              v{brain.profile.version}
            </span>
          </div>
          <p className="text-xs text-zinc-400">
            Brand: <span className="text-zinc-200">{brain.profile.brand}</span> · Artist:{" "}
            <span className="text-zinc-200">{brain.profile.artist}</span>
          </p>
          <p className="text-xs text-zinc-400">
            Cut Pacing: <span className="font-mono text-zinc-100">{brain.profile.cut_pacing_preference}</span> ·
            Fade-Out Default: <span className="font-mono text-zinc-100">{brain.profile.default_fade_out_ms}ms</span>
          </p>
          <div className="pt-2 space-y-1">
            <span className="text-[11px] font-semibold uppercase tracking-wide text-zinc-400">
              Taste Principles
            </span>
            <ul className="space-y-1 text-xs text-zinc-300 list-disc list-inside">
              {brain.profile.taste_principles.map((p, i) => (
                <li key={i}>{p}</li>
              ))}
            </ul>
          </div>
        </div>

        {/* Active Color Defaults & LUTs */}
        <div className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-4 space-y-2">
          <div className="flex items-center gap-2 text-sm font-semibold text-zinc-100">
            <Sparkles className="h-4 w-4 text-amber-400" /> Active Color Weights & LUT Vault
          </div>
          <div className="grid grid-cols-2 gap-1.5 text-xs">
            {Object.entries(brain.profile.color_defaults)
              .filter(([, v]) => typeof v === "number" || typeof v === "string")
              .slice(0, 10)
              .map(([k, v]) => (
                <div
                  key={k}
                  className="flex justify-between rounded bg-zinc-950 px-2 py-1 border border-zinc-800/80"
                >
                  <span className="text-zinc-400 truncate pr-2">{k}</span>
                  <span className="font-mono text-zinc-100">{String(v)}</span>
                </div>
              ))}
          </div>
          {Object.keys(brain.profile.preferred_luts).length > 0 && (
            <div className="pt-2">
              <span className="text-[11px] font-semibold uppercase tracking-wide text-zinc-400">
                Registered Artist .cube LUTs
              </span>
              <div className="mt-1 flex flex-wrap gap-1.5">
                {Object.keys(brain.profile.preferred_luts).map((lut) => (
                  <span
                    key={lut}
                    className="rounded bg-amber-400/10 border border-amber-400/30 px-2 py-0.5 text-[11px] font-mono text-amber-200"
                  >
                    {lut}
                  </span>
                ))}
              </div>
            </div>
          )}
        </div>

        {/* Slang-to-Params Lexicon */}
        <div className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-4 space-y-2">
          <div className="flex items-center gap-2 text-sm font-semibold text-zinc-100">
            <BookOpen className="h-4 w-4 text-amber-400" /> Slang-to-Params Lexicon
          </div>
          <div className="space-y-1.5 max-h-60 overflow-y-auto pr-1">
            {brain.lexicon.map((entry) => (
              <div
                key={entry.phrase}
                className="rounded-lg border border-zinc-800 bg-zinc-950 p-2 text-xs"
              >
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-amber-300">“{entry.phrase}”</span>
                  <span className="font-mono text-[10px] text-zinc-500">{entry.target_stage}</span>
                </div>
                <p className="text-[11px] text-zinc-400 mt-0.5">{entry.rationale}</p>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Feedback History */}
      <div className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-4 space-y-3">
        <div className="flex items-center gap-2 text-sm font-semibold text-zinc-100">
          <History className="h-4 w-4 text-amber-400" /> Append-Only Feedback & A/B History (
          {brain.recent_feedback.length})
        </div>
        {brain.recent_feedback.length === 0 ? (
          <p className="text-xs text-zinc-500">
            No human feedback logged yet — vote on Option A vs Option B in the Review Studio to
            train OCC Brain live.
          </p>
        ) : (
          <div className="space-y-2">
            {brain.recent_feedback.map((ev) => (
              <div
                key={ev.event_id}
                className="rounded-lg border border-zinc-800 bg-zinc-950 p-3 text-xs space-y-1"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-semibold text-zinc-100">
                    “{ev.human_note}”
                  </span>
                  <span className="font-mono text-[11px] text-amber-300">
                    Winner: {ev.winner_variant} · {ev.stage} · Brain v{ev.brain_version_after}
                  </span>
                </div>
                <p className="font-mono text-[11px] text-zinc-400">
                  Translated deltas: {JSON.stringify(ev.translated_deltas)}
                </p>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
