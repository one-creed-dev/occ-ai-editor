"use client";

import React from "react";
import { AlertTriangle, ArrowRight, CheckCircle2, Layers } from "lucide-react";
import { ProjectDetail, StageSnapshot } from "@/lib/api";

const STAGE_META = [
  { key: "stage3_rough", step: "Step 1", label: "Base Take (Single Take)", short: "95% of the reel — chosen performance" },
  { key: "stage5_color", step: "Step 2", label: "Color Grade", short: "S-Log3 → High-Fashion Look" },
  { key: "stage6_captions", step: "Step 3", label: "Captions & Master", short: "Safe-Zone Text + Master Audio Fade" },
] as const;

export type StageKey = "stage3_rough" | "stage4_fine" | "stage5_color" | "stage6_captions";

interface StageVersionStripProps {
  project: ProjectDetail;
  selectedStage: StageKey;
  onSelectStage: (stage: StageKey) => void;
  onActivateVersion: (stage: StageKey, version: number) => Promise<void>;
}

export function StageVersionStrip({
  project,
  selectedStage,
  onSelectStage,
  onActivateVersion,
}: StageVersionStripProps) {
  const activeSnap: StageSnapshot | undefined = (project.stages[selectedStage] || []).find(
    (s) => s.version === project.head.active_versions[selectedStage]
  );

  return (
    <div className="space-y-3">
      <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
        {STAGE_META.map((meta, idx) => {
          const versions = project.stages[meta.key] || [];
          const activeV = project.head.active_versions[meta.key];
          const activeStageSnap = versions.find((v) => v.version === activeV);
          const isStale = project.head.stale_stages.includes(meta.key);
          const isSelected = selectedStage === meta.key;

          return (
            <div
              key={meta.key}
              onClick={() => onSelectStage(meta.key)}
              className={`cursor-pointer rounded-2xl border p-4 transition ${
                isSelected
                  ? "border-amber-400 bg-amber-500/10"
                  : "border-zinc-800 bg-zinc-900/60 hover:border-zinc-700"
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span className="rounded-md bg-zinc-800 px-1.5 py-0.5 text-[10px] font-bold uppercase tracking-wider text-zinc-300">
                    {meta.step}
                  </span>
                  <span className="text-xs font-semibold text-zinc-100">{meta.label}</span>
                </div>
                {isStale ? (
                  <span className="inline-flex items-center gap-1 rounded bg-amber-500/20 px-1.5 py-0.5 text-[10px] font-semibold text-amber-300">
                    <AlertTriangle className="h-3 w-3" /> STALE
                  </span>
                ) : activeStageSnap ? (
                  <span className="rounded-md bg-emerald-500/15 px-2 py-0.5 text-[11px] font-mono text-emerald-300">
                    {activeStageSnap.version_label || `v${activeV}`}
                  </span>
                ) : (
                  <span className="text-[10px] text-zinc-500">—</span>
                )}
              </div>

              <p className="mt-1.5 text-[11px] text-zinc-400">
                {activeStageSnap?.diff_summary || meta.short}
              </p>

              {/* ONLY show version switcher pills when there are 2+ real versions, always labeled with WHAT changed */}
              {versions.length > 1 && (
                <div className="mt-3 flex flex-wrap gap-1.5 pt-2 border-t border-zinc-800/80">
                  {versions.map((snap) => (
                    <button
                      key={snap.version}
                      type="button"
                      title={snap.diff_summary || undefined}
                      onClick={(e) => {
                        e.stopPropagation();
                        onSelectStage(meta.key);
                        if (snap.version !== activeV) {
                          void onActivateVersion(meta.key, snap.version);
                        }
                      }}
                      className={`rounded-lg px-2 py-1 text-[11px] font-mono transition ${
                        snap.version === activeV
                          ? "bg-amber-400 text-zinc-950 font-bold"
                          : "bg-zinc-800 text-zinc-300 hover:bg-zinc-700"
                      }`}
                    >
                      v{snap.version} · {snap.version_label || "Edit"}
                    </button>
                  ))}
                </div>
              )}

              {idx < STAGE_META.length - 1 && (
                <ArrowRight className="hidden" />
              )}
            </div>
          );
        })}
      </div>

      {/* Active Stage Summary Banner */}
      {activeSnap && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-zinc-800 bg-zinc-900/50 px-4 py-2.5 text-xs">
          <div className="flex items-center gap-2 text-zinc-200">
            {activeSnap.critique.passed ? (
              <CheckCircle2 className="h-4 w-4 text-emerald-400 shrink-0" />
            ) : (
              <AlertTriangle className="h-4 w-4 text-amber-400 shrink-0" />
            )}
            <span className="font-semibold text-amber-300">
              v{activeSnap.version} · {activeSnap.version_label || activeSnap.stage}
            </span>
            <span className="text-zinc-500">·</span>
            <span className="text-zinc-200">
              {activeSnap.diff_summary || activeSnap.critique.summary}
            </span>
          </div>
          <div className="flex items-center gap-2 text-zinc-500 font-mono text-[11px]">
            <Layers className="h-3.5 w-3.5" />
            <span>Single Take</span>
            <span>·</span>
            <span>Brain v{activeSnap.brain_version}</span>
          </div>
        </div>
      )}
    </div>
  );
}
