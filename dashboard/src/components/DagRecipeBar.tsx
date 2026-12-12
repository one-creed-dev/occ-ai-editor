"use client";

import React from "react";
import { ArrowRight, Film, Palette, Type, Loader2, Lock, Zap } from "lucide-react";
import { DecisionOption, NodePreviewsResponse, ProjectDetail } from "@/lib/api";

export type DagNodeKey = "base_take" | "color_grade" | "captions_master";

interface DagRecipeBarProps {
  project: ProjectDetail;
  nodePreviews: NodePreviewsResponse | null;
  focusedNode: DagNodeKey;
  onFocusNode: (node: DagNodeKey) => void;
  composingLabel: string | null;
  onCompose: (
    payload: {
      clip_id?: string | null;
      color_preset?: string | null;
      caption_style?: string | null;
      burn_captions?: boolean | null;
      fade_out_ms?: number | null;
      color_mood_note?: string;
    },
    statusLabel: string
  ) => Promise<void>;
}

export function DagRecipeBar({
  project,
  nodePreviews,
  focusedNode,
  onFocusNode,
  composingLabel,
  onCompose,
}: DagRecipeBarProps) {
  const activeS3 = (project.stages.stage3_rough || []).find(
    (s) => s.version === project.head.active_versions.stage3_rough
  );
  const takeOptions: DecisionOption[] = activeS3?.decision_trail?.considered_options || [];
  const recipe = nodePreviews?.active_recipe;

  const activeTakeName =
    recipe?.clip_filename || String(activeS3?.params?.primary_filename || "Base Take");
  const activeColorLabel = recipe?.color_label || "High Fashion Elusive";
  const activeCaptionLabel = recipe?.caption_label || "Bold Clean";

  const busy = composingLabel !== null;

  return (
    <div className="space-y-3">
      {/* 3 Composable DAG Nodes: clicking any option swaps ONLY that node and freezes the other two */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-3">
        {/* NODE 1: BASE TAKE */}
        <div
          onClick={() => onFocusNode("base_take")}
          className={`cursor-pointer rounded-2xl border p-4 transition space-y-3 ${
            focusedNode === "base_take"
              ? "border-amber-400 bg-amber-500/10"
              : "border-zinc-800 bg-zinc-900/60 hover:border-zinc-700"
          }`}
        >
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <span className="inline-flex h-6 w-6 items-center justify-center rounded-lg bg-zinc-800 text-amber-400">
                <Film className="h-3.5 w-3.5" />
              </span>
              <div>
                <div className="text-[10px] font-bold uppercase tracking-wider text-zinc-400">
                  Node 1 · Base Take (95%)
                </div>
                <div className="text-sm font-bold text-zinc-100">{activeTakeName}</div>
              </div>
            </div>
            <span className="rounded-md bg-zinc-800 px-2 py-0.5 text-[10px] font-mono text-zinc-300">
              {takeOptions.length} takes
            </span>
          </div>

          {takeOptions.length > 0 && (
            <div className="flex flex-wrap gap-1.5 pt-2 border-t border-zinc-800/80">
              {takeOptions.map((opt) => {
                const fname = String(opt.params?.filename || opt.label.split("—")[0].trim());
                const isActive = opt.clip_id === recipe?.clip_id || opt.selected;
                return (
                  <button
                    key={opt.option_id}
                    type="button"
                    disabled={busy}
                    onClick={(e) => {
                      e.stopPropagation();
                      onFocusNode("base_take");
                      if (!isActive && opt.clip_id) {
                        void onCompose(
                          { clip_id: opt.clip_id },
                          `Swapping base take to ${fname} (keeping ${activeColorLabel} & ${activeCaptionLabel})...`
                        );
                      }
                    }}
                    className={`rounded-lg px-2.5 py-1 text-[11px] font-mono transition disabled:opacity-40 ${
                      isActive
                        ? "bg-amber-400 text-zinc-950 font-bold"
                        : "bg-zinc-800 text-zinc-300 hover:bg-zinc-700"
                    }`}
                  >
                    {fname}
                  </button>
                );
              })}
            </div>
          )}
        </div>

        {/* NODE 2: COLOR GRADE */}
        <div
          onClick={() => onFocusNode("color_grade")}
          className={`cursor-pointer rounded-2xl border p-4 transition space-y-3 ${
            focusedNode === "color_grade"
              ? "border-amber-400 bg-amber-500/10"
              : "border-zinc-800 bg-zinc-900/60 hover:border-zinc-700"
          }`}
        >
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <span className="inline-flex h-6 w-6 items-center justify-center rounded-lg bg-zinc-800 text-amber-400">
                <Palette className="h-3.5 w-3.5" />
              </span>
              <div>
                <div className="text-[10px] font-bold uppercase tracking-wider text-zinc-400">
                  Node 2 · Color Grade
                </div>
                <div className="text-sm font-bold text-zinc-100">{activeColorLabel}</div>
              </div>
            </div>
            <span className="rounded-md bg-zinc-800 px-2 py-0.5 text-[10px] font-mono text-zinc-300">
              {nodePreviews?.color_options.length ?? 5} looks
            </span>
          </div>

          <div className="flex flex-wrap gap-1.5 pt-2 border-t border-zinc-800/80">
            {(nodePreviews?.color_options || []).map((c) => (
              <button
                key={c.preset_name}
                type="button"
                disabled={busy}
                onClick={(e) => {
                  e.stopPropagation();
                  onFocusNode("color_grade");
                  if (!c.active) {
                    void onCompose(
                      { color_preset: c.preset_name },
                      `Applying ${c.label} on ${activeTakeName} (base take & captions frozen)...`
                    );
                  }
                }}
                className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-[11px] transition disabled:opacity-40 ${
                  c.active
                    ? "bg-amber-400 text-zinc-950 font-bold"
                    : "bg-zinc-800 text-zinc-300 hover:bg-zinc-700"
                }`}
              >
                {c.label}
                {c.cached_video && !c.active && (
                  <Zap className="h-2.5 w-2.5 text-emerald-400" />
                )}
              </button>
            ))}
          </div>
        </div>

        {/* NODE 3: CAPTIONS & MASTER */}
        <div
          onClick={() => onFocusNode("captions_master")}
          className={`cursor-pointer rounded-2xl border p-4 transition space-y-3 ${
            focusedNode === "captions_master"
              ? "border-amber-400 bg-amber-500/10"
              : "border-zinc-800 bg-zinc-900/60 hover:border-zinc-700"
          }`}
        >
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <span className="inline-flex h-6 w-6 items-center justify-center rounded-lg bg-zinc-800 text-amber-400">
                <Type className="h-3.5 w-3.5" />
              </span>
              <div>
                <div className="text-[10px] font-bold uppercase tracking-wider text-zinc-400">
                  Node 3 · Captions & Master
                </div>
                <div className="text-sm font-bold text-zinc-100">{activeCaptionLabel}</div>
              </div>
            </div>
            <span className="rounded-md bg-zinc-800 px-2 py-0.5 text-[10px] font-mono text-zinc-300">
              {recipe ? `${(recipe.fade_out_ms / 1000).toFixed(1)}s fade` : "1.2s fade"}
            </span>
          </div>

          <div className="flex flex-wrap gap-1.5 pt-2 border-t border-zinc-800/80">
            {(nodePreviews?.caption_options || []).map((cap) => (
              <button
                key={cap.style_key}
                type="button"
                disabled={busy}
                onClick={(e) => {
                  e.stopPropagation();
                  onFocusNode("captions_master");
                  if (!cap.active) {
                    void onCompose(
                      {
                        caption_style: cap.caption_style,
                        burn_captions: cap.burn_captions,
                      },
                      `Applying ${cap.label} on ${activeTakeName} (base take & color frozen)...`
                    );
                  }
                }}
                className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-[11px] transition disabled:opacity-40 ${
                  cap.active
                    ? "bg-amber-400 text-zinc-950 font-bold"
                    : "bg-zinc-800 text-zinc-300 hover:bg-zinc-700"
                }`}
              >
                {cap.label.replace(" (Clean Master)", "")}
                {cap.cached_video && !cap.active && (
                  <Zap className="h-2.5 w-2.5 text-emerald-400" />
                )}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Live DAG Trace Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-zinc-800 bg-zinc-900/50 px-4 py-2.5 text-xs">
        {composingLabel ? (
          <div className="flex items-center gap-2.5 text-amber-300 font-medium">
            <Loader2 className="h-4 w-4 animate-spin shrink-0" />
            <span>{composingLabel}</span>
          </div>
        ) : (
          <div className="flex flex-wrap items-center gap-2 text-zinc-300">
            <Lock className="h-3.5 w-3.5 text-emerald-400 shrink-0" />
            <span className="text-zinc-500 uppercase text-[10px] font-bold tracking-wider">
              Active DAG Trace:
            </span>
            <span className="rounded bg-zinc-800 px-2 py-0.5 font-mono text-amber-200">
              {activeTakeName}
            </span>
            <ArrowRight className="h-3.5 w-3.5 text-zinc-600" />
            <span className="rounded bg-zinc-800 px-2 py-0.5 text-zinc-200">
              {activeColorLabel}
            </span>
            <ArrowRight className="h-3.5 w-3.5 text-zinc-600" />
            <span className="rounded bg-zinc-800 px-2 py-0.5 text-zinc-200">
              {activeCaptionLabel}
            </span>
          </div>
        )}
        <span className="text-[11px] text-zinc-500">
          Swapping any node freezes the other two · <Zap className="inline h-3 w-3 text-emerald-400" /> = already rendered (instant)
        </span>
      </div>
    </div>
  );
}
