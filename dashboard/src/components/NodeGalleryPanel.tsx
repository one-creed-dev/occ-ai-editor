"use client";

import React, { useState } from "react";
import {
  Film,
  Palette,
  Type,
  Check,
  ChevronDown,
  ChevronRight,
  Trash2,
  Zap,
  Sparkles,
  Loader2,
} from "lucide-react";
import {
  DecisionOption,
  FootageItem,
  mediaUrl,
  NodePreviewsResponse,
  StageSnapshot,
} from "@/lib/api";
import { InlineVideoCard } from "@/components/InlineVideoCard";
import { DagNodeKey } from "@/components/DagRecipeBar";

interface NodeGalleryPanelProps {
  focusedNode: DagNodeKey;
  onFocusNode: (node: DagNodeKey) => void;
  baseTakeSnapshot: StageSnapshot | null;
  nodePreviews: NodePreviewsResponse | null;
  footage: FootageItem[];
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
  onLogClipNote?: (clipId: string, filename: string, note: string) => Promise<void>;
}

export function NodeGalleryPanel({
  focusedNode,
  onFocusNode,
  baseTakeSnapshot,
  nodePreviews,
  footage,
  composingLabel,
  onCompose,
  onLogClipNote,
}: NodeGalleryPanelProps) {
  const [showFiltered, setShowFiltered] = useState(false);
  const [customColorNote, setCustomColorNote] = useState("");

  const baseTrail = baseTakeSnapshot?.decision_trail;
  const takeOptions: DecisionOption[] = baseTrail?.considered_options || [];
  const footageById = new Map(footage.map((f) => [f.clip_id, f]));
  const recipe = nodePreviews?.active_recipe;
  const busy = composingLabel !== null;

  const handleCustomColorIterate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!customColorNote.trim() || busy) return;
    const note = customColorNote.trim();
    setCustomColorNote("");
    await onCompose(
      {
        color_preset: recipe?.color_preset || "occ_high_fashion_elusive",
        color_mood_note: note,
      },
      `Iterating color grade with "${note}" (base take & captions frozen)...`
    );
  };

  return (
    <div className="rounded-2xl border border-zinc-800 bg-zinc-900/50 p-6 space-y-6">
      {/* Gallery Node Switcher Tabs */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-zinc-800 pb-4">
        <div className="flex flex-wrap items-center gap-2">
          {[
            {
              key: "base_take" as DagNodeKey,
              label: "1. Base Take Gallery",
              count: takeOptions.length,
              icon: Film,
            },
            {
              key: "color_grade" as DagNodeKey,
              label: "2. Color Grade Gallery",
              count: nodePreviews?.color_options.length ?? 5,
              icon: Palette,
            },
            {
              key: "captions_master" as DagNodeKey,
              label: "3. Captions & Master Gallery",
              count: nodePreviews?.caption_options.length ?? 4,
              icon: Type,
            },
          ].map((tab) => {
            const Icon = tab.icon;
            const active = focusedNode === tab.key;
            return (
              <button
                key={tab.key}
                type="button"
                onClick={() => onFocusNode(tab.key)}
                className={`inline-flex items-center gap-2 rounded-xl px-4 py-2 text-xs font-semibold transition ${
                  active
                    ? "bg-amber-400 text-zinc-950"
                    : "bg-zinc-950 border border-zinc-800 text-zinc-300 hover:border-zinc-700"
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                <span>{tab.label}</span>
                <span
                  className={`rounded-md px-1.5 py-0.5 text-[10px] font-mono ${
                    active ? "bg-zinc-950/15 text-zinc-950" : "bg-zinc-800 text-zinc-400"
                  }`}
                >
                  {tab.count}
                </span>
              </button>
            );
          })}
        </div>

        <span className="text-xs text-zinc-500">
          {focusedNode === "base_take"
            ? "Play every clean lip-synced single take inline — swapping keeps Color & Captions frozen"
            : focusedNode === "color_grade"
            ? `Live LUT previews on ${recipe?.clip_filename || "active take"} — swapping keeps Base Take & Captions frozen`
            : `Live caption & master previews on ${recipe?.clip_filename || "active take"} — swapping keeps Base Take & Color frozen`}
        </span>
      </div>

      {/* TAB 1: BASE TAKE VISUAL GALLERY (Inline Job-Trimmed Mini-Players) */}
      {focusedNode === "base_take" && (
        <div className="space-y-5">
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-5">
            {takeOptions.map((opt) => {
              const clip = opt.clip_id ? footageById.get(opt.clip_id) : undefined;
              const poster = clip?.keyframe_urls?.[1] || clip?.keyframe_urls?.[0] || null;
              const fname = clip?.filename || opt.label;
              const isSelected = opt.clip_id === recipe?.clip_id || opt.selected;
              return (
                <InlineVideoCard
                  key={opt.option_id}
                  clipId={opt.clip_id || opt.option_id}
                  title={fname}
                  subtitle={
                    opt.passage_clip_url
                      ? "Trimmed to exact reel window (word 1)"
                      : undefined
                  }
                  posterUrl={poster}
                  videoUrl={opt.passage_clip_url || `/api/footage/${opt.clip_id}/video`}
                  vibe={opt.category}
                  lipSyncScore={opt.lip_sync_score ?? clip?.overall_lip_sync_score}
                  score={null}
                  rationale={opt.rationale}
                  isSelected={isSelected}
                  promoteLabel={busy ? "Composing..." : "Use This Take"}
                  onPromote={async () => {
                    if (opt.clip_id) {
                      await onCompose(
                        { clip_id: opt.clip_id },
                        `Swapping base take to ${fname} (keeping ${recipe?.color_label || "current color"} & ${recipe?.caption_label || "current captions"})...`
                      );
                    }
                  }}
                  onLogNote={
                    onLogClipNote && opt.clip_id
                      ? (note) => onLogClipNote(opt.clip_id!, fname, note)
                      : undefined
                  }
                />
              );
            })}
          </div>

          {baseTrail && baseTrail.filtered_out_summary.length > 0 && (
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

      {/* TAB 2: COLOR GRADE VISUAL GALLERY (Real Graded Frame Previews of Active Take) */}
      {focusedNode === "color_grade" && (
        <div className="space-y-5">
          {!nodePreviews ? (
            <div className="flex items-center justify-center py-12 text-xs text-zinc-400 gap-2">
              <Loader2 className="h-4 w-4 animate-spin text-amber-400" />
              Generating live LUT previews on {recipe?.clip_filename || "active take"}...
            </div>
          ) : (
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-5 gap-4">
              {nodePreviews.color_options.map((look) => {
                const imgSrc = mediaUrl(look.preview_url);
                return (
                  <div
                    key={look.preset_name}
                    className={`rounded-2xl border overflow-hidden flex flex-col transition ${
                      look.active
                        ? "border-amber-400 bg-amber-500/10"
                        : "border-zinc-800 bg-zinc-950/70 hover:border-zinc-700"
                    }`}
                  >
                    <div className="relative aspect-[9/16] bg-black overflow-hidden">
                      {imgSrc && (
                        <img
                          src={imgSrc}
                          alt={look.label}
                          className="h-full w-full object-cover"
                        />
                      )}
                      {look.active && (
                        <span className="absolute top-2.5 left-2.5 inline-flex items-center gap-1 rounded-md bg-amber-400 px-2 py-0.5 text-[10px] font-bold text-zinc-950 shadow">
                          <Check className="h-3 w-3" /> ACTIVE LOOK
                        </span>
                      )}
                      {look.cached_video && !look.active && (
                        <span className="absolute top-2.5 right-2.5 inline-flex items-center gap-1 rounded-md bg-emerald-500/90 px-2 py-0.5 text-[10px] font-bold text-zinc-950 shadow">
                          <Zap className="h-2.5 w-2.5" /> Instant
                        </span>
                      )}
                    </div>

                    <div className="p-3.5 flex-1 flex flex-col justify-between gap-3">
                      <div className="space-y-1">
                        <div className="text-sm font-bold text-zinc-100">{look.label}</div>
                        <p className="text-[11px] text-zinc-400 leading-relaxed">
                          {look.description}
                        </p>
                      </div>
                      {!look.active && (
                        <button
                          type="button"
                          disabled={busy}
                          onClick={() =>
                            void onCompose(
                              { color_preset: look.preset_name },
                              `Applying ${look.label} on ${recipe?.clip_filename || "active take"} (base take & captions frozen)...`
                            )
                          }
                          className="w-full rounded-xl bg-amber-400/15 border border-amber-400/40 px-3 py-2 text-xs font-semibold text-amber-200 hover:bg-amber-400 hover:text-zinc-950 transition disabled:opacity-40"
                        >
                          Apply {look.label}
                        </button>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          )}

          {/* Iterate Color Gallery with natural language */}
          <form
            onSubmit={handleCustomColorIterate}
            className="flex flex-wrap items-center gap-2.5 border-t border-zinc-800 pt-4"
          >
            <Sparkles className="h-4 w-4 text-amber-400 shrink-0" />
            <input
              type="text"
              value={customColorNote}
              onChange={(e) => setCustomColorNote(e.target.value)}
              placeholder='Want a custom color adjustment? e.g. "lift shadows slightly, warmer skin tones, less grain"'
              className="flex-1 min-w-[260px] rounded-xl border border-zinc-700 bg-zinc-950 px-3.5 py-2 text-xs text-zinc-100 placeholder:text-zinc-500 focus:border-amber-400 focus:outline-none"
            />
            <button
              type="submit"
              disabled={busy || !customColorNote.trim()}
              className="rounded-xl bg-zinc-800 px-4 py-2 text-xs font-semibold text-zinc-100 hover:bg-zinc-700 disabled:opacity-40"
            >
              Iterate Color
            </button>
          </form>
        </div>
      )}

      {/* TAB 3: CAPTIONS & MASTER VISUAL GALLERY */}
      {focusedNode === "captions_master" && (
        <div className="space-y-5">
          {!nodePreviews ? (
            <div className="flex items-center justify-center py-12 text-xs text-zinc-400 gap-2">
              <Loader2 className="h-4 w-4 animate-spin text-amber-400" />
              Generating live caption previews...
            </div>
          ) : (
            <>
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
                {nodePreviews.caption_options.map((cap) => {
                  const imgSrc = mediaUrl(cap.preview_url);
                  return (
                    <div
                      key={cap.style_key}
                      className={`rounded-2xl border overflow-hidden flex flex-col transition ${
                        cap.active
                          ? "border-amber-400 bg-amber-500/10"
                          : "border-zinc-800 bg-zinc-950/70 hover:border-zinc-700"
                      }`}
                    >
                      <div className="relative aspect-[9/16] bg-black overflow-hidden">
                        {imgSrc && (
                          <img
                            src={imgSrc}
                            alt={cap.label}
                            className="h-full w-full object-cover"
                          />
                        )}
                        {cap.active && (
                          <span className="absolute top-2.5 left-2.5 inline-flex items-center gap-1 rounded-md bg-amber-400 px-2 py-0.5 text-[10px] font-bold text-zinc-950 shadow">
                            <Check className="h-3 w-3" /> ACTIVE
                          </span>
                        )}
                        {cap.cached_video && !cap.active && (
                          <span className="absolute top-2.5 right-2.5 inline-flex items-center gap-1 rounded-md bg-emerald-500/90 px-2 py-0.5 text-[10px] font-bold text-zinc-950 shadow">
                            <Zap className="h-2.5 w-2.5" /> Instant
                          </span>
                        )}
                      </div>

                      <div className="p-3.5 flex-1 flex flex-col justify-between gap-3">
                        <div className="space-y-1">
                          <div className="text-sm font-bold text-zinc-100">{cap.label}</div>
                          <p className="text-[11px] text-zinc-400 leading-relaxed">
                            {cap.description}
                          </p>
                        </div>
                        {!cap.active && (
                          <button
                            type="button"
                            disabled={busy}
                            onClick={() =>
                              void onCompose(
                                {
                                  caption_style: cap.caption_style,
                                  burn_captions: cap.burn_captions,
                                },
                                `Applying ${cap.label} (base take & color frozen)...`
                              )
                            }
                            className="w-full rounded-xl bg-amber-400/15 border border-amber-400/40 px-3 py-2 text-xs font-semibold text-amber-200 hover:bg-amber-400 hover:text-zinc-950 transition disabled:opacity-40"
                          >
                            Apply {cap.label.replace(" (Clean Master)", "")}
                          </button>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>

              {/* Audio End Fade-Out Quick Selector (part of Node 3 Master) */}
              <div className="flex flex-wrap items-center justify-between gap-3 border-t border-zinc-800 pt-4 text-xs">
                <span className="text-zinc-400 font-medium">
                  Master Audio End Fade-Out (base take & color stay frozen):
                </span>
                <div className="flex items-center gap-1.5">
                  {[0, 800, 1200, 2000].map((ms) => {
                    const isCur = (recipe?.fade_out_ms ?? 1200) === ms;
                    return (
                      <button
                        key={ms}
                        type="button"
                        disabled={busy}
                        onClick={() => {
                          if (!isCur) {
                            void onCompose(
                              { fade_out_ms: ms },
                              `Updating master audio end fade to ${(ms / 1000).toFixed(1)}s...`
                            );
                          }
                        }}
                        className={`rounded-lg px-3 py-1.5 font-mono text-xs transition disabled:opacity-40 ${
                          isCur
                            ? "bg-amber-400 text-zinc-950 font-bold"
                            : "bg-zinc-800 text-zinc-300 hover:bg-zinc-700"
                        }`}
                      >
                        {ms === 0 ? "No fade" : `${(ms / 1000).toFixed(1)}s`}
                      </button>
                    );
                  })}
                </div>
              </div>
            </>
          )}
        </div>
      )}
    </div>
  );
}
