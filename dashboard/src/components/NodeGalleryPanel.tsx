"use client";

import React, { useState } from "react";
import {
  Film,
  Layers,
  Palette,
  Type,
  Check,
  ChevronDown,
  ChevronRight,
  Trash2,
  Zap,
  Sparkles,
  Loader2,
  Download,
  BookmarkPlus,
  Wind,
} from "lucide-react";
import {
  api,
  DecisionOption,
  FootageItem,
  mediaUrl,
  NodePreviewsResponse,
  StageSnapshot,
} from "@/lib/api";
import { InlineVideoCard } from "@/components/InlineVideoCard";
import { ComposePayload, DagNodeKey } from "@/components/DagRecipeBar";

interface NodeGalleryPanelProps {
  projectId: string;
  focusedNode: DagNodeKey;
  onFocusNode: (node: DagNodeKey) => void;
  baseTakeSnapshot: StageSnapshot | null;
  nodePreviews: NodePreviewsResponse | null;
  footage: FootageItem[];
  composingLabel: string | null;
  onCompose: (payload: ComposePayload, statusLabel: string) => Promise<void>;
  onGenerateSet: (label: string, prompt: string, mode?: "2d" | "3d") => Promise<void>;
  onSaveCurrentLook: (name: string) => Promise<void>;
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
  onGenerateSet,
  onSaveCurrentLook,
  onLogClipNote,
}: NodeGalleryPanelProps) {
  const [showFiltered, setShowFiltered] = useState(false);
  const [customColorNote, setCustomColorNote] = useState("");
  const [saveLookName, setSaveLookName] = useState("");
  const [savingLook, setSavingLook] = useState(false);
  const [newSetLabel, setNewSetLabel] = useState("");
  const [newSetPrompt, setNewSetPrompt] = useState("");
  const [newSetMode, setNewSetMode] = useState<"3d" | "2d">("3d");
  const [generatingSet, setGeneratingSet] = useState(false);

  const baseTrail = baseTakeSnapshot?.decision_trail;
  const takeOptions: DecisionOption[] = baseTrail?.considered_options || [];
  const footageById = new Map(footage.map((f) => [f.clip_id, f]));
  const recipe = nodePreviews?.active_recipe;
  const busy = composingLabel !== null || generatingSet || savingLook;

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
      `Iterating color grade with "${note}" (Base Take, Set & Captions frozen)...`
    );
  };

  const handleSaveLook = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!saveLookName.trim() || busy) return;
    setSavingLook(true);
    try {
      await onSaveCurrentLook(saveLookName.trim());
      setSaveLookName("");
    } finally {
      setSavingLook(false);
    }
  };

  const handleCreateSet = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newSetLabel.trim() || !newSetPrompt.trim() || busy) return;
    setGeneratingSet(true);
    try {
      await onGenerateSet(newSetLabel.trim(), newSetPrompt.trim(), newSetMode);
      setNewSetLabel("");
      setNewSetPrompt("");
    } finally {
      setGeneratingSet(false);
    }
  };

  return (
    <div className="rounded-2xl border border-zinc-800 bg-zinc-900/50 p-6 space-y-6">
      {/* 4-Node Visual Gallery Tabs */}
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
              key: "set_background" as DagNodeKey,
              label: "2. Set / Background Gallery",
              count: nodePreviews?.set_options.length ?? 6,
              icon: Layers,
            },
            {
              key: "color_grade" as DagNodeKey,
              label: "3. Color Grade Gallery",
              count: nodePreviews?.color_options.length ?? 5,
              icon: Palette,
            },
            {
              key: "captions_master" as DagNodeKey,
              label: "4. Captions & Master Gallery",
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
            ? "Play every clean lip-synced single take inline — swapping freezes Set, Color & Captions"
            : focusedNode === "set_background"
            ? `Live RVM matted composites of ${recipe?.clip_filename || "active take"} — swapping freezes Base Take, Color & Captions`
            : focusedNode === "color_grade"
            ? `Live .cube LUT previews on ${recipe?.clip_filename || "active take"} + ${recipe?.set_label || "active set"}`
            : `Word-highlighted kinetic captions on ${recipe?.clip_filename || "active take"}`}
        </span>
      </div>

      {/* TAB 1: BASE TAKE VISUAL GALLERY */}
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
                  subtitle={opt.passage_clip_url ? "Trimmed to exact reel window (word 1)" : undefined}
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
                        `Swapping base take to ${fname} (Set, Color & Captions frozen)...`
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

      {/* TAB 2: SET / BACKGROUND VISUAL GALLERY (Live Matted Composites!) */}
      {focusedNode === "set_background" && (
        <div className="space-y-5">
          {!nodePreviews ? (
            <div className="flex items-center justify-center py-12 text-xs text-zinc-400 gap-2">
              <Loader2 className="h-4 w-4 animate-spin text-amber-400" />
              Compositing live RVM matte previews on {recipe?.clip_filename || "active take"}...
            </div>
          ) : (
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6 gap-4">
              {nodePreviews.set_options.map((setOpt) => {
                const imgSrc = mediaUrl(setOpt.preview_url);
                return (
                  <div
                    key={setOpt.set_id}
                    className={`rounded-2xl border overflow-hidden flex flex-col transition ${
                      setOpt.active
                        ? "border-amber-400 bg-amber-500/10"
                        : "border-zinc-800 bg-zinc-950/70 hover:border-zinc-700"
                    }`}
                  >
                    <div className="relative aspect-[9/16] bg-black overflow-hidden">
                      {imgSrc && (
                        <img
                          src={imgSrc}
                          alt={setOpt.label}
                          className="h-full w-full object-cover"
                        />
                      )}
                      {setOpt.active && (
                        <span className="absolute top-2 left-2 inline-flex items-center gap-1 rounded-md bg-amber-400 px-2 py-0.5 text-[10px] font-bold text-zinc-950 shadow">
                          <Check className="h-3 w-3" /> ACTIVE SET
                        </span>
                      )}
                      {setOpt.render_mode === "blender_3d" && (
                        <span className="absolute bottom-2 right-2 inline-flex items-center gap-1 rounded-md bg-purple-500/90 px-1.5 py-0.5 text-[9px] font-bold text-white shadow">
                          3D BLENDER
                        </span>
                      )}
                      {setOpt.subtle_motion && (
                        <span className="absolute bottom-2 left-2 inline-flex items-center gap-1 rounded-md bg-zinc-950/80 border border-zinc-700 px-1.5 py-0.5 text-[9px] text-zinc-200">
                          <Wind className="h-2.5 w-2.5 text-amber-300" /> {setOpt.render_mode === "blender_3d" ? "3D Dolly" : "Ambient Drift"}
                        </span>
                      )}
                      {setOpt.cached_video && !setOpt.active && (
                        <span className="absolute top-2 right-2 inline-flex items-center gap-1 rounded-md bg-emerald-500/90 px-1.5 py-0.5 text-[10px] font-bold text-zinc-950 shadow">
                          <Zap className="h-2.5 w-2.5" /> Instant
                        </span>
                      )}
                    </div>

                    <div className="p-3 flex-1 flex flex-col justify-between gap-2.5">
                      <div className="space-y-1">
                        <div className="text-xs font-bold text-zinc-100">{setOpt.label}</div>
                        <p className="text-[11px] text-zinc-400 leading-relaxed line-clamp-3">
                          {setOpt.description}
                        </p>
                      </div>
                      {!setOpt.active && (
                        <button
                          type="button"
                          disabled={busy}
                          onClick={() =>
                            void onCompose(
                              { set_id: setOpt.set_id },
                              `Compositing ${recipe?.clip_filename || "take"} onto ${setOpt.label} (first matte caches permanently)...`
                            )
                          }
                          className="w-full rounded-xl bg-amber-400/15 border border-amber-400/40 px-2.5 py-1.5 text-xs font-semibold text-amber-200 hover:bg-amber-400 hover:text-zinc-950 transition disabled:opacity-40"
                        >
                          Apply Set
                        </button>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          )}

          {/* Generate Brand-New 3D Blender or 2D Set into the Gallery */}
          <form
            onSubmit={handleCreateSet}
            className="flex flex-wrap items-center gap-2.5 border-t border-zinc-800 pt-4"
          >
            <div className="inline-flex items-center rounded-xl border border-zinc-700 bg-zinc-950 p-0.5 text-[11px]">
              <button
                type="button"
                onClick={() => setNewSetMode("3d")}
                className={`rounded-lg px-2.5 py-1 font-semibold transition ${
                  newSetMode === "3d" ? "bg-purple-500 text-white" : "text-zinc-400 hover:text-zinc-100"
                }`}
              >
                Blender 3D
              </button>
              <button
                type="button"
                onClick={() => setNewSetMode("2d")}
                className={`rounded-lg px-2.5 py-1 font-semibold transition ${
                  newSetMode === "2d" ? "bg-amber-400 text-zinc-950" : "text-zinc-400 hover:text-zinc-100"
                }`}
              >
                2D Still
              </button>
            </div>
            <input
              type="text"
              value={newSetLabel}
              onChange={(e) => setNewSetLabel(e.target.value)}
              placeholder="New set name (e.g. Parisian Subway)"
              className="w-52 rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2 text-xs text-zinc-100 placeholder:text-zinc-500 focus:border-amber-400 focus:outline-none"
            />
            <input
              type="text"
              value={newSetPrompt}
              onChange={(e) => setNewSetPrompt(e.target.value)}
              placeholder={
                newSetMode === "3d"
                  ? 'Describe a 3D Blender world (e.g. "Rain-wet concrete tunnel with warm amber sodium lights & cyan fog")'
                  : 'Describe a 2D set plate (e.g. "Moody dark concrete parking garage at night, soft bokeh")'
              }
              className="flex-1 min-w-[240px] rounded-xl border border-zinc-700 bg-zinc-950 px-3.5 py-2 text-xs text-zinc-100 placeholder:text-zinc-500 focus:border-amber-400 focus:outline-none"
            />
            <button
              type="submit"
              disabled={busy || !newSetLabel.trim() || !newSetPrompt.trim()}
              className="inline-flex items-center gap-1.5 rounded-xl bg-amber-400 px-4 py-2 text-xs font-bold text-zinc-950 hover:bg-amber-300 disabled:opacity-40"
            >
              {generatingSet ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Sparkles className="h-3.5 w-3.5" />}
              {generatingSet ? "Rendering Set..." : newSetMode === "3d" ? "Build 3D Blender Set" : "Generate 2D Set"}
            </button>
          </form>
        </div>
      )}

      {/* TAB 3: COLOR GRADE VISUAL GALLERY + MONITOR `.cube` DOWNLOADS + SAVE TO HOUSE PALETTE */}
      {focusedNode === "color_grade" && (
        <div className="space-y-5">
          {!nodePreviews ? (
            <div className="flex items-center justify-center py-12 text-xs text-zinc-400 gap-2">
              <Loader2 className="h-4 w-4 animate-spin text-amber-400" />
              Generating live LUT previews...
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
                      {look.is_saved_look && !look.active && (
                        <span className="absolute top-2.5 left-2.5 rounded-md bg-violet-500/90 px-2 py-0.5 text-[10px] font-bold text-white shadow">
                          OCC HOUSE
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

                      <div className="space-y-2">
                        {!look.active && (
                          <button
                            type="button"
                            disabled={busy}
                            onClick={() =>
                              void onCompose(
                                { color_preset: look.preset_name },
                                `Applying ${look.label} (Base Take, Set & Captions frozen)...`
                              )
                            }
                            className="w-full rounded-xl bg-amber-400/15 border border-amber-400/40 px-3 py-2 text-xs font-semibold text-amber-200 hover:bg-amber-400 hover:text-zinc-950 transition disabled:opacity-40"
                          >
                            Apply {look.label.replace(" (House LUT)", "")}
                          </button>
                        )}
                        <div className="flex items-center gap-1.5 text-[10px]">
                          <a
                            href={api.lutDownloadUrl(look.preset_name, "slog3")}
                            download
                            className="flex-1 inline-flex items-center justify-center gap-1 rounded-lg border border-zinc-800 bg-zinc-900 px-2 py-1 text-zinc-300 hover:border-amber-400/40 hover:text-amber-200"
                            title="33pt .cube LUT for Sony S-Log3 camera/field monitor"
                          >
                            <Download className="h-2.5 w-2.5" /> Monitor .cube
                          </a>
                          <a
                            href={api.lutDownloadUrl(look.preset_name, "rec709")}
                            download
                            className="flex-1 inline-flex items-center justify-center gap-1 rounded-lg border border-zinc-800 bg-zinc-900 px-2 py-1 text-zinc-400 hover:border-zinc-600 hover:text-zinc-200"
                            title="33pt .cube LUT for Rec.709 editing"
                          >
                            <Download className="h-2.5 w-2.5" /> Rec709 .cube
                          </a>
                        </div>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          )}

          {/* Iterate Color OR Save Active Look permanently to OCC House Palette */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-3 border-t border-zinc-800 pt-4">
            <form onSubmit={handleCustomColorIterate} className="flex items-center gap-2">
              <Sparkles className="h-4 w-4 text-amber-400 shrink-0" />
              <input
                type="text"
                value={customColorNote}
                onChange={(e) => setCustomColorNote(e.target.value)}
                placeholder='Tweak color in words (e.g. "colder shadows, less grain, warmer skin")'
                className="flex-1 rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2 text-xs text-zinc-100 placeholder:text-zinc-500 focus:border-amber-400 focus:outline-none"
              />
              <button
                type="submit"
                disabled={busy || !customColorNote.trim()}
                className="rounded-xl bg-zinc-800 px-3.5 py-2 text-xs font-semibold text-zinc-100 hover:bg-zinc-700 disabled:opacity-40"
              >
                Iterate Color
              </button>
            </form>

            <form onSubmit={handleSaveLook} className="flex items-center gap-2">
              <BookmarkPlus className="h-4 w-4 text-emerald-400 shrink-0" />
              <input
                type="text"
                value={saveLookName}
                onChange={(e) => setSaveLookName(e.target.value)}
                placeholder='Save active grade as OCC House LUT (e.g. "OCC Winter Concrete")'
                className="flex-1 rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2 text-xs text-zinc-100 placeholder:text-zinc-500 focus:border-emerald-400 focus:outline-none"
              />
              <button
                type="submit"
                disabled={busy || !saveLookName.trim()}
                className="rounded-xl bg-emerald-500/15 border border-emerald-500/40 px-3.5 py-2 text-xs font-semibold text-emerald-300 hover:bg-emerald-500 hover:text-zinc-950 disabled:opacity-40"
              >
                {savingLook ? "Baking .cube..." : "Save House LUT"}
              </button>
            </form>
          </div>
        </div>
      )}

      {/* TAB 4: CAPTIONS & MASTER VISUAL GALLERY */}
      {focusedNode === "captions_master" && (
        <div className="space-y-5">
          {!nodePreviews ? (
            <div className="flex items-center justify-center py-12 text-xs text-zinc-400 gap-2">
              <Loader2 className="h-4 w-4 animate-spin text-amber-400" />
              Generating kinetic caption previews...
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
                                `Applying ${cap.label} (Base Take, Set & Color frozen)...`
                              )
                            }
                            className="w-full rounded-xl bg-amber-400/15 border border-amber-400/40 px-3 py-2 text-xs font-semibold text-amber-200 hover:bg-amber-400 hover:text-zinc-950 transition disabled:opacity-40"
                          >
                            Apply {cap.label.replace(" (Clean Master)", "").replace(" (Kinetic)", "")}
                          </button>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>

              <div className="flex flex-wrap items-center justify-between gap-3 border-t border-zinc-800 pt-4 text-xs">
                <span className="text-zinc-400 font-medium">
                  Master Audio End Fade-Out (Base Take, Set & Color stay frozen):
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
