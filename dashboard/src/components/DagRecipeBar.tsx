"use client";

import React from "react";
import { ArrowRight, Box, Download, Film, GitBranch, Layers, Music, Palette, Scissors, Sparkles, Type, Loader2, Lock, ShieldCheck, Zap } from "lucide-react";
import { DagEvidenceResponse, DecisionOption, NodePreviewsResponse, ProjectDetail } from "@/lib/api";

export type DagNodeKey = "base_take" | "set_background" | "color_grade" | "captions_master";

export interface ComposePayload {
  clip_id?: string | null;
  set_id?: string | null;
  color_preset?: string | null;
  caption_style?: string | null;
  burn_captions?: boolean | null;
  fade_out_ms?: number | null;
  color_mood_note?: string;
}

interface DagRecipeBarProps {
  project: ProjectDetail;
  nodePreviews: NodePreviewsResponse | null;
  focusedNode: DagNodeKey;
  onFocusNode: (node: DagNodeKey) => void;
  composingLabel: string | null;
  exporting1080p: boolean;
  onExport1080p: () => Promise<void>;
  onCompose: (payload: ComposePayload, statusLabel: string) => Promise<void>;
  dagEvidence?: DagEvidenceResponse | null;
  onOpenEvidence?: () => void;
  onOpenNodeWorkspace?: (nodeId: string) => void;
  compact?: boolean;
}

export function DagRecipeBar({
  project,
  nodePreviews,
  focusedNode,
  onFocusNode,
  composingLabel,
  exporting1080p,
  onExport1080p,
  onCompose,
  dagEvidence,
  onOpenEvidence,
  onOpenNodeWorkspace,
  compact = false,
}: DagRecipeBarProps) {
  const activeS3 = (project.stages.stage3_rough || []).find(
    (s) => s.version === project.head.active_versions.stage3_rough
  );
  const takeOptions: DecisionOption[] = activeS3?.decision_trail?.considered_options || [];
  const recipe = nodePreviews?.active_recipe;

  const activeTakeName =
    recipe?.clip_filename || String(activeS3?.params?.primary_filename || "Base Take");
  const activeSetLabel = recipe?.set_label || "Original Green Screen";
  const activeColorLabel = recipe?.color_label || "High Fashion Elusive";
  const activeCaptionLabel = recipe?.caption_label || "Bold Clean (Kinetic)";

  const busy = composingLabel !== null || exporting1080p;

  const fullDagPills: {
    id: string;
    num: number;
    label: string;
    optional?: boolean;
    focusKey?: DagNodeKey;
    scrollToId?: string;
    Icon: React.ElementType;
  }[] = [
    { id: "sync_audio", num: 1, label: "Song Intel", scrollToId: "creative-edit-workbench", Icon: Music },
    { id: "base_take", num: 2, label: "Base Take", focusKey: "base_take", Icon: Film },
    { id: "3d_set_world", num: 3, label: "3D World", optional: true, focusKey: "set_background", Icon: Box },
    { id: "set_matte", num: 4, label: "Set & Matte", focusKey: "set_background", Icon: Layers },
    { id: "creative_edit", num: 5, label: "Creative Edit", optional: true, scrollToId: "creative-edit-workbench", Icon: Scissors },
    { id: "vfx_foundry", num: 6, label: "VFX Foundry", optional: true, scrollToId: "vfx-foundry-workbench", Icon: Sparkles },
    { id: "color_grade", num: 7, label: "Color Grade", focusKey: "color_grade", Icon: Palette },
    { id: "captions", num: 8, label: "Captions", focusKey: "captions_master", Icon: Type },
    { id: "final_composite", num: 9, label: "Final Master", focusKey: "captions_master", Icon: ShieldCheck },
  ];

  const evidenceByNode = new Map((dagEvidence?.nodes || []).map((n) => [n.node_id, n]));

  return (
    <div className="space-y-3">
      {/* Full 8-Node Studio Pipeline Strip — hidden in compact 30s Studio mode to avoid clutter! */}
      {!compact && (
      <div className="rounded-2xl border border-zinc-800 bg-zinc-950/70 px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5">
          {fullDagPills.map((node, idx) => {
            const evNode = evidenceByNode.get(node.id as never);
            const st = evNode?.receipt?.status;
            const isFocused = node.focusKey === focusedNode && !node.optional;
            const NodeIcon = node.Icon;
            return (
              <React.Fragment key={node.id}>
                <button
                  type="button"
                  title={`Open dedicated ${node.num}. ${node.label} Captain tab`}
                  onClick={() => {
                    if (onOpenNodeWorkspace) {
                      onOpenNodeWorkspace(node.id);
                      return;
                    }
                    if (node.focusKey) onFocusNode(node.focusKey);
                  }}
                  className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-[11px] transition ${
                    isFocused
                      ? "border-amber-400 bg-amber-400/15 text-amber-200 font-semibold"
                      : node.id === "creative_edit"
                        ? "border-cyan-500/35 bg-cyan-500/10 text-cyan-200 hover:border-cyan-400"
                        : "border-zinc-800 bg-zinc-900/70 text-zinc-300 hover:border-zinc-700"
                  }`}
                >
                  <NodeIcon className="h-3 w-3 text-amber-400" />
                  <span>
                    {node.num}. {node.label}
                  </span>
                  {node.optional && (
                    <span className="text-[9px] uppercase text-zinc-500">opt</span>
                  )}
                  {st === "passed" && <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />}
                  {st === "escalated_passed" && <span className="h-1.5 w-1.5 rounded-full bg-amber-400" />}
                </button>
                {idx < fullDagPills.length - 1 && (
                  <ArrowRight className="h-3 w-3 text-zinc-700 shrink-0" />
                )}
              </React.Fragment>
            );
          })}
        </div>
        {onOpenEvidence && (
          <button
            type="button"
            onClick={onOpenEvidence}
            className="inline-flex items-center gap-1 text-[11px] text-amber-300 hover:text-amber-200 shrink-0"
          >
            <GitBranch className="h-3 w-3" /> Inspect Receipts
          </button>
        )}
      </div>
      )}

      {/* 4 Quick-Swap Composable Studio Controls: swap any ONE node, freeze the other three */}
      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-3">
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
            <div className="flex items-center gap-2 min-w-0">
              <span className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-lg bg-zinc-800 text-amber-400">
                <Film className="h-3.5 w-3.5" />
              </span>
              <div className="min-w-0">
                <div className="text-[10px] font-bold uppercase tracking-wider text-zinc-400">
                  Node 1 · Base Take
                </div>
                <div className="text-sm font-bold text-zinc-100 truncate">{activeTakeName}</div>
              </div>
            </div>
            <span className="rounded-md bg-zinc-800 px-2 py-0.5 text-[10px] font-mono text-zinc-300 shrink-0">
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
                          `Swapping base take to ${fname} (Set, Color & Captions frozen)...`
                        );
                      }
                    }}
                    className={`rounded-lg px-2 py-1 text-[11px] font-mono transition disabled:opacity-40 ${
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

        {/* NODE 2: SET / BACKGROUND (STAGE 4 GREEN-SCREEN MATTING & 2D SETS) */}
        <div
          onClick={() => onFocusNode("set_background")}
          className={`cursor-pointer rounded-2xl border p-4 transition space-y-3 ${
            focusedNode === "set_background"
              ? "border-amber-400 bg-amber-500/10"
              : "border-zinc-800 bg-zinc-900/60 hover:border-zinc-700"
          }`}
        >
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 min-w-0">
              <span className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-lg bg-zinc-800 text-amber-400">
                <Layers className="h-3.5 w-3.5" />
              </span>
              <div className="min-w-0">
                <div className="text-[10px] font-bold uppercase tracking-wider text-zinc-400">
                  Node 2 · Set / Background
                </div>
                <div className="text-sm font-bold text-zinc-100 truncate">{activeSetLabel}</div>
              </div>
            </div>
            <span className="rounded-md bg-zinc-800 px-2 py-0.5 text-[10px] font-mono text-zinc-300 shrink-0">
              {nodePreviews?.set_options.length ?? 6} sets
            </span>
          </div>

          <div className="flex flex-wrap gap-1.5 pt-2 border-t border-zinc-800/80">
            {(nodePreviews?.set_options || []).map((s) => (
              <button
                key={s.set_id}
                type="button"
                disabled={busy}
                onClick={(e) => {
                  e.stopPropagation();
                  onFocusNode("set_background");
                  if (!s.active) {
                    void onCompose(
                      { set_id: s.set_id },
                      `Compositing ${activeTakeName} onto ${s.label} (Base Take, Color & Captions frozen)...`
                    );
                  }
                }}
                className={`inline-flex items-center gap-1 rounded-lg px-2 py-1 text-[11px] transition disabled:opacity-40 ${
                  s.active
                    ? "bg-amber-400 text-zinc-950 font-bold"
                    : "bg-zinc-800 text-zinc-300 hover:bg-zinc-700"
                }`}
              >
                {s.label.replace("Original Green Screen", "Green Screen")}
                {s.cached_video && !s.active && (
                  <Zap className="h-2.5 w-2.5 text-emerald-400" />
                )}
              </button>
            ))}
          </div>
        </div>

        {/* NODE 3: COLOR GRADE */}
        <div
          onClick={() => onFocusNode("color_grade")}
          className={`cursor-pointer rounded-2xl border p-4 transition space-y-3 ${
            focusedNode === "color_grade"
              ? "border-amber-400 bg-amber-500/10"
              : "border-zinc-800 bg-zinc-900/60 hover:border-zinc-700"
          }`}
        >
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 min-w-0">
              <span className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-lg bg-zinc-800 text-amber-400">
                <Palette className="h-3.5 w-3.5" />
              </span>
              <div className="min-w-0">
                <div className="text-[10px] font-bold uppercase tracking-wider text-zinc-400">
                  Node 3 · Color Grade
                </div>
                <div className="text-sm font-bold text-zinc-100 truncate">{activeColorLabel}</div>
              </div>
            </div>
            <span className="rounded-md bg-zinc-800 px-2 py-0.5 text-[10px] font-mono text-zinc-300 shrink-0">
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
                      `Applying ${c.label} on ${activeTakeName} (Base Take, Set & Captions frozen)...`
                    );
                  }
                }}
                className={`inline-flex items-center gap-1 rounded-lg px-2 py-1 text-[11px] transition disabled:opacity-40 ${
                  c.active
                    ? "bg-amber-400 text-zinc-950 font-bold"
                    : "bg-zinc-800 text-zinc-300 hover:bg-zinc-700"
                }`}
              >
                {c.label.replace(" (House LUT)", "")}
                {c.cached_video && !c.active && (
                  <Zap className="h-2.5 w-2.5 text-emerald-400" />
                )}
              </button>
            ))}
          </div>
        </div>

        {/* NODE 4: CAPTIONS & MASTER */}
        <div
          onClick={() => onFocusNode("captions_master")}
          className={`cursor-pointer rounded-2xl border p-4 transition space-y-3 ${
            focusedNode === "captions_master"
              ? "border-amber-400 bg-amber-500/10"
              : "border-zinc-800 bg-zinc-900/60 hover:border-zinc-700"
          }`}
        >
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 min-w-0">
              <span className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-lg bg-zinc-800 text-amber-400">
                <Type className="h-3.5 w-3.5" />
              </span>
              <div className="min-w-0">
                <div className="text-[10px] font-bold uppercase tracking-wider text-zinc-400">
                  Node 4 · Captions & Master
                </div>
                <div className="text-sm font-bold text-zinc-100 truncate">
                  {activeCaptionLabel.replace(" (Kinetic)", "")}
                </div>
              </div>
            </div>
            <span className="rounded-md bg-zinc-800 px-2 py-0.5 text-[10px] font-mono text-zinc-300 shrink-0">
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
                      `Applying ${cap.label} (Base Take, Set & Color frozen)...`
                    );
                  }
                }}
                className={`inline-flex items-center gap-1 rounded-lg px-2 py-1 text-[11px] transition disabled:opacity-40 ${
                  cap.active
                    ? "bg-amber-400 text-zinc-950 font-bold"
                    : "bg-zinc-800 text-zinc-300 hover:bg-zinc-700"
                }`}
              >
                {cap.label.replace(" (Clean Master)", "").replace(" (Kinetic)", "")}
                {cap.cached_video && !cap.active && (
                  <Zap className="h-2.5 w-2.5 text-emerald-400" />
                )}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Live 4-Node DAG Trace Bar + 1-Click 1080p Release Master Export */}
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
              Active DAG:
            </span>
            <span className="rounded bg-zinc-800 px-2 py-0.5 font-mono text-amber-200">
              {activeTakeName}
            </span>
            <ArrowRight className="h-3.5 w-3.5 text-zinc-600" />
            <span className="rounded bg-zinc-800 px-2 py-0.5 text-zinc-200">
              {activeSetLabel}
            </span>
            <ArrowRight className="h-3.5 w-3.5 text-zinc-600" />
            <span className="rounded bg-zinc-800 px-2 py-0.5 text-zinc-200">
              {activeColorLabel.replace(" (House LUT)", "")}
            </span>
            <ArrowRight className="h-3.5 w-3.5 text-zinc-600" />
            <span className="rounded bg-zinc-800 px-2 py-0.5 text-zinc-200">
              {activeCaptionLabel.replace(" (Kinetic)", "")}
            </span>
          </div>
        )}

        <div className="flex flex-wrap items-center gap-2">
          {onOpenEvidence && (
            <button
              type="button"
              onClick={onOpenEvidence}
              className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-semibold transition ${
                dagEvidence && !dagEvidence.active_manifest.overall_passed
                  ? "border-red-500/40 bg-red-500/15 text-red-200 hover:bg-red-500/25"
                  : "border-zinc-700 bg-zinc-950 text-zinc-200 hover:border-amber-400/60 hover:text-amber-200"
              }`}
            >
              {dagEvidence ? (
                <ShieldCheck className="h-3.5 w-3.5 text-emerald-400" />
              ) : (
                <GitBranch className="h-3.5 w-3.5 text-amber-400" />
              )}
              {dagEvidence
                ? `QC ${dagEvidence.active_manifest.overall_score.toFixed(1)}/10 · View Evidence →`
                : "DAG & Evidence →"}
            </button>
          )}

          <button
            type="button"
            disabled={busy}
            onClick={() => void onExport1080p()}
            className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-500/15 border border-emerald-500/40 px-3 py-1.5 text-xs font-semibold text-emerald-300 hover:bg-emerald-500 hover:text-zinc-950 transition disabled:opacity-40"
          >
            {exporting1080p ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Download className="h-3.5 w-3.5" />
            )}
            {exporting1080p ? "Rendering 1080p..." : "Export 1080p Master"}
          </button>
        </div>
      </div>
    </div>
  );
}
