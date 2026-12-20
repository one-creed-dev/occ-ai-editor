"use client";

import React from "react";
import {
  ArrowRight,
  Box,
  Brain,
  Database,
  Film,
  Layers,
  Music,
  Palette,
  Scissors,
  ShieldCheck,
  Sparkles,
  Type,
} from "lucide-react";
import {
  BrainSummary,
  DagEvidenceResponse,
  EffectRecipeItem,
  FootageItem,
  NodePreviewsResponse,
  ProjectDetail,
  ProjectHead,
  SongManifest,
} from "@/lib/api";
import { ComposePayload } from "@/components/DagRecipeBar";
import { NodeCaptainHub, NodeWorkspaceId } from "@/components/NodeCaptainHub";
import { BrainTab } from "@/components/BrainTab";

export type DepartmentId = NodeWorkspaceId | "studio_memory";

interface DepartmentMeta {
  id: DepartmentId;
  group: "Inputs" | "Layer 1 · Assembly" | "Layer 2 · VFX & 3D" | "Layer 3 · Color" | "Layer 4 · Finish" | "Studio Memory";
  label: string;
  receivesFrom: string;
  owns: string;
  handsOffTo: string;
  Icon: React.ElementType;
}

export const DEPARTMENT_DIRECTORY: DepartmentMeta[] = [
  {
    id: "catalog_manager",
    group: "Inputs",
    label: "Footage Catalog",
    receivesFrom: "Raw 4K GCS uploads",
    owns: "Semantic tagging, clip hygiene & B-roll curation",
    handsOffTo: "Assembly & Creative Edit",
    Icon: Database,
  },
  {
    id: "sync_audio",
    group: "Inputs",
    label: "Song Intel & Sync",
    receivesFrom: "Master track WAV/MP3",
    owns: "Beats, lyrics, ad-lib guards & vocal timing",
    handsOffTo: "Assembly & Captions",
    Icon: Music,
  },
  {
    id: "creative_edit",
    group: "Layer 1 · Assembly",
    label: "Creative Edit",
    receivesFrom: "Footage Catalog + Song Intel",
    owns: "Multi-track cuts, timing & concept catalog (ungraded)",
    handsOffTo: "Layer 2 · VFX & 3D",
    Icon: Scissors,
  },
  {
    id: "base_take",
    group: "Layer 1 · Assembly",
    label: "Base Take (30s Reel)",
    receivesFrom: "Sync Audio + Performance takes",
    owns: "Sample-locked single-take selection & trim",
    handsOffTo: "Layer 2 · 3D World & Matte",
    Icon: Film,
  },
  {
    id: "vfx_foundry",
    group: "Layer 2 · VFX & 3D",
    label: "VFX Foundry",
    receivesFrom: "Raw Layer 1 Assembly frames",
    owns: "Bullet shatter, skull peel, matte-grids & sky extensions",
    handsOffTo: "Layer 3 · Colorist DI",
    Icon: Sparkles,
  },
  {
    id: "3d_set_world",
    group: "Layer 2 · VFX & 3D",
    label: "3D World (Blender)",
    receivesFrom: "Set brief + Poly Haven 4K PBR",
    owns: "Real 3D architectural sets (London Tube Station, Arch)",
    handsOffTo: "Matte & Layer 3 Color DI",
    Icon: Box,
  },
  {
    id: "set_matte",
    group: "Layer 2 · VFX & 3D",
    label: "Green-Screen Matte",
    receivesFrom: "Base Take + 3D World plate",
    owns: "Edge-clean alpha matting, despill & light-wrap",
    handsOffTo: "Layer 3 · Colorist DI",
    Icon: Layers,
  },
  {
    id: "color_grade",
    group: "Layer 3 · Color",
    label: "Colorist DI",
    receivesFrom: "Ungraded Layer 2 VFX & 3D output",
    owns: "Per-frame auto-exposure, highlight rolloff, black-floor lock & 35mm grain",
    handsOffTo: "Layer 4 · Captions & Critic",
    Icon: Palette,
  },
  {
    id: "captions",
    group: "Layer 4 · Finish",
    label: "Captions & Type",
    receivesFrom: "Graded Layer 3 master + Song Intel",
    owns: "Unified Freedom Charter / cinema editorial typography burned once",
    handsOffTo: "Final Master & Blind Critic",
    Icon: Type,
  },
  {
    id: "final_composite",
    group: "Layer 4 · Finish",
    label: "Final Master & QC",
    receivesFrom: "All 4 layers + Blind Critic",
    owns: "1080p master export, Tend-Towards-10 gate & cross-layer verification",
    handsOffTo: "Studio Screening Room",
    Icon: ShieldCheck,
  },
  {
    id: "studio_memory",
    group: "Studio Memory",
    label: "Brain & Learned Rules",
    receivesFrom: "Director feedback + Captain proposals",
    owns: "Persistent studio taste rules, calibration & process upgrades",
    handsOffTo: "Every Department Captain",
    Icon: Brain,
  },
];

const GROUP_ORDER: DepartmentMeta["group"][] = [
  "Inputs",
  "Layer 1 · Assembly",
  "Layer 2 · VFX & 3D",
  "Layer 3 · Color",
  "Layer 4 · Finish",
  "Studio Memory",
];

interface DepartmentsRoomProps {
  activeDepartment: DepartmentId;
  onSelectDepartment: (dept: DepartmentId) => void;
  projects: ProjectHead[];
  selectedProjectId: string | null;
  onSelectProject: (pid: string) => Promise<void>;
  projectDetail: ProjectDetail | null;
  nodePreviews: NodePreviewsResponse | null;
  dagEvidence: DagEvidenceResponse | null;
  songs: SongManifest[];
  footage: FootageItem[];
  brain: BrainSummary | null;
  onBrainUpdated: (brain: BrainSummary) => void;
  composingLabel: string | null;
  exporting1080p: boolean;
  onExport1080p: () => Promise<void>;
  onCompose: (payload: ComposePayload, statusLabel: string) => Promise<void>;
  onGenerateSet: (label: string, prompt: string, mode?: "2d" | "3d") => Promise<void>;
  onSaveCurrentLook: (name: string) => Promise<void>;
  onApplyCameraEffect: (fx: EffectRecipeItem) => Promise<void>;
  onRefreshAll: () => Promise<void>;
  onRefreshProject: () => Promise<void>;
  onOpenPipeline: () => void;
}

export function DepartmentsRoom({
  activeDepartment,
  onSelectDepartment,
  projects,
  selectedProjectId,
  onSelectProject,
  projectDetail,
  nodePreviews,
  dagEvidence,
  songs,
  footage,
  brain,
  onBrainUpdated,
  composingLabel,
  exporting1080p,
  onExport1080p,
  onCompose,
  onGenerateSet,
  onSaveCurrentLook,
  onApplyCameraEffect,
  onRefreshAll,
  onRefreshProject,
  onOpenPipeline,
}: DepartmentsRoomProps) {
  const meta =
    DEPARTMENT_DIRECTORY.find((d) => d.id === activeDepartment) || DEPARTMENT_DIRECTORY[2];

  return (
    <div className="grid grid-cols-1 md:grid-cols-12 gap-5 items-start">
      {/* Clean Vertical Left Department Directory (stays side-by-side even on narrow laptops >= 768px!) */}
      <aside className="md:col-span-3 xl:col-span-2 rounded-2xl border border-zinc-800 bg-zinc-900/45 p-3 space-y-3.5 md:sticky md:top-20">
        {GROUP_ORDER.map((group) => {
          const items = DEPARTMENT_DIRECTORY.filter((d) => d.group === group);
          return (
            <div key={group} className="space-y-1">
              <div className="px-2 text-[10px] font-bold uppercase tracking-wider text-zinc-500">
                {group}
              </div>
              {items.map((item) => {
                const Icon = item.Icon;
                const active = activeDepartment === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => {
                      onSelectDepartment(item.id);
                      window.scrollTo({ top: 0, behavior: "instant" });
                    }}
                    className={`flex w-full items-center gap-2 rounded-xl px-2.5 py-2 text-left text-xs font-medium transition ${
                      active
                        ? "bg-amber-400 text-zinc-950 font-semibold"
                        : "text-zinc-300 hover:bg-zinc-800/70 hover:text-zinc-100"
                    }`}
                  >
                    <Icon className="h-3.5 w-3.5 shrink-0" />
                    <span className="truncate">{item.label}</span>
                  </button>
                );
              })}
            </div>
          );
        })}
      </aside>

      {/* Focused Single-Department Page */}
      <div className="md:col-span-9 xl:col-span-10 space-y-5 min-w-0">
        {/* Crisp Role & Handoff Header Card */}
        <div className="rounded-2xl border border-zinc-800 bg-gradient-to-r from-zinc-900/90 via-zinc-950 to-zinc-950 p-4 flex flex-wrap items-center justify-between gap-4">
          <div className="space-y-1">
            <div className="text-[10px] font-bold uppercase tracking-wider text-amber-300">
              {meta.group}
            </div>
            <h2 className="text-base font-bold text-zinc-100">{meta.label}</h2>
            <p className="text-xs text-zinc-400">{meta.owns}</p>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-[11px]">
            <div className="rounded-xl border border-zinc-800 bg-zinc-950 px-3 py-1.5 text-zinc-300">
              <span className="text-zinc-500">In ← </span>
              <span className="font-medium">{meta.receivesFrom}</span>
            </div>
            <ArrowRight className="h-3.5 w-3.5 text-amber-400" />
            <div className="rounded-xl border border-zinc-800 bg-zinc-950 px-3 py-1.5 text-zinc-300">
              <span className="text-zinc-500">Out → </span>
              <span className="font-medium">{meta.handsOffTo}</span>
            </div>
            <button
              type="button"
              onClick={onOpenPipeline}
              className="rounded-xl border border-amber-400/35 bg-amber-400/10 px-3 py-1.5 font-semibold text-amber-200 hover:bg-amber-400/20 transition"
            >
              View in Pipeline →
            </button>
          </div>
        </div>

        {/* Dedicated Department Body */}
        {activeDepartment === "studio_memory" ? (
          <BrainTab brain={brain} onBrainUpdated={onBrainUpdated} />
        ) : (
          <NodeCaptainHub
            activeNode={activeDepartment}
            onSelectNode={(n) => onSelectDepartment(n)}
            hideTopNav
            projects={projects}
            selectedProjectId={selectedProjectId}
            onSelectProject={onSelectProject}
            projectDetail={projectDetail}
            nodePreviews={nodePreviews}
            dagEvidence={dagEvidence}
            songs={songs}
            footage={footage}
            brain={brain}
            composingLabel={composingLabel}
            exporting1080p={exporting1080p}
            onExport1080p={onExport1080p}
            onCompose={onCompose}
            onGenerateSet={onGenerateSet}
            onSaveCurrentLook={onSaveCurrentLook}
            onApplyCameraEffect={onApplyCameraEffect}
            onRefreshAll={onRefreshAll}
            onRefreshProject={onRefreshProject}
            onOpenBrain={() => onSelectDepartment("studio_memory")}
            onOpenEvidence={onOpenPipeline}
          />
        )}
      </div>
    </div>
  );
}
