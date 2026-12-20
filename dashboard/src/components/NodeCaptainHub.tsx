"use client";

import React, { useEffect, useState } from "react";
import {
  BookmarkPlus,
  Box,
  Check,
  Database,
  Download,
  Film,
  Layers,
  Loader2,
  Music,
  Palette,
  RefreshCw,
  Scissors,
  Shield,
  ShieldCheck,
  Sparkles,
  Type,
  Zap,
} from "lucide-react";
import {
  api,
  BrainRule,
  BrainSummary,
  BrollHandoffMarker,
  CaptainRosterItem,
  DagEvidenceResponse,
  DagNodeId,
  EffectRecipeItem,
  FootageItem,
  mediaUrl,
  NodePreviewsResponse,
  ProjectDetail,
  ProjectHead,
  SongDramaMap,
  SongManifest,
} from "@/lib/api";
import { CatalogueTab } from "@/components/CatalogueTab";
import { CreativeEditTab } from "@/components/CreativeEditTab";
import { VfxFoundryTab } from "@/components/VfxFoundryTab";
import { InlineVideoCard } from "@/components/InlineVideoCard";
import { ComposePayload } from "@/components/DagRecipeBar";

export type NodeWorkspaceId =
  | "catalog_manager"
  | "sync_audio"
  | "base_take"
  | "3d_set_world"
  | "set_matte"
  | "creative_edit"
  | "vfx_foundry"
  | "color_grade"
  | "captions"
  | "final_composite";

export const NODE_WORKSPACES: {
  id: NodeWorkspaceId;
  num: number;
  label: string;
  shortLabel: string;
  Icon: React.ElementType;
}[] = [
  { id: "catalog_manager", num: 0, label: "Catalog & Takes", shortLabel: "0. Catalog", Icon: Database },
  { id: "sync_audio", num: 1, label: "Song Intel & Sync", shortLabel: "1. Song Intel", Icon: Music },
  { id: "base_take", num: 2, label: "Base Take", shortLabel: "2. Base Take", Icon: Film },
  { id: "3d_set_world", num: 3, label: "3D World (Poly Haven)", shortLabel: "3. 3D World", Icon: Box },
  { id: "set_matte", num: 4, label: "Set & Matte", shortLabel: "4. Set & Matte", Icon: Layers },
  { id: "creative_edit", num: 5, label: "Creative Edit", shortLabel: "5. Creative Edit", Icon: Scissors },
  { id: "vfx_foundry", num: 6, label: "VFX Foundry (Layers)", shortLabel: "6. VFX Foundry", Icon: Sparkles },
  { id: "color_grade", num: 7, label: "Color Grade", shortLabel: "7. Color Grade", Icon: Palette },
  { id: "captions", num: 8, label: "Captions", shortLabel: "8. Captions", Icon: Type },
  { id: "final_composite", num: 9, label: "Final Master", shortLabel: "9. Final Master", Icon: ShieldCheck },
];

interface NodeCaptainHubProps {
  activeNode: NodeWorkspaceId;
  onSelectNode: (node: NodeWorkspaceId) => void;
  hideTopNav?: boolean;
  projects: ProjectHead[];
  selectedProjectId: string | null;
  onSelectProject: (pid: string) => Promise<void>;
  projectDetail: ProjectDetail | null;
  nodePreviews: NodePreviewsResponse | null;
  dagEvidence: DagEvidenceResponse | null;
  songs: SongManifest[];
  footage: FootageItem[];
  brain: BrainSummary | null;
  composingLabel: string | null;
  exporting1080p: boolean;
  onExport1080p: () => Promise<void>;
  onCompose: (payload: ComposePayload, statusLabel: string) => Promise<void>;
  onGenerateSet: (label: string, prompt: string, mode?: "2d" | "3d") => Promise<void>;
  onSaveCurrentLook: (name: string) => Promise<void>;
  onApplyCameraEffect: (fx: EffectRecipeItem) => Promise<void>;
  onRefreshAll: () => Promise<void>;
  onRefreshProject: () => Promise<void>;
  onOpenBrain: () => void;
  onOpenEvidence: () => void;
}

function CaptainRulesPanel({
  rules,
  evidenceUrls,
  onOpenEvidence,
}: {
  rules: BrainRule[];
  evidenceUrls?: Record<string, string>;
  onOpenEvidence: () => void;
}) {
  const sheets = Object.entries(evidenceUrls || {}).filter(
    ([, u]) => u && (u.endsWith(".jpg") || u.endsWith(".png") || u.includes("sheet") || u.includes("frame"))
  );
  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
      <div className="lg:col-span-7 rounded-2xl border border-zinc-800 bg-zinc-900/50 p-4 space-y-2.5">
        <div className="flex items-center justify-between">
          <span className="text-xs font-bold uppercase tracking-wider text-zinc-400">
            Active OCC Brain Rules ({rules.length})
          </span>
          <button type="button" onClick={onOpenEvidence} className="text-[11px] text-amber-300 hover:text-amber-200">
            Manage in DAG &amp; Evidence →
          </button>
        </div>
        {rules.length === 0 ? (
          <p className="text-xs text-zinc-500">No scoped rules saved for this node yet.</p>
        ) : (
          <div className="space-y-1.5">
            {rules.slice(0, 8).map((r) => (
              <div key={r.rule_id} className="rounded-xl border border-zinc-800 bg-zinc-950/75 px-3 py-2 text-xs">
                <div className="flex items-center gap-2">
                  <span
                    className={`rounded px-1.5 py-0.5 font-mono text-[9px] uppercase ${
                      r.scope === "hard_rule"
                        ? "bg-red-500/20 text-red-300"
                        : r.scope === "brain_preference"
                          ? "bg-amber-400/20 text-amber-200"
                          : "bg-zinc-800 text-zinc-300"
                    }`}
                  >
                    {r.scope}
                  </span>
                  <span className="font-semibold text-zinc-100">{r.title}</span>
                </div>
                <p className="text-[11px] text-zinc-400 mt-1">{r.directive}</p>
              </div>
            ))}
          </div>
        )}
      </div>

      <div className="lg:col-span-5 rounded-2xl border border-zinc-800 bg-zinc-900/50 p-4 space-y-2.5">
        <span className="text-xs font-bold uppercase tracking-wider text-zinc-400">
          Latest Visual QC Contact Sheets ({sheets.length})
        </span>
        {sheets.length === 0 ? (
          <p className="text-xs text-zinc-500">No contact sheets captured on the active version yet.</p>
        ) : (
          <div className="grid grid-cols-1 gap-2.5">
            {sheets.slice(0, 2).map(([k, u]) => {
              const full = mediaUrl(u);
              if (!full) return null;
              return (
                <div key={k} className="space-y-1">
                  <div className="font-mono text-[10px] text-zinc-400">{k}</div>
                  <img
                    src={full}
                    alt={k}
                    className="w-full max-h-60 rounded-lg border border-zinc-800 bg-black object-contain"
                  />
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}

export function NodeCaptainHub({
  activeNode,
  onSelectNode,
  hideTopNav = false,
  projects,
  selectedProjectId,
  onSelectProject,
  projectDetail,
  nodePreviews,
  dagEvidence,
  songs,
  footage,
  brain,
  composingLabel,
  exporting1080p,
  onExport1080p,
  onCompose,
  onGenerateSet,
  onSaveCurrentLook,
  onApplyCameraEffect,
  onRefreshAll,
  onRefreshProject,
  onOpenBrain,
  onOpenEvidence,
}: NodeCaptainHubProps) {
  const [roster, setRoster] = useState<CaptainRosterItem[]>([]);
  const [selectedSongId, setSelectedSongId] = useState<string>("");
  const [dramaMap, setDramaMap] = useState<SongDramaMap | null>(null);
  const [loadingDrama, setLoadingDrama] = useState(false);
  const [acousticOnly, setAcousticOnly] = useState(false);

  const [handoffMarkers, setHandoffMarkers] = useState<BrollHandoffMarker[]>([]);

  const [new3DLabel, setNew3DLabel] = useState("");
  const [new3DPrompt, setNew3DPrompt] = useState("");
  const [new2DLabel, setNew2DLabel] = useState("");
  const [new2DPrompt, setNew2DPrompt] = useState("");
  const [genBusy, setGenBusy] = useState(false);

  const [customColorNote, setCustomColorNote] = useState("");
  const [saveLookName, setSaveLookName] = useState("");
  const [savingLook, setSavingLook] = useState(false);

  useEffect(() => {
    void api
      .captainsRoster(selectedProjectId)
      .then((r) => setRoster(r.captains || []))
      .catch(() => setRoster([]));
  }, [selectedProjectId]);

  useEffect(() => {
    const defaultId =
      projectDetail?.head.song_id ||
      songs.find((s) => s.title.toLowerCase().includes("little history"))?.song_id ||
      songs[0]?.song_id ||
      "";
    if (defaultId && !selectedSongId) setSelectedSongId(defaultId);
  }, [projectDetail, songs, selectedSongId]);

  useEffect(() => {
    if (!selectedSongId) return;
    setLoadingDrama(true);
    void api
      .getSongDramaMap(selectedSongId)
      .then((r) => setDramaMap(r.drama_map))
      .catch(() => setDramaMap(null))
      .finally(() => setLoadingDrama(false));
  }, [selectedSongId]);

  useEffect(() => {
    if (!selectedProjectId) return;
    void api
      .listCreativeEditPlans(selectedProjectId)
      .then((r) => setHandoffMarkers(r.handoff_markers || []))
      .catch(() => setHandoffMarkers([]));
  }, [selectedProjectId]);

  const activeCaptain = roster.find((c) => c.node_id === activeNode);
  const evNode = (dagEvidence?.nodes || []).find((n) => n.node_id === (activeNode as DagNodeId));
  const nodeRules = evNode?.brain_memory?.rules || [];

  const activeS3 = projectDetail
    ? (projectDetail.stages.stage3_rough || []).find(
        (s) => s.version === projectDetail.head.active_versions.stage3_rough
      )
    : null;
  const activeFinal = projectDetail
    ? (projectDetail.stages.stage6_captions || []).find(
        (s) => s.version === projectDetail.head.active_versions.stage6_captions
      ) ||
      (projectDetail.stages.stage5_color || []).find(
        (s) => s.version === projectDetail.head.active_versions.stage5_color
      )
    : null;

  const footageById = new Map(footage.map((f) => [f.clip_id, f]));
  const recipe = nodePreviews?.active_recipe;
  const busy = composingLabel !== null || genBusy || savingLook;

  const handleRunSongIntel = async () => {
    if (!selectedSongId) return;
    setLoadingDrama(true);
    try {
      const res = await api.computeSongDramaMap(selectedSongId, {
        privacy_mode: acousticOnly ? "acoustic_only" : "vertex_private",
        force: true,
      });
      setDramaMap(res.drama_map);
    } finally {
      setLoadingDrama(false);
    }
  };

  const handleCreateSet = async (mode: "3d" | "2d", e: React.FormEvent) => {
    e.preventDefault();
    const label = mode === "3d" ? new3DLabel.trim() : new2DLabel.trim();
    const prompt = mode === "3d" ? new3DPrompt.trim() : new2DPrompt.trim();
    if (!label || !prompt) return;
    setGenBusy(true);
    try {
      await onGenerateSet(label, prompt, mode);
      if (mode === "3d") {
        setNew3DLabel("");
        setNew3DPrompt("");
      } else {
        setNew2DLabel("");
        setNew2DPrompt("");
      }
    } finally {
      setGenBusy(false);
    }
  };

  const handleSaveLook = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!saveLookName.trim()) return;
    setSavingLook(true);
    try {
      await onSaveCurrentLook(saveLookName.trim());
      setSaveLookName("");
    } finally {
      setSavingLook(false);
    }
  };

  const sets3D = (nodePreviews?.set_options || []).filter(
    (s) => s.set_id.startsWith("set_3d_") || s.label.toLowerCase().includes("3d") || s.label.toLowerCase().includes("blender") || s.label.toLowerCase().includes("gothic") || s.label.toLowerCase().includes("brutalist")
  );

  // Filter drama map phrases overlapping the active reel window for Captions tab preview
  const winStart = projectDetail?.head.window_start_ms ?? 0;
  const winEnd = projectDetail?.head.window_end_ms ?? 999999;
  const reelPhrases = (dramaMap?.phrases || []).filter(
    (p) => p.end_ms >= winStart && p.start_ms <= winEnd
  );

  return (
    <div className="space-y-5">
      {/* 9-CAPTAIN DEDICATED TAB STRIP + ACTIVE REEL SWITCHER (Hidden when hosted inside DepartmentsRoom sidebar!) */}
      {!hideTopNav && (
      <div className="rounded-2xl border border-zinc-800 bg-zinc-900/70 p-3 space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5">
            {NODE_WORKSPACES.map((nw) => {
              const Icon = nw.Icon;
              const active = activeNode === nw.id;
              const nodeEv = (dagEvidence?.nodes || []).find((n) => n.node_id === (nw.id as DagNodeId));
              const st = nodeEv?.receipt?.status;
              return (
                <button
                  key={nw.id}
                  type="button"
                  onClick={() => onSelectNode(nw.id)}
                  className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs transition ${
                    active
                      ? "border-amber-400 bg-amber-400 text-zinc-950 font-bold"
                      : "border-zinc-800 bg-zinc-950 text-zinc-300 hover:border-zinc-700 hover:text-zinc-100"
                  }`}
                >
                  <Icon className={`h-3.5 w-3.5 ${active ? "text-zinc-950" : "text-amber-400"}`} />
                  <span>{nw.shortLabel}</span>
                  {!active && st === "passed" && <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />}
                  {!active && st === "escalated_passed" && <span className="h-1.5 w-1.5 rounded-full bg-amber-400" />}
                </button>
              );
            })}
          </div>

          {projects.length > 0 && activeNode !== "catalog_manager" && (
            <div className="flex items-center gap-1.5 text-xs">
              <span className="text-[10px] uppercase tracking-wider text-zinc-500">Reel:</span>
              <select
                value={selectedProjectId || ""}
                onChange={(e) => void onSelectProject(e.target.value)}
                className="rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1 text-xs text-zinc-200"
              >
                {projects.map((p) => (
                  <option key={p.project_id} value={p.project_id}>
                    {p.project_id.replace(/_/g, " ")} ({(p.window_start_ms / 1000).toFixed(0)}s–{(p.window_end_ms / 1000).toFixed(0)}s)
                  </option>
                ))}
              </select>
            </div>
          )}
        </div>
      </div>
      )}

      {/* UNIFIED CAPTAIN HEADER BANNER (Nodes 1..8) */}
      {activeNode !== "catalog_manager" && (
        <div className="rounded-2xl border border-zinc-800 bg-zinc-900/50 px-5 py-4 flex flex-wrap items-center justify-between gap-4">
          <div className="space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              <span className="rounded-md bg-amber-400/20 border border-amber-400/35 px-2 py-0.5 font-mono text-[10px] font-bold text-amber-200">
                NODE {NODE_WORKSPACES.find((n) => n.id === activeNode)?.num}
              </span>
              <h2 className="text-base font-bold text-zinc-100">
                {activeCaptain?.title || NODE_WORKSPACES.find((n) => n.id === activeNode)?.label}
              </h2>
              {activeCaptain && (
                <span className="rounded-full border border-zinc-700 bg-zinc-950 px-2 py-0.5 text-[10px] uppercase font-mono text-zinc-400">
                  {activeCaptain.node_kind}
                </span>
              )}
              {evNode?.receipt && (
                <span className="rounded-full bg-emerald-500/15 border border-emerald-500/30 px-2 py-0.5 text-[10px] font-mono text-emerald-300">
                  QC {evNode.receipt.score.toFixed(1)}/10 · {evNode.receipt.status}
                </span>
              )}
            </div>
            <p className="text-xs text-zinc-400">
              {activeCaptain?.owns || "Dedicated Node Captain workspace, catalog, rules, and live outputs."}
            </p>
          </div>
          {activeCaptain && (
            <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono">
              <span className="rounded-lg border border-zinc-800 bg-zinc-950 px-2.5 py-1 text-zinc-300">
                Engine: <span className="text-amber-300">{activeCaptain.primary_engine}</span>
              </span>
              <span className="rounded-lg border border-zinc-800 bg-zinc-950 px-2.5 py-1 text-zinc-300">
                Critic: <span className="text-cyan-300">{activeCaptain.critic_model}</span>
              </span>
              <span className="rounded-lg border border-zinc-800 bg-zinc-950 px-2.5 py-1 text-zinc-300">
                Rules: <span className="text-emerald-300">{activeCaptain.active_rules_count}</span>
              </span>
            </div>
          )}
        </div>
      )}

      {/* ==================== NODE 0: CATALOG & TAKES ==================== */}
      {activeNode === "catalog_manager" && (
        <CatalogueTab songs={songs} footage={footage} onRefresh={onRefreshAll} />
      )}

      {/* ==================== NODE 1: SONG INTEL & SYNC ==================== */}
      {activeNode === "sync_audio" && (
        <div className="space-y-5">
          <div className="rounded-2xl border border-zinc-800 bg-zinc-900/55 p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2.5">
                <span className="text-xs font-bold text-zinc-300">Track:</span>
                <select
                  value={selectedSongId}
                  onChange={(e) => setSelectedSongId(e.target.value)}
                  className="rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs text-zinc-100"
                >
                  {songs.map((s) => (
                    <option key={s.song_id} value={s.song_id}>
                      {s.title} ({s.artist})
                    </option>
                  ))}
                </select>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <label className="inline-flex items-center gap-1.5 rounded-xl border border-zinc-800 bg-zinc-950 px-3 py-1.5 text-[11px] text-zinc-300 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={acousticOnly}
                    onChange={(e) => setAcousticOnly(e.target.checked)}
                    className="accent-amber-400"
                  />
                  <Shield className="h-3.5 w-3.5 text-emerald-400" />
                  Acoustic-Only (100% Local DSP)
                </label>
                <button
                  type="button"
                  disabled={loadingDrama || !selectedSongId}
                  onClick={() => void handleRunSongIntel()}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-amber-400 px-4 py-1.5 text-xs font-bold text-zinc-950 hover:bg-amber-300 disabled:opacity-40"
                >
                  {loadingDrama ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <RefreshCw className="h-3.5 w-3.5" />}
                  {dramaMap ? "Refresh Song Intel" : "Analyze Track"}
                </button>
              </div>
            </div>

            {dramaMap ? (
              <div className="space-y-4">
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                  <div className="rounded-xl border border-zinc-800 bg-zinc-950/70 p-3">
                    <div className="text-[10px] uppercase text-zinc-500">Tempo</div>
                    <div className="text-lg font-black text-amber-300 font-mono">{dramaMap.bpm.toFixed(1)} BPM</div>
                  </div>
                  <div className="rounded-xl border border-zinc-800 bg-zinc-950/70 p-3">
                    <div className="text-[10px] uppercase text-zinc-500">Snare Hits Detected</div>
                    <div className="text-lg font-black text-zinc-100 font-mono">{dramaMap.snare_timestamps_ms.length}</div>
                  </div>
                  <div className="rounded-xl border border-zinc-800 bg-zinc-950/70 p-3">
                    <div className="text-[10px] uppercase text-zinc-500">Beat Dropouts</div>
                    <div className="text-lg font-black text-cyan-300 font-mono">{dramaMap.beat_dropouts.length}</div>
                  </div>
                  <div className="rounded-xl border border-zinc-800 bg-zinc-950/70 p-3">
                    <div className="text-[10px] uppercase text-zinc-500">Editorial Phrases</div>
                    <div className="text-lg font-black text-emerald-300 font-mono">{dramaMap.phrases.length}</div>
                  </div>
                </div>

                <div className="rounded-xl border border-cyan-500/25 bg-cyan-950/15 p-3.5 text-xs text-zinc-300">
                  <strong className="text-cyan-200">Song Anatomy Summary ({dramaMap.privacy_mode}):</strong>{" "}
                  {dramaMap.drama_summary}
                </div>

                {dramaMap.beat_dropouts.length > 0 && (
                  <div className="space-y-2">
                    <div className="text-xs font-bold uppercase tracking-wider text-zinc-400">
                      Detected Beat Dropouts (Hero Hold Moments)
                    </div>
                    <div className="flex flex-wrap gap-1.5">
                      {dramaMap.beat_dropouts.map((d, idx) => (
                        <span
                          key={idx}
                          className="rounded-lg border border-cyan-500/30 bg-cyan-500/10 px-2.5 py-1 font-mono text-[11px] text-cyan-200"
                        >
                          {(d.start_ms / 1000).toFixed(1)}s–{(d.end_ms / 1000).toFixed(1)}s ({d.note || "beat dropout"})
                        </span>
                      ))}
                    </div>
                  </div>
                )}

                <div className="space-y-2">
                  <div className="text-xs font-bold uppercase tracking-wider text-zinc-400">
                    Editorial Caption &amp; Rhythm Phrases (First 30)
                  </div>
                  <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-2 max-h-96 overflow-y-auto pr-1">
                    {dramaMap.phrases.slice(0, 30).map((ph) => (
                      <div
                        key={ph.phrase_id}
                        className={`rounded-xl border p-2.5 text-xs space-y-1 ${
                          ph.display_mode === "solo_impact"
                            ? "border-amber-400/50 bg-amber-400/10"
                            : "border-zinc-800 bg-zinc-950/75"
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2 font-mono text-[10px]">
                          <span className="text-zinc-400">
                            {(ph.start_ms / 1000).toFixed(1)}s–{(ph.end_ms / 1000).toFixed(1)}s
                          </span>
                          <span
                            className={`rounded px-1.5 py-0.5 uppercase ${
                              ph.display_mode === "solo_impact"
                                ? "bg-amber-400 text-zinc-950 font-bold"
                                : ph.display_mode === "tight_pair"
                                  ? "bg-cyan-500/20 text-cyan-200"
                                  : "bg-zinc-800 text-zinc-400"
                            }`}
                          >
                            {ph.display_mode}
                          </span>
                        </div>
                        <div className="font-semibold text-zinc-100">{ph.text}</div>
                        <div className="flex flex-wrap gap-1 text-[10px] text-zinc-400">
                          {ph.is_punchline && <span className="text-amber-300">punchline</span>}
                          {ph.is_beat_dropout && <span className="text-cyan-300">beat dropout</span>}
                          {ph.safe_for_broll_cutaway && <span className="text-emerald-300">safe cutaway</span>}
                          {ph.visual_imagery_cues.slice(0, 2).map((cue, idx) => (
                            <span key={idx} className="text-zinc-500">#{cue}</span>
                          ))}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            ) : (
              <div className="rounded-xl border border-dashed border-zinc-800 p-8 text-center text-xs text-zinc-400">
                No Song Drama Map computed yet for this track. Click <strong>Analyze Track</strong> to map BPM, snares, beat dropouts, and solo 1-word punchlines.
              </div>
            )}
          </div>
          <CaptainRulesPanel
            rules={nodeRules}
            evidenceUrls={evNode?.receipt?.evidence_urls}
            onOpenEvidence={onOpenEvidence}
          />
        </div>
      )}

      {/* ==================== NODE 2: BASE TAKE ==================== */}
      {activeNode === "base_take" && (
        <div className="space-y-5">
          {/* B-Roll Handoff Markers Timeline */}
          <div className="rounded-2xl border border-zinc-800 bg-zinc-900/55 p-5 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-bold text-zinc-100">
                  B-Roll Handoff Markers ({handoffMarkers.length} windows passed to Node 5 Creative Edit)
                </h3>
                <p className="text-xs text-zinc-400">
                  Tells the Editor Captain where it&apos;s safe to cut away vs where Tex&apos;s face MUST stay locked on screen.
                </p>
              </div>
              <div className="flex items-center gap-2 text-[10px] font-mono">
                <span className="rounded bg-emerald-500/15 border border-emerald-500/30 px-2 py-0.5 text-emerald-300">
                  Safe Cutaway
                </span>
                <span className="rounded bg-amber-400/15 border border-amber-400/30 px-2 py-0.5 text-amber-200">
                  Punchline Hold Face
                </span>
                <span className="rounded bg-cyan-500/15 border border-cyan-500/30 px-2 py-0.5 text-cyan-200">
                  Beat Dropout Hero
                </span>
              </div>
            </div>
            {handoffMarkers.length > 0 ? (
              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-2">
                {handoffMarkers.map((m) => (
                  <div
                    key={m.marker_id}
                    className={`rounded-xl border p-2.5 text-xs space-y-1 ${
                      m.kind === "safe_broll_cutaway"
                        ? "border-emerald-500/30 bg-emerald-950/20"
                        : m.kind === "beat_dropout_hero"
                          ? "border-cyan-500/35 bg-cyan-950/20"
                          : "border-amber-400/30 bg-amber-950/15"
                    }`}
                  >
                    <div className="flex items-center justify-between font-mono text-[10px]">
                      <span className="text-zinc-300">
                        {(m.start_ms / 1000).toFixed(1)}s–{(m.end_ms / 1000).toFixed(1)}s
                      </span>
                      <span className="uppercase text-zinc-400">{m.kind.replace(/_/g, " ")}</span>
                    </div>
                    <div className="text-zinc-200 font-medium truncate">{m.lyric_context || m.reason}</div>
                  </div>
                ))}
              </div>
            ) : (
              <p className="text-xs text-zinc-500">Select a reel project to view its B-Roll Handoff Markers.</p>
            )}
          </div>

          {/* Candidate Base Takes Inline Video Gallery */}
          <div className="rounded-2xl border border-zinc-800 bg-zinc-900/55 p-5 space-y-3">
            <h3 className="text-sm font-bold text-zinc-100">
              Ranked Single-Take Candidates ({activeS3?.decision_trail?.considered_options?.length ?? 0})
            </h3>
            <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
              {(activeS3?.decision_trail?.considered_options || []).map((opt) => {
                const clip = opt.clip_id ? footageById.get(opt.clip_id) : undefined;
                const fname = String(opt.params?.filename || clip?.filename || opt.label);
                const isActive = opt.clip_id === recipe?.clip_id || opt.selected;
                const vid = clip?.video_url || "";
                const poster = clip?.keyframe_urls?.[0] || clip?.storyboard_url || null;
                return (
                  <InlineVideoCard
                    key={opt.option_id}
                    clipId={opt.clip_id || opt.option_id}
                    title={fname}
                    subtitle={opt.label}
                    posterUrl={poster}
                    videoUrl={vid}
                    badgeText={isActive ? "ACTIVE TAKE" : "CANDIDATE"}
                    badgeTone={isActive ? "amber" : "zinc"}
                    score={opt.score}
                    lipSyncScore={typeof opt.params?.lip_sync_score === "number" ? opt.params.lip_sync_score : clip?.overall_lip_sync_score}
                    rationale={opt.rationale}
                    isSelected={isActive}
                    promoteLabel="Swap Base Take"
                    onPromote={
                      !isActive && opt.clip_id && !busy
                        ? () =>
                            void onCompose(
                              { clip_id: opt.clip_id },
                              `Swapping Base Take to ${fname} (Set, Color & Captions frozen)...`
                            )
                        : undefined
                    }
                  />
                );
              })}
            </div>
          </div>

          <CaptainRulesPanel
            rules={nodeRules}
            evidenceUrls={evNode?.receipt?.evidence_urls}
            onOpenEvidence={onOpenEvidence}
          />
        </div>
      )}

      {/* ==================== NODE 3: 3D WORLD (BLENDER) ==================== */}
      {activeNode === "3d_set_world" && (
        <div className="space-y-5">
          <div className="rounded-2xl border border-zinc-800 bg-zinc-900/55 p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-bold text-zinc-100">
                  Blender 5.3 Procedural 3D Cinema Sets ({sets3D.length})
                </h3>
                <p className="text-xs text-zinc-400">
                  Locked to 0° architectural lens shift (vertical columns stay razor-straight behind Tex) with continuous 30s slow camera/light motion.
                </p>
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
              {sets3D.map((s) => {
                const thumb = mediaUrl(s.preview_url);
                return (
                  <div
                    key={s.set_id}
                    className={`rounded-2xl border overflow-hidden flex flex-col justify-between ${
                      s.active ? "border-amber-400 bg-amber-400/10" : "border-zinc-800 bg-zinc-950/75"
                    }`}
                  >
                    {thumb && (
                      <img src={thumb} alt={s.label} className="w-full h-56 object-cover bg-black" />
                    )}
                    <div className="p-3.5 space-y-2">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-bold text-zinc-100">{s.label}</span>
                        {s.cached_video && (
                          <span className="inline-flex items-center gap-0.5 text-[10px] text-emerald-300 font-mono">
                            <Zap className="h-3 w-3" /> Cached
                          </span>
                        )}
                      </div>
                      <p className="text-[11px] text-zinc-400 line-clamp-2">{s.description}</p>
                      <button
                        type="button"
                        disabled={busy || s.active}
                        onClick={() =>
                          void onCompose(
                            { set_id: s.set_id },
                            `Compositing ${recipe?.clip_filename || "take"} into 3D world ${s.label}...`
                          )
                        }
                        className={`w-full rounded-xl py-1.5 text-xs font-semibold transition ${
                          s.active
                            ? "bg-amber-400 text-zinc-950"
                            : "border border-zinc-700 bg-zinc-900 text-zinc-200 hover:border-amber-400"
                        }`}
                      >
                        {s.active ? "Active 3D World" : "Apply 3D World to Reel"}
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>

            {/* Build New 3D World Form */}
            <form
              onSubmit={(e) => void handleCreateSet("3d", e)}
              className="rounded-xl border border-zinc-800 bg-zinc-950/70 p-4 flex flex-col sm:flex-row gap-2.5"
            >
              <input
                type="text"
                value={new3DLabel}
                onChange={(e) => setNew3DLabel(e.target.value)}
                placeholder="3D Set Name (e.g. Brutalist Rain Courtyard)"
                className="sm:w-56 rounded-xl border border-zinc-700 bg-zinc-900 px-3 py-2 text-xs text-zinc-100"
              />
              <input
                type="text"
                value={new3DPrompt}
                onChange={(e) => setNew3DPrompt(e.target.value)}
                placeholder="Describe architecture, lighting shafts, practical fixtures..."
                className="flex-1 rounded-xl border border-zinc-700 bg-zinc-900 px-3 py-2 text-xs text-zinc-100"
              />
              <button
                type="submit"
                disabled={busy || !new3DLabel.trim() || !new3DPrompt.trim()}
                className="inline-flex items-center justify-center gap-1.5 rounded-xl bg-amber-400 px-4 py-2 text-xs font-bold text-zinc-950 hover:bg-amber-300 disabled:opacity-40"
              >
                {genBusy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Sparkles className="h-3.5 w-3.5" />}
                Render New 3D Set
              </button>
            </form>
          </div>

          <CaptainRulesPanel
            rules={nodeRules}
            evidenceUrls={evNode?.receipt?.evidence_urls}
            onOpenEvidence={onOpenEvidence}
          />
        </div>
      )}

      {/* ==================== NODE 4: SET & MATTE ==================== */}
      {activeNode === "set_matte" && (
        <div className="space-y-5">
          <div className="rounded-2xl border border-zinc-800 bg-zinc-900/55 p-5 space-y-4">
            <h3 className="text-sm font-bold text-zinc-100">
              All Composited Sets &amp; Green-Screen Mattes ({nodePreviews?.set_options.length ?? 0})
            </h3>
            <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-3.5">
              {(nodePreviews?.set_options || []).map((s) => {
                const thumb = mediaUrl(s.preview_url);
                return (
                  <button
                    key={s.set_id}
                    type="button"
                    disabled={busy}
                    onClick={() => {
                      if (!s.active) {
                        void onCompose(
                          { set_id: s.set_id },
                          `Compositing onto ${s.label} (Base Take, Color & Captions frozen)...`
                        );
                      }
                    }}
                    className={`rounded-2xl border overflow-hidden text-left transition disabled:opacity-50 ${
                      s.active
                        ? "border-amber-400 ring-1 ring-amber-400 bg-amber-400/10"
                        : "border-zinc-800 bg-zinc-950/75 hover:border-zinc-600"
                    }`}
                  >
                    {thumb && <img src={thumb} alt={s.label} className="w-full h-48 object-cover bg-black" />}
                    <div className="p-3 space-y-1">
                      <div className="flex items-center justify-between gap-1">
                        <span className="text-xs font-bold text-zinc-100 truncate">{s.label}</span>
                        {s.active ? (
                          <Check className="h-3.5 w-3.5 text-amber-400 shrink-0" />
                        ) : s.cached_video ? (
                          <Zap className="h-3 w-3 text-emerald-400 shrink-0" />
                        ) : null}
                      </div>
                      <p className="text-[10px] text-zinc-400 line-clamp-2">{s.description}</p>
                    </div>
                  </button>
                );
              })}
            </div>

            <form
              onSubmit={(e) => void handleCreateSet("2d", e)}
              className="rounded-xl border border-zinc-800 bg-zinc-950/70 p-4 flex flex-col sm:flex-row gap-2.5"
            >
              <input
                type="text"
                value={new2DLabel}
                onChange={(e) => setNew2DLabel(e.target.value)}
                placeholder="New 2D Set Name (e.g. Rainy Soho Alley)"
                className="sm:w-56 rounded-xl border border-zinc-700 bg-zinc-900 px-3 py-2 text-xs text-zinc-100"
              />
              <input
                type="text"
                value={new2DPrompt}
                onChange={(e) => setNew2DPrompt(e.target.value)}
                placeholder="Prompt for Imagen 2D background plate..."
                className="flex-1 rounded-xl border border-zinc-700 bg-zinc-900 px-3 py-2 text-xs text-zinc-100"
              />
              <button
                type="submit"
                disabled={busy || !new2DLabel.trim() || !new2DPrompt.trim()}
                className="inline-flex items-center justify-center gap-1.5 rounded-xl bg-amber-400 px-4 py-2 text-xs font-bold text-zinc-950 hover:bg-amber-300 disabled:opacity-40"
              >
                {genBusy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Sparkles className="h-3.5 w-3.5" />}
                Generate 2D Plate
              </button>
            </form>
          </div>

          <CaptainRulesPanel
            rules={nodeRules}
            evidenceUrls={evNode?.receipt?.evidence_urls}
            onOpenEvidence={onOpenEvidence}
          />
        </div>
      )}

      {/* ==================== NODE 5: CREATIVE EDIT (FLAGSHIP CONCEPT CATALOG) ==================== */}
      {activeNode === "creative_edit" && selectedProjectId && (
        <div className="space-y-5">
          <CreativeEditTab
            projectId={selectedProjectId}
            activeEffectId={String(activeFinal?.params?.effect_id || "none")}
            composingLabel={composingLabel}
            onApplyCameraEffect={onApplyCameraEffect}
            onRefreshProject={onRefreshProject}
            onOpenBrain={onOpenBrain}
          />
          <CaptainRulesPanel
            rules={nodeRules}
            evidenceUrls={evNode?.receipt?.evidence_urls}
            onOpenEvidence={onOpenEvidence}
          />
        </div>
      )}

      {/* ==================== NODE 6: VFX FOUNDRY (HOLLYWOOD LAYER STACK) ==================== */}
      {activeNode === "vfx_foundry" && selectedProjectId && (
        <div className="space-y-5">
          <VfxFoundryTab projectId={selectedProjectId} />
          <CaptainRulesPanel
            rules={nodeRules}
            evidenceUrls={evNode?.receipt?.evidence_urls}
            onOpenEvidence={onOpenEvidence}
          />
        </div>
      )}

      {/* ==================== NODE 7: COLOR GRADE ==================== */}
      {activeNode === "color_grade" && (
        <div className="space-y-5">
          <div className="rounded-2xl border border-zinc-800 bg-zinc-900/55 p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-sm font-bold text-zinc-100">
                French 35mm Cinema DI Looks ({nodePreviews?.color_options.length ?? 0})
              </h3>
              <span className="text-[11px] text-zinc-400">
                Includes Luma Toe Lift (&lt;0.11 protection) + post-saturation Skin-Tone Clamp
              </span>
            </div>

            <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-3.5">
              {(nodePreviews?.color_options || []).map((c) => {
                const thumb = mediaUrl(c.preview_url);
                return (
                  <div
                    key={c.preset_name}
                    className={`rounded-2xl border overflow-hidden flex flex-col justify-between ${
                      c.active
                        ? "border-amber-400 ring-1 ring-amber-400 bg-amber-400/10"
                        : "border-zinc-800 bg-zinc-950/75"
                    }`}
                  >
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => {
                        if (!c.active) {
                          void onCompose(
                            { color_preset: c.preset_name },
                            `Applying ${c.label} (Base Take, Set & Captions frozen)...`
                          );
                        }
                      }}
                      className="text-left"
                    >
                      {thumb && <img src={thumb} alt={c.label} className="w-full h-48 object-cover bg-black" />}
                      <div className="p-3 space-y-1">
                        <div className="flex items-center justify-between gap-1">
                          <span className="text-xs font-bold text-zinc-100 truncate">{c.label}</span>
                          {c.active ? (
                            <Check className="h-3.5 w-3.5 text-amber-400 shrink-0" />
                          ) : c.cached_video ? (
                            <Zap className="h-3 w-3 text-emerald-400 shrink-0" />
                          ) : null}
                        </div>
                        <p className="text-[10px] text-zinc-400 line-clamp-2">{c.description}</p>
                      </div>
                    </button>
                    <div className="px-3 pb-3 flex items-center gap-1.5">
                      <a
                        href={api.lutDownloadUrl(c.preset_name, "rec709")}
                        className="flex-1 text-center rounded-lg border border-zinc-800 bg-zinc-900 py-1 text-[10px] font-mono text-zinc-300 hover:border-amber-400"
                      >
                        Rec.709 .cube
                      </a>
                      <a
                        href={api.lutDownloadUrl(c.preset_name, "slog3")}
                        className="flex-1 text-center rounded-lg border border-zinc-800 bg-zinc-900 py-1 text-[10px] font-mono text-zinc-300 hover:border-amber-400"
                      >
                        S-Log3 .cube
                      </a>
                    </div>
                  </div>
                );
              })}
            </div>

            {/* Iterate Grade + Save House LUT */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-3 pt-2 border-t border-zinc-800">
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  if (!customColorNote.trim()) return;
                  const note = customColorNote.trim();
                  setCustomColorNote("");
                  void onCompose(
                    { color_preset: recipe?.color_preset || "french_nocturne_35mm", color_mood_note: note },
                    `Iterating color grade with "${note}"...`
                  );
                }}
                className="flex gap-2"
              >
                <input
                  type="text"
                  value={customColorNote}
                  onChange={(e) => setCustomColorNote(e.target.value)}
                  placeholder='Direct Colorist (e.g. "Warmer highlights, richer teal shadows, softer blacks")'
                  className="flex-1 rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2 text-xs text-zinc-100"
                />
                <button
                  type="submit"
                  disabled={busy || !customColorNote.trim()}
                  className="rounded-xl bg-amber-400 px-4 py-2 text-xs font-bold text-zinc-950 hover:bg-amber-300 disabled:opacity-40"
                >
                  Iterate Look
                </button>
              </form>

              <form onSubmit={(e) => void handleSaveLook(e)} className="flex gap-2">
                <input
                  type="text"
                  value={saveLookName}
                  onChange={(e) => setSaveLookName(e.target.value)}
                  placeholder="Save current grade as permanent House LUT..."
                  className="flex-1 rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2 text-xs text-zinc-100"
                />
                <button
                  type="submit"
                  disabled={busy || !saveLookName.trim()}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-500/40 bg-emerald-500/15 px-4 py-2 text-xs font-semibold text-emerald-200 hover:bg-emerald-500/25 disabled:opacity-40"
                >
                  <BookmarkPlus className="h-3.5 w-3.5" /> Save Look
                </button>
              </form>
            </div>

            {(brain?.saved_looks || []).length > 0 && (
              <div className="pt-2 border-t border-zinc-800 space-y-2">
                <div className="text-xs font-bold uppercase tracking-wider text-zinc-400">
                  Saved House Palette ({brain?.saved_looks?.length})
                </div>
                <div className="flex flex-wrap gap-2">
                  {(brain?.saved_looks || []).map((lk) => (
                    <div
                      key={lk.look_id}
                      className="rounded-xl border border-zinc-800 bg-zinc-950 px-3 py-2 text-xs flex items-center gap-3"
                    >
                      <span className="font-semibold text-zinc-100">{lk.name}</span>
                      <a
                        href={api.lutDownloadUrl(lk.look_id, "slog3")}
                        className="font-mono text-[10px] text-amber-300 hover:underline"
                      >
                        S-Log3 .cube
                      </a>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>

          <CaptainRulesPanel
            rules={nodeRules}
            evidenceUrls={evNode?.receipt?.evidence_urls}
            onOpenEvidence={onOpenEvidence}
          />
        </div>
      )}

      {/* ==================== NODE 7: CAPTIONS ==================== */}
      {activeNode === "captions" && (
        <div className="space-y-5">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
            {/* Freedom Charter Specimen */}
            <div className="lg:col-span-5 rounded-2xl border border-zinc-800 bg-zinc-900/55 p-5 space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-bold text-zinc-100">OCC Freedom Charter v2 Typography</h3>
                <a
                  href={api.freedomCharterFontUrl()}
                  className="inline-flex items-center gap-1 rounded-lg border border-amber-400/40 bg-amber-400/15 px-2.5 py-1 text-[11px] font-semibold text-amber-200 hover:bg-amber-400/25"
                >
                  <Download className="h-3 w-3" /> .TTF
                </a>
              </div>
              <img
                src={api.freedomCharterSpecimenUrl()}
                alt="Freedom Charter Font Specimen"
                className="w-full rounded-xl border border-zinc-800 bg-black object-contain"
              />
              <p className="text-[11px] text-zinc-400">
                Includes 3 handwritten glyph variants per vowel/consonant, normalized ink stroke weights, cut-aware −80ms lead clamp, and dynamic background contrast scaling.
              </p>
            </div>

            {/* Caption Styles Gallery */}
            <div className="lg:col-span-7 rounded-2xl border border-zinc-800 bg-zinc-900/55 p-5 space-y-3">
              <h3 className="text-sm font-bold text-zinc-100">
                Caption Style Options ({nodePreviews?.caption_options.length ?? 0})
              </h3>
              <div className="grid grid-cols-2 gap-3">
                {(nodePreviews?.caption_options || []).map((cap) => {
                  const thumb = mediaUrl(cap.preview_url);
                  return (
                    <button
                      key={cap.style_key}
                      type="button"
                      disabled={busy}
                      onClick={() => {
                        if (!cap.active) {
                          void onCompose(
                            { caption_style: cap.caption_style, burn_captions: cap.burn_captions },
                            `Applying caption style ${cap.label}...`
                          );
                        }
                      }}
                      className={`rounded-2xl border overflow-hidden text-left transition ${
                        cap.active
                          ? "border-amber-400 ring-1 ring-amber-400 bg-amber-400/10"
                          : "border-zinc-800 bg-zinc-950/75 hover:border-zinc-600"
                      }`}
                    >
                      {thumb && <img src={thumb} alt={cap.label} className="w-full h-40 object-cover object-bottom bg-black" />}
                      <div className="p-2.5 flex items-center justify-between gap-1">
                        <span className="text-xs font-bold text-zinc-100 truncate">{cap.label}</span>
                        {cap.active && <Check className="h-3.5 w-3.5 text-amber-400 shrink-0" />}
                      </div>
                    </button>
                  );
                })}
              </div>

              {/* Song Intel Phrasing Preview for this Reel */}
              {reelPhrases.length > 0 && (
                <div className="pt-2 border-t border-zinc-800 space-y-2">
                  <div className="text-[11px] font-bold uppercase tracking-wider text-zinc-400">
                    Active Reel Song-Intel Caption Cues ({reelPhrases.length})
                  </div>
                  <div className="flex flex-wrap gap-1.5 max-h-36 overflow-y-auto">
                    {reelPhrases.map((p) => (
                      <span
                        key={p.phrase_id}
                        className={`rounded-lg border px-2 py-0.5 text-[11px] ${
                          p.display_mode === "solo_impact"
                            ? "border-amber-400/50 bg-amber-400/15 text-amber-200 font-bold"
                            : "border-zinc-800 bg-zinc-950 text-zinc-300"
                        }`}
                      >
                        {p.text}
                      </span>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>

          <CaptainRulesPanel
            rules={nodeRules}
            evidenceUrls={evNode?.receipt?.evidence_urls}
            onOpenEvidence={onOpenEvidence}
          />
        </div>
      )}

      {/* ==================== NODE 8: FINAL MASTER ==================== */}
      {activeNode === "final_composite" && (
        <div className="space-y-5">
          <div className="rounded-2xl border border-zinc-800 bg-zinc-900/55 p-5 grid grid-cols-1 lg:grid-cols-12 gap-5">
            <div className="lg:col-span-5 space-y-3">
              <div className="text-xs font-bold uppercase tracking-wider text-zinc-400">Active Final Master Preview</div>
              {mediaUrl(activeFinal?.preview_url) ? (
                <video
                  src={mediaUrl(activeFinal?.preview_url) || undefined}
                  controls
                  playsInline
                  className="w-full max-h-[440px] rounded-xl border border-zinc-800 bg-black object-contain"
                />
              ) : (
                <div className="rounded-xl border border-dashed border-zinc-800 p-12 text-center text-xs text-zinc-500">
                  No final master preview available.
                </div>
              )}
            </div>

            <div className="lg:col-span-7 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h3 className="text-sm font-bold text-zinc-100">Master Verification &amp; Release Export</h3>
                  <p className="text-xs text-zinc-400">
                    -14 LUFS loudness normalization, temporal continuity audit, and full-res 1080×1920 master export.
                  </p>
                </div>
                <button
                  type="button"
                  disabled={exporting1080p}
                  onClick={() => void onExport1080p()}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-400 px-4 py-2 text-xs font-bold text-zinc-950 hover:bg-emerald-300 disabled:opacity-40"
                >
                  {exporting1080p ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Download className="h-3.5 w-3.5" />}
                  {exporting1080p ? "Rendering 1080p..." : "Export 1080p Master"}
                </button>
              </div>

              {dagEvidence && (
                <div className="rounded-xl border border-zinc-800 bg-zinc-950/75 p-4 space-y-2 text-xs">
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-zinc-200">
                      Overall DAG Score: {dagEvidence.active_manifest.overall_score.toFixed(1)}/10
                    </span>
                    <span
                      className={`rounded-full px-2 py-0.5 text-[10px] font-mono ${
                        dagEvidence.active_manifest.overall_passed
                          ? "bg-emerald-500/15 text-emerald-300"
                          : "bg-red-500/15 text-red-300"
                      }`}
                    >
                      {dagEvidence.active_manifest.overall_passed ? "PASSED" : "NEEDS REVIEW"}
                    </span>
                  </div>
                  <p className="text-zinc-400">{dagEvidence.active_manifest.overall_summary}</p>
                  {dagEvidence.active_manifest.cross_node_constraints.length > 0 && (
                    <div className="pt-2 border-t border-zinc-800 space-y-1">
                      <div className="text-[10px] font-bold uppercase text-amber-300">
                        Cross-Node Constraints Applied ({dagEvidence.active_manifest.cross_node_constraints.length})
                      </div>
                      {dagEvidence.active_manifest.cross_node_constraints.map((c) => (
                        <div key={c.constraint_id} className="text-[11px] text-zinc-300">
                          <span className="font-mono text-zinc-500">
                            {c.from_node} → {c.to_node}:
                          </span>{" "}
                          {c.directive}
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>

          <CaptainRulesPanel
            rules={nodeRules}
            evidenceUrls={evNode?.receipt?.evidence_urls}
            onOpenEvidence={onOpenEvidence}
          />
        </div>
      )}
    </div>
  );
}
