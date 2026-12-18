"use client";

import React, { useMemo, useState } from "react";
import {
  Music,
  Film,
  Trophy,
  Plus,
  Search,
  Trash2,
  ChevronDown,
  ChevronRight,
  Sparkles,
  Cloud,
  X,
  Grid2x2,
  Loader2,
} from "lucide-react";
import {
  api,
  CatalogSearchResponse,
  FootageItem,
  mediaUrl,
  PassageShortlist,
  SongManifest,
} from "@/lib/api";
import { InlineVideoCard } from "@/components/InlineVideoCard";

interface CatalogueTabProps {
  songs: SongManifest[];
  footage: FootageItem[];
  onRefresh: () => Promise<void>;
}

const ROLE_LABELS: Record<string, string> = {
  performance_lipsync: "Performance",
  b_roll_subject: "B-Roll Subject",
  b_roll_environment: "Environment",
  texture_surface: "Texture / Surface",
  driving_vehicle: "Driving",
  drone_aerial: "Drone / Aerial",
  cctv_surveillance: "CCTV",
  walking_tracking: "Walking / Tracking",
  bts_chatter: "BTS / Chatter",
  post_production_asset: "Post-Prod Asset",
  junk_unusable: "Junk",
};

const QUICK_PROMPTS = [
  "Nighttime clips that look gritty like The Wire — brick walls, flats, or urban movement",
  "People or subjects walking through streets with handheld energy",
  "Raw textures, buildings, or environment B-roll for fast flicker cuts",
  "Clean studio or location performance takes",
];

function formatRole(role?: string | null): string {
  if (!role) return "B-Roll";
  return ROLE_LABELS[role] || role.replace(/_/g, " ");
}

function ClipRichDetails({ clip }: { clip: FootageItem }) {
  const [showBoard, setShowBoard] = useState(false);
  const cp = clip.catalog_profile;
  if (!cp) return null;

  const boardSrc = mediaUrl(clip.storyboard_url);

  return (
    <div className="space-y-2 pt-1">
      <div className="flex flex-wrap gap-1">
        <span className="rounded-md bg-zinc-800 px-1.5 py-0.5 text-[10px] font-medium text-amber-300">
          {cp.time_of_day.replace(/_/g, " ")}
        </span>
        <span className="rounded-md bg-zinc-800 px-1.5 py-0.5 text-[10px] text-zinc-300">
          {cp.camera_motion} · {cp.motion_intensity}
        </span>
        <span className="rounded-md bg-zinc-800 px-1.5 py-0.5 text-[10px] text-zinc-300">
          {cp.shot_scale}
        </span>
        {cp.duplicate_uris.length > 0 && (
          <span className="rounded-md bg-emerald-500/15 border border-emerald-500/30 px-1.5 py-0.5 text-[10px] text-emerald-300">
            {cp.duplicate_uris.length + 1}x deduped
          </span>
        )}
      </div>

      {cp.visual_elements.length > 0 && (
        <div className="flex flex-wrap gap-1">
          {cp.visual_elements.slice(0, 6).map((el) => (
            <span
              key={el}
              className="rounded-md border border-zinc-800 bg-zinc-950 px-1.5 py-0.5 text-[10px] text-zinc-300"
            >
              {el.replace(/_/g, " ")}
            </span>
          ))}
        </div>
      )}

      {cp.vibe_references.length > 0 && (
        <div className="text-[10px] text-zinc-400">
          Vibe anchors:{" "}
          <span className="text-zinc-200">{cp.vibe_references.slice(0, 4).join(" · ")}</span>
        </div>
      )}

      {cp.source_folder_hints.length > 0 && (
        <div className="text-[10px] text-zinc-500 truncate">
          Folders: {cp.source_folder_hints.join(", ")}
        </div>
      )}

      {boardSrc && (
        <div>
          <button
            type="button"
            onClick={() => setShowBoard((v) => !v)}
            className="inline-flex items-center gap-1 text-[10px] text-amber-300 hover:text-amber-200 transition"
          >
            <Grid2x2 className="h-3 w-3" />
            {showBoard ? "Hide 6-frame storyboard" : "View 6-frame storyboard"}
          </button>
          {showBoard && (
            <img
              src={boardSrc}
              alt={`${clip.filename} 6-frame storyboard`}
              className="mt-1.5 w-full rounded-lg border border-zinc-800"
            />
          )}
        </div>
      )}
    </div>
  );
}

export function CatalogueTab({ songs, footage, onRefresh }: CatalogueTabProps) {
  const [selectedSongId, setSelectedSongId] = useState<string>(
    songs.find((s) => s.title.toLowerCase().includes("little history"))?.song_id ||
      songs[0]?.song_id ||
      ""
  );
  const [newWinLabel, setNewWinLabel] = useState("");
  const [newWinSpec, setNewWinSpec] = useState("");
  const [shortlist, setShortlist] = useState<PassageShortlist | null>(null);
  const [showBinnedShortlist, setShowBinnedShortlist] = useState(false);
  const [busy, setBusy] = useState(false);
  const [hygieneMsg, setHygieneMsg] = useState<string | null>(null);

  // Brainy Catalog Manager semantic search state
  const [briefQuery, setBriefQuery] = useState("");
  const [searching, setSearching] = useState(false);
  const [searchResult, setSearchResult] = useState<CatalogSearchResponse | null>(null);
  const [searchError, setSearchError] = useState<string | null>(null);

  // Library scope & filters
  const richArchiveCount = useMemo(
    () => footage.filter((f) => f.catalog_profile != null).length,
    [footage]
  );
  const [libraryView, setLibraryView] = useState<"all" | "archive" | "song">(
    richArchiveCount > 0 ? "archive" : "song"
  );
  const [roleFilter, setRoleFilter] = useState<string>("all");
  const [timeFilter, setTimeFilter] = useState<string>("all");
  const [windowFilter, setWindowFilter] = useState<string>("all");
  const [searchQuery, setSearchQuery] = useState<string>("");

  const handleRunBriefSearch = async (queryOverride?: string) => {
    const q = (queryOverride ?? briefQuery).trim();
    if (!q) return;
    if (queryOverride !== undefined) setBriefQuery(queryOverride);
    setSearching(true);
    setSearchError(null);
    try {
      const res = await api.searchCatalog(q, 24);
      setSearchResult(res);
    } catch (err) {
      setSearchError(err instanceof Error ? err.message : "Catalog search failed.");
    } finally {
      setSearching(false);
    }
  };

  const handleCleanJunk = async () => {
    setBusy(true);
    setHygieneMsg(null);
    try {
      const res = await api.cleanJunkClips();
      setHygieneMsg(
        `Cleaned ${res.cleaned_count} short/false-positive match(es) (${res.cleaned_clip_ids.slice(0, 5).join(", ") || "already clean"}).`
      );
      await onRefresh();
    } finally {
      setBusy(false);
    }
  };

  const selectedSong = songs.find((s) => s.song_id === selectedSongId);
  const activeWindowObj = selectedSong?.reel_windows.find((w) => w.label === windowFilter);
  const footageById = useMemo(
    () => new Map(footage.map((f) => [f.clip_id, f])),
    [footage]
  );

  const shortOrUnmatchedCount = footage.filter(
    (f) => !f.sync.matched || f.technical.duration_ms < 5000
  ).length;

  // Dynamic role & time counts for archive / all views
  const availableRoles = useMemo(() => {
    const counts = new Map<string, number>();
    for (const f of footage) {
      if (libraryView === "archive" && !f.catalog_profile) continue;
      const role =
        f.catalog_profile?.content_role ||
        (f.sync.matched ? "performance_lipsync" : "b_roll_environment");
      counts.set(role, (counts.get(role) || 0) + 1);
    }
    return Array.from(counts.entries()).sort((a, b) => b[1] - a[1]);
  }, [footage, libraryView]);

  const availableTimes = useMemo(() => {
    const counts = new Map<string, number>();
    for (const f of footage) {
      const tod = f.catalog_profile?.time_of_day;
      if (tod && tod !== "unknown") {
        counts.set(tod, (counts.get(tod) || 0) + 1);
      }
    }
    return Array.from(counts.entries()).sort((a, b) => b[1] - a[1]);
  }, [footage]);

  const filteredFootage = footage.filter((f) => {
    if (libraryView === "archive" && !f.catalog_profile) {
      return false;
    }

    if (libraryView === "song") {
      if (windowFilter === "unmatched") {
        return !f.sync.matched || f.technical.duration_ms < 5000;
      }
      if (selectedSongId && (!f.sync.matched || f.sync.song_id !== selectedSongId)) {
        return false;
      }
      if (f.technical.duration_ms < 5000) {
        return false;
      }
      if (activeWindowObj) {
        if (f.sync.covered_start_ms === null || f.sync.covered_end_ms === null) {
          return false;
        }
        const winLen = Math.max(activeWindowObj.end_ms - activeWindowObj.start_ms, 1);
        const ovStart = Math.max(activeWindowObj.start_ms, f.sync.covered_start_ms);
        const ovEnd = Math.min(activeWindowObj.end_ms, f.sync.covered_end_ms);
        if (!(ovEnd > ovStart && (ovEnd - ovStart) / winLen >= 0.8)) {
          return false;
        }
      }
    } else {
      if (roleFilter !== "all") {
        const r =
          f.catalog_profile?.content_role ||
          (f.sync.matched ? "performance_lipsync" : "b_roll_environment");
        if (r !== roleFilter) return false;
      }
      if (timeFilter !== "all") {
        if ((f.catalog_profile?.time_of_day || "unknown") !== timeFilter) return false;
      }
    }

    if (searchQuery.trim()) {
      const q = searchQuery.toLowerCase();
      const cp = f.catalog_profile;
      const hay = [
        f.filename,
        f.shoot_id,
        f.performance_vibe || "",
        ...f.summary_tags,
        ...(cp ? cp.visual_elements : []),
        ...(cp ? cp.subjects : []),
        ...(cp ? cp.actions : []),
        ...(cp ? cp.vibe_references : []),
        ...(cp ? cp.source_folder_hints : []),
        cp?.editor_pitch || "",
        cp?.setting || "",
        cp?.time_of_day || "",
      ]
        .join(" ")
        .toLowerCase();
      if (!hay.includes(q)) return false;
    }

    return true;
  });

  const handleAddWindow = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedSongId || !newWinLabel.trim() || !newWinSpec.trim()) return;
    setBusy(true);
    try {
      await api.addReelWindow(selectedSongId, newWinLabel.trim(), newWinSpec.trim());
      setNewWinLabel("");
      setNewWinSpec("");
      await onRefresh();
    } finally {
      setBusy(false);
    }
  };

  const handleComputeShortlist = async (spec: string) => {
    if (!selectedSongId) return;
    setBusy(true);
    try {
      const res = await api.shortlist(selectedSongId, spec);
      setShortlist(res);
      setShowBinnedShortlist(false);
    } finally {
      setBusy(false);
    }
  };

  const handleDeleteClip = async (clip: FootageItem) => {
    await api.deleteFootage(clip.clip_id);
    setSearchResult((prev) =>
      prev
        ? {
            ...prev,
            total_catalog_clips: Math.max(0, prev.total_catalog_clips - 1),
            hits: prev.hits.filter((h) => h.clip_id !== clip.clip_id),
          }
        : null
    );
    await onRefresh();
  };

  const logTakeNote = async (clip: FootageItem, note: string) => {
    await api.submitFeedback({
      project_id: clip.shoot_id,
      stage: "stage2_catalog",
      winner_variant: "single",
      human_note: `[${clip.filename}] ${note}`,
      option_a_params: {
        clip_id: clip.clip_id,
        active_performance_ratio: clip.active_performance_ratio,
        lip_sync: clip.overall_lip_sync_score,
        vibe: clip.performance_vibe,
        content_role: clip.catalog_profile?.content_role,
      },
    });
    await onRefresh();
  };

  const keptShortlist = (shortlist?.ranked_takes || []).filter(
    (t) => t.status === "primary" || t.status === "alternate"
  );
  const binnedShortlist = (shortlist?.ranked_takes || []).filter(
    (t) => t.status !== "primary" && t.status !== "alternate"
  );

  return (
    <div className="space-y-8">
      {/* Brainy Catalog Manager Creative Search Bar */}
      <div className="rounded-2xl border border-amber-500/30 bg-gradient-to-br from-zinc-900/90 via-zinc-900/70 to-amber-950/20 p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="space-y-0.5">
            <div className="flex items-center gap-2 font-semibold text-base text-zinc-100">
              <Sparkles className="h-4 w-4 text-amber-400" />
              Ask the Catalog Manager Agent
              <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 border border-emerald-500/30 px-2 py-0.5 text-[10px] font-medium text-emerald-300">
                <Cloud className="h-3 w-3" /> {richArchiveCount} Cloud-Tagged · {footage.length} Total
              </span>
            </div>
            <p className="text-xs text-zinc-400">
              Describe what you need in plain English (subjects, setting, mood, movement, references) — the agent translates your brief into ranked clips without you scrubbing through raw folders.
            </p>
          </div>
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            void handleRunBriefSearch();
          }}
          className="flex flex-col sm:flex-row gap-2.5"
        >
          <div className="relative flex-1">
            <Search className="h-4 w-4 text-zinc-400 absolute left-3.5 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={briefQuery}
              onChange={(e) => setBriefQuery(e.target.value)}
              placeholder='e.g. "Nighttime clips that look quite hood like The Wire — brick walls, flats, movement"'
              className="w-full rounded-xl border border-zinc-700 bg-zinc-950 pl-10 pr-10 py-2.5 text-sm text-zinc-100 placeholder:text-zinc-500 focus:border-amber-400 focus:outline-none"
            />
            {briefQuery && (
              <button
                type="button"
                onClick={() => {
                  setBriefQuery("");
                  setSearchResult(null);
                  setSearchError(null);
                }}
                className="absolute right-3 top-1/2 -translate-y-1/2 text-zinc-500 hover:text-zinc-200"
              >
                <X className="h-4 w-4" />
              </button>
            )}
          </div>
          <button
            type="submit"
            disabled={searching || !briefQuery.trim()}
            className="inline-flex items-center justify-center gap-2 rounded-xl bg-amber-400 px-5 py-2.5 text-xs font-bold text-zinc-950 hover:bg-amber-300 transition disabled:opacity-40 shrink-0"
          >
            {searching ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Sparkles className="h-3.5 w-3.5" />}
            {searching ? "Matching..." : "Find Clips"}
          </button>
        </form>

        <div className="flex flex-wrap gap-1.5">
          {QUICK_PROMPTS.map((q) => (
            <button
              key={q}
              type="button"
              disabled={searching}
              onClick={() => void handleRunBriefSearch(q)}
              className="rounded-lg border border-zinc-800 bg-zinc-950/70 px-2.5 py-1 text-[11px] text-zinc-300 hover:border-amber-400/50 hover:text-amber-200 transition"
            >
              {q}
            </button>
          ))}
        </div>

        {searchError && (
          <div className="rounded-xl border border-red-500/40 bg-red-500/10 px-4 py-2 text-xs text-red-200">
            {searchError}
          </div>
        )}

        {searchResult && (
          <div className="space-y-4 border-t border-zinc-800 pt-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <div className="text-xs font-semibold text-amber-300">
                  Catalog Manager Picked {searchResult.hits.length} Clip(s) (from {searchResult.total_catalog_clips} indexed)
                </div>
                <p className="text-xs text-zinc-300 mt-0.5">{searchResult.interpreted_brief}</p>
              </div>
              <button
                type="button"
                onClick={() => setSearchResult(null)}
                className="text-xs text-zinc-400 hover:text-zinc-200 inline-flex items-center gap-1"
              >
                <X className="h-3.5 w-3.5" /> Clear results
              </button>
            </div>

            {searchResult.hits.length === 0 ? (
              <p className="text-xs text-zinc-400 py-2">
                No clips strongly matched that brief in the current indexed batch. Try broadening your terms or indexing the full archive!
              </p>
            ) : (
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-5">
                {searchResult.hits.map((hit, idx) => {
                  const clip = hit.clip;
                  const cp = clip.catalog_profile;
                  return (
                    <InlineVideoCard
                      key={`search-${hit.clip_id}`}
                      clipId={clip.clip_id}
                      title={`#${idx + 1} ${clip.filename}`}
                      subtitle={
                        cp
                          ? `${formatRole(cp.content_role)} · ${cp.setting.replace(/_/g, " ")} · ${(clip.technical.duration_ms / 1000).toFixed(1)}s`
                          : `${clip.sync.song_title || clip.shoot_id} · ${(clip.technical.duration_ms / 1000).toFixed(1)}s`
                      }
                      posterUrl={clip.keyframe_urls?.[1] || clip.keyframe_urls?.[0] || null}
                      videoUrl={clip.video_url || `/api/footage/${clip.clip_id}/video`}
                      badgeText={`${hit.relevance_score.toFixed(1)}/10`}
                      badgeTone={hit.relevance_score >= 8 ? "emerald" : "amber"}
                      vibe={cp ? formatRole(cp.content_role) : clip.performance_vibe}
                      lipSyncScore={null}
                      score={null}
                      rationale={hit.why_it_fits}
                      isSelected={idx === 0}
                      onLogNote={(note) => logTakeNote(clip, note)}
                      onDelete={() => handleDeleteClip(clip)}
                      extraDetails={<ClipRichDetails clip={clip} />}
                    />
                  );
                })}
              </div>
            )}

            {searchResult.suggested_followups.length > 0 && (
              <div className="flex flex-wrap items-center gap-2 pt-1">
                <span className="text-[11px] text-zinc-400">Refine search:</span>
                {searchResult.suggested_followups.map((fup) => (
                  <button
                    key={fup}
                    type="button"
                    onClick={() => void handleRunBriefSearch(fup)}
                    className="rounded-lg border border-amber-500/30 bg-amber-500/10 px-2.5 py-1 text-[11px] text-amber-200 hover:bg-amber-500/20 transition"
                  >
                    {fup}
                  </button>
                ))}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Stage 1 Song & Reel Windows Bar */}
      <div className="rounded-2xl border border-zinc-800 bg-zinc-900/50 p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2 font-semibold text-base text-zinc-100">
            <Music className="h-4 w-4 text-amber-400" />
            Stage 1: Song & Reel Windows ({songs.length} tracks in GCS)
          </div>
          <select
            value={selectedSongId}
            onChange={(e) => {
              setSelectedSongId(e.target.value);
              setWindowFilter("all");
              setShortlist(null);
            }}
            className="rounded-xl border border-zinc-700 bg-zinc-950 px-3.5 py-2 text-xs text-zinc-100"
          >
            {songs.map((s) => (
              <option key={s.song_id} value={s.song_id}>
                {s.title} ({Math.round(s.audio.duration_ms / 1000)}s · {s.audio.bpm.toFixed(0)} BPM)
              </option>
            ))}
          </select>
        </div>

        {selectedSong && (
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex flex-wrap gap-2">
              {selectedSong.reel_windows.map((w) => (
                <button
                  key={w.window_id}
                  type="button"
                  onClick={() => void handleComputeShortlist(w.label)}
                  className="inline-flex items-center gap-2 rounded-xl border border-zinc-700 bg-zinc-950 px-4 py-2 text-xs hover:border-amber-400 transition"
                >
                  <Trophy className="h-3.5 w-3.5 text-amber-400" />
                  <span className="font-semibold text-zinc-100">Shortlist {w.label}</span>
                  <span className="font-mono text-zinc-400">
                    {(w.start_ms / 1000).toFixed(1)}s–{(w.end_ms / 1000).toFixed(1)}s
                  </span>
                </button>
              ))}
            </div>

            <form onSubmit={handleAddWindow} className="flex flex-wrap gap-2">
              <input
                type="text"
                value={newWinLabel}
                onChange={(e) => setNewWinLabel(e.target.value)}
                placeholder="Label (e.g. reel_4)"
                className="rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs text-zinc-100 w-36"
              />
              <input
                type="text"
                value={newWinSpec}
                onChange={(e) => setNewWinSpec(e.target.value)}
                placeholder='Range (e.g. "00:20-00:48.5")'
                className="rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs text-zinc-100 w-52"
              />
              <button
                type="submit"
                disabled={busy}
                className="inline-flex items-center gap-1 rounded-xl bg-zinc-800 px-3.5 py-1.5 text-xs font-medium text-zinc-200 hover:bg-zinc-700"
              >
                <Plus className="h-3.5 w-3.5" /> Add
              </button>
            </form>
          </div>
        )}
      </div>

      {/* Shortlist Inline Mini-Player Gallery (ZERO pop-ups!) */}
      {shortlist && (
        <div className="rounded-2xl border border-amber-500/30 bg-zinc-900/60 p-6 space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-base font-bold text-amber-300">
                Shortlisted Clean Takes: {shortlist.passage_label} (
                {(shortlist.start_ms / 1000).toFixed(1)}s–{(shortlist.end_ms / 1000).toFixed(1)}s)
              </h3>
              <p className="text-xs text-zinc-400 mt-0.5">
                {keptShortlist.length} usable clean take(s) — click Play directly on any card to watch inline
              </p>
            </div>
          </div>

          {keptShortlist.length === 0 ? (
            <p className="text-sm text-zinc-400 py-4">
              No takes met the strict active-performance & lip-sync threshold for this window.
            </p>
          ) : (
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-5">
              {keptShortlist.map((t) => {
                const clip = footageById.get(t.clip_id);
                return (
                  <InlineVideoCard
                    key={t.clip_id}
                    clipId={t.clip_id}
                    title={`#${t.rank} ${t.filename}`}
                    subtitle={
                      t.passage_clip_url
                        ? `Trimmed to ${shortlist.passage_label} (${(shortlist.start_ms / 1000).toFixed(1)}–${(shortlist.end_ms / 1000).toFixed(1)}s)`
                        : `Coverage ${Math.round(t.covered_ratio * 100)}%`
                    }
                    posterUrl={clip?.keyframe_urls?.[1] || clip?.keyframe_urls?.[0] || null}
                    videoUrl={t.passage_clip_url || `/api/footage/${t.clip_id}/video`}
                    badgeText={t.status}
                    badgeTone={t.status === "primary" ? "emerald" : "amber"}
                    vibe={t.performance_vibe}
                    lipSyncScore={t.lip_sync_score}
                    score={null}
                    rationale={t.reach_for_rationale}
                    isSelected={t.status === "primary"}
                    onLogNote={clip ? (note) => logTakeNote(clip, note) : undefined}
                  />
                );
              })}
            </div>
          )}

          {binnedShortlist.length > 0 && (
            <div className="border-t border-zinc-800 pt-3">
              <button
                type="button"
                onClick={() => setShowBinnedShortlist((v) => !v)}
                className="inline-flex items-center gap-2 text-xs text-zinc-400 hover:text-zinc-200"
              >
                {showBinnedShortlist ? (
                  <ChevronDown className="h-4 w-4" />
                ) : (
                  <ChevronRight className="h-4 w-4" />
                )}
                <Trash2 className="h-3.5 w-3.5 text-red-400" />
                Show {binnedShortlist.length} binned / filtered-out takes
              </button>
              {showBinnedShortlist && (
                <div className="mt-3 grid grid-cols-1 md:grid-cols-2 gap-2 text-xs">
                  {binnedShortlist.map((t) => (
                    <div
                      key={t.clip_id}
                      className="rounded-lg border border-zinc-800 bg-zinc-950/70 px-3 py-2 flex justify-between gap-3"
                    >
                      <span className="font-mono text-zinc-200 shrink-0">{t.filename}</span>
                      <span className="text-zinc-400 truncate">{t.reach_for_rationale}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* Full Footage Library Inline Mini-Player Gallery */}
      <div className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-3">
            <div className="flex items-center gap-2 font-semibold text-base text-zinc-100">
              <Film className="h-4 w-4 text-amber-400" />
              Content Library ({filteredFootage.length} of {footage.length} clips)
            </div>

            {/* Library View Mode Switcher */}
            <div className="inline-flex rounded-xl border border-zinc-800 bg-zinc-950 p-1 text-xs">
              {[
                { id: "archive" as const, label: `Cloud Archive (${richArchiveCount})` },
                { id: "all" as const, label: `All Footage (${footage.length})` },
                { id: "song" as const, label: `Song Synced` },
              ].map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => {
                    setLibraryView(tab.id);
                    setRoleFilter("all");
                    setTimeFilter("all");
                  }}
                  className={`rounded-lg px-3 py-1 font-medium transition ${
                    libraryView === tab.id
                      ? "bg-amber-400 text-zinc-950 font-semibold"
                      : "text-zinc-400 hover:text-zinc-100"
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <div className="relative">
              <Search className="h-3.5 w-3.5 text-zinc-500 absolute left-3 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Filter tags, element, folder..."
                className="rounded-xl border border-zinc-700 bg-zinc-950 pl-8 pr-3 py-1.5 text-xs text-zinc-100 w-56"
              />
            </div>

            {libraryView === "song" && (
              <button
                type="button"
                disabled={busy}
                onClick={() => void handleCleanJunk()}
                className="inline-flex items-center gap-1 rounded-lg border border-red-500/35 bg-red-500/10 px-3 py-1.5 text-xs font-medium text-red-200 hover:bg-red-500/20 transition disabled:opacity-40"
                title="Clear false-positive <4.5s song matches from Firestore"
              >
                <Trash2 className="h-3 w-3" />
                Clean Short/Junk Matches
              </button>
            )}
          </div>
        </div>

        {/* Context-Aware Filter Pills */}
        {libraryView === "song" ? (
          <div className="flex flex-wrap gap-1.5">
            {[
              { id: "all", label: "All Matched" },
              ...(selectedSong?.reel_windows.map((w) => ({
                id: w.label,
                label: w.label,
              })) || []),
              { id: "unmatched", label: `Short / Unmatched (${shortOrUnmatchedCount})` },
            ].map((pill) => (
              <button
                key={pill.id}
                type="button"
                onClick={() => setWindowFilter(pill.id)}
                className={`rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                  windowFilter === pill.id
                    ? "bg-amber-400 text-zinc-950 font-semibold"
                    : "bg-zinc-900 border border-zinc-800 text-zinc-400 hover:text-zinc-100"
                }`}
              >
                {pill.label}
              </button>
            ))}
          </div>
        ) : (
          <div className="space-y-2">
            <div className="flex flex-wrap gap-1.5">
              <button
                type="button"
                onClick={() => setRoleFilter("all")}
                className={`rounded-lg px-3 py-1 text-xs font-medium transition ${
                  roleFilter === "all"
                    ? "bg-amber-400 text-zinc-950 font-semibold"
                    : "bg-zinc-900 border border-zinc-800 text-zinc-400 hover:text-zinc-100"
                }`}
              >
                All Roles
              </button>
              {availableRoles.map(([role, count]) => (
                <button
                  key={role}
                  type="button"
                  onClick={() => setRoleFilter(role)}
                  className={`rounded-lg px-3 py-1 text-xs font-medium transition ${
                    roleFilter === role
                      ? "bg-amber-400 text-zinc-950 font-semibold"
                      : "bg-zinc-900 border border-zinc-800 text-zinc-400 hover:text-zinc-100"
                  }`}
                >
                  {formatRole(role)} ({count})
                </button>
              ))}
            </div>

            {availableTimes.length > 0 && (
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="text-[11px] text-zinc-500 mr-1">Time / Lighting:</span>
                <button
                  type="button"
                  onClick={() => setTimeFilter("all")}
                  className={`rounded-md px-2.5 py-0.5 text-[11px] font-medium transition ${
                    timeFilter === "all"
                      ? "bg-zinc-200 text-zinc-950"
                      : "bg-zinc-900 border border-zinc-800 text-zinc-400 hover:text-zinc-100"
                  }`}
                >
                  Any
                </button>
                {availableTimes.map(([tod, count]) => (
                  <button
                    key={tod}
                    type="button"
                    onClick={() => setTimeFilter(tod)}
                    className={`rounded-md px-2.5 py-0.5 text-[11px] font-medium transition ${
                      timeFilter === tod
                        ? "bg-zinc-200 text-zinc-950"
                        : "bg-zinc-900 border border-zinc-800 text-zinc-400 hover:text-zinc-100"
                    }`}
                  >
                    {tod.replace(/_/g, " ")} ({count})
                  </button>
                ))}
              </div>
            )}
          </div>
        )}

        {hygieneMsg && (
          <div className="rounded-xl border border-emerald-500/35 bg-emerald-500/10 px-4 py-2 text-xs text-emerald-200">
            {hygieneMsg}
          </div>
        )}

        {filteredFootage.length === 0 ? (
          <div className="rounded-2xl border border-zinc-800 bg-zinc-900/40 p-12 text-center text-xs text-zinc-400">
            No clips match the current filter. Try switching between <strong className="text-zinc-200">Cloud Archive</strong>, <strong className="text-zinc-200">All Footage</strong>, or <strong className="text-zinc-200">Song Synced</strong>.
          </div>
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-5">
            {filteredFootage.map((clip) => {
              const cp = clip.catalog_profile;
              return (
                <InlineVideoCard
                  key={clip.clip_id}
                  clipId={clip.clip_id}
                  title={clip.filename}
                  subtitle={
                    cp
                      ? `${cp.setting.replace(/_/g, " ")} · ${(clip.technical.duration_ms / 1000).toFixed(1)}s${clip.sync.matched ? ` · ${clip.sync.song_title}` : ""}`
                      : clip.sync.matched
                        ? `${clip.sync.song_title || "Matched"} · ${((clip.sync.covered_start_ms || 0) / 1000).toFixed(1)}s–${((clip.sync.covered_end_ms || 0) / 1000).toFixed(1)}s (${(clip.technical.duration_ms / 1000).toFixed(1)}s)`
                        : `Unmatched · ${(clip.technical.duration_ms / 1000).toFixed(1)}s`
                  }
                  posterUrl={clip.keyframe_urls?.[1] || clip.keyframe_urls?.[0] || null}
                  videoUrl={clip.video_url || `/api/footage/${clip.clip_id}/video`}
                  badgeText={
                    cp
                      ? cp.is_junk
                        ? "Junk"
                        : formatRole(cp.content_role)
                      : clip.sync.matched
                        ? clip.green_screen.is_green_screen
                          ? "GS · S-Log"
                          : "Matched"
                        : "Unmatched"
                  }
                  badgeTone={
                    cp?.is_junk || cp?.content_role === "post_production_asset"
                      ? "red"
                      : cp || clip.sync.matched
                        ? "emerald"
                        : "zinc"
                  }
                  vibe={cp ? cp.lighting_mood : clip.performance_vibe}
                  lipSyncScore={null}
                  score={cp ? cp.quality_score : null}
                  rationale={cp?.editor_pitch || ""}
                  onLogNote={(note) => logTakeNote(clip, note)}
                  onDelete={() => handleDeleteClip(clip)}
                  extraDetails={cp ? <ClipRichDetails clip={clip} /> : undefined}
                />
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
