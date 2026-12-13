"use client";

import React, { useState } from "react";
import { Music, Film, Trophy, Plus, Search, Trash2, ChevronDown, ChevronRight } from "lucide-react";
import { api, FootageItem, PassageShortlist, SongManifest } from "@/lib/api";
import { InlineVideoCard } from "@/components/InlineVideoCard";

interface CatalogueTabProps {
  songs: SongManifest[];
  footage: FootageItem[];
  onRefresh: () => Promise<void>;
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

  const [windowFilter, setWindowFilter] = useState<string>("all");
  const [searchQuery, setSearchQuery] = useState<string>("");

  const selectedSong = songs.find((s) => s.song_id === selectedSongId);
  const activeWindowObj = selectedSong?.reel_windows.find((w) => w.label === windowFilter);
  const footageById = new Map(footage.map((f) => [f.clip_id, f]));

  const shortOrUnmatchedCount = footage.filter(
    (f) => !f.sync.matched || f.technical.duration_ms < 5000
  ).length;

  const filteredFootage = footage.filter((f) => {
    if (windowFilter === "unmatched") {
      return !f.sync.matched || f.technical.duration_ms < 5000;
    }
    // Strictly show ONLY clips actually matched to the selected song (never leak unmatched clips into every song)
    if (selectedSongId && (!f.sync.matched || f.sync.song_id !== selectedSongId)) {
      return false;
    }
    if (f.technical.duration_ms < 5000) {
      return false;
    }
    if (searchQuery.trim()) {
      const q = searchQuery.toLowerCase();
      const hit =
        f.filename.toLowerCase().includes(q) ||
        f.summary_tags.some((t) => t.toLowerCase().includes(q)) ||
        (f.performance_vibe || "").toLowerCase().includes(q);
      if (!hit) return false;
    }
    if (windowFilter === "b_roll") {
      return f.classification === "b_roll";
    }
    if (activeWindowObj) {
      if (f.sync.covered_start_ms === null || f.sync.covered_end_ms === null) {
        return false;
      }
      // Require >= 80% coverage of the reel window so partial/junk touches don't clutter the filter
      const winLen = Math.max(activeWindowObj.end_ms - activeWindowObj.start_ms, 1);
      const ovStart = Math.max(activeWindowObj.start_ms, f.sync.covered_start_ms);
      const ovEnd = Math.min(activeWindowObj.end_ms, f.sync.covered_end_ms);
      return ovEnd > ovStart && (ovEnd - ovStart) / winLen >= 0.8;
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

      {/* Full Raw Shoot Inline Mini-Player Gallery */}
      <div className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2 font-semibold text-base text-zinc-100">
            <Film className="h-4 w-4 text-amber-400" />
            Shoot Gallery ({filteredFootage.length} of {footage.length} clips — plays inline)
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <div className="relative">
              <Search className="h-3.5 w-3.5 text-zinc-500 absolute left-3 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Search filename or vibe..."
                className="rounded-xl border border-zinc-700 bg-zinc-950 pl-8 pr-3 py-1.5 text-xs text-zinc-100 w-48"
              />
            </div>

            <div className="flex flex-wrap gap-1.5">
              {[
                { id: "all", label: "All" },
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
            </div>
          </div>
        </div>

        {hygieneMsg && (
          <div className="rounded-xl border border-emerald-500/35 bg-emerald-500/10 px-4 py-2 text-xs text-emerald-200">
            {hygieneMsg}
          </div>
        )}

        {filteredFootage.length === 0 ? (
          <div className="rounded-2xl border border-zinc-800 bg-zinc-900/40 p-12 text-center text-xs text-zinc-400">
            No clips matched to <strong className="text-zinc-200">{selectedSong?.title || "this filter"}</strong> yet.
            Ingest shoot footage for this song to auto-sync and catalog it here.
          </div>
        ) : (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-5">
          {filteredFootage.map((clip) => (
            <InlineVideoCard
              key={clip.clip_id}
              clipId={clip.clip_id}
              title={clip.filename}
              subtitle={
                clip.sync.matched
                  ? `${clip.sync.song_title || "Matched"} · ${((clip.sync.covered_start_ms || 0) / 1000).toFixed(1)}s–${((clip.sync.covered_end_ms || 0) / 1000).toFixed(1)}s (${(clip.technical.duration_ms / 1000).toFixed(1)}s)`
                  : `Unmatched · ${(clip.technical.duration_ms / 1000).toFixed(1)}s`
              }
              posterUrl={clip.keyframe_urls?.[1] || clip.keyframe_urls?.[0] || null}
              videoUrl={clip.video_url || `/api/footage/${clip.clip_id}/video`}
              badgeText={
                clip.sync.matched
                  ? clip.green_screen.is_green_screen
                    ? "GS · S-Log"
                    : "Matched"
                  : "Unmatched"
              }
              badgeTone={clip.sync.matched ? "emerald" : "zinc"}
              vibe={clip.performance_vibe}
              lipSyncScore={null}
              score={null}
              rationale=""
              onLogNote={(note) => logTakeNote(clip, note)}
            />
          ))}
        </div>
        )}
      </div>
    </div>
  );
}
