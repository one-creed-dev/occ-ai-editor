"use client";

import React, { useCallback, useEffect, useState } from "react";
import {
  Award,
  Box,
  CheckCircle2,
  Clapperboard,
  Coins,
  Film,
  Flame,
  Loader2,
  RefreshCw,
  Sparkles,
  Trophy,
  Wand2,
} from "lucide-react";
import {
  api,
  DifferentiationLadderData,
  DifferentiationLevelId,
  mediaUrl,
} from "@/lib/api";

interface ShowdownLadderPanelProps {
  projectId: string;
}

const LEVEL_BADGE_META: Record<
  DifferentiationLevelId,
  { short: string; tagline: string; accent: string }
> = {
  L0_replica: {
    short: "L0 · Replica",
    tagline: "Clean raw 4K fidelity",
    accent: "from-zinc-700/40 to-zinc-900/60 border-zinc-700",
  },
  L1_cinema_polish: {
    short: "L1 · Cinema Polish",
    tagline: "35mm transitions & editorial titles",
    accent: "from-amber-500/20 to-zinc-900/60 border-amber-500/40",
  },
  L2_vfx_showdown: {
    short: "L2 · VFX Showdown",
    tagline: "Top 3 curated per set-piece",
    accent: "from-emerald-500/20 to-zinc-900/60 border-emerald-500/40",
  },
  L3_kinetic_rhythm: {
    short: "L3 · Kinetic",
    tagline: "Beat-locked motion & framed PiPs",
    accent: "from-cyan-500/20 to-zinc-900/60 border-cyan-500/40",
  },
  L4_blender_3d_suite: {
    short: "L4 · Blender 5.3",
    tagline: "Negative-space Gothic 3D worlds",
    accent: "from-violet-500/25 to-zinc-900/60 border-violet-500/45",
  },
  L5_director_reimagine: {
    short: "L5 · AI Director",
    tagline: "Unlocks after L1–L3 taste picks",
    accent: "from-rose-500/15 to-zinc-900/60 border-zinc-800",
  },
};

export function ShowdownLadderPanel({ projectId }: ShowdownLadderPanelProps) {
  const [ladder, setLadder] = useState<DifferentiationLadderData | null>(null);
  const [loading, setLoading] = useState(true);
  const [activeLevel, setActiveLevel] = useState<DifferentiationLevelId>("L2_vfx_showdown");
  const [activeSetPieceId, setActiveSetPieceId] = useState<string>("");
  const [activeChapterIdx, setActiveChapterIdx] = useState<number>(0);
  const [activeBlenderId, setActiveBlenderId] = useState<string>("");
  const [winnerNote, setWinnerNote] = useState("");
  const [pickingId, setPickingId] = useState<string | null>(null);
  const [banner, setBanner] = useState<string | null>(null);
  const [errMsg, setErrMsg] = useState<string | null>(null);

  const loadLadder = useCallback(async () => {
    setLoading(true);
    setErrMsg(null);
    try {
      const res = await api.getProjectLadder(projectId);
      setLadder(res.ladder);
      if (res.ladder.vfx_showdowns.length > 0 && !activeSetPieceId) {
        setActiveSetPieceId(res.ladder.vfx_showdowns[0].set_piece_id);
      }
      if (res.ladder.blender_l4_suite.length > 0 && !activeBlenderId) {
        setActiveBlenderId(res.ladder.blender_l4_suite[0].set_id);
      }
    } catch (e) {
      setErrMsg(e instanceof Error ? e.message : "Could not load Differentiation Ladder.");
    } finally {
      setLoading(false);
    }
  }, [projectId, activeSetPieceId, activeBlenderId]);

  useEffect(() => {
    void loadLadder();
  }, [loadLadder]);

  const handlePickWinner = async (setPieceId: string, candidateId: string) => {
    setPickingId(candidateId);
    setBanner(null);
    setErrMsg(null);
    try {
      const res = await api.pickShowdownWinner(projectId, {
        set_piece_id: setPieceId,
        candidate_id: candidateId,
        human_note: winnerNote.trim(),
      });
      setLadder(res.ladder);
      setWinnerNote("");
      setBanner(
        `Locked "${res.winner_title}" as winner — updated timeline & saved taste rule (${res.rule_id}) into OCC Brain!`
      );
    } catch (e) {
      setErrMsg(e instanceof Error ? e.message : "Could not save winner.");
    } finally {
      setPickingId(null);
    }
  };

  if (loading && !ladder) {
    return (
      <div className="rounded-3xl border border-zinc-800/80 bg-zinc-950/70 p-12 flex items-center justify-center gap-3 text-sm text-zinc-400">
        <Loader2 className="h-5 w-5 animate-spin text-amber-400" />
        Loading Differentiation Ladder, VFX Showdowns &amp; Blender 5.3 Suite...
      </div>
    );
  }

  if (!ladder) {
    return (
      <div className="rounded-3xl border border-zinc-800 bg-zinc-950/70 p-8 text-sm text-zinc-400">
        {errMsg || "No differentiation ladder data yet."}
      </div>
    );
  }

  const currentLevelObj = ladder.levels.find((l) => l.level === activeLevel) || ladder.levels[0];
  const currentShowdown =
    ladder.vfx_showdowns.find((s) => s.set_piece_id === activeSetPieceId) || ladder.vfx_showdowns[0] || null;
  const currentBlender =
    ladder.blender_l4_suite.find((b) => b.set_id === activeBlenderId) || ladder.blender_l4_suite[0] || null;

  return (
    <section className="space-y-6">
      {/* HERO HEADER + SPEND METER */}
      <div className="rounded-3xl border border-zinc-800/90 bg-gradient-to-br from-zinc-900/90 via-zinc-950 to-zinc-950 p-6 shadow-2xl shadow-black/40 space-y-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-1.5">
            <div className="inline-flex items-center gap-2 rounded-full border border-amber-400/30 bg-amber-400/10 px-3 py-1 text-[11px] font-mono font-semibold text-amber-200">
              <Sparkles className="h-3.5 w-3.5 text-amber-400" />
              OCC Differentiation Ladder · Clean Replica (L0) → Blender 5.3 Gothic Suite (L4)
            </div>
            <h2 className="text-xl font-bold tracking-tight text-zinc-50">
              Review Studio · Compare Every Craft Tier &amp; Pick Your VFX Winners
            </h2>
            <p className="text-xs text-zinc-400 max-w-3xl leading-relaxed">
              Every tier below is rendered directly from raw 4K GCS masters &amp; Cycles Metal GPU. Click any rung to watch
              full masters, compare our Top-3 curated VFX contenders per set-piece (each winner teaches OCC Brain), or inspect
              our negative-space Blender 5.3 Gothic worlds unobstructed and with Tex.
            </p>
          </div>

          <div className="flex items-center gap-3">
            <div className="rounded-2xl border border-zinc-800 bg-zinc-950/90 px-4 py-2.5 text-right">
              <div className="flex items-center justify-end gap-1.5 text-[10px] font-mono uppercase tracking-wider text-zinc-500">
                <Coins className="h-3 w-3 text-emerald-400" /> Overnight Gen-AI Spend
              </div>
              <div className="font-mono text-sm font-bold text-emerald-300">
                £{ladder.total_spent_gbp.toFixed(2)}{" "}
                <span className="text-xs font-normal text-zinc-500">/ £{ladder.budget_cap_gbp.toFixed(0)} cap</span>
              </div>
            </div>
            <button
              type="button"
              onClick={() => void loadLadder()}
              className="inline-flex items-center gap-1.5 rounded-2xl border border-zinc-800 bg-zinc-900 px-3.5 py-2.5 text-xs font-semibold text-zinc-200 hover:border-amber-400 transition"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} /> Refresh
            </button>
          </div>
        </div>

        {/* 6-RUNG INTERACTIVE LADDER BAR */}
        <div className="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-6 gap-2.5">
          {ladder.levels.map((lv) => {
            const meta = LEVEL_BADGE_META[lv.level];
            const selected = lv.level === activeLevel;
            const ready = lv.status === "ready";
            return (
              <button
                key={lv.level}
                type="button"
                onClick={() => {
                  setActiveLevel(lv.level);
                  setActiveChapterIdx(0);
                }}
                className={`group text-left rounded-2xl border p-3.5 transition-all bg-gradient-to-br ${meta.accent} ${
                  selected
                    ? "ring-2 ring-amber-400/90 shadow-lg shadow-amber-500/10 scale-[1.01]"
                    : "opacity-80 hover:opacity-100 hover:border-zinc-600"
                }`}
              >
                <div className="flex items-center justify-between gap-1">
                  <span className="text-xs font-bold text-zinc-100">{meta.short}</span>
                  {ready ? (
                    <span className="rounded-full bg-emerald-500/20 px-2 py-0.5 font-mono text-[10px] font-bold text-emerald-300">
                      {lv.critic_score > 0 ? `${lv.critic_score.toFixed(1)}` : "READY"}
                    </span>
                  ) : (
                    <span className="rounded-full bg-zinc-800 px-2 py-0.5 font-mono text-[9px] text-zinc-400">
                      {lv.status.toUpperCase()}
                    </span>
                  )}
                </div>
                <div className="text-[11px] text-zinc-400 mt-1 line-clamp-1">{meta.tagline}</div>
              </button>
            );
          })}
        </div>

        {banner && (
          <div className="rounded-2xl border border-emerald-500/40 bg-emerald-500/10 px-4 py-3 text-xs text-emerald-200 flex items-center gap-2">
            <CheckCircle2 className="h-4 w-4 text-emerald-400 shrink-0" />
            <span>{banner}</span>
          </div>
        )}
        {errMsg && (
          <div className="rounded-2xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
            {errMsg}
          </div>
        )}
      </div>

      {/* ACTIVE RUNG CONTENT */}
      {activeLevel === "L2_vfx_showdown" ? (
        <div className="rounded-3xl border border-emerald-500/30 bg-zinc-950/85 p-6 space-y-5 shadow-xl">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-800/80 pb-4">
            <div>
              <div className="flex items-center gap-2">
                <Trophy className="h-4 w-4 text-amber-400" />
                <h3 className="text-base font-bold text-zinc-100">
                  L2 · Curated Top-3 VFX Showdown Lab
                </h3>
              </div>
              <p className="text-xs text-zinc-400 mt-1">
                Our Crew tested 4–5 approaches internally per signature moment (Veo 3.1 + Optical Cinema VFX + Clean Luma Key) and surfaced only the Top 3.
              </p>
            </div>
            <div className="flex flex-wrap gap-2">
              {ladder.vfx_showdowns.map((sd) => {
                const isAct = currentShowdown?.set_piece_id === sd.set_piece_id;
                return (
                  <button
                    key={sd.set_piece_id}
                    type="button"
                    onClick={() => setActiveSetPieceId(sd.set_piece_id)}
                    className={`rounded-xl border px-3 py-2 text-xs font-semibold transition ${
                      isAct
                        ? "border-amber-400 bg-amber-400/15 text-amber-200"
                        : "border-zinc-800 bg-zinc-900/80 text-zinc-300 hover:border-zinc-600"
                    }`}
                  >
                    {sd.title.split("·")[0].trim()}
                  </button>
                );
              })}
            </div>
          </div>

          {currentShowdown ? (
            <div className="space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <div className="text-sm font-bold text-zinc-100">{currentShowdown.title}</div>
                  <div className="text-xs text-zinc-400 mt-0.5">
                    {currentShowdown.description} ·{" "}
                    <span className="font-mono text-zinc-300">
                      {currentShowdown.window_start_s.toFixed(1)}s → {currentShowdown.window_end_s.toFixed(1)}s
                    </span>{" "}
                    · Curated Top 3 from {currentShowdown.total_internal_candidates} internal renders
                  </div>
                </div>
                <input
                  type="text"
                  value={winnerNote}
                  onChange={(e) => setWinnerNote(e.target.value)}
                  placeholder="Optional taste note to teach OCC Brain when picking..."
                  className="w-full sm:w-80 rounded-xl border border-zinc-700 bg-zinc-900 px-3.5 py-2 text-xs text-zinc-100 placeholder:text-zinc-500"
                />
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
                {currentShowdown.top3.map((cand, rankIdx) => {
                  const isWin = cand.is_winner || currentShowdown.winner_candidate_id === cand.candidate_id;
                  return (
                    <div
                      key={cand.candidate_id}
                      className={`rounded-2xl border p-4 flex flex-col justify-between gap-3.5 transition ${
                        isWin
                          ? "border-amber-400/70 bg-gradient-to-b from-amber-500/10 to-zinc-900/90 shadow-lg shadow-amber-500/10"
                          : "border-zinc-800 bg-zinc-900/60 hover:border-zinc-700"
                      }`}
                    >
                      <div className="space-y-3">
                        <div className="flex items-start justify-between gap-2">
                          <div className="flex items-center gap-2">
                            <span className="flex h-6 w-6 items-center justify-center rounded-lg bg-zinc-800 font-mono text-xs font-bold text-amber-300">
                              #{rankIdx + 1}
                            </span>
                            <div className="text-xs font-bold text-zinc-100 leading-snug">{cand.title}</div>
                          </div>
                          <span className="rounded-lg bg-emerald-500/15 border border-emerald-500/30 px-2 py-0.5 font-mono text-[11px] font-bold text-emerald-300 shrink-0">
                            {cand.critic_score.toFixed(1)}/10
                          </span>
                        </div>

                        {mediaUrl(cand.video_url) && (
                          <video
                            src={mediaUrl(cand.video_url) || undefined}
                            controls
                            loop
                            playsInline
                            className="w-full aspect-video rounded-xl border border-zinc-800 bg-black object-contain"
                          />
                        )}

                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="rounded-md bg-zinc-800/90 px-2 py-0.5 font-mono text-[10px] text-cyan-300">
                            {cand.engine_used}
                          </span>
                          {isWin && (
                            <span className="inline-flex items-center gap-1 rounded-md bg-amber-400/20 px-2 py-0.5 font-mono text-[10px] font-bold text-amber-200">
                              <Award className="h-3 w-3" /> Selected Winner
                            </span>
                          )}
                        </div>

                        <p className="text-[11px] text-zinc-300 leading-relaxed">{cand.technique}</p>
                        <p className="text-[11px] text-zinc-400 italic border-l-2 border-zinc-700 pl-2.5">
                          {cand.critic_summary}
                        </p>
                      </div>

                      <button
                        type="button"
                        disabled={pickingId !== null}
                        onClick={() => void handlePickWinner(currentShowdown.set_piece_id, cand.candidate_id)}
                        className={`w-full inline-flex items-center justify-center gap-1.5 rounded-xl px-4 py-2.5 text-xs font-bold transition ${
                          isWin
                            ? "bg-emerald-500/20 border border-emerald-500/50 text-emerald-200 hover:bg-emerald-500/30"
                            : "bg-amber-400 text-zinc-950 hover:bg-amber-300"
                        }`}
                      >
                        {pickingId === cand.candidate_id ? (
                          <Loader2 className="h-3.5 w-3.5 animate-spin" />
                        ) : (
                          <Wand2 className="h-3.5 w-3.5" />
                        )}
                        {isWin ? "Locked Winner (Click to Re-Save Note)" : "Pick Winner → Save to OCC Brain"}
                      </button>
                    </div>
                  );
                })}
              </div>
            </div>
          ) : (
            <div className="text-xs text-zinc-400 py-8 text-center">
              VFX Showdowns are rendering on Cloud Run — click Refresh in a moment!
            </div>
          )}
        </div>
      ) : activeLevel === "L4_blender_3d_suite" ? (
        <div className="rounded-3xl border border-violet-500/35 bg-zinc-950/85 p-6 space-y-5 shadow-xl">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-800/80 pb-4">
            <div>
              <div className="flex items-center gap-2">
                <Box className="h-4 w-4 text-violet-400" />
                <h3 className="text-base font-bold text-zinc-100">
                  Interim L4 · Blender 5.3 Cycles Negative-Space Gothic 3D Suite
                </h3>
              </div>
              <p className="text-xs text-zinc-400 mt-1">
                Every architectural detail (16-spoke Rose Window, 7-branch candelabras, 48-candle crypt niches, hanging chandelier, moonlit ruins &amp; wall torches) is placed explicitly in the visible top 30% crown and left/right flanks around Tex.
              </p>
            </div>
            <div className="flex flex-wrap gap-2">
              {ladder.blender_l4_suite.map((b) => (
                <button
                  key={b.set_id}
                  type="button"
                  onClick={() => setActiveBlenderId(b.set_id)}
                  className={`rounded-xl border px-3.5 py-2 text-xs font-semibold transition ${
                    currentBlender?.set_id === b.set_id
                      ? "border-violet-400 bg-violet-500/20 text-violet-100"
                      : "border-zinc-800 bg-zinc-900 text-zinc-300 hover:border-zinc-600"
                  }`}
                >
                  {b.label.split("·")[0].trim()} · {b.critic_score.toFixed(1)}
                </button>
              ))}
            </div>
          </div>

          {currentBlender ? (
            <div className="space-y-5">
              <div className="rounded-2xl border border-violet-500/25 bg-violet-500/5 p-4 flex flex-wrap items-start justify-between gap-3">
                <div className="space-y-1 max-w-3xl">
                  <div className="text-sm font-bold text-zinc-100">{currentBlender.label}</div>
                  <p className="text-xs text-zinc-300 leading-relaxed">{currentBlender.description}</p>
                  <p className="text-[11px] font-mono text-violet-200 pt-1">
                    Negative-Space Architecture: {currentBlender.negative_space_design}
                  </p>
                </div>
                <span className="rounded-xl bg-emerald-500/15 border border-emerald-500/35 px-3 py-1.5 font-mono text-xs font-bold text-emerald-300">
                  3D World QC {currentBlender.critic_score.toFixed(1)}/10
                </span>
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                {mediaUrl(currentBlender.flythrough_video_url) && (
                  <div className="space-y-2">
                    <div className="text-[11px] font-mono uppercase tracking-wider text-amber-300">
                      Unobstructed Cycles 3D Set Flythrough (Inspect Every Detail)
                    </div>
                    <video
                      src={mediaUrl(currentBlender.flythrough_video_url) || undefined}
                      controls
                      loop
                      playsInline
                      className="w-full max-h-[540px] rounded-2xl border border-zinc-800 bg-black object-contain"
                    />
                  </div>
                )}
                {mediaUrl(currentBlender.composited_tex_video_url) && (
                  <div className="space-y-2">
                    <div className="text-[11px] font-mono uppercase tracking-wider text-emerald-300">
                      Live Negative-Space Proof with Tex + Colored Rim Light-Wrap
                    </div>
                    <video
                      src={mediaUrl(currentBlender.composited_tex_video_url) || undefined}
                      controls
                      loop
                      playsInline
                      className="w-full max-h-[540px] rounded-2xl border border-emerald-500/40 bg-black object-contain"
                    />
                  </div>
                )}
              </div>

              {mediaUrl(currentBlender.proof_sheet_url) && (
                <div className="space-y-2">
                  <div className="text-[11px] font-mono uppercase tracking-wider text-zinc-400">
                    4-Panel Negative-Space Architectural Proof Sheet
                  </div>
                  <img
                    src={mediaUrl(currentBlender.proof_sheet_url) || undefined}
                    alt={currentBlender.label}
                    className="w-full rounded-2xl border border-zinc-800 bg-black object-contain"
                  />
                </div>
              )}
              <div className="text-xs text-zinc-400 italic">{currentBlender.critic_summary}</div>
            </div>
          ) : (
            <div className="text-xs text-zinc-400 py-8 text-center">
              Blender 5.3 Cycles Gothic Suite is rendering — click Refresh shortly!
            </div>
          )}
        </div>
      ) : (
        /* L0 / L1 / L3 / L5 MASTER & CHAPTER VIEWER */
        <div className="rounded-3xl border border-zinc-800/90 bg-zinc-950/85 p-6 space-y-5 shadow-xl">
          <div className="flex flex-wrap items-start justify-between gap-3 border-b border-zinc-800 pb-4">
            <div>
              <div className="flex items-center gap-2">
                {activeLevel === "L3_kinetic_rhythm" ? (
                  <Flame className="h-4 w-4 text-cyan-400" />
                ) : (
                  <Clapperboard className="h-4 w-4 text-amber-400" />
                )}
                <h3 className="text-base font-bold text-zinc-100">{currentLevelObj?.title}</h3>
              </div>
              <p className="text-xs text-zinc-400 mt-1">{currentLevelObj?.summary || currentLevelObj?.description}</p>
            </div>
            {currentLevelObj && currentLevelObj.critic_score > 0 && (
              <span className="rounded-xl bg-emerald-500/15 border border-emerald-500/35 px-3 py-1.5 font-mono text-xs font-bold text-emerald-300">
                Avg QC {currentLevelObj.critic_score.toFixed(1)}/10
              </span>
            )}
          </div>

          {currentLevelObj?.status === "ready" ? (
            <div className="space-y-6">
              {/* FULL-LENGTH MASTER PLAYER */}
              {mediaUrl(currentLevelObj.full_video_url) && (
                <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
                  <div className="xl:col-span-7 space-y-2">
                    <div className="text-[11px] font-mono uppercase tracking-wider text-amber-300 flex items-center gap-1.5">
                      <Film className="h-3.5 w-3.5" /> Full Master Playback ({currentLevelObj.title})
                    </div>
                    <video
                      key={currentLevelObj.full_video_url}
                      src={mediaUrl(currentLevelObj.full_video_url) || undefined}
                      controls
                      playsInline
                      className="w-full max-h-[440px] rounded-2xl border border-amber-500/35 bg-black object-contain shadow-xl"
                    />
                  </div>
                  {mediaUrl(currentLevelObj.preview_sheet_url) && (
                    <div className="xl:col-span-5 space-y-2">
                      <div className="text-[11px] font-mono uppercase tracking-wider text-zinc-400">
                        Multi-Point Visual Verification Sheet
                      </div>
                      <img
                        src={mediaUrl(currentLevelObj.preview_sheet_url) || undefined}
                        alt="Master verification sheet"
                        className="w-full max-h-[440px] rounded-2xl border border-zinc-800 bg-black object-contain"
                      />
                    </div>
                  )}
                </div>
              )}

              {/* 7-CHAPTER SELECTOR FOR L0 & L1 */}
              {currentLevelObj.chapter_renders && currentLevelObj.chapter_renders.length > 0 && (
                <div className="space-y-4 pt-4 border-t border-zinc-800">
                  <div className="text-xs font-bold uppercase tracking-wider text-zinc-400">
                    All 7 Converged Chapters (Click Any Chapter to Inspect Close-Up)
                  </div>
                  <div className="flex flex-wrap gap-2">
                    {currentLevelObj.chapter_renders.map((ch, idx) => (
                      <button
                        key={ch.chapter_id}
                        type="button"
                        onClick={() => setActiveChapterIdx(idx)}
                        className={`rounded-xl border px-3 py-2 text-xs transition ${
                          activeChapterIdx === idx
                            ? "border-amber-400 bg-amber-400/15 text-amber-200 font-bold"
                            : "border-zinc-800 bg-zinc-900 text-zinc-300 hover:border-zinc-700"
                        }`}
                      >
                        {ch.label} · <span className="font-mono text-emerald-300">{ch.score.toFixed(1)}</span>
                      </button>
                    ))}
                  </div>

                  {currentLevelObj.chapter_renders[activeChapterIdx] && (
                    <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 rounded-2xl border border-zinc-800 bg-zinc-900/50 p-4">
                      <div className="space-y-2">
                        <div className="text-[11px] font-mono text-amber-300">
                          {currentLevelObj.chapter_renders[activeChapterIdx].label} (
                          {currentLevelObj.chapter_renders[activeChapterIdx].start_s}s →{" "}
                          {currentLevelObj.chapter_renders[activeChapterIdx].end_s}s)
                        </div>
                        {mediaUrl(currentLevelObj.chapter_renders[activeChapterIdx].video_url) && (
                          <video
                            key={currentLevelObj.chapter_renders[activeChapterIdx].video_url}
                            src={mediaUrl(currentLevelObj.chapter_renders[activeChapterIdx].video_url) || undefined}
                            controls
                            loop
                            playsInline
                            className="w-full max-h-[340px] rounded-xl border border-zinc-800 bg-black object-contain"
                          />
                        )}
                        <p className="text-xs text-zinc-300">
                          {currentLevelObj.chapter_renders[activeChapterIdx].summary}
                        </p>
                      </div>
                      {mediaUrl(currentLevelObj.chapter_renders[activeChapterIdx].sheet_url) && (
                        <div className="space-y-2">
                          <div className="text-[11px] font-mono text-zinc-400">Chapter Before-vs-After Sheet</div>
                          <img
                            src={mediaUrl(currentLevelObj.chapter_renders[activeChapterIdx].sheet_url) || undefined}
                            alt="Chapter sheet"
                            className="w-full max-h-[360px] rounded-xl border border-zinc-800 bg-black object-contain"
                          />
                        </div>
                      )}
                    </div>
                  )}
                </div>
              )}
            </div>
          ) : (
            <div className="rounded-2xl border border-zinc-800 bg-zinc-900/40 p-8 text-center text-xs text-zinc-400 space-y-2">
              <div className="text-sm font-semibold text-zinc-200">{currentLevelObj?.title}</div>
              <p>{currentLevelObj?.description}</p>
            </div>
          )}
        </div>
      )}
    </section>
  );
}
