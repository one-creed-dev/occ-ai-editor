"use client";

import React, { useCallback, useEffect, useState } from "react";
import {
  Award,
  CheckCircle2,
  Clapperboard,
  Eye,
  Film,
  GraduationCap,
  Layers,
  Link2,
  Loader2,
  MessageSquare,
  Play,
  RefreshCw,
  Rocket,
  Send,
  Sparkles,
  Upload,
  Wand2,
} from "lucide-react";
import {
  api,
  FootageItem,
  mediaUrl,
  StudioLiveActivity,
  TrainingReferenceItem,
  TrainingRoomStateResponse,
  TrainingSessionItem,
} from "@/lib/api";
import { VoiceMicButton } from "@/components/VoiceMicButton";

interface TrainingRoomProps {
  footage: FootageItem[];
}

const LAYER_SQUADS = [
  {
    id: "layer2_vfx" as const,
    label: "Layer 2 Squad · VFX + Matte + 3D",
    captains: ["vfx_foundry", "set_matte", "3d_set_world"],
    ready: true,
  },
  {
    id: "layer1_assembly" as const,
    label: "Layer 1 Squad · Takes + Assembly",
    captains: ["base_take", "creative_edit"],
    ready: false,
  },
  {
    id: "layer3_color" as const,
    label: "Layer 3 · Color DI",
    captains: ["color_grade"],
    ready: false,
  },
  {
    id: "layer4_captions" as const,
    label: "Layer 4 · Captions",
    captains: ["captions"],
    ready: false,
  },
];

export function TrainingRoom({ footage }: TrainingRoomProps) {
  const [state, setState] = useState<TrainingRoomStateResponse | null>(null);
  const [liveActivity, setLiveActivity] = useState<StudioLiveActivity | null>(null);
  const [layerId, setLayerId] = useState<"layer2_vfx" | "layer1_assembly" | "layer3_color" | "layer4_captions">(
    "layer2_vfx"
  );
  const [intakeTab, setIntakeTab] = useState<"links" | "upload" | "scene">("links");

  // Intake inputs
  const [urlsText, setUrlsText] = useState("");
  const [browserCookies, setBrowserCookies] = useState("none");
  const [urlNote, setUrlNote] = useState("");
  const [uploadNote, setUploadNote] = useState("");
  const [sceneText, setSceneText] = useState("");
  const [ingesting, setIngesting] = useState(false);

  // Selected reference & session
  const [selectedRefId, setSelectedRefId] = useState<string>("");
  const [selectedSessionId, setSelectedSessionId] = useState<string>("");
  const [spokenPickText, setSpokenPickText] = useState("");
  const [matchingSpoken, setMatchingSpoken] = useState(false);

  // Practice & graduation
  const [practiceLoading, setPracticeLoading] = useState(false);
  const [overrideClipIds, setOverrideClipIds] = useState<string[]>([]);
  const [showClipPicker, setShowClipPicker] = useState(false);
  const [iterateFeedback, setIterateFeedback] = useState("");
  const [tasteNote, setTasteNote] = useState("");
  const [graduating, setGraduating] = useState(false);
  const [parkingGap, setParkingGap] = useState(false);

  // Squad Discussion across ALL ingested references & team capabilities
  const [discussInput, setDiscussInput] = useState("");
  const [discussing, setDiscussing] = useState(false);
  const [discussElapsedSec, setDiscussElapsedSec] = useState(0);
  const [practiceElapsedSec, setPracticeElapsedSec] = useState(0);
  const [launchingLabel, setLaunchingLabel] = useState<string>("");
  const [nowMs, setNowMs] = useState<number>(() => Date.now());
  const [queuedMsgIds, setQueuedMsgIds] = useState<Record<string, boolean>>({});
  const [queuingMsgId, setQueuingMsgId] = useState<string | null>(null);

  const [banner, setBanner] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const [st, act] = await Promise.all([
        api.getTrainingState(),
        api.getStudioLiveActivity().catch(() => null),
      ]);
      setState(st);
      if (act) setLiveActivity(act);
      if (st.references.length > 0) {
        setSelectedRefId((prev) =>
          prev && st.references.some((r) => r.ref_id === prev) ? prev : st.references[0].ref_id
        );
      }
      if (st.sessions.length > 0) {
        setSelectedSessionId((prev) =>
          prev && st.sessions.some((s) => s.session_id === prev) ? prev : st.sessions[0].session_id
        );
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load Training Room");
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const activeSession: TrainingSessionItem | null =
    state?.sessions.find((s) => s.session_id === selectedSessionId) || state?.sessions[0] || null;
  const latestAttempt =
    activeSession && activeSession.attempts.length > 0
      ? activeSession.attempts[activeSession.attempts.length - 1]
      : null;

  const activeRenderingSessions = (state?.sessions || []).filter((s) => {
    const last = s.attempts[s.attempts.length - 1];
    return s.status === "rendering" || last?.status === "running" || last?.status === "queued";
  });

  // Live 1s timers so every progress bar ticks smoothly in real time
  useEffect(() => {
    if (!discussing) {
      setDiscussElapsedSec(0);
      return;
    }
    const t = setInterval(() => setDiscussElapsedSec((s) => s + 1), 1000);
    return () => clearInterval(t);
  }, [discussing]);

  useEffect(() => {
    if (!practiceLoading) {
      setPracticeElapsedSec(0);
      return;
    }
    const t = setInterval(() => setPracticeElapsedSec((s) => s + 1), 1000);
    return () => clearInterval(t);
  }, [practiceLoading]);

  useEffect(() => {
    if (activeRenderingSessions.length === 0) return;
    setNowMs(Date.now());
    const t = setInterval(() => setNowMs(Date.now()), 1000);
    return () => clearInterval(t);
  }, [activeRenderingSessions.length]);

  // Auto-poll every 3s while ANY Cloud GPU practice render or background link batch is running!
  useEffect(() => {
    const busy =
      ingesting ||
      practiceLoading ||
      activeRenderingSessions.length > 0 ||
      (liveActivity?.status === "running" && liveActivity.active_phase.startsWith("Training"));
    if (!busy) return;
    const t = setInterval(() => {
      void load();
    }, 3000);
    return () => clearInterval(t);
  }, [ingesting, practiceLoading, activeRenderingSessions.length, liveActivity?.status, liveActivity?.active_phase, load]);

  const formatTimer = (secs: number) => {
    const s = Math.max(0, Math.floor(secs));
    const m = Math.floor(s / 60);
    const r = s % 60;
    return `${m}:${r.toString().padStart(2, "0")}`;
  };

  const resolveRecommendedTargets = (
    m: NonNullable<TrainingRoomStateResponse["discussion_history"]>[number]
  ): { ref_id: string; effect_id: string; label: string }[] => {
    if (m.recommended_test_targets && m.recommended_test_targets.length > 0) {
      return m.recommended_test_targets;
    }
    const refs = state?.references || [];
    if (refs.length === 0 || !m.recommended_first_tests || m.recommended_first_tests.length === 0) {
      return [];
    }
    const out: { ref_id: string; effect_id: string; label: string }[] = [];
    for (const raw of m.recommended_first_tests) {
      const refNumMatch = raw.match(/Ref\s*#?(\d+)/i);
      const low = raw.toLowerCase();
      let matchedRef: TrainingReferenceItem | undefined;
      if (refNumMatch) {
        const idx = parseInt(refNumMatch[1], 10) - 1;
        if (idx >= 0 && idx < refs.length) matchedRef = refs[idx];
      }
      let matchedEff = matchedRef?.effects?.[0];
      if (matchedRef && matchedRef.effects.length > 1) {
        const exact = matchedRef.effects.find((e) =>
          low.includes(e.name.toLowerCase().slice(0, 14)) ||
          e.name.toLowerCase().split(/\s+/).some((w) => w.length > 4 && low.includes(w))
        );
        if (exact) matchedEff = exact;
      }
      if (!matchedRef) {
        for (const r of refs) {
          const hit = r.effects.find(
            (e) =>
              low.includes(e.name.toLowerCase().slice(0, 14)) ||
              e.name.toLowerCase().includes(low.split("(")[0].trim().slice(0, 14))
          );
          if (hit) {
            matchedRef = r;
            matchedEff = hit;
            break;
          }
        }
      }
      if (matchedRef && matchedEff) {
        out.push({
          ref_id: matchedRef.ref_id,
          effect_id: matchedEff.effect_id,
          label: raw.length > 64 ? `${raw.slice(0, 61)}...` : raw,
        });
      }
    }
    return out;
  };

  const activeRef: TrainingReferenceItem | null =
    state?.references.find((r) => r.ref_id === selectedRefId) || state?.references[0] || null;

  const handleIngestUrls = async () => {
    const lines = urlsText
      .split(/\s+/)
      .map((x) => x.trim())
      .filter((x) => x.startsWith("http"));
    if (lines.length === 0) return;
    setIngesting(true);
    setError(null);
    setBanner(null);
    try {
      const res = await api.ingestTrainingUrls({
        urls: lines,
        browser_cookies: browserCookies,
        director_note: urlNote,
      });
      setState(res.state);
      if (res.started) {
        setUrlsText("");
        setUrlNote("");
        setBanner(
          `Started background intake for ${res.queued_count || 0} new reference(s)` +
            (res.skipped_count ? ` (${res.skipped_count} already ingested)` : "") +
            " — they will appear live one by one below!" +
            (res.rss_cap_warning ? ` Note: ${res.rss_cap_warning}` : "")
        );
        void load();
      } else if (res.added.length > 0) {
        setSelectedRefId(res.added[0].ref_id);
        setUrlsText("");
        setUrlNote("");
        setBanner(
          `Watched ${res.added.length} link(s) and extracted ${res.added.reduce(
            (sum, r) => sum + r.effects.length,
            0
          )} effect(s)!` +
            (res.rss_cap_warning ? ` Note: ${res.rss_cap_warning}` : "") +
            (res.errors.length > 0 ? ` (${res.errors.length} link(s) failed — see below)` : "")
        );
      } else if (res.skipped_count) {
        setBanner(`All ${res.skipped_count} pin(s) in that feed were already ingested — nothing new to add!`);
      }
      if (res.errors.length > 0) {
        setError(res.errors.map((e) => `${e.url}: ${e.error}`).join(" | "));
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to ingest reference link(s)");
    } finally {
      setIngesting(false);
    }
  };

  const handleIngestUpload = async (file: File | null) => {
    if (!file) return;
    setIngesting(true);
    setError(null);
    setBanner(null);
    try {
      const res = await api.ingestTrainingUpload(file, uploadNote);
      setState(res.state);
      setSelectedRefId(res.reference.ref_id);
      setUploadNote("");
      setBanner(
        `Analyzed '${res.reference.title}' and spotted ${res.reference.effects.length} trainable effect(s)!`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload analysis failed");
    } finally {
      setIngesting(false);
    }
  };

  const handleIngestScene = async (overrideText?: string) => {
    const desc = (overrideText ?? sceneText).trim();
    if (!desc) return;
    setIngesting(true);
    setError(null);
    setBanner(null);
    try {
      const res = await api.ingestTrainingScene(desc);
      setState(res.state);
      setSelectedRefId(res.reference.ref_id);
      setSceneText("");
      setBanner(
        `Researched '${res.reference.title}' — broke down ${res.reference.effects.length} Hollywood craft technique(s)!`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Scene research failed");
    } finally {
      setIngesting(false);
    }
  };

  const handleStartPractice = async (refId: string, effectId: string, extraNote = "", label = "") => {
    setPracticeLoading(true);
    setLaunchingLabel(label || effectId);
    setError(null);
    setBanner(null);
    try {
      const res = await api.startOrIterateTrainingPractice({
        ref_id: refId,
        effect_id: effectId,
        layer_id: layerId,
        director_note: extraNote,
        override_clip_ids: overrideClipIds.length > 0 ? overrideClipIds : undefined,
      });
      setState(res.state);
      setSelectedSessionId(res.session.session_id);
      setOverrideClipIds([]);
      setShowClipPicker(false);
      setBanner(
        `Layer 2 Squad picked ${res.session.selected_clip_labels.join(", ")} from Catalog and launched 4s practice render on Cloud Run L4 GPU (${res.execution_name || "running"}, ~45–90s)!`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to launch practice render");
    } finally {
      setPracticeLoading(false);
      setLaunchingLabel("");
    }
  };

  const handleLaunchPracticeBatch = async (
    targets: { ref_id: string; effect_id: string; label?: string }[],
    extraNote = ""
  ) => {
    if (targets.length === 0) return;
    setPracticeLoading(true);
    setLaunchingLabel(`${targets.length} parallel L4 GPU tests`);
    setError(null);
    setBanner(null);
    try {
      const res = await api.launchTrainingPracticeBatch({
        targets,
        layer_id: layerId,
        director_note: extraNote,
      });
      setState(res.state);
      if (res.launched.length > 0) {
        setSelectedSessionId(res.launched[0].session.session_id);
      }
      const errNote =
        res.errors.length > 0 ? ` (${res.errors.length} failed to dispatch: ${res.errors[0].error})` : "";
      setBanner(
        `Launched ${res.launched_count}/${targets.length} practice renders SIMULTANEOUSLY in parallel on Cloud Run NVIDIA L4 GPUs (~45–90s)!${errNote}`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to launch parallel batch");
    } finally {
      setPracticeLoading(false);
      setLaunchingLabel("");
    }
  };

  const handleQueueUpgradesDirect = async (
    msgId: string,
    upgrades: { node_id: string; text: string }[]
  ) => {
    if (upgrades.length === 0) return;
    setQueuingMsgId(msgId);
    setError(null);
    try {
      const res = await api.queueTrainingUpgrades({
        upgrades,
        director_note: "Approved directly from Training Room Squad Discussion",
      });
      setQueuedMsgIds((prev) => ({ ...prev, [msgId]: true }));
      setBanner(
        `Queued ${res.count} prep upgrade(s) straight onto Pipeline (${res.queued_receipts.join(" · ")}) — ready for batch Execute All Approved!`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not queue upgrades to Pipeline");
    } finally {
      setQueuingMsgId(null);
    }
  };

  const handleSpokenPickAndTrain = async (spoken: string) => {
    if (!activeRef || !spoken.trim()) return;
    setMatchingSpoken(true);
    setError(null);
    try {
      const matched = await api.matchSpokenTrainingEffect(activeRef.ref_id, spoken);
      setSpokenPickText("");
      await handleStartPractice(activeRef.ref_id, matched.effect_id, matched.extra_direction);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not match spoken effect");
    } finally {
      setMatchingSpoken(false);
    }
  };

  const handleIterateSession = async (overrideFeedback?: string) => {
    if (!activeSession) return;
    const fb = (overrideFeedback ?? iterateFeedback).trim();
    setPracticeLoading(true);
    setError(null);
    setBanner(null);
    try {
      const res = await api.startOrIterateTrainingPractice({
        session_id: activeSession.session_id,
        layer_id: activeSession.layer_id,
        director_note: fb,
        override_clip_ids: overrideClipIds.length > 0 ? overrideClipIds : undefined,
      });
      setState(res.state);
      setIterateFeedback("");
      setOverrideClipIds([]);
      setBanner(
        `Squad patched '${activeSession.effect_name}' from your feedback and launched Attempt #${res.session.attempts.length} on Cloud Run L4 GPU (~45–90s). Blind Critic absorbed your taste note silently.`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Practice iteration failed");
    } finally {
      setPracticeLoading(false);
    }
  };

  const handleGraduate = async () => {
    if (!activeSession) return;
    setGraduating(true);
    setError(null);
    setBanner(null);
    try {
      const res = await api.graduateTrainingEffect(activeSession.session_id, {
        attempt_num: latestAttempt?.attempt_num,
        taste_note: tasteNote,
        category: activeSession.layer_id,
      });
      setState(res.state);
      setTasteNote("");
      setBanner(
        `Graduated '${res.effect.name}' into your Permanent Mastered Effects Catalog! VFX Foundry & Studio PM can now pull it off the shelf on future videos.`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Graduation failed");
    } finally {
      setGraduating(false);
    }
  };

  const handleParkGap = async () => {
    if (!activeSession) return;
    setParkingGap(true);
    setError(null);
    setBanner(null);
    try {
      const fb = (iterateFeedback.trim() || tasteNote.trim() || "Not good enough yet — queue upgrades for Round 2.");
      const res = await api.parkTrainingGap(activeSession.session_id, { director_feedback: fb });
      setState(res.state);
      setIterateFeedback("");
      setTasteNote("");
      setBanner(
        `Parked '${activeSession.effect_name}' for Round 2 & synced ${res.pipeline_sync_receipts.length} upgrade/learning item(s) straight to Pipeline (${res.diagnosis}). Ready for the next effect!`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not log gap");
    } finally {
      setParkingGap(false);
    }
  };

  const handleDiscussWithSquad = async (overrideMsg?: string, queueUpgrades = false) => {
    const txt = (overrideMsg ?? discussInput).trim();
    if (!txt) return;
    setDiscussing(true);
    setError(null);
    try {
      const res = await api.discussTrainingWithSquad({
        message: txt,
        layer_id: layerId,
        queue_suggested_upgrades: queueUpgrades,
      });
      setState(res.state);
      setDiscussInput("");
      if (res.queued_receipts.length > 0) {
        setBanner(`Queued ${res.queued_receipts.length} prep upgrade(s) straight onto Pipeline for batch execution!`);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Squad discussion failed");
    } finally {
      setDiscussing(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* 1. HEADER & LAYER SQUAD BAR */}
      <section className="rounded-2xl border border-zinc-800 bg-gradient-to-br from-zinc-900/95 via-zinc-950 to-zinc-950 p-5 space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-1 max-w-3xl">
            <div className="flex flex-wrap items-center gap-2 text-[11px] font-semibold uppercase tracking-wider text-cyan-300">
              <GraduationCap className="h-3.5 w-3.5" />
              Studio Training Room · Taste-Making &amp; Effect Dojo
              <span className="inline-flex items-center gap-1 rounded-md border border-zinc-700 bg-zinc-900 px-2 py-0.5 text-[10px] font-medium text-zinc-400 normal-case">
                <Eye className="h-3 w-3 text-zinc-500" />
                Blind Critic: Silent Fly on the Wall (Zero Interrupts)
              </span>
            </div>
            <h2 className="text-xl font-bold tracking-tight text-zinc-100">
              Show References, Jam on 4s Tex Tests, Graduate Winners to Your Catalog
            </h2>
            <p className="text-xs text-zinc-400 leading-relaxed">
              Drop YouTube / Instagram / TikTok / X links (1 or a batch of 40), upload a phone clip of a film, or just
              describe a scene (*&ldquo;Season 2 Ep 4 of The Wire&rdquo;*). Your Layer Squad breaks down every effect,
              reads your Footage Catalog itself, renders fast 4s tests on Cloud Run L4 GPU, and locks graduated effects
              permanently into your studio library.
            </p>
          </div>
          <button
            type="button"
            onClick={() => void load()}
            className="inline-flex items-center gap-1.5 rounded-xl border border-zinc-800 bg-zinc-900 px-3 py-2 text-xs text-zinc-300 hover:border-cyan-400/50 transition"
          >
            <RefreshCw className="h-3.5 w-3.5" /> Refresh
          </button>
        </div>

        {/* Layer Squad Selector */}
        <div className="flex flex-wrap items-center gap-2">
          {LAYER_SQUADS.map((sq) => {
            const active = layerId === sq.id;
            return (
              <button
                key={sq.id}
                type="button"
                disabled={!sq.ready}
                onClick={() => setLayerId(sq.id)}
                className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-semibold transition ${
                  active
                    ? "border-cyan-400 bg-cyan-500/20 text-cyan-100"
                    : sq.ready
                    ? "border-zinc-800 bg-zinc-900 text-zinc-300 hover:border-zinc-600"
                    : "border-zinc-800/60 bg-zinc-950 text-zinc-600 cursor-not-allowed"
                }`}
              >
                <Layers className="h-3.5 w-3.5" />
                {sq.label}
                {!sq.ready && <span className="text-[10px] font-normal">(Next)</span>}
              </button>
            );
          })}
        </div>

        {/* REFERENCE INTAKE (3 MODES: LINKS | UPLOAD | FILM/TV SCENE) */}
        <div className="rounded-xl border border-cyan-500/25 bg-cyan-500/[0.03] p-4 space-y-3">
          <div className="flex flex-wrap items-center gap-2">
            {[
              { id: "links" as const, label: "Paste Links (Pinterest Boards/Pins · IG · YT · TikTok · X)", icon: Link2 },
              { id: "upload" as const, label: "Upload Video / Phone-at-TV / Screenshot", icon: Upload },
              { id: "scene" as const, label: "Describe a Film / TV Scene (Voice or Text)", icon: Clapperboard },
            ].map((t) => {
              const Icon = t.icon;
              const active = intakeTab === t.id;
              return (
                <button
                  key={t.id}
                  type="button"
                  onClick={() => setIntakeTab(t.id)}
                  className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-semibold transition ${
                    active
                      ? "border-cyan-400 bg-cyan-400 text-zinc-950"
                      : "border-zinc-800 bg-zinc-950 text-zinc-300 hover:border-zinc-600"
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  {t.label}
                </button>
              );
            })}
          </div>

          {intakeTab === "links" && (
            <div className="space-y-2.5">
              <textarea
                rows={3}
                value={urlsText}
                onChange={(e) => setUrlsText(e.target.value)}
                placeholder="Paste a Pinterest Profile / Board (e.g. pinterest.com/onecreedcollective/_pins/), or 1–40 YouTube, Instagram, TikTok, or X URLs..."
                className="w-full rounded-xl border border-zinc-700 bg-zinc-950 p-3 text-xs text-zinc-100 placeholder:text-zinc-500 focus:border-cyan-400 focus:outline-none"
              />
              <div className="flex flex-wrap items-center gap-2">
                <label className="inline-flex items-center gap-1.5 text-[11px] text-zinc-400">
                  <span>Browser Login Session:</span>
                  <select
                    value={browserCookies}
                    onChange={(e) => setBrowserCookies(e.target.value)}
                    className="rounded-lg border border-zinc-700 bg-zinc-900 px-2 py-1 text-xs text-zinc-100"
                  >
                    <option value="chrome">Chrome (Logged-in IG/TikTok/X)</option>
                    <option value="safari">Safari (Logged-in IG/TikTok/X)</option>
                    <option value="brave">Brave</option>
                    <option value="firefox">Firefox</option>
                    <option value="none">No Cookies (Public Only)</option>
                  </select>
                </label>
                <VoiceMicButton
                  disabled={ingesting}
                  onTranscript={(spoken) => setUrlNote((p) => (p ? `${p} ${spoken}` : spoken))}
                />
                <input
                  type="text"
                  value={urlNote}
                  onChange={(e) => setUrlNote(e.target.value)}
                  placeholder="Optional spoken/typed note (e.g. 'focus on the transitions')..."
                  className="flex-1 min-w-[200px] rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs text-zinc-100 placeholder:text-zinc-500"
                />
                <button
                  type="button"
                  disabled={ingesting || !urlsText.trim()}
                  onClick={() => void handleIngestUrls()}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-cyan-400 px-4 py-1.5 text-xs font-bold text-zinc-950 hover:bg-cyan-300 disabled:opacity-45 transition"
                >
                  {ingesting ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Sparkles className="h-3.5 w-3.5" />}
                  {ingesting ? "Watching & Breaking Down..." : "Watch & Extract Effects"}
                </button>
              </div>
              <p className="text-[11px] text-zinc-500">
                Tip: Log into Instagram / TikTok / X once in your selected browser above — then paste 1 or 40 links straight in with zero manual downloads.
              </p>
            </div>
          )}

          {intakeTab === "upload" && (
            <div className="flex flex-wrap items-center gap-3">
              <label className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-dashed border-cyan-500/50 bg-zinc-950 px-4 py-2.5 text-xs font-semibold text-cyan-200 hover:bg-cyan-500/10 transition">
                {ingesting ? <Loader2 className="h-4 w-4 animate-spin" /> : <Upload className="h-4 w-4" />}
                {ingesting ? "Uploading & Analyzing..." : "Choose Video / Phone Clip / Screenshot"}
                <input
                  type="file"
                  accept="video/*,image/*"
                  disabled={ingesting}
                  className="hidden"
                  onChange={(e) => void handleIngestUpload(e.target.files?.[0] || null)}
                />
              </label>
              <VoiceMicButton
                disabled={ingesting}
                onTranscript={(t) => setUploadNote((p) => (p ? `${p} ${t}` : t))}
              />
              <input
                type="text"
                value={uploadNote}
                onChange={(e) => setUploadNote(e.target.value)}
                placeholder="Optional note before picking file (e.g. 'the effect at the end')..."
                className="flex-1 min-w-[220px] rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-xs text-zinc-100 placeholder:text-zinc-500"
              />
            </div>
          )}

          {intakeTab === "scene" && (
            <div className="flex flex-wrap items-center gap-2">
              <VoiceMicButton
                disabled={ingesting}
                onTranscript={(spoken) => {
                  const full = sceneText.trim() ? `${sceneText.trim()} ${spoken}` : spoken;
                  setSceneText(full);
                  void handleIngestScene(full);
                }}
              />
              <input
                type="text"
                value={sceneText}
                onChange={(e) => setSceneText(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !ingesting) void handleIngestScene();
                }}
                placeholder="Speak or type: 'Season 2 Episode 4 of The Wire...' or 'that whip-pan match cut from Kendrick Humble'..."
                className="flex-1 min-w-[260px] rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-xs text-zinc-100 placeholder:text-zinc-500 focus:border-cyan-400 focus:outline-none"
              />
              <button
                type="button"
                disabled={ingesting || !sceneText.trim()}
                onClick={() => void handleIngestScene()}
                className="inline-flex items-center gap-1.5 rounded-xl bg-cyan-400 px-4 py-2 text-xs font-bold text-zinc-950 hover:bg-cyan-300 disabled:opacity-45 transition"
              >
                {ingesting ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Wand2 className="h-3.5 w-3.5" />}
                {ingesting ? "Researching..." : "Research & Break Down"}
              </button>
            </div>
          )}
        </div>

        {/* Live status / feedback banners */}
        {banner && (
          <div className="rounded-xl border border-emerald-500/40 bg-emerald-500/10 px-4 py-2.5 text-xs text-emerald-200 flex items-center gap-2">
            <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
            {banner}
          </div>
        )}
        {error && (
          <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-2.5 text-xs text-rose-200">
            {error}
          </div>
        )}
        {liveActivity && liveActivity.status === "running" && liveActivity.active_phase.startsWith("Training") && (() => {
          const fracMatch = liveActivity.active_detail.match(/(\d+)\s*\/\s*(\d+)/);
          const pct = fracMatch
            ? Math.min(98, Math.max(5, Math.round((parseInt(fracMatch[1], 10) / Math.max(1, parseInt(fracMatch[2], 10))) * 100)))
            : null;
          return (
            <div className="rounded-xl border border-sky-500/35 bg-sky-500/10 px-4 py-3 text-xs text-sky-200 space-y-2">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Loader2 className="h-4 w-4 animate-spin shrink-0 text-sky-400" />
                  <span>
                    <strong>{liveActivity.active_phase}:</strong> {liveActivity.active_detail}
                  </span>
                </div>
                {pct !== null && <span className="font-mono text-[11px] font-bold text-sky-300">{pct}%</span>}
              </div>
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-zinc-900/90">
                <div
                  className={`h-full rounded-full bg-gradient-to-r from-sky-400 to-cyan-300 transition-all duration-500 ${
                    pct === null ? "w-2/3 animate-pulse" : ""
                  }`}
                  style={pct !== null ? { width: `${pct}%` } : undefined}
                />
              </div>
            </div>
          );
        })()}
      </section>

      {/* LIVE CLOUD RUN L4 GPU PRACTICE PROGRESS BAR PANEL */}
      {(practiceLoading || activeRenderingSessions.length > 0) && (
        <section className="rounded-2xl border border-cyan-500/40 bg-cyan-500/[0.06] p-4 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-cyan-300">
              <Loader2 className="h-4 w-4 animate-spin text-cyan-400" />
              Active Cloud Run NVIDIA L4 GPU Practice Jobs
            </div>
            <span className="text-[11px] text-zinc-400">Auto-refreshing every 3s · 0% local laptop load</span>
          </div>

          {practiceLoading && (
            <div className="rounded-xl border border-cyan-500/30 bg-zinc-950/90 p-3 space-y-2">
              <div className="flex items-center justify-between gap-2 text-xs">
                <span className="font-semibold text-cyan-200">
                  Authoring recipe &amp; picking catalog clips{launchingLabel ? ` for '${launchingLabel}'` : ""}...
                </span>
                <span className="font-mono text-[11px] text-cyan-300">
                  {Math.min(28, 8 + practiceElapsedSec)}% · {formatTimer(practiceElapsedSec)}
                </span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-zinc-900">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-cyan-500 to-violet-400 transition-all duration-700"
                  style={{ width: `${Math.min(28, 8 + practiceElapsedSec)}%` }}
                />
              </div>
              <div className="text-[11px] text-zinc-400">
                Step 1/4: Layer 2 Squad reading Footage Catalog + writing BiRefNet / Blender Cycles / VFX script before booting NVIDIA L4 GPU...
              </div>
            </div>
          )}

          {activeRenderingSessions.map((sess) => {
            const att = sess.attempts[sess.attempts.length - 1];
            const startedMs = att?.created_at ? Date.parse(att.created_at) : nowMs;
            const liveSecs = Math.max(0, Math.round((nowMs - startedMs) / 1000));
            const basePct = att?.progress_pct || 35;
            const smoothPct = Math.min(95, Math.max(basePct, Math.min(basePct + Math.floor(liveSecs / 4), 92)));
            return (
              <div key={sess.session_id} className="rounded-xl border border-cyan-500/30 bg-zinc-950/90 p-3 space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <div className="flex items-center gap-2">
                    <span className="font-bold text-zinc-100">{sess.effect_name}</span>
                    <span className="rounded-md bg-cyan-500/15 border border-cyan-500/30 px-1.5 py-0.5 text-[10px] font-mono text-cyan-300">
                      Attempt #{att?.attempt_num || 1}
                    </span>
                    {att?.execution_name && (
                      <span className="text-[10px] font-mono text-zinc-500">{att.execution_name}</span>
                    )}
                  </div>
                  <div className="flex items-center gap-3">
                    <span className="font-mono text-[11px] font-bold text-cyan-300">
                      {smoothPct}% · {formatTimer(liveSecs)}
                    </span>
                    <button
                      type="button"
                      onClick={() => setSelectedSessionId(sess.session_id)}
                      className="rounded-md border border-zinc-700 bg-zinc-900 px-2 py-0.5 text-[10px] font-semibold text-zinc-200 hover:border-cyan-400"
                    >
                      View Stage
                    </button>
                  </div>
                </div>
                <div className="h-2 w-full overflow-hidden rounded-full bg-zinc-900">
                  <div
                    className="h-full rounded-full bg-gradient-to-r from-cyan-500 via-sky-400 to-emerald-400 transition-all duration-700"
                    style={{ width: `${smoothPct}%` }}
                  />
                </div>
                <div className="text-[11px] text-zinc-300">
                  {att?.stage_label || "Booting Cloud Run NVIDIA L4 GPU & rendering 4s practice test..."}
                </div>
              </div>
            );
          })}
        </section>
      )}

      {/* 1.5. LAYER 2 SQUAD DISCUSSION BAR (TALK ACROSS ALL REFERENCES & CAPABILITIES BEFORE BUILDING!) */}
      <section className="rounded-2xl border border-violet-500/30 bg-violet-500/[0.04] p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="space-y-0.5">
            <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-violet-300">
              <MessageSquare className="h-4 w-4" />
              Squad Discussion · Talk Across All {state?.references.length || 0} References &amp; Team Capabilities
            </div>
            <p className="text-[11px] text-zinc-400">
              Ask the Layer 2 Squad (`VFX Foundry` + `Matte` + `3D World`) what patterns they see across your whole board,
              what they can nail today vs what needs prep/assets/filming, and which tests to run first.
            </p>
          </div>
          <button
            type="button"
            disabled={discussing || !state || state.references.length === 0}
            onClick={() =>
              void handleDiscussWithSquad(
                "Look across ALL our ingested references as a whole: what styles/effects do you see, what can our team build cleanly right now with our installed Cloud GPU tools, what needs missing assets/upgrades or special filming with Tex first, and which 3–5 tests should we run first?"
              )
            }
            className="inline-flex items-center gap-1.5 rounded-xl border border-violet-400/50 bg-violet-500/20 px-3 py-1.5 text-xs font-semibold text-violet-100 hover:bg-violet-500/30 disabled:opacity-45 transition"
          >
            {discussing ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Sparkles className="h-3.5 w-3.5" />}
            Audit Whole Board &amp; Capabilities
          </button>
        </div>

        {/* Voice + Text Discussion Bar */}
        <div className="flex flex-wrap items-center gap-2">
          <VoiceMicButton
            disabled={discussing}
            onTranscript={(spoken) => {
              const full = discussInput.trim() ? `${discussInput.trim()} ${spoken}` : spoken;
              setDiscussInput(full);
              void handleDiscussWithSquad(full);
            }}
          />
          <input
            type="text"
            value={discussInput}
            onChange={(e) => setDiscussInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !discussing) void handleDiscussWithSquad();
            }}
            placeholder="Speak or ask the Squad across all references (e.g. 'Which of these mixed-media effects can we pull off right now?')..."
            className="flex-1 min-w-[240px] rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2 text-xs text-zinc-100 placeholder:text-zinc-500 focus:border-violet-400 focus:outline-none"
          />
          <button
            type="button"
            disabled={discussing || !discussInput.trim()}
            onClick={() => void handleDiscussWithSquad()}
            className="inline-flex items-center gap-1.5 rounded-xl bg-violet-500 px-4 py-2 text-xs font-bold text-white hover:bg-violet-400 disabled:opacity-45 transition"
          >
            {discussing ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Send className="h-3.5 w-3.5" />}
            {discussing ? `Squad Thinking (${formatTimer(discussElapsedSec)})...` : "Ask Squad"}
          </button>
        </div>

        {/* Squad Discussion Thinking Progress Bar */}
        {discussing && (() => {
          const pct = Math.min(94, Math.max(10, Math.round((discussElapsedSec / 32) * 90) + 10));
          const stepTxt =
            discussElapsedSec < 8
              ? `Reading all ${state?.references.length || 0} references & ${footage.length || 520} catalog clips...`
              : discussElapsedSec < 18
                ? "Cross-checking installed Cloud Run L4 GPU Workshop gear (BiRefNet · Blender Cycles · Kornia)..."
                : "Drafting Layer 2 Squad breakdown & clickable first-test targets...";
          return (
            <div className="rounded-xl border border-violet-500/35 bg-zinc-950/90 p-3 space-y-2">
              <div className="flex items-center justify-between gap-2 text-xs">
                <span className="flex items-center gap-2 font-semibold text-violet-200">
                  <Loader2 className="h-3.5 w-3.5 animate-spin text-violet-400" />
                  {stepTxt}
                </span>
                <span className="font-mono text-[11px] font-bold text-violet-300">
                  {pct}% · {formatTimer(discussElapsedSec)}
                </span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-zinc-900">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-violet-500 via-fuchsia-400 to-cyan-400 transition-all duration-700"
                  style={{ width: `${pct}%` }}
                />
              </div>
            </div>
          );
        })()}

        {/* Discussion Thread */}
        {state?.discussion_history && state.discussion_history.length > 0 && (
          <div className="space-y-3 max-h-[420px] overflow-y-auto pr-1">
            {state.discussion_history.map((m) => (
              <div
                key={m.msg_id}
                className={`rounded-xl border p-3.5 space-y-2.5 text-xs ${
                  m.role === "director"
                    ? "border-amber-500/30 bg-amber-500/[0.06] ml-6"
                    : "border-zinc-800 bg-zinc-950/90 mr-4"
                }`}
              >
                <div className="flex items-center justify-between gap-2 text-[10px] font-bold uppercase tracking-wider">
                  <span className={m.role === "director" ? "text-amber-300" : "text-violet-300"}>
                    {m.role === "director" ? "Director Alex" : "Layer 2 Squad (VFX · Matte · 3D)"}
                  </span>
                </div>
                <p className="text-zinc-100 leading-relaxed whitespace-pre-line">{m.text}</p>

                {m.role === "squad" &&
                  ((m.ready_now && m.ready_now.length > 0) || (m.needs_prep && m.needs_prep.length > 0)) && (
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5 pt-1">
                      {m.ready_now && m.ready_now.length > 0 && (
                        <div className="rounded-lg border border-emerald-500/25 bg-emerald-500/[0.05] p-2.5 space-y-1">
                          <div className="text-[10px] font-bold uppercase text-emerald-300">Ready to Test Today</div>
                          <ul className="space-y-1 text-[11px] text-zinc-200 list-disc pl-3.5">
                            {m.ready_now.map((x, i) => (
                              <li key={i}>{x}</li>
                            ))}
                          </ul>
                        </div>
                      )}
                      {m.needs_prep && m.needs_prep.length > 0 && (
                        <div className="rounded-lg border border-amber-500/25 bg-amber-500/[0.05] p-2.5 space-y-1">
                          <div className="text-[10px] font-bold uppercase text-amber-300">Needs Prep / Assets / Filming</div>
                          <ul className="space-y-1 text-[11px] text-zinc-300 list-disc pl-3.5">
                            {m.needs_prep.map((x, i) => (
                              <li key={i}>{x}</li>
                            ))}
                          </ul>
                        </div>
                      )}
                    </div>
                  )}

                {m.role === "squad" && m.recommended_first_tests && m.recommended_first_tests.length > 0 && (() => {
                  const targets = resolveRecommendedTargets(m);
                  return (
                    <div className="rounded-lg border border-cyan-500/25 bg-cyan-500/[0.05] p-2.5 space-y-2">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="text-[10px] font-bold uppercase tracking-wider text-cyan-300">
                          Recommended First Tests · Click to Actually Launch on Cloud Run L4 GPU
                        </span>
                        {targets.length > 1 && (
                          <button
                            type="button"
                            disabled={practiceLoading}
                            onClick={() => void handleLaunchPracticeBatch(targets)}
                            className="rounded-lg border border-cyan-400/60 bg-cyan-500/20 px-2.5 py-1 text-[10px] font-bold text-cyan-100 hover:bg-cyan-500/35 disabled:opacity-45"
                          >
                            ▶ Launch All {targets.length} on L4 GPU (Parallel)
                          </button>
                        )}
                      </div>
                      {targets.length > 0 ? (
                        <div className="flex flex-wrap gap-2">
                          {targets.map((t, idx) => (
                            <button
                              key={`${t.ref_id}_${t.effect_id}_${idx}`}
                              type="button"
                              disabled={practiceLoading}
                              onClick={() => void handleStartPractice(t.ref_id, t.effect_id, "", t.label)}
                              className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-500/40 bg-zinc-950/90 px-2.5 py-1.5 text-[11px] font-semibold text-cyan-100 hover:border-cyan-400 hover:bg-cyan-500/15 disabled:opacity-45 transition"
                            >
                              <Play className="h-3 w-3 text-cyan-400" />
                              {t.label}
                            </button>
                          ))}
                        </div>
                      ) : (
                        <div className="text-[11px] text-cyan-200">
                          {m.recommended_first_tests.join(" · ")}
                        </div>
                      )}
                    </div>
                  );
                })()}

                {m.role === "squad" && m.suggested_upgrades && m.suggested_upgrades.length > 0 && (
                  <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-violet-500/25 bg-violet-500/[0.06] p-2.5">
                    <div className="text-[11px] text-zinc-300 space-y-0.5">
                      <div className="text-[10px] font-bold uppercase text-violet-300">
                        Suggested Prep Upgrades ({m.suggested_upgrades.length})
                      </div>
                      {m.suggested_upgrades.map((u, i) => (
                        <div key={i}>
                          <span className="font-mono text-violet-200">[{u.node_id}]</span> {u.text}
                        </div>
                      ))}
                    </div>
                    <button
                      type="button"
                      disabled={queuingMsgId === m.msg_id || Boolean(queuedMsgIds[m.msg_id])}
                      onClick={() => void handleQueueUpgradesDirect(m.msg_id, m.suggested_upgrades || [])}
                      className={`shrink-0 rounded-lg border px-3 py-1.5 text-[11px] font-semibold transition ${
                        queuedMsgIds[m.msg_id]
                          ? "border-emerald-400/60 bg-emerald-500/20 text-emerald-200"
                          : "border-violet-400 bg-violet-500/25 text-violet-100 hover:bg-violet-500/35"
                      }`}
                    >
                      {queuedMsgIds[m.msg_id]
                        ? "✓ Queued to Pipeline"
                        : queuingMsgId === m.msg_id
                          ? "Queuing..."
                          : "Queue Upgrades to Pipeline"}
                    </button>
                  </div>
                )}
              </div>
            ))}
          </div>
        )}
      </section>

      {/* 2. REFERENCE BREAKDOWN ("TELL ME EVERYTHING YOU SAW") */}
      {state && state.references.length > 0 && (
        <section className="rounded-2xl border border-zinc-800 bg-zinc-900/40 p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-xs font-bold uppercase tracking-wider text-amber-300">
                1. Reference Effect Breakdown
              </span>
              <select
                value={activeRef?.ref_id || ""}
                onChange={(e) => setSelectedRefId(e.target.value)}
                className="max-w-md rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1 text-xs text-zinc-100"
              >
                {state.references.map((r) => (
                  <option key={r.ref_id} value={r.ref_id}>
                    {r.title} ({r.effects.length} effects · {r.source_kind})
                  </option>
                ))}
              </select>
              {activeRef && activeRef.effects.length > 1 && (
                <button
                  type="button"
                  disabled={practiceLoading}
                  onClick={() =>
                    void handleLaunchPracticeBatch(
                      activeRef.effects.map((e) => ({
                        ref_id: activeRef.ref_id,
                        effect_id: e.effect_id,
                        label: e.name,
                      }))
                    )
                  }
                  className="rounded-lg border border-cyan-400/50 bg-cyan-500/15 px-2.5 py-1 text-[11px] font-bold text-cyan-100 hover:bg-cyan-500/30 disabled:opacity-45 transition"
                >
                  ▶ Launch All {activeRef.effects.length} Effects (Parallel)
                </button>
              )}
            </div>

            {/* Speak to pick an effect without typing timestamps! */}
            {activeRef && (
              <div className="flex items-center gap-2">
                <VoiceMicButton
                  disabled={matchingSpoken || practiceLoading}
                  onTranscript={(spoken) => {
                    setSpokenPickText(spoken);
                    void handleSpokenPickAndTrain(spoken);
                  }}
                />
                <input
                  type="text"
                  value={spokenPickText}
                  onChange={(e) => setSpokenPickText(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && spokenPickText.trim()) void handleSpokenPickAndTrain(spokenPickText);
                  }}
                  placeholder="Say 'I like the cutout zoom effect — build it'..."
                  className="w-64 rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100 placeholder:text-zinc-500"
                />
              </div>
            )}
          </div>

          {activeRef && (
            <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-3">
              {activeRef.effects.map((eff) => (
                <div
                  key={eff.effect_id}
                  className="rounded-xl border border-zinc-800 bg-zinc-950/85 p-3.5 flex flex-col justify-between gap-3"
                >
                  <div className="space-y-2">
                    <div className="flex items-start justify-between gap-2">
                      <div>
                        <div className="text-sm font-bold text-zinc-100">{eff.name}</div>
                        <div className="font-mono text-[10px] text-cyan-300">
                          {eff.start_s.toFixed(1)}s – {eff.end_s.toFixed(1)}s · {eff.difficulty}
                        </div>
                      </div>
                      <div className="flex flex-wrap gap-1 justify-end">
                        {eff.required_captains.map((c) => (
                          <span
                            key={c}
                            className="rounded border border-violet-500/35 bg-violet-500/15 px-1.5 py-0.5 font-mono text-[9px] text-violet-200"
                          >
                            {c}
                          </span>
                        ))}
                      </div>
                    </div>
                    {eff.slice_video_url &&
                      (/\.(jpg|jpeg|png|webp)(\?|$)/i.test(eff.slice_video_url) ? (
                        <img
                          src={mediaUrl(eff.slice_video_url) || undefined}
                          alt={eff.name}
                          className="w-full h-40 rounded-lg border border-zinc-800 bg-black object-contain"
                        />
                      ) : (
                        <video
                          src={mediaUrl(eff.slice_video_url) || undefined}
                          controls
                          muted
                          playsInline
                          className="w-full h-36 rounded-lg border border-zinc-800 bg-black object-cover"
                        />
                      ))}
                    <p className="text-xs text-zinc-300 leading-snug">{eff.summary}</p>
                    {eff.how_hollywood_built_it && (
                      <p className="text-[11px] text-zinc-400 leading-snug">
                        <strong className="text-zinc-300">Hollywood Craft:</strong> {eff.how_hollywood_built_it}
                      </p>
                    )}
                    <div className="text-[10px] text-zinc-500">
                      <strong>Catalog Needs:</strong> {eff.footage_needed}
                    </div>
                  </div>

                  <button
                    type="button"
                    disabled={practiceLoading}
                    onClick={() => void handleStartPractice(activeRef.ref_id, eff.effect_id)}
                    className="w-full inline-flex items-center justify-center gap-1.5 rounded-xl bg-amber-400 px-3 py-2 text-xs font-bold text-zinc-950 hover:bg-amber-300 disabled:opacity-50 transition"
                  >
                    {practiceLoading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Rocket className="h-3.5 w-3.5" />}
                    Recreate With Our Catalog (Cloud GPU)
                  </button>
                </div>
              ))}
            </div>
          )}
        </section>
      )}

      {/* 3. SIDE-BY-SIDE PRACTICE TEST STAGE (ALWAYS VISIBLE SO YOU KNOW WHERE TESTS APPEAR!) */}
      {!activeSession ? (
        <section className="rounded-2xl border border-dashed border-amber-500/35 bg-zinc-900/30 p-6 text-center space-y-1.5">
          <div className="inline-flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-amber-300">
            <Play className="h-3.5 w-3.5" />
            2. Practice Test Stage (Side-by-Side Reference vs Tex Output)
          </div>
          <p className="text-xs text-zinc-400 max-w-xl mx-auto">
            This is where every 4-second Cloud GPU practice test plays side-by-side against your reference clip — with
            voice feedback to iterate, <strong>Graduate to Catalog</strong>, and <strong>Log Gap &amp; Move On</strong>.
            Click <strong>Recreate With Our Catalog (Cloud GPU)</strong> on any effect card above to launch your first test here!
          </p>
        </section>
      ) : (
        <section className="rounded-2xl border border-amber-500/30 bg-zinc-900/50 p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="space-y-0.5">
              <div className="flex flex-wrap items-center gap-2 text-[11px] font-bold uppercase tracking-wider text-amber-300">
                <Play className="h-3.5 w-3.5" />
                2. Practice Stage · {activeSession.effect_name}
                <span className="rounded border border-zinc-700 bg-zinc-950 px-2 py-0.5 font-mono text-[10px] text-zinc-300">
                  {activeSession.status.toUpperCase()} · Attempt #{latestAttempt?.attempt_num || 1}
                </span>
              </div>
              <div className="flex flex-wrap items-center gap-2 text-[11px] text-zinc-400">
                <span>
                  <strong className="text-zinc-200">Catalog Clips Squad Picked:</strong>{" "}
                  {activeSession.selected_clip_labels.join(", ") || "Auto"}
                </span>
                <button
                  type="button"
                  onClick={() => setShowClipPicker((v) => !v)}
                  className="text-cyan-300 hover:underline"
                >
                  {showClipPicker ? "Hide clip override" : "Swap clips"}
                </button>
              </div>
            </div>

            {state && state.sessions.length > 1 && (
              <select
                value={activeSession.session_id}
                onChange={(e) => setSelectedSessionId(e.target.value)}
                className="rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1 text-xs text-zinc-200"
              >
                {state.sessions.map((s) => (
                  <option key={s.session_id} value={s.session_id}>
                    {s.effect_name} ({s.attempts.length} try · {s.status})
                  </option>
                ))}
              </select>
            )}
          </div>

          {activeSession.catalog_gap_note && (
            <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-[11px] text-amber-200">
              <strong>Catalog Self-Service Note (Auto-sent to Standup → Catalog Captain):</strong>{" "}
              {activeSession.catalog_gap_note}
            </div>
          )}

          {showClipPicker && footage.length > 0 && (
            <div className="rounded-xl border border-zinc-800 bg-zinc-950/90 p-3 space-y-2">
              <div className="text-[11px] font-semibold text-zinc-300">
                Optional Override: Pick 1–3 Clips for Next Practice Attempt ({overrideClipIds.length} selected)
              </div>
              <div className="flex flex-wrap gap-1.5 max-h-28 overflow-y-auto">
                {footage.slice(0, 45).map((f) => {
                  const sel = overrideClipIds.includes(f.clip_id);
                  return (
                    <button
                      key={f.clip_id}
                      type="button"
                      onClick={() =>
                        setOverrideClipIds((prev) =>
                          prev.includes(f.clip_id)
                            ? prev.filter((x) => x !== f.clip_id)
                            : [...prev, f.clip_id].slice(0, 3)
                        )
                      }
                      className={`rounded-md border px-2 py-0.5 text-[10px] font-mono ${
                        sel
                          ? "border-cyan-400 bg-cyan-500/20 text-cyan-200"
                          : "border-zinc-800 bg-zinc-900 text-zinc-400 hover:border-zinc-600"
                      }`}
                    >
                      {f.filename}
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {/* SIDE-BY-SIDE VIDEO PLAYERS */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="space-y-1.5">
              <div className="text-[11px] font-bold uppercase tracking-wider text-zinc-400">
                Reference Effect
              </div>
              <div className="overflow-hidden rounded-xl border border-zinc-800 bg-black aspect-video flex items-center justify-center">
                {activeSession.reference_slice_url ? (
                  /\.(jpg|jpeg|png|webp)(\?|$)/i.test(activeSession.reference_slice_url) ? (
                    <img
                      src={mediaUrl(activeSession.reference_slice_url) || undefined}
                      alt={activeSession.effect_name}
                      className="w-full h-full object-contain"
                    />
                  ) : (
                    <video
                      key={activeSession.reference_slice_url}
                      src={mediaUrl(activeSession.reference_slice_url) || undefined}
                      controls
                      playsInline
                      className="w-full h-full object-contain"
                    />
                  )
                ) : (
                  <div className="p-6 text-center text-xs text-zinc-400">
                    Scene Description Reference — {activeSession.effect_brief}
                  </div>
                )}
              </div>
            </div>

            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-[11px] font-bold uppercase tracking-wider text-amber-300">
                <span>Layer 2 Squad · Tex Practice Output</span>
                {latestAttempt?.elapsed_s ? (
                  <span className="font-mono text-[10px] text-zinc-400">{latestAttempt.elapsed_s}s on L4 GPU</span>
                ) : null}
              </div>
              <div className="overflow-hidden rounded-xl border border-amber-500/35 bg-black aspect-video flex items-center justify-center">
                {latestAttempt?.output_video_url ? (
                  <video
                    key={latestAttempt.output_video_url}
                    src={mediaUrl(latestAttempt.output_video_url) || undefined}
                    controls
                    playsInline
                    className="w-full h-full object-contain"
                  />
                ) : latestAttempt?.status === "failed" ? (
                  <div className="p-5 text-xs text-rose-300 space-y-2 max-w-md">
                    <div className="font-bold">Attempt #{latestAttempt.attempt_num} hit an execution error:</div>
                    <pre className="whitespace-pre-wrap text-[10px] text-rose-200/80 max-h-32 overflow-y-auto">
                      {latestAttempt.error_message}
                    </pre>
                  </div>
                ) : (() => {
                  const startedMs = latestAttempt?.created_at ? Date.parse(latestAttempt.created_at) : nowMs;
                  const liveSecs = Math.max(0, Math.round((nowMs - startedMs) / 1000));
                  const basePct = latestAttempt?.progress_pct || 30;
                  const smoothPct = Math.min(95, Math.max(basePct, Math.min(basePct + Math.floor(liveSecs / 4), 92)));
                  return (
                    <div className="w-full max-w-md px-6 space-y-3 text-center">
                      <div className="flex items-center justify-center gap-2 text-xs font-bold text-cyan-300">
                        <Loader2 className="h-4 w-4 animate-spin" />
                        <span>Cloud Run NVIDIA L4 GPU · {smoothPct}%</span>
                        <span className="font-mono text-zinc-400">({formatTimer(liveSecs)})</span>
                      </div>
                      <div className="h-2.5 w-full overflow-hidden rounded-full bg-zinc-900 border border-zinc-800">
                        <div
                          className="h-full rounded-full bg-gradient-to-r from-cyan-500 via-sky-400 to-emerald-400 transition-all duration-700"
                          style={{ width: `${smoothPct}%` }}
                        />
                      </div>
                      <div className="text-[11px] text-zinc-300">
                        {latestAttempt?.stage_label || "Rendering 4s practice test on NVIDIA L4 GPU (~45–90s)..."}
                      </div>
                      <div className="grid grid-cols-4 gap-1 text-[9px] font-mono">
                        {[
                          { min: 20, label: "1. Recipe" },
                          { min: 35, label: "2. L4 Boot" },
                          { min: 60, label: "3. GPU Render" },
                          { min: 88, label: "4. MP4 Upload" },
                        ].map((st) => (
                          <div
                            key={st.label}
                            className={`rounded px-1 py-0.5 border ${
                              smoothPct >= st.min
                                ? "border-cyan-500/50 bg-cyan-500/15 text-cyan-200"
                                : "border-zinc-800 bg-zinc-900 text-zinc-500"
                            }`}
                          >
                            {st.label}
                          </div>
                        ))}
                      </div>
                    </div>
                  );
                })()}
              </div>
            </div>
          </div>

          {/* Squad Lane Split + Notes */}
          {latestAttempt && (
            <div className="rounded-xl border border-zinc-800 bg-zinc-950/80 p-3.5 space-y-2 text-xs">
              <div className="text-zinc-200">
                <strong className="text-cyan-300">Squad Notes:</strong> {latestAttempt.captain_notes}
              </div>
              {Object.keys(latestAttempt.lane_split || {}).length > 0 && (
                <div className="flex flex-wrap gap-2 text-[11px]">
                  {Object.entries(latestAttempt.lane_split).map(([k, v]) => (
                    <span
                      key={k}
                      className="rounded-lg border border-zinc-800 bg-zinc-900 px-2.5 py-1 text-zinc-300"
                    >
                      <strong className="font-mono text-violet-300">{k}:</strong> {v}
                    </span>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* VOICE FEEDBACK TO ITERATE + GRADUATE OR LOG GAP & MOVE ON */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-3 pt-1">
            <div className="lg:col-span-7 flex flex-wrap items-center gap-2 rounded-xl border border-zinc-800 bg-zinc-950/70 p-3">
              <VoiceMicButton
                disabled={practiceLoading || parkingGap}
                onTranscript={(spoken) => {
                  const full = iterateFeedback.trim() ? `${iterateFeedback.trim()} ${spoken}` : spoken;
                  setIterateFeedback(full);
                }}
              />
              <input
                type="text"
                value={iterateFeedback}
                onChange={(e) => setIterateFeedback(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !practiceLoading) void handleIterateSession();
                }}
                placeholder="Speak or type to the Squad (e.g. 'Tighten the cutout edge, kill the glow, make it hit faster')..."
                className="flex-1 min-w-[200px] rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-2 text-xs text-zinc-100 placeholder:text-zinc-500"
              />
              <button
                type="button"
                disabled={practiceLoading}
                onClick={() => void handleIterateSession()}
                className="inline-flex items-center gap-1.5 rounded-xl border border-amber-400/60 bg-amber-400/20 px-3.5 py-2 text-xs font-semibold text-amber-100 hover:bg-amber-400/30 disabled:opacity-50"
              >
                {practiceLoading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Send className="h-3.5 w-3.5" />}
                Iterate on Cloud GPU
              </button>
            </div>

            <div className="lg:col-span-5 flex flex-col gap-2 rounded-xl border border-emerald-500/30 bg-emerald-500/[0.05] p-3">
              <div className="flex items-center gap-1.5">
                <VoiceMicButton
                  disabled={graduating || parkingGap}
                  onTranscript={(spoken) => setTasteNote((p) => (p ? `${p} ${spoken}` : spoken))}
                />
                <input
                  type="text"
                  value={tasteNote}
                  onChange={(e) => setTasteNote(e.target.value)}
                  placeholder="Speak/type taste rule or why to park for Round 2..."
                  className="flex-1 min-w-0 rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-[11px] text-zinc-100 placeholder:text-zinc-500"
                />
              </div>
              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  disabled={graduating || !latestAttempt?.output_video_url}
                  onClick={() => void handleGraduate()}
                  className="inline-flex items-center justify-center gap-1.5 rounded-xl bg-emerald-500 px-3 py-2 text-xs font-bold text-zinc-950 hover:bg-emerald-400 disabled:opacity-45 transition"
                >
                  {graduating ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Award className="h-3.5 w-3.5" />}
                  Graduate to Catalog
                </button>
                <button
                  type="button"
                  disabled={parkingGap}
                  onClick={() => void handleParkGap()}
                  className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-amber-500/50 bg-amber-500/15 px-3 py-2 text-xs font-semibold text-amber-200 hover:bg-amber-500/25 disabled:opacity-45 transition"
                >
                  {parkingGap ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Layers className="h-3.5 w-3.5" />}
                  Log Gap &amp; Move On
                </button>
              </div>
            </div>
          </div>

          {/* LIVE PIPELINE SYNC RECEIPTS (PROOF EVERY LEARNING/UPGRADE/CRITIC NOTE SYNCED!) */}
          {activeSession.pipeline_sync_receipts && activeSession.pipeline_sync_receipts.length > 0 && (
            <div className="rounded-xl border border-violet-500/30 bg-violet-500/[0.05] p-3 space-y-1.5">
              <div className="flex items-center gap-1.5 text-[10px] font-bold uppercase tracking-wider text-violet-300">
                <CheckCircle2 className="h-3.5 w-3.5" />
                Live Synced Into Main Pipeline Brain ({activeSession.pipeline_sync_receipts.length})
              </div>
              <ul className="space-y-0.5 text-[11px] text-zinc-300">
                {activeSession.pipeline_sync_receipts.map((rec, i) => (
                  <li key={i}>• {rec}</li>
                ))}
              </ul>
            </div>
          )}
        </section>
      )}

      {/* 4. PERMANENT MASTERED EFFECTS CATALOG */}
      <section className="rounded-2xl border border-zinc-800 bg-zinc-900/40 p-5 space-y-4">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-emerald-300">
            <Award className="h-4 w-4" />
            Mastered Effects Catalog ({state?.mastered_effects.length || 0} Graduated Effects)
          </div>
          <span className="text-[11px] text-zinc-500">
            Permanent Tex-approved effects ready for VFX Foundry on future videos
          </span>
        </div>

        {!state || state.mastered_effects.length === 0 ? (
          <div className="rounded-xl border border-dashed border-zinc-800 bg-zinc-950/60 p-8 text-center text-xs text-zinc-500">
            No effects graduated yet — drop a reference link or film scene above, jam with the Layer 2 Squad, and
            graduate your first signature effect!
          </div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
            {state.mastered_effects.map((fx) => (
              <div
                key={fx.catalog_effect_id}
                className="rounded-xl border border-emerald-500/25 bg-zinc-950/90 p-3.5 space-y-2.5"
              >
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <div className="text-sm font-bold text-zinc-100">{fx.name}</div>
                    <div className="text-[10px] font-mono text-emerald-300">
                      {fx.required_captains.join(" + ")}
                    </div>
                  </div>
                  <Film className="h-4 w-4 text-emerald-400 shrink-0" />
                </div>
                {fx.winning_demo_url && (
                  <video
                    src={mediaUrl(fx.winning_demo_url) || undefined}
                    controls
                    playsInline
                    className="w-full aspect-video rounded-lg border border-zinc-800 bg-black"
                  />
                )}
                <p className="text-xs text-zinc-300 leading-snug">{fx.summary}</p>
                {fx.taste_notes.length > 0 && (
                  <div className="rounded-lg border border-zinc-800 bg-zinc-900/70 p-2 text-[11px] text-zinc-400 space-y-0.5">
                    <div className="text-[10px] font-bold uppercase text-amber-300">Alex &amp; Tex Taste Notes</div>
                    {fx.taste_notes.map((n, i) => (
                      <div key={i}>• {n}</div>
                    ))}
                  </div>
                )}
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
