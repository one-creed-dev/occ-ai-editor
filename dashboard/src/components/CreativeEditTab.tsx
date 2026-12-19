"use client";

import React, { useEffect, useState } from "react";
import {
  CheckCircle2,
  Cloud,
  FileUp,
  Film,
  Layers,
  Loader2,
  RefreshCw,
  Scissors,
  Sparkles,
  Wand2,
} from "lucide-react";
import {
  api,
  CreativeEditCatalogResponse,
  CreativeEditConceptItem,
  CreativeEditPlan,
  CreativeEditPlansResponse,
  EffectRecipeItem,
  mediaUrl,
} from "@/lib/api";
import { InteractiveTimelinePanel } from "@/components/InteractiveTimelinePanel";

interface CreativeEditTabProps {
  projectId: string;
  activeEffectId?: string;
  composingLabel: string | null;
  onApplyCameraEffect: (fx: EffectRecipeItem) => Promise<void>;
  onRefreshProject?: () => Promise<void>;
  onOpenBrain?: () => void;
}

const CATEGORY_LABELS: Record<string, string> = {
  cutaway: "Cutaway",
  rhythm: "Rhythm / Flicker",
  matte_layer: "Matte Layer",
  optical_transition: "Optical Transition",
  frame_pip: "Frame / PiP",
  genai_opt_in: "Opt-In GenAI",
};

function ConceptSnippetPlayer({
  videoUrl,
  durationBadge,
  label,
}: {
  videoUrl: string;
  durationBadge: string;
  label: string;
}) {
  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between gap-2">
        <span className="text-[10px] font-mono text-zinc-400 truncate">{label}</span>
        <span className="rounded-md border border-emerald-500/35 bg-emerald-500/15 px-2 py-0.5 font-mono text-[10px] font-semibold text-emerald-200 shrink-0">
          {durationBadge} · loops
        </span>
      </div>
      <video
        src={videoUrl}
        controls
        loop
        playsInline
        preload="metadata"
        className="w-full max-h-56 rounded-lg border border-zinc-800 bg-black object-contain"
      />
    </div>
  );
}

export function CreativeEditTab({
  projectId,
  activeEffectId = "none",
  composingLabel,
  onApplyCameraEffect,
  onRefreshProject,
  onOpenBrain,
}: CreativeEditTabProps) {
  const [catalog, setCatalog] = useState<CreativeEditCatalogResponse | null>(null);
  const [plansData, setPlansData] = useState<CreativeEditPlansResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [catFilter, setCatFilter] = useState<string>("all");

  const [demoLoadingTool, setDemoLoadingTool] = useState<string | null>(null);
  const [modeTab, setModeTab] = useState<"davinci" | "from_scratch">("davinci");
  const [selectedStyle, setSelectedStyle] = useState("archival_wire_flicker");
  const [brief, setBrief] = useState("");
  const [allowGenai, setAllowGenai] = useState(false);
  const [planning, setPlanning] = useState(false);

  const [xmlFile, setXmlFile] = useState<File | null>(null);
  const [polishBrief, setPolishBrief] = useState(
    "Keep the core edit backbone, polish weak transitions with 35mm flashes/whip-pans, and finish the intro & outro using the 520-clip archive."
  );
  const [importNote, setImportNote] = useState<string | null>(null);

  const [dispatchingPlanId, setDispatchingPlanId] = useState<string | null>(null);
  const [banner, setBanner] = useState<string | null>(null);
  const [errMsg, setErrMsg] = useState<string | null>(null);

  const loadAll = async () => {
    setLoading(true);
    setErrMsg(null);
    try {
      const [catRes, plRes] = await Promise.all([
        api.creativeEditCatalog(projectId),
        api.listCreativeEditPlans(projectId),
      ]);
      setCatalog(catRes);
      setPlansData(plRes);
    } catch (e) {
      setErrMsg(e instanceof Error ? e.message : "Could not load Creative Edit catalog.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadAll();
  }, [projectId]);

  const handleDemoTool = async (concept: CreativeEditConceptItem) => {
    setDemoLoadingTool(concept.tool);
    setErrMsg(null);
    setBanner(null);
    try {
      const res = await api.demoCreativeEditTool(projectId, {
        tool: concept.tool,
        dispatch_cloud: true,
        target_height: 720,
      });
      setBanner(
        res.dispatched
          ? `Dispatched isolated "${concept.label}" demo (${res.plan.plan_id}) to Cloud Run (${res.region}, 0% laptop CPU). Click Refresh in ~40s to watch it right on this card!`
          : `Saved isolated "${concept.label}" demo plan (${res.plan.plan_id}).`
      );
      await loadAll();
    } catch (e) {
      setErrMsg(e instanceof Error ? e.message : "Could not launch concept demo.");
    } finally {
      setDemoLoadingTool(null);
    }
  };

  const handleAuthorPlan = async (e: React.FormEvent) => {
    e.preventDefault();
    setPlanning(true);
    setErrMsg(null);
    setBanner(null);
    try {
      await api.createCreativeEditPlan(projectId, {
        style_name: selectedStyle,
        brief,
        allow_genai: allowGenai,
      });
      await loadAll();
      if (onRefreshProject) await onRefreshProject();
    } catch (e) {
      setErrMsg(e instanceof Error ? e.message : "Failed to author Creative Edit EDL.");
    } finally {
      setPlanning(false);
    }
  };

  const handleImportDavinci = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!xmlFile) return;
    setPlanning(true);
    setErrMsg(null);
    setImportNote(null);
    try {
      const res = await api.importDavinciFcpxml(projectId, xmlFile, polishBrief, allowGenai);
      setImportNote(
        `Matched ${res.import_summary.resolved_count}/${res.import_summary.total_video_clips} raw clips from "${res.import_summary.timeline_name}" in your GCS catalog.`
      );
      setXmlFile(null);
      await loadAll();
    } catch (e) {
      setErrMsg(e instanceof Error ? e.message : "DaVinci FCPXML import failed.");
    } finally {
      setPlanning(false);
    }
  };

  const handleRenderCloud = async (plan: CreativeEditPlan) => {
    setDispatchingPlanId(plan.plan_id);
    setErrMsg(null);
    setBanner(null);
    try {
      const res = await api.renderCreativeEditCloud(projectId, plan.plan_id, 720);
      setBanner(
        `Dispatched ${plan.plan_id} to Cloud Run (${res.region}, 0% laptop CPU). Click Refresh in ~45s to inspect the render & Transition Contact Sheet!`
      );
    } catch (e) {
      setErrMsg(e instanceof Error ? e.message : "Cloud Run dispatch failed.");
    } finally {
      setDispatchingPlanId(null);
    }
  };

  const concepts = catalog?.concepts || [];
  const filteredConcepts = concepts.filter((c) => {
    if (catFilter === "all") return true;
    if (catFilter === "transitions") return c.category === "optical_transition";
    if (catFilter === "cutaways") return c.category === "cutaway" || c.category === "matte_layer" || c.category === "frame_pip";
    if (catFilter === "rhythm") return c.category === "rhythm";
    if (catFilter === "genai") return c.kind === "genai_opt_in";
    return true;
  });

  const nonDemoPlans = (plansData?.plans || []).filter((p) => !p.style_name.startsWith("demo:"));

  return (
    <div className="space-y-6">
      {errMsg && (
        <div className="rounded-xl border border-red-500/40 bg-red-500/10 px-4 py-2.5 text-xs text-red-200">
          {errMsg}
        </div>
      )}
      {banner && (
        <div className="rounded-xl border border-emerald-500/40 bg-emerald-500/10 px-4 py-2.5 text-xs text-emerald-200 flex flex-wrap items-center justify-between gap-2">
          <span>{banner}</span>
          <button
            type="button"
            onClick={() => void loadAll()}
            className="inline-flex items-center gap-1 rounded-lg bg-emerald-500/20 px-2.5 py-1 text-[11px] font-semibold text-emerald-100 hover:bg-emerald-500/30"
          >
            <RefreshCw className="h-3 w-3" /> Refresh
          </button>
        </div>
      )}

      {/* SECTION 0 (PRIMARY): FIRST-PRINCIPLES INTERACTIVE MULTI-TRACK TIMELINE */}
      <InteractiveTimelinePanel projectId={projectId} />

      {/* SECTION 1: VISUAL CONCEPTS & TECHNIQUE CATALOG */}
      <section className="rounded-2xl border border-zinc-800 bg-zinc-900/55 p-5 space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-3 border-b border-zinc-800 pb-4">
          <div className="space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              <Layers className="h-4 w-4 text-amber-400" />
              <h3 className="text-sm font-bold text-zinc-100">
                Editing Concepts &amp; Technique Catalog ({concepts.length} core tools · {(catalog?.camera_rhythm_effects || []).length} camera effects)
              </h3>
              <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 text-[10px] font-medium text-emerald-300">
                <Cloud className="inline h-3 w-3 mr-1" />
                Cloud Demos · 0% Laptop CPU
              </span>
            </div>
            <p className="text-xs text-zinc-400">
              Every move the Editor Captain knows how to execute. Inspect real examples on Tex&apos;s clips below, or click{" "}
              <strong className="text-zinc-200">Demo on Our Clips (Cloud)</strong> to verify any single concept in isolation before combining them.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            {[
              { id: "all", label: `All (${concepts.length})` },
              { id: "cutaways", label: "Cutaways & Matte" },
              { id: "transitions", label: "Transitions" },
              { id: "rhythm", label: "Flicker / Rhythm" },
              { id: "genai", label: "Opt-In GenAI" },
            ].map((f) => (
              <button
                key={f.id}
                type="button"
                onClick={() => setCatFilter(f.id)}
                className={`rounded-lg px-2.5 py-1 text-[11px] font-medium transition ${
                  catFilter === f.id
                    ? "bg-amber-400 text-zinc-950 font-bold"
                    : "border border-zinc-800 bg-zinc-950 text-zinc-400 hover:text-zinc-100"
                }`}
              >
                {f.label}
              </button>
            ))}
            <button
              type="button"
              onClick={() => void loadAll()}
              className="inline-flex items-center gap-1 rounded-lg border border-zinc-800 bg-zinc-950 px-2.5 py-1 text-[11px] text-zinc-300 hover:border-zinc-700"
            >
              <RefreshCw className={`h-3 w-3 ${loading ? "animate-spin" : ""}`} /> Refresh
            </button>
          </div>
        </div>

        {loading && concepts.length === 0 ? (
          <div className="flex items-center justify-center py-12 text-xs text-zinc-400 gap-2">
            <Loader2 className="h-4 w-4 animate-spin text-amber-400" /> Loading Editing Concept Catalog...
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            {filteredConcepts.map((c) => {
              const isolatedUrl = mediaUrl(c.demo_plan?.rendered_video_url);
              const isolatedSheet = mediaUrl(c.demo_plan?.transition_contact_sheet_url);
              const liveEx = c.live_examples[0];
              const snippetUrl = mediaUrl(liveEx?.snippet_url || liveEx?.rendered_video_url);
              const firstTs = liveEx?.timestamps?.[0];
              const isDemoBusy = demoLoadingTool === c.tool;

              return (
                <div
                  key={c.tool}
                  className="rounded-2xl border border-zinc-800 bg-zinc-950/75 p-4 flex flex-col justify-between gap-3"
                >
                  <div className="space-y-2.5">
                    <div className="flex flex-wrap items-start justify-between gap-2">
                      <div>
                        <div className="flex flex-wrap items-center gap-2">
                          <h4 className="text-sm font-bold text-zinc-100">{c.label}</h4>
                          <span className="rounded bg-zinc-800 px-1.5 py-0.5 text-[10px] font-mono text-zinc-300">
                            {CATEGORY_LABELS[c.category] || c.category}
                          </span>
                          <span
                            className={`rounded px-1.5 py-0.5 text-[10px] font-mono ${
                              c.kind === "genai_opt_in"
                                ? "bg-purple-500/15 text-purple-300 border border-purple-500/30"
                                : "bg-emerald-500/15 text-emerald-300 border border-emerald-500/25"
                            }`}
                          >
                            {c.kind === "genai_opt_in"
                              ? `Opt-In GenAI (≤${c.max_duration_s ?? 1.5}s)`
                              : "Programmatic · $0"}
                          </span>
                        </div>
                        <div className="font-mono text-[10px] text-zinc-500 mt-0.5">{c.tool}</div>
                      </div>

                      {c.supports_demo && (
                        <button
                          type="button"
                          disabled={isDemoBusy}
                          onClick={() => void handleDemoTool(c)}
                          className="inline-flex items-center gap-1.5 rounded-xl border border-amber-400/40 bg-amber-400/15 px-3 py-1.5 text-[11px] font-semibold text-amber-200 hover:bg-amber-400/25 disabled:opacity-40 shrink-0"
                        >
                          {isDemoBusy ? (
                            <Loader2 className="h-3 w-3 animate-spin" />
                          ) : (
                            <Cloud className="h-3 w-3" />
                          )}
                          {isolatedUrl ? "Re-run Demo (Cloud)" : "Demo on Our Clips"}
                        </button>
                      )}
                    </div>

                    <p className="text-xs text-zinc-300 leading-relaxed">{c.description}</p>
                    <p className="text-[11px] text-zinc-400">
                      <strong className="text-zinc-300">Best used for:</strong> {c.best_used_for}
                    </p>

                    {c.default_params && Object.keys(c.default_params).length > 0 && (
                      <div className="flex flex-wrap gap-1.5">
                        {Object.entries(c.default_params).map(([k, v]) => (
                          <span
                            key={k}
                            className="rounded border border-zinc-800 bg-zinc-900 px-2 py-0.5 font-mono text-[10px] text-zinc-400"
                          >
                            {k}={String(v)}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>

                  {/* Real-Clip Visual Demo / Live Proof */}
                  <div className="border-t border-zinc-800/80 pt-3 space-y-2">
                    {isolatedUrl ? (
                      <div className="space-y-2">
                        <div className="flex items-center justify-between text-[10px]">
                          <span className="font-semibold text-emerald-300">
                            ✓ Isolated Concept Demo Rendered ({c.demo_plan?.plan_id})
                          </span>
                          {c.demo_plan?.critic_score ? (
                            <span className="font-mono text-zinc-400">
                              QC {c.demo_plan.critic_score.toFixed(1)}/10
                            </span>
                          ) : null}
                        </div>
                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                          <ConceptSnippetPlayer
                            videoUrl={isolatedUrl}
                            durationBadge="4.2s isolated demo"
                            label="Isolated Demo MP4"
                          />
                          {isolatedSheet && (
                            <div className="space-y-1">
                              <div className="text-[10px] font-mono text-zinc-400">
                                Contact Sheet [PRE | CUT | POST]
                              </div>
                              <img
                                src={isolatedSheet}
                                alt={`${c.tool} demo sheet`}
                                className="w-full max-h-56 rounded-lg border border-zinc-800 object-contain bg-black"
                              />
                            </div>
                          )}
                        </div>
                      </div>
                    ) : snippetUrl && liveEx ? (
                      <div className="space-y-2">
                        <div className="flex flex-wrap items-center justify-between gap-2 text-[10px]">
                          <span className="text-cyan-300 font-semibold">
                            Focused Micro-Clip ({liveEx.snippet_start_s?.toFixed(1) ?? "0.0"}s → {liveEx.snippet_end_s?.toFixed(1) ?? "2.5"}s from {liveEx.plan_id})
                          </span>
                          <div className="flex flex-wrap gap-1">
                            {liveEx.timestamps.slice(0, 2).map((ts, idx) => (
                              <span
                                key={idx}
                                className="rounded bg-zinc-900 border border-zinc-800 px-1.5 py-0.5 font-mono text-[10px] text-zinc-300"
                              >
                                {ts.clips[0] ? ts.clips[0] : `${ts.start_s.toFixed(1)}s`}
                              </span>
                            ))}
                          </div>
                        </div>
                        <ConceptSnippetPlayer
                          videoUrl={snippetUrl}
                          durationBadge={`${(liveEx.snippet_duration_s ?? 2.4).toFixed(1)}s clip`}
                          label={firstTs?.rationale || `Trimmed strictly to ${c.label}`}
                        />
                      </div>
                    ) : c.demo_plan ? (
                      <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-[11px] text-amber-200 flex items-center justify-between gap-2">
                        <span>
                          Isolated demo <strong>{c.demo_plan.plan_id}</strong> queued/saved — click Refresh once Cloud Run finishes (~40s).
                        </span>
                        <button
                          type="button"
                          onClick={() => void loadAll()}
                          className="underline text-amber-100 shrink-0"
                        >
                          Refresh
                        </button>
                      </div>
                    ) : (
                      <div className="rounded-lg border border-dashed border-zinc-800 bg-zinc-900/40 px-3 py-2.5 text-[11px] text-zinc-500">
                        {c.supports_demo
                          ? "No isolated demo rendered yet — click 'Demo on Our Clips' to render a 4s test on Cloud Run."
                          : "Opt-in GenAI tool (off by default; strictly capped ≤1.5s when enabled in Mode A/B)."}
                      </div>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </section>

      {/* SECTION 2: CAMERA MOTION & RHYTHM EFFECTS + REFERENCE-LEARNED CONCEPTS */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <section className="lg:col-span-7 rounded-2xl border border-zinc-800 bg-zinc-900/55 p-5 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Film className="h-4 w-4 text-amber-400" />
              <h3 className="text-xs font-bold uppercase tracking-wider text-zinc-200">
                Camera Motion &amp; Beat-Rhythm Effects (Opt-In)
              </h3>
            </div>
            <span className="text-[10px] text-zinc-500">Applies directly to active reel</span>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
            {(catalog?.camera_rhythm_effects || []).map((fx) => {
              const active = activeEffectId === fx.effect_id;
              return (
                <button
                  key={fx.effect_id}
                  type="button"
                  disabled={composingLabel !== null}
                  onClick={() => void onApplyCameraEffect(fx)}
                  className={`rounded-xl border p-3 text-left transition disabled:opacity-40 ${
                    active
                      ? "border-amber-400 bg-amber-400/15"
                      : "border-zinc-800 bg-zinc-950/70 hover:border-zinc-700"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-bold text-zinc-100">{fx.label}</span>
                    <span className="rounded bg-zinc-800 px-1.5 py-0.5 font-mono text-[9px] text-zinc-400">
                      {fx.category}
                    </span>
                  </div>
                  <p className="text-[11px] text-zinc-400 mt-1 leading-snug">{fx.description}</p>
                </button>
              );
            })}
          </div>
        </section>

        <section className="lg:col-span-5 rounded-2xl border border-zinc-800 bg-zinc-900/55 p-5 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Wand2 className="h-4 w-4 text-cyan-400" />
              <h3 className="text-xs font-bold uppercase tracking-wider text-zinc-200">
                Reference-Learned Concepts ({(catalog?.reference_concepts || []).length})
              </h3>
            </div>
            {onOpenBrain && (
              <button
                type="button"
                onClick={onOpenBrain}
                className="text-[11px] text-amber-300 hover:text-amber-200"
              >
                Add Reference in OCC Brain →
              </button>
            )}
          </div>
          {(catalog?.reference_concepts || []).length === 0 ? (
            <div className="rounded-xl border border-dashed border-zinc-800 bg-zinc-950/60 p-4 text-xs text-zinc-400 space-y-1.5">
              <p className="text-zinc-200 font-medium">Ready for your 10 Hero Videos &amp; editing tutorials.</p>
              <p className="text-[11px] leading-relaxed">
                Drop any reel, music video, or Instagram tutorial into <strong>OCC Brain</strong> under category{" "}
                <span className="font-mono text-amber-300">edit_rhythm</span> — it decomposes here so you can test the Captain&apos;s execution on Tex&apos;s clips before adding it to your permanent playbook.
              </p>
            </div>
          ) : (
            <div className="space-y-2">
              {(catalog?.reference_concepts || []).map((r) => (
                <div key={r.ref_id} className="rounded-xl border border-zinc-800 bg-zinc-950/75 p-3 space-y-1">
                  <div className="text-xs font-bold text-zinc-100">{r.title}</div>
                  <p className="text-[11px] text-zinc-400">{r.why_occ_likes_it}</p>
                  {r.structured_signals?.edit_rhythm_notes && (
                    <p className="text-[10px] text-cyan-300">{r.structured_signals.edit_rhythm_notes}</p>
                  )}
                </div>
              ))}
            </div>
          )}
        </section>
      </div>

      {/* SECTION 3: DIRECTOR WORKBENCH — MODE B (DAVINCI .FCPXML) & MODE A (FROM SCRATCH) */}
      <section className="rounded-2xl border border-amber-500/30 bg-zinc-900/60 p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <Scissors className="h-4 w-4 text-amber-400" />
            <h3 className="text-sm font-bold text-zinc-100">
              Author &amp; Execute Edit Plans (DaVinci .fcpxml Polish or Brief)
            </h3>
          </div>
          <div className="flex flex-wrap items-center gap-3">
            <div className="inline-flex rounded-xl border border-zinc-800 bg-zinc-950 p-1 text-xs">
              <button
                type="button"
                onClick={() => setModeTab("davinci")}
                className={`rounded-lg px-3 py-1.5 font-medium transition ${
                  modeTab === "davinci" ? "bg-amber-400 text-zinc-950 font-bold" : "text-zinc-400 hover:text-zinc-100"
                }`}
              >
                Mode B · DaVinci Resolve .fcpxml Polish
              </button>
              <button
                type="button"
                onClick={() => setModeTab("from_scratch")}
                className={`rounded-lg px-3 py-1.5 font-medium transition ${
                  modeTab === "from_scratch" ? "bg-amber-400 text-zinc-950 font-bold" : "text-zinc-400 hover:text-zinc-100"
                }`}
              >
                Mode A · From Scratch / Brief
              </button>
            </div>
            <label className="inline-flex items-center gap-1.5 text-[11px] text-zinc-400 cursor-pointer">
              <input
                type="checkbox"
                checked={allowGenai}
                onChange={(e) => setAllowGenai(e.target.checked)}
                className="accent-amber-400"
              />
              Opt-in Veo flashes (≤1.5s)
            </label>
          </div>
        </div>

        {modeTab === "davinci" ? (
          <form onSubmit={handleImportDavinci} className="space-y-3 rounded-xl border border-zinc-800 bg-zinc-950/60 p-4">
            <p className="text-xs text-zinc-300">
              In DaVinci Resolve: <span className="font-mono text-amber-300">File → Export → Timeline... → FCPXML 1.10</span>. DaVinci saves a <span className="font-mono text-zinc-200">.fcpxmld</span> folder — upload the <span className="font-mono text-amber-300">Info.fcpxml</span> file inside it and we auto-link every Sony clip straight to your raw 4K masters in <span className="font-mono">gs://occ-raw-footage</span>!
            </p>
            <div className="flex flex-col sm:flex-row gap-2.5">
              <label className="inline-flex items-center gap-2 rounded-xl border border-dashed border-zinc-700 bg-zinc-900 px-4 py-2 text-xs text-zinc-200 hover:border-amber-400 cursor-pointer shrink-0">
                <FileUp className="h-4 w-4 text-amber-400" />
                <span>{xmlFile ? xmlFile.name : "Choose .fcpxml file"}</span>
                <input
                  type="file"
                  accept=".fcpxml,.xml"
                  className="hidden"
                  onChange={(e) => setXmlFile(e.target.files?.[0] || null)}
                />
              </label>
              <input
                type="text"
                value={polishBrief}
                onChange={(e) => setPolishBrief(e.target.value)}
                className="flex-1 rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2 text-xs text-zinc-100"
              />
              <button
                type="submit"
                disabled={planning || !xmlFile}
                className="inline-flex items-center justify-center gap-2 rounded-xl bg-amber-400 px-5 py-2 text-xs font-bold text-zinc-950 hover:bg-amber-300 disabled:opacity-40 shrink-0"
              >
                {planning ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Sparkles className="h-3.5 w-3.5" />}
                {planning ? "Importing..." : "Import & Polish"}
              </button>
            </div>
            {importNote && (
              <div className="text-xs text-emerald-300 flex items-center gap-1.5">
                <CheckCircle2 className="h-3.5 w-3.5" /> {importNote}
              </div>
            )}
          </form>
        ) : (
          <form onSubmit={handleAuthorPlan} className="space-y-3">
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2">
              {Object.entries(plansData?.styles || {})
                .filter(([k]) => k !== "davinci_polish")
                .map(([key, info]) => (
                  <button
                    key={key}
                    type="button"
                    onClick={() => setSelectedStyle(key)}
                    className={`rounded-xl border p-3 text-left transition ${
                      selectedStyle === key
                        ? "border-amber-400 bg-amber-400/15"
                        : "border-zinc-800 bg-zinc-950/70 hover:border-zinc-700"
                    }`}
                  >
                    <div className="text-xs font-bold text-zinc-100">{info.label}</div>
                    <div className="text-[11px] text-zinc-400 mt-0.5 leading-snug">{info.description}</div>
                  </button>
                ))}
            </div>
            <div className="flex flex-col sm:flex-row gap-2">
              <input
                type="text"
                value={brief}
                onChange={(e) => setBrief(e.target.value)}
                placeholder='Optional brief (e.g. "Nighttime Wire-style flickers on snares, driving lights behind Tex on the hook")'
                className="flex-1 rounded-xl border border-zinc-700 bg-zinc-950 px-3.5 py-2 text-xs text-zinc-100 placeholder:text-zinc-500"
              />
              <button
                type="submit"
                disabled={planning}
                className="inline-flex items-center justify-center gap-2 rounded-xl bg-amber-400 px-5 py-2 text-xs font-bold text-zinc-950 hover:bg-amber-300 disabled:opacity-40 shrink-0"
              >
                {planning ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Sparkles className="h-3.5 w-3.5" />}
                {planning ? "Drafting EDL..." : "Author Edit Plan (Pro)"}
              </button>
            </div>
          </form>
        )}

        {/* Saved Full Edit Plans */}
        {nonDemoPlans.length > 0 && (
          <div className="space-y-3 border-t border-zinc-800 pt-4">
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold uppercase tracking-wider text-zinc-400">
                Authored Full Edit Plans ({nonDemoPlans.length}) · Pre-Grade Output
              </span>
              <span className="text-[10px] text-zinc-500">
                Note: Creative Edit renders pre-grade and emits DownstreamColorHint → Node 6 Color Grade
              </span>
            </div>
            <div className="grid grid-cols-1 gap-4">
              {nonDemoPlans.slice(0, 6).map((plan) => {
                const srcUrl = mediaUrl(plan.source_video_url);
                const vidUrl = mediaUrl(plan.rendered_video_url);
                const sheetUrl = mediaUrl(plan.transition_contact_sheet_url);
                return (
                  <div key={plan.plan_id} className="rounded-xl border border-zinc-800 bg-zinc-950/80 p-4 space-y-3">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="font-mono text-xs font-bold text-amber-300">{plan.style_name}</span>
                          {plan.source_fcpxml_name && (
                            <span className="rounded bg-cyan-500/15 border border-cyan-500/30 px-1.5 py-0.5 text-[10px] font-mono text-cyan-200">
                              {plan.source_fcpxml_name}
                            </span>
                          )}
                          <span className="rounded bg-zinc-800 px-1.5 py-0.5 text-[10px] font-mono text-zinc-300">
                            {plan.events.length} moves · {plan.cut_timestamps_s.length} cuts
                          </span>
                          <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] font-mono text-emerald-300">
                            {plan.critic_score.toFixed(1)}/10
                          </span>
                        </div>
                        <p className="text-xs text-zinc-300 mt-1 leading-relaxed">{plan.critic_summary}</p>
                      </div>
                      <button
                        type="button"
                        disabled={dispatchingPlanId === plan.plan_id}
                        onClick={() => void handleRenderCloud(plan)}
                        className="inline-flex items-center gap-1.5 rounded-lg border border-amber-400/40 bg-amber-400/15 px-3 py-1.5 text-[11px] font-semibold text-amber-200 hover:bg-amber-400/25 disabled:opacity-40 shrink-0"
                      >
                        {dispatchingPlanId === plan.plan_id ? (
                          <Loader2 className="h-3 w-3 animate-spin" />
                        ) : (
                          <Cloud className="h-3 w-3" />
                        )}
                        {vidUrl ? "Re-render in Cloud" : "Render in Cloud"}
                      </button>
                    </div>
                    {plan.events.length > 0 && (
                      <div className="flex flex-wrap gap-1.5">
                        {plan.events.slice(0, 18).map((ev) => (
                          <span
                            key={ev.event_id}
                            title={ev.rationale}
                            className="rounded border border-zinc-800 bg-zinc-900 px-2 py-0.5 font-mono text-[10px] text-zinc-300"
                          >
                            {(ev.timeline_start_ms / 1000).toFixed(1)}s {ev.tool.replace(/_/g, " ")}
                            {ev.clip_filenames[0] ? ` (${ev.clip_filenames[0]})` : ""}
                          </span>
                        ))}
                      </div>
                    )}
                    {(srcUrl || vidUrl || sheetUrl) && (
                      <div className={`grid grid-cols-1 ${srcUrl && vidUrl ? "lg:grid-cols-3" : "sm:grid-cols-2"} gap-3 pt-1`}>
                        {srcUrl && (
                          <div className="space-y-1">
                            <div className="text-[10px] font-mono text-zinc-400 uppercase">Original DaVinci Cut</div>
                            <video
                              src={srcUrl}
                              controls
                              playsInline
                              preload="metadata"
                              className="w-full max-h-64 rounded-lg border border-zinc-800 bg-black object-contain"
                            />
                          </div>
                        )}
                        {vidUrl && (
                          <div className="space-y-1">
                            <div className="text-[10px] font-mono text-amber-300 uppercase">AI-Polished Render</div>
                            <video
                              src={vidUrl}
                              controls
                              playsInline
                              preload="metadata"
                              className="w-full max-h-64 rounded-lg border border-amber-500/35 bg-black object-contain"
                            />
                          </div>
                        )}
                        {sheetUrl && (
                          <div className="space-y-1">
                            <div className="text-[10px] font-mono text-zinc-400 uppercase">Transition Contact Sheet [PRE | CUT | POST]</div>
                            <img
                              src={sheetUrl}
                              alt={`${plan.plan_id} transition sheet`}
                              className="w-full max-h-64 rounded-lg border border-zinc-800 object-contain bg-black"
                            />
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
