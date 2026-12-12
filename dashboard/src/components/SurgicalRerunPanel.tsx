"use client";

import React, { useState } from "react";
import { RefreshCw, Palette, Type, ChevronDown, ChevronRight, SlidersHorizontal } from "lucide-react";
import { PresetsResponse } from "@/lib/api";

interface SurgicalRerunPanelProps {
  projectId: string;
  presets: PresetsResponse | null;
  onRerun: (stage: string, params: Record<string, unknown>, cascade?: boolean) => Promise<void>;
}

export function SurgicalRerunPanel({ projectId, presets, onRerun }: SurgicalRerunPanelProps) {
  const [open, setOpen] = useState(false);
  const [busyStage, setBusyStage] = useState<string | null>(null);

  // Stage 5 controls (no fake Look B by default)
  const [colorPreset, setColorPreset] = useState("occ_high_fashion_elusive");
  const [moodNote, setMoodNote] = useState("");

  // Stage 6 controls
  const [captionStyle, setCaptionStyle] = useState("occ_bold_clean");
  const [burnCaptions, setBurnCaptions] = useState(true);
  const [fadeOutMs, setFadeOutMs] = useState(1200);

  const run = async (stage: string, params: Record<string, unknown>, cascade = false) => {
    setBusyStage(stage);
    try {
      await onRerun(stage, params, cascade);
    } finally {
      setBusyStage(null);
    }
  };

  return (
    <div className="rounded-2xl border border-zinc-800 bg-zinc-900/40 p-4">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center justify-between text-left"
      >
        <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-zinc-400">
          <SlidersHorizontal className="h-3.5 w-3.5 text-zinc-400" />
          Fine-Tune Color & Captions (Optional 2% Polish on {projectId.replace(/_/g, " ")})
        </div>
        {open ? (
          <ChevronDown className="h-4 w-4 text-zinc-400" />
        ) : (
          <ChevronRight className="h-4 w-4 text-zinc-400" />
        )}
      </button>

      {open && (
        <div className="mt-4 grid grid-cols-1 lg:grid-cols-2 gap-4">
          {/* Stage 5 Color Grade */}
          <div className="rounded-xl border border-zinc-800 bg-zinc-950/60 p-4 space-y-3">
            <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-amber-300">
              <Palette className="h-3.5 w-3.5" />
              Adjust Color Look
            </div>
            <div>
              <label className="block text-[10px] text-zinc-400 mb-1">Color Preset</label>
              <select
                value={colorPreset}
                onChange={(e) => setColorPreset(e.target.value)}
                className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-2 text-xs text-zinc-100"
              >
                {(presets?.color_presets || ["occ_high_fashion_elusive"]).map((p) => (
                  <option key={p} value={p}>
                    {p.replace("occ_", "").replace(/_/g, " ")}
                  </option>
                ))}
              </select>
            </div>
            <input
              type="text"
              value={moodNote}
              onChange={(e) => setMoodNote(e.target.value)}
              placeholder='Optional tweak (e.g. "lift shadows, cooler highlights")'
              className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100 placeholder:text-zinc-500"
            />
            <button
              type="button"
              disabled={busyStage !== null}
              onClick={() =>
                void run(
                  "stage5_color",
                  {
                    preset_name: colorPreset,
                    variant_b_preset: null,
                    mood_note: moodNote,
                  },
                  true
                )
              }
              className="w-full inline-flex items-center justify-center gap-1.5 rounded-lg bg-amber-400 px-3 py-2 text-xs font-semibold text-zinc-950 hover:bg-amber-300 disabled:opacity-40"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${busyStage === "stage5_color" ? "animate-spin" : ""}`} />
              {busyStage === "stage5_color" ? "Grading & Rendering..." : "Apply Color Look to Final Reel"}
            </button>
          </div>

          {/* Stage 6 Captions & Master Audio */}
          <div className="rounded-xl border border-zinc-800 bg-zinc-950/60 p-4 space-y-3">
            <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-zinc-300">
              <Type className="h-3.5 w-3.5 text-amber-400" />
              Adjust Captions & End Fade
            </div>
            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="block text-[10px] text-zinc-400 mb-1">Caption Style</label>
                <select
                  value={captionStyle}
                  onChange={(e) => setCaptionStyle(e.target.value)}
                  className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-2 py-2 text-xs text-zinc-100"
                >
                  {(presets?.caption_styles || ["occ_bold_clean", "occ_minimal_editorial"]).map((s) => (
                    <option key={s} value={s}>
                      {s.replace("occ_", "").replace(/_/g, " ")}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block text-[10px] text-zinc-400 mb-1">End Fade-Out (ms)</label>
                <input
                  type="number"
                  step={100}
                  min={0}
                  max={5000}
                  value={fadeOutMs}
                  onChange={(e) => setFadeOutMs(Number(e.target.value))}
                  className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-2 py-2 text-xs font-mono text-zinc-100"
                />
              </div>
            </div>
            <label className="flex items-center gap-2 text-xs text-zinc-300">
              <input
                type="checkbox"
                checked={burnCaptions}
                onChange={(e) => setBurnCaptions(e.target.checked)}
                className="accent-amber-400"
              />
              Burn safe-zone lyric captions into video
            </label>
            <button
              type="button"
              disabled={busyStage !== null}
              onClick={() =>
                void run("stage6_captions", {
                  caption_style_name: captionStyle,
                  burn_captions: burnCaptions,
                  fade_out_ms: fadeOutMs,
                })
              }
              className="w-full inline-flex items-center justify-center gap-1.5 rounded-lg bg-zinc-800 px-3 py-2 text-xs font-semibold text-zinc-100 hover:bg-zinc-700 disabled:opacity-40"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${busyStage === "stage6_captions" ? "animate-spin" : ""}`} />
              {busyStage === "stage6_captions" ? "Rendering Master..." : "Update Captions & Audio"}
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
