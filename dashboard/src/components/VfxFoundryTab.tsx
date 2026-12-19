"use client";

import React, { useEffect, useState } from "react";
import { Layers, Loader2, ShieldCheck, Sparkles, Box } from "lucide-react";
import { api, mediaUrl, VfxFoundryResponse } from "@/lib/api";

interface VfxFoundryTabProps {
  projectId: string;
}

export function VfxFoundryTab({ projectId }: VfxFoundryTabProps) {
  const [data, setData] = useState<VfxFoundryResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);
    api
      .getVfxFoundry(projectId)
      .then((res) => {
        if (active) setData(res);
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [projectId]);

  if (loading) {
    return (
      <div className="rounded-2xl border border-zinc-800 bg-zinc-900/50 p-8 flex items-center justify-center gap-2 text-xs text-zinc-400">
        <Loader2 className="h-4 w-4 animate-spin text-amber-400" />
        Loading VFX Foundry Layer Stacks...
      </div>
    );
  }

  if (error || !data) {
    return (
      <div className="rounded-2xl border border-rose-500/30 bg-rose-950/20 p-5 text-xs text-rose-200">
        Could not load VFX Foundry: {error || "No data"}
      </div>
    );
  }

  return (
    <div id="vfx-foundry-workbench" className="space-y-5">
      {/* Sacred Real-Subject Policy Banner */}
      <div className="rounded-2xl border border-emerald-500/35 bg-emerald-950/20 p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="space-y-1">
          <div className="flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-amber-400" />
            <h3 className="text-sm font-bold text-zinc-100">{data.title}</h3>
            <span className="inline-flex items-center gap-1 rounded-full border border-emerald-400/40 bg-emerald-500/15 px-2.5 py-0.5 text-[10px] font-bold uppercase tracking-wider text-emerald-200">
              <ShieldCheck className="h-3 w-3" /> 0% AI Tex Replacement
            </span>
          </div>
          <p className="text-xs text-zinc-300">{data.sacred_policy}</p>
        </div>
        <div className="text-[11px] font-mono text-zinc-400">
          {data.layer_stacks.length} Hollywood Layer Stacks · {data.polyhaven_worlds.length} Poly Haven 4K PBR Sets
        </div>
      </div>

      {/* Shot Layer Stack Cards */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {data.layer_stacks.map((stack) => {
          const vid = mediaUrl(stack.video_url);
          const demoVid = mediaUrl(stack.standalone_demo_url);
          return (
            <div
              key={stack.stack_id}
              className="rounded-2xl border border-zinc-800 bg-zinc-950/80 overflow-hidden flex flex-col justify-between"
            >
              <div className="p-4 space-y-3">
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <h4 className="text-xs font-bold text-zinc-100">{stack.title}</h4>
                    <p className="text-[11px] text-amber-300/90 font-mono mt-0.5">{stack.engine}</p>
                  </div>
                  <span className="shrink-0 rounded-full border border-emerald-500/35 bg-emerald-500/10 px-2 py-0.5 text-[10px] font-semibold text-emerald-300">
                    {stack.ai_tex_replacement_pct}% AI Subject
                  </span>
                </div>

                {vid && (
                  <video
                    src={vid}
                    controls
                    playsInline
                    preload="metadata"
                    className="w-full rounded-xl border border-zinc-800 bg-black aspect-video object-contain"
                  />
                )}

                {/* Nuke-style Z-Order Shot Layer Stack Inspector */}
                <div className="rounded-xl border border-zinc-800/80 bg-zinc-900/60 p-3 space-y-1.5">
                  <div className="flex items-center gap-1.5 text-[10px] font-bold uppercase tracking-wider text-zinc-400">
                    <Layers className="h-3 w-3 text-cyan-400" />
                    Shot Layer Stack (Bottom → Top Z-Order)
                  </div>
                  {stack.layers.map((layer) => (
                    <div
                      key={`${stack.stack_id}_z${layer.z_index}`}
                      className="flex items-center justify-between gap-2 rounded-lg border border-zinc-800/70 bg-zinc-950/75 px-2.5 py-1.5 text-[11px]"
                    >
                      <div className="flex items-center gap-2 min-w-0">
                        <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-cyan-500/15 text-cyan-300 border border-cyan-500/30">
                          Z{layer.z_index}
                        </span>
                        <span className="text-zinc-200 truncate">{layer.label}</span>
                      </div>
                      <span className="shrink-0 font-mono text-[10px] text-zinc-400 uppercase">{layer.blend}</span>
                    </div>
                  ))}
                </div>

                {demoVid && (
                  <div className="pt-1 space-y-1.5">
                    <div className="text-[10px] font-bold uppercase tracking-wider text-amber-300">
                      Standalone Generalization Proof (3 Different Archive Clips · Zero Hardcoding)
                    </div>
                    <video
                      src={demoVid}
                      controls
                      playsInline
                      preload="metadata"
                      className="w-full rounded-xl border border-amber-500/25 bg-black aspect-video object-contain"
                    />
                  </div>
                )}
              </div>
            </div>
          );
        })}
      </div>

      {/* Poly Haven 4K PBR & 8K HDRI Real Cinema Asset Registry */}
      <div className="rounded-2xl border border-zinc-800 bg-zinc-900/50 p-4 space-y-3">
        <div className="flex items-center gap-2">
          <Box className="h-4 w-4 text-amber-400" />
          <h4 className="text-xs font-bold uppercase tracking-wider text-zinc-200">
            Poly Haven CC0 Photogrammetry PBR + 360° HDRI Asset Registry (Shared with Node 3 · 3D World)
          </h4>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
          {data.polyhaven_worlds.map((w) => (
            <div key={w.set_id} className="rounded-xl border border-zinc-800 bg-zinc-950/75 p-3 space-y-1.5 text-[11px]">
              <div className="font-bold text-zinc-100">{w.label}</div>
              <div className="font-mono text-[10px] text-zinc-400 space-y-0.5">
                <div>HDRI: <span className="text-cyan-300">{w.hdri_id}</span></div>
                <div>4K PBR: <span className="text-amber-300">{w.pbr_id}</span></div>
                {w.crown_model_id && <div>Crown GLTF: <span className="text-emerald-300">{w.crown_model_id}</span></div>}
                {w.flank_model_id && <div>Flank GLTF: <span className="text-emerald-300">{w.flank_model_id}</span></div>}
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
