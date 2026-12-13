"use client";

import React, { useState } from "react";
import {
  Brain,
  Sparkles,
  BookOpen,
  History,
  Upload,
  Link2,
  MessageSquare,
  Download,
  UserCheck,
  Palette,
  Loader2,
  ExternalLink,
} from "lucide-react";
import { api, BrainSummary, mediaUrl } from "@/lib/api";

interface BrainTabProps {
  brain: BrainSummary | null;
  onBrainUpdated: (updated: BrainSummary) => void;
}

const REF_CATEGORIES = [
  { value: "", label: "Auto-Detect Category" },
  { value: "color_grade", label: "Color Grade / Look" },
  { value: "set_design", label: "Set / Background Design" },
  { value: "lighting", label: "Lighting Reference" },
  { value: "framing", label: "Framing / Shot Style" },
  { value: "captions", label: "Captions / Typography" },
  { value: "edit_rhythm", label: "Edit Rhythm / Cuts (v0.3)" },
  { value: "tutorial", label: "Tutorial / Technique" },
  { value: "tex_character", label: "Tex Character / Wardrobe" },
];

export function BrainTab({ brain, onBrainUpdated }: BrainTabProps) {
  const [intakeMode, setIntakeMode] = useState<"file" | "url" | "chat">("file");
  const [busy, setBusy] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // File upload state
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [fileTitle, setFileTitle] = useState("");
  const [fileCategory, setFileCategory] = useState("");
  const [fileNote, setFileNote] = useState("");

  // URL state
  const [refUrl, setRefUrl] = useState("");
  const [urlTitle, setUrlTitle] = useState("");
  const [urlCategory, setUrlCategory] = useState("");
  const [urlNote, setUrlNote] = useState("");

  // Chat dump state (Instagram DM JSON or plain-text links+notes)
  const [chatDump, setChatDump] = useState("");
  const [matchingRefId, setMatchingRefId] = useState<string | null>(null);

  if (!brain) {
    return <div className="text-sm text-zinc-400">Loading OCC Brain...</div>;
  }

  const handleUploadFile = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!uploadFile || busy) return;
    setBusy(true);
    setErrorMsg(null);
    setStatusMsg(null);
    try {
      const fd = new FormData();
      fd.append("file", uploadFile);
      fd.append("title", fileTitle || uploadFile.name);
      fd.append("why_occ_likes_it", fileNote);
      fd.append("category", fileCategory);
      const res = await api.uploadBrainReference(fd);
      onBrainUpdated(res.brain);
      setUploadFile(null);
      setFileTitle("");
      setFileNote("");
      setStatusMsg(`Added & auto-decomposed "${res.reference.title}" into OCC Brain.`);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setBusy(false);
    }
  };

  const handleAddUrl = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!refUrl.trim() || busy) return;
    setBusy(true);
    setErrorMsg(null);
    setStatusMsg(null);
    try {
      const res = await api.addBrainReferenceUrl({
        url: refUrl.trim(),
        title: urlTitle.trim(),
        why_occ_likes_it: urlNote.trim(),
        category: urlCategory,
      });
      onBrainUpdated(res.brain);
      setRefUrl("");
      setUrlTitle("");
      setUrlNote("");
      setStatusMsg(`Stored & analyzed "${res.reference.title}" in OCC Brain.`);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "URL intake failed");
    } finally {
      setBusy(false);
    }
  };

  const handleImportChat = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!chatDump.trim() || busy) return;
    setBusy(true);
    setErrorMsg(null);
    setStatusMsg(null);
    try {
      const res = await api.importBrainChatDump(chatDump.trim(), 12);
      onBrainUpdated(res.brain);
      setChatDump("");
      setStatusMsg(`Imported & distilled ${res.imported_count} reference(s) from chat dump.`);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Chat import failed");
    } finally {
      setBusy(false);
    }
  };

  const handleChatJsonFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f) return;
    const text = await f.text();
    setChatDump(text);
  };

  const handleCreateMatchedLook = async (refId: string) => {
    setMatchingRefId(refId);
    setErrorMsg(null);
    setStatusMsg(null);
    try {
      const res = await api.createLookFromReference(refId);
      onBrainUpdated(res.brain);
      setStatusMsg(`Synthesized "${res.look.name}" + baked 33pt Rec.709 & S-Log3 Monitor .cube LUTs!`);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to synthesize matched look");
    } finally {
      setMatchingRefId(null);
    }
  };

  const sheet = brain.tex_character_sheet;
  const savedLooks = brain.saved_looks || [];

  return (
    <div className="space-y-6">
      {statusMsg && (
        <div className="rounded-xl border border-emerald-500/40 bg-emerald-500/10 px-4 py-3 text-xs text-emerald-200">
          {statusMsg}
        </div>
      )}
      {errorMsg && (
        <div className="rounded-xl border border-red-500/40 bg-red-500/10 px-4 py-3 text-xs text-red-200">
          {errorMsg}
        </div>
      )}

      {/* SECTION 0: OCC SIGNATURE TYPEFACE — FREEDOM CHARTER (.TTF) */}
      <div className="rounded-2xl border border-amber-400/35 bg-zinc-900/60 p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-amber-300">
              <Sparkles className="h-4 w-4" />
              OCC Signature Typeface — OCC_FreedomCharter.ttf
            </div>
            <p className="text-xs text-zinc-400 mt-1">
              Hand-vectorized directly from the original South African Freedom Charter wall inscription (24 authentic glyphs + bespoke X/Z synthesis). Active default for Node 5 Captions.
            </p>
          </div>
          <a
            href={api.freedomCharterFontUrl()}
            download="OCC_FreedomCharter.ttf"
            className="inline-flex items-center gap-1.5 rounded-xl bg-amber-400 px-4 py-2 text-xs font-bold text-zinc-950 hover:bg-amber-300 transition shrink-0"
          >
            <Download className="h-3.5 w-3.5" />
            Download OCC_FreedomCharter.ttf
          </a>
        </div>
        <div className="rounded-xl border border-zinc-800 bg-zinc-950 overflow-hidden">
          <img
            src={api.freedomCharterSpecimenUrl()}
            alt="OCC Freedom Charter custom font specimen"
            className="w-full max-h-[340px] object-contain bg-zinc-950"
          />
        </div>
      </div>

      {/* SECTION 1: UNIVERSAL REFERENCE DROP-IN (File / Public URL / IG DM Chat Dump) */}
      <div className="rounded-2xl border border-amber-500/30 bg-zinc-900/60 p-6 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-amber-300">
              <Sparkles className="h-4 w-4" />
              Universal Reference Vault — Drop Anything Into OCC Brain
            </div>
            <p className="text-xs text-zinc-400 mt-1">
              Upload screenshots, clips, tutorials, YouTube/TikTok links, or Instagram DM exports. Gemini Vision auto-decomposes color palette, lighting, framing, techniques & v0.3 edit rhythm.
            </p>
          </div>

          <div className="flex items-center gap-1 rounded-xl border border-zinc-800 bg-zinc-950 p-1 text-xs">
            {[
              { id: "file", label: "Upload File", icon: Upload },
              { id: "url", label: "Paste URL", icon: Link2 },
              { id: "chat", label: "Import IG / Chat Dump", icon: MessageSquare },
            ].map((m) => {
              const Icon = m.icon;
              const active = intakeMode === m.id;
              return (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setIntakeMode(m.id as "file" | "url" | "chat")}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium transition ${
                    active ? "bg-amber-400 text-zinc-950 font-semibold" : "text-zinc-400 hover:text-zinc-100"
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  {m.label}
                </button>
              );
            })}
          </div>
        </div>

        {intakeMode === "file" && (
          <form onSubmit={handleUploadFile} className="grid grid-cols-1 md:grid-cols-12 gap-3 text-xs">
            <div className="md:col-span-5 min-w-0">
              <label className="block text-[11px] text-zinc-400 mb-1">Image / Video / Tutorial Clip</label>
              <input
                type="file"
                accept="image/*,video/*"
                onChange={(e) => setUploadFile(e.target.files?.[0] || null)}
                className="w-full min-w-0 overflow-hidden rounded-xl border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-[11px] text-zinc-200 file:mr-2.5 file:rounded-lg file:border-0 file:bg-zinc-800 file:px-2.5 file:py-1 file:text-[11px] file:text-zinc-200 hover:file:bg-zinc-700"
              />
            </div>
            <div className="md:col-span-4 min-w-0">
              <label className="block text-[11px] text-zinc-400 mb-1">Title</label>
              <input
                type="text"
                value={fileTitle}
                onChange={(e) => setFileTitle(e.target.value)}
                placeholder="e.g. A24 Rain Lighting Ref"
                className="w-full rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2 text-zinc-100"
              />
            </div>
            <div className="md:col-span-3 min-w-0">
              <label className="block text-[11px] text-zinc-400 mb-1">Category</label>
              <select
                value={fileCategory}
                onChange={(e) => setFileCategory(e.target.value)}
                className="w-full rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2 text-zinc-100"
              >
                {REF_CATEGORIES.map((c) => (
                  <option key={c.value} value={c.value}>
                    {c.label}
                  </option>
                ))}
              </select>
            </div>
            <div className="md:col-span-9 min-w-0">
              <input
                type="text"
                value={fileNote}
                onChange={(e) => setFileNote(e.target.value)}
                placeholder="Describe in your own words what you like about this reference and what we should capture..."
                className="w-full rounded-xl border border-zinc-700 bg-zinc-950 px-3.5 py-2 text-zinc-100 placeholder:text-zinc-500"
              />
            </div>
            <div className="md:col-span-3 flex items-center">
              <button
                type="submit"
                disabled={busy || !uploadFile}
                className="w-full inline-flex items-center justify-center gap-1.5 rounded-xl bg-amber-400 px-3 py-2 font-bold text-zinc-950 hover:bg-amber-300 disabled:opacity-40 whitespace-nowrap"
              >
                {busy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Upload className="h-3.5 w-3.5" />}
                Analyze & Save
              </button>
            </div>
          </form>
        )}

        {intakeMode === "url" && (
          <form onSubmit={handleAddUrl} className="grid grid-cols-1 md:grid-cols-12 gap-3 text-xs">
            <div className="md:col-span-5">
              <label className="block text-[11px] text-zinc-400 mb-1">Public YouTube / TikTok / Web Link</label>
              <input
                type="url"
                required
                value={refUrl}
                onChange={(e) => setRefUrl(e.target.value)}
                placeholder="https://www.youtube.com/watch?v=..."
                className="w-full rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2 text-zinc-100"
              />
            </div>
            <div className="md:col-span-3">
              <label className="block text-[11px] text-zinc-400 mb-1">Title (Optional)</label>
              <input
                type="text"
                value={urlTitle}
                onChange={(e) => setUrlTitle(e.target.value)}
                placeholder="Auto-fetched if blank"
                className="w-full rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2 text-zinc-100"
              />
            </div>
            <div className="md:col-span-2">
              <label className="block text-[11px] text-zinc-400 mb-1">Category</label>
              <select
                value={urlCategory}
                onChange={(e) => setUrlCategory(e.target.value)}
                className="w-full rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2 text-zinc-100"
              >
                {REF_CATEGORIES.map((c) => (
                  <option key={c.value} value={c.value}>
                    {c.label}
                  </option>
                ))}
              </select>
            </div>
            <div className="md:col-span-2 flex items-end">
              <button
                type="submit"
                disabled={busy || !refUrl.trim()}
                className="w-full inline-flex items-center justify-center gap-1.5 rounded-xl bg-amber-400 py-2 font-bold text-zinc-950 hover:bg-amber-300 disabled:opacity-40"
              >
                {busy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Link2 className="h-3.5 w-3.5" />}
                Fetch & Save
              </button>
            </div>
            <div className="md:col-span-12">
              <input
                type="text"
                value={urlNote}
                onChange={(e) => setUrlNote(e.target.value)}
                placeholder="What about this link do you want OCC Brain to remember? (e.g. slow zoom, color mood, transition tutorial)"
                className="w-full rounded-xl border border-zinc-700 bg-zinc-950 px-3.5 py-2 text-zinc-100 placeholder:text-zinc-500"
              />
            </div>
          </form>
        )}

        {intakeMode === "chat" && (
          <form onSubmit={handleImportChat} className="space-y-3 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-zinc-400">
                Upload an Instagram DM export (<code className="text-zinc-200">message_1.json</code>) or paste any chat thread with shared links & commentary:
              </span>
              <label className="cursor-pointer rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-zinc-200 hover:border-amber-400/50">
                Load JSON / Text File
                <input type="file" accept=".json,.txt" onChange={handleChatJsonFile} className="hidden" />
              </label>
            </div>
            <textarea
              rows={4}
              value={chatDump}
              onChange={(e) => setChatDump(e.target.value)}
              placeholder='Paste Instagram message_1.json contents or links + notes (e.g. "Bro love the desaturated shadows in https://youtu.be/...")'
              className="w-full rounded-xl border border-zinc-700 bg-zinc-950 p-3 font-mono text-[11px] text-zinc-100 placeholder:text-zinc-500"
            />
            <button
              type="submit"
              disabled={busy || !chatDump.trim()}
              className="inline-flex items-center gap-1.5 rounded-xl bg-amber-400 px-4 py-2 font-bold text-zinc-950 hover:bg-amber-300 disabled:opacity-40"
            >
              {busy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <MessageSquare className="h-3.5 w-3.5" />}
              {busy ? "Distilling Chat References..." : "Extract & Distill Links Into OCC Brain"}
            </button>
          </form>
        )}

        {/* Stored Reference Cards */}
        {brain.references.length > 0 && (
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4 pt-2 border-t border-zinc-800">
            {brain.references.map((ref) => {
              const imgUrl = mediaUrl(ref.asset_url);
              const palette = ref.structured_signals?.palette_hex || [];
              return (
                <div
                  key={ref.ref_id}
                  className="rounded-xl border border-zinc-800 bg-zinc-950/80 overflow-hidden flex flex-col"
                >
                  {imgUrl && (
                    <div className="h-40 bg-black overflow-hidden">
                      <img src={imgUrl} alt={ref.title} className="h-full w-full object-cover" />
                    </div>
                  )}
                  <div className="p-3.5 space-y-2.5 flex-1 flex flex-col justify-between text-xs">
                    <div className="space-y-2">
                      <div className="flex items-start justify-between gap-2">
                        <span className="font-bold text-zinc-100">{ref.title}</span>
                        <span className="rounded bg-amber-400/15 px-2 py-0.5 text-[10px] font-mono text-amber-300 shrink-0">
                          {ref.category}
                        </span>
                      </div>
                      {ref.why_occ_likes_it && (
                        <p className="text-[11px] text-zinc-300 leading-relaxed">
                          “{ref.why_occ_likes_it}”
                        </p>
                      )}
                      {palette.length > 0 && (
                        <div className="flex items-center gap-1.5">
                          {palette.map((hex) => (
                            <span
                              key={hex}
                              title={hex}
                              className="h-4 w-6 rounded border border-zinc-700"
                              style={{ backgroundColor: hex }}
                            />
                          ))}
                        </div>
                      )}
                      {ref.extracted_descriptors && ref.extracted_descriptors.length > 0 && (
                        <ul className="space-y-0.5 text-[11px] text-zinc-400 list-disc list-inside">
                          {ref.extracted_descriptors.slice(0, 3).map((d, i) => (
                            <li key={i}>{d}</li>
                          ))}
                        </ul>
                      )}
                      {ref.structured_signals && (
                        <div className="space-y-1 rounded-lg border border-zinc-800/80 bg-zinc-900/60 p-2 text-[10px] text-zinc-400">
                          {ref.structured_signals.lighting_notes && (
                            <div>
                              <span className="text-amber-300 font-semibold">Lighting:</span>{" "}
                              {ref.structured_signals.lighting_notes}
                            </div>
                          )}
                          {ref.structured_signals.edit_rhythm_notes && (
                            <div>
                              <span className="text-amber-300 font-semibold">Edit Rhythm (v0.3):</span>{" "}
                              {ref.structured_signals.edit_rhythm_notes}
                            </div>
                          )}
                          {ref.structured_signals.tutorial_takeaways &&
                            ref.structured_signals.tutorial_takeaways.length > 0 && (
                              <div>
                                <span className="text-emerald-300 font-semibold">Techniques Stored:</span>{" "}
                                {ref.structured_signals.tutorial_takeaways.slice(0, 2).join(" · ")}
                              </div>
                            )}
                        </div>
                      )}
                    </div>

                    <div className="flex flex-wrap items-center gap-2 pt-2 border-t border-zinc-800/80">
                      <button
                        type="button"
                        disabled={matchingRefId !== null}
                        onClick={() => void handleCreateMatchedLook(ref.ref_id)}
                        className="flex-1 inline-flex items-center justify-center gap-1 rounded-lg bg-amber-400/15 border border-amber-400/40 px-2.5 py-1.5 text-[11px] font-semibold text-amber-200 hover:bg-amber-400 hover:text-zinc-950 transition disabled:opacity-40"
                      >
                        <Palette className="h-3 w-3" />
                        {matchingRefId === ref.ref_id ? "Baking LUT..." : "Match Color & Bake .cube"}
                      </button>
                      {ref.source_url && (
                        <a
                          href={ref.source_url}
                          target="_blank"
                          rel="noreferrer"
                          className="inline-flex items-center gap-1 rounded-lg border border-zinc-800 px-2 py-1.5 text-[11px] text-zinc-400 hover:text-zinc-100"
                        >
                          <ExternalLink className="h-3 w-3" /> Link
                        </a>
                      )}
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* SECTION 2: TEX CHARACTER & WARDROBE SHEET + OCC HOUSE MONITOR `.cube` VAULT */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        {/* Tex Character Sheet */}
        {sheet && (
          <div className="xl:col-span-7 rounded-2xl border border-zinc-800 bg-zinc-900/60 p-5 space-y-4">
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-2 text-sm font-bold text-zinc-100">
                <UserCheck className="h-4 w-4 text-amber-400" /> Tex — Character, Wardrobe & Lighting Sheet
              </span>
              <span className="rounded bg-zinc-800 px-2 py-0.5 text-[10px] font-mono text-zinc-400">
                {sheet.reference_clip_ids.length} clean reference takes
              </span>
            </div>

            <p className="text-xs text-zinc-300 leading-relaxed">{sheet.summary}</p>

            {sheet.keyframe_urls && sheet.keyframe_urls.length > 0 && (
              <div className="grid grid-cols-5 gap-2">
                {sheet.keyframe_urls.filter(Boolean).slice(0, 5).map((u, idx) => (
                  <div key={idx} className="aspect-[9/16] rounded-lg overflow-hidden bg-black border border-zinc-800">
                    <img src={mediaUrl(u) || ""} alt={`Tex ref ${idx + 1}`} className="h-full w-full object-cover" />
                  </div>
                ))}
              </div>
            )}

            <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
              <div className="rounded-xl border border-zinc-800 bg-zinc-950/60 p-3 space-y-1">
                <div className="text-[10px] font-bold uppercase tracking-wider text-amber-300">
                  Wardrobe & Appearance
                </div>
                <ul className="space-y-1 text-[11px] text-zinc-300 list-disc list-inside">
                  {sheet.appearance_and_wardrobe.map((item, i) => (
                    <li key={i}>{item}</li>
                  ))}
                </ul>
              </div>
              <div className="rounded-xl border border-zinc-800 bg-zinc-950/60 p-3 space-y-1">
                <div className="text-[10px] font-bold uppercase tracking-wider text-amber-300">
                  Lighting & Set-Matching Profile
                </div>
                <ul className="space-y-1 text-[11px] text-zinc-300 list-disc list-inside">
                  {sheet.lighting_profile.map((item, i) => (
                    <li key={i}>{item}</li>
                  ))}
                </ul>
              </div>
            </div>
          </div>
        )}

        {/* Saved OCC House Color Palette & Monitor .cube LUT Vault */}
        <div
          className={`${
            sheet ? "xl:col-span-5" : "xl:col-span-12"
          } rounded-2xl border border-zinc-800 bg-zinc-900/60 p-5 space-y-4`}
        >
          <div className="flex items-center justify-between">
            <span className="inline-flex items-center gap-2 text-sm font-bold text-zinc-100">
              <Palette className="h-4 w-4 text-amber-400" /> OCC House LUT Vault (33pt .cube)
            </span>
            <span className="text-[11px] text-zinc-500">Camera Monitor & Rec.709 Ready</span>
          </div>

          {savedLooks.length === 0 ? (
            <p className="text-xs text-zinc-500">
              Save any iterated color grade from the Review Studio (or match a reference above) to build your permanent OCC monitor `.cube` LUT library.
            </p>
          ) : (
            <div className="space-y-2.5">
              {savedLooks.map((lk) => (
                <div
                  key={lk.look_id}
                  className="rounded-xl border border-zinc-800 bg-zinc-950/70 p-3.5 space-y-2 text-xs"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-bold text-zinc-100">{lk.name}</span>
                    <span className="font-mono text-[10px] text-zinc-500">{lk.look_id}</span>
                  </div>
                  {lk.description && <p className="text-[11px] text-zinc-400">{lk.description}</p>}
                  <div className="flex items-center gap-2 pt-1">
                    <a
                      href={api.lutDownloadUrl(lk.look_id, "slog3")}
                      download
                      className="flex-1 inline-flex items-center justify-center gap-1.5 rounded-lg bg-amber-400/15 border border-amber-400/40 px-2.5 py-1.5 text-[11px] font-semibold text-amber-200 hover:bg-amber-400 hover:text-zinc-950 transition"
                    >
                      <Download className="h-3 w-3" /> Sony S-Log3 Monitor .cube
                    </a>
                    <a
                      href={api.lutDownloadUrl(lk.look_id, "rec709")}
                      download
                      className="flex-1 inline-flex items-center justify-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-[11px] text-zinc-300 hover:border-zinc-500"
                    >
                      <Download className="h-3 w-3" /> Rec.709 .cube
                    </a>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* SECTION 3: TASTE PROFILE, LEXICON & FEEDBACK HISTORY */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-4 space-y-2">
          <div className="flex items-center justify-between">
            <span className="inline-flex items-center gap-2 text-sm font-semibold text-amber-300">
              <Brain className="h-4 w-4" /> OCC Taste Profile
            </span>
            <span className="rounded bg-amber-400/15 px-2 py-0.5 font-mono text-xs text-amber-300">
              v{brain.profile.version}
            </span>
          </div>
          <p className="text-xs text-zinc-400">
            Brand: <span className="text-zinc-200">{brain.profile.brand}</span> · Artist:{" "}
            <span className="text-zinc-200">{brain.profile.artist}</span>
          </p>
          <ul className="space-y-1 text-xs text-zinc-300 list-disc list-inside pt-1">
            {brain.profile.taste_principles.map((p, i) => (
              <li key={i}>{p}</li>
            ))}
          </ul>
        </div>

        <div className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-4 space-y-2">
          <div className="flex items-center gap-2 text-sm font-semibold text-zinc-100">
            <BookOpen className="h-4 w-4 text-amber-400" /> Slang-to-Params Lexicon
          </div>
          <div className="space-y-1.5 max-h-56 overflow-y-auto pr-1">
            {brain.lexicon.map((entry) => (
              <div key={entry.phrase} className="rounded-lg border border-zinc-800 bg-zinc-950 p-2 text-xs">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-amber-300">“{entry.phrase}”</span>
                  <span className="font-mono text-[10px] text-zinc-500">{entry.target_stage}</span>
                </div>
                <p className="text-[11px] text-zinc-400 mt-0.5">{entry.rationale}</p>
              </div>
            ))}
          </div>
        </div>

        <div className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-4 space-y-2">
          <div className="flex items-center gap-2 text-sm font-semibold text-zinc-100">
            <History className="h-4 w-4 text-amber-400" /> Feedback History ({brain.recent_feedback.length})
          </div>
          <div className="space-y-1.5 max-h-56 overflow-y-auto pr-1">
            {brain.recent_feedback.length === 0 ? (
              <p className="text-xs text-zinc-500">No feedback logged yet.</p>
            ) : (
              brain.recent_feedback.slice(0, 10).map((ev) => (
                <div key={ev.event_id} className="rounded-lg border border-zinc-800 bg-zinc-950 p-2 text-xs">
                  <div className="flex items-center justify-between text-[10px] text-zinc-500 font-mono">
                    <span>{ev.stage}</span>
                    <span>Brain v{ev.brain_version_after}</span>
                  </div>
                  <p className="text-[11px] text-zinc-200 mt-0.5">“{ev.human_note}”</p>
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
