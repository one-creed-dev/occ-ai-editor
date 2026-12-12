# OCC AI Video Editor — Project Handoff & Context

## 1. Mission & Brand Context
- **Brand / Collective:** One Creed Collective (OCC)
- **Artist:** Tex (UK rapper, 30s)
- **Lead / Builder:** Alex (Head of Data, comfortable with Google Cloud architecture)
- **Objective:** Build an autonomous, self-reviewing AI video editing harness that turns raw shoot footage into release-ready short-form reels (30s) and music videos, powered by a persistent, evolving brand taste engine (**OCC Brain**).
- **Full Architectural Specification:** Read `docs/OCC_AI_Editor_Spec_v1.md` before planning or writing code.

## 2. Current GCP Infrastructure State (Already Provisioned)
- **GCP Project ID:** `OCC-AI` (billing attached)
- **Enabled APIs:** Vertex AI (`aiplatform.googleapis.com`), Cloud Storage (`storage.googleapis.com`), Cloud Run Admin (`run.googleapis.com`)
- **GCS Buckets (Region: `EU`, Standard Storage):**
  1. `gs://occ-raw-footage` — Raw camera dumps, green-screen performance takes, B-roll, master audio, lyric sheets
  2. `gs://occ-song-and-catalog-manifests` — Stage 1 song/lyric timing manifests & Stage 2 tagged footage catalog
  3. `gs://occ-proxies-and-intermediates` — Low-res proxies (360p/5s test clips), rough cuts, intermediate renders
  4. `gs://occ-final-renders` — Approved deliverables
  5. `gs://occ-brain-preferences` — Standalone OCC Brain store (references, style examples, A/B human choices, feedback history). **NEVER attach a delete lifecycle rule to this bucket.**
- **Remaining GCP Setup Task:** Generate `scripts/setup_gcp.sh` to configure bucket lifecycle rules (auto-cleanup on `occ-proxies-and-intermediates`, retention on `occ-final-renders`, zero deletion on `occ-brain-preferences`), create the `occ-editor-runtime` service account, and bind least-privilege IAM roles (`roles/storage.objectAdmin`, `roles/aiplatform.user`, `roles/datastore.user`).

## 3. Phased Build Scope (Strict Boundaries)
- **Current Target — `v0.1` (Core Performance Pipeline + Local Review Dashboard):**
  - **Stage 1 (Song & Lyric Library):** Ingest master audio (`.wav`/`.mp3`), auto-transcribe word/line timestamps (with optional lyric sheet override), extract tempo/energy metadata, support custom timestamp blocks (e.g., `00:34–01:07`) alongside Verse/Hook labels, save `song_manifest.json`.
  - **Stage 2 (Footage Ingestion & Tagging):** Auto-sync performance takes to master audio via waveform cross-correlation; run Gemini multimodal video analysis to tag foreground & background subjects, shot type, camera motion, lip-sync accuracy, energy, and defects; rank takes per passage.
  - **Stages 3, 5 & 6 (Rough Cut, Color Grade & Captions):** Assemble lip-synced performance cut for a requested section/timestamp range, apply programmatic color grading (OpenColorIO / FFmpeg LUTs) and styled captions, and run an automated Gemini self-critique gate before rendering.
  - **OCC Brain (`core/occ_brain.py`):** Persist references, style preferences, A/B review choices, and unstructured human feedback notes ("more gritty/hood", "hold that punchline") so future runs adapt automatically.
  - **Modular Version Control:** Store stage outputs independently so a user can re-run Stage 5 (color) or Stage 6 (captions) without re-running Stage 3 (cuts).
  - **Review UI (`dashboard/`):** Lightweight local web app to submit prompts, inspect side-by-side A/B renders, log feedback into OCC Brain, and trigger single-stage re-runs.
- **Deferred to `v0.2`:** Green-screen matting + 2D generative background sets (Imagen / Veo / Seedance), beat-transient transitions/whip-pans, and mandatory 360p/5s proxy preview gate before full-res generative renders.
- **Deferred to `v0.3`:** Headless Blender 3D environment generation & camera-matched compositing, multi-track B-roll cutaway logic, and Tex's consistent generative character sheet.

## 4. Engineering & Cost Guardrails
- **Model Routing:** Default to Gemini Flash / lightweight vision passes for bulk tagging and draft checks; reserve Pro / high-cost generative models for complex reasoning and final creative passes.
- **Programmatic Rendering:** Do NOT depend on DaVinci Resolve. Represent timelines declaratively (JSON) and render via FFmpeg + OpenColorIO so every stage is reproducible and headless-ready for Cloud Run.
- **Secrets & Data:** Never commit GCP keys, `.env` files, or raw video files to Git.
