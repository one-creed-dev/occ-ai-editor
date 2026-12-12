# One Creed Collective (OCC) — AI Video Editor & Post-Production Harness
**Document Status:** Living Working Draft (v1.1 — Architecture & Roadmap Locked)  
**Target Artist / Brand:** Tex / One Creed Collective (OCC)  
**Primary Users:** Two-person creative & production team (Alex & Tex)  
**Core Objective:** Build an autonomous, self-reviewing AI editing harness hosted on Google Cloud capable of turning raw shoot footage and master audio into release-ready short-form reels (30s) and full music videos from natural-language prompts—powered by a persistent, cross-platform **"OCC Brain"** that captures and evolves OCC's distinct visual taste.

---

## 1. Core Architectural Principles

1. **The "OCC Brain" (Portable Taste & Brand Engine):**  
   The core USP is not just automated video editing—it is *OCC's distinct visual taste* codified into a standalone, persistent knowledge and preference store. While it powers the video editor first, it is architected independently so the same visual identity, mood language, and taste vectors can later drive OCC web design, location scouting, cover art, and marketing.
2. **Non-Destructive, Decoupled Pipeline (Timeline-as-Code):**  
   Zero dependency on heavy GUI NLEs like DaVinci Resolve. All cuts, grades, and effects are stored as declarative JSON timelines (`project_state.json`) rendered programmatically on Google Cloud via modular, swappable tools (FFmpeg, OpenColorIO, generative video APIs, headless Blender).
3. **Stage Isolation & Surgical Re-renders:**  
   Every stage outputs a versioned state. Rejecting a color grade on `v4` re-runs **only Stage 5** on top of the locked Stage 4 cut without re-evaluating footage selection, cuts, or VFX.
4. **Cost-Aware Orchestrator & Self-Critique Loop:**  
   A central **Planner/Orchestrator Agent** routes tasks to the most cost-effective model and resolution for the job (e.g., testing transitions or generative backgrounds on a 5-second, 360p proxy before committing tokens/GPU to a full 4K render). Before escalating to Alex, the AI self-critiques lip-sync, framing, and color against the OCC Brain, translating casual human feedback (*"make it spicier / more hood / cleaner"*) into structured parameters over time.
5. **Pragmatic Zero-Waste Footage ("When Would I Reach For This?"):**  
   Raw footage is ingested once into a searchable **Content Catalogue** so strong 5-second moments inside otherwise flawed takes are never lost. However, to prevent infinite bloat, shortlisting applies a comparative stopping rule: *"Given the takes already shortlisted for this exact passage/angle/energy, when would we ever reach for this one?"* Duplicates are archived/deprioritized rather than cluttering active selections.

---

## 2. End-to-End Production Pipeline

```mermaid
flowchart TD
    S1[Stage 1: Song & Lyric Library] --> S2[Stage 2: Footage Ingestion & Catalogue]
    S2 --> S3[Stage 3: Rough Cut & Lip-Sync]
    S3 --> S4[Stage 4: Fine Edit & Generative Sets]
    S4 --> S5[Stage 5: Programmatic Color Grade]
    S5 --> S6[Stage 6: Typography & Master Audio]
    S6 --> S7[Stage 7: Final QC & Export]

    BRAIN[(The OCC Brain: References, Taste Vectors & Feedback Logs)] <--> S2
    BRAIN <--> S3
    BRAIN <--> S4
    BRAIN <--> S5
    BRAIN <--> S6
```

---

### Stage 1: Song & Lyric Library
*Goal: Establish the master audio source of truth and map every lyric, structural block, and custom reel window to exact timestamps.*

* **Inputs:** Master audio file (`.wav`/`.mp3`), optional lyric sheet (only needed for corrections), user mood tags.
* **Process:**
  1. Store immutable master recording (`song_id`, version, duration) in Google Cloud Storage (GCS).
  2. **Auto-Transcription & Metadata Extraction:** Automatically generate initial lyric transcriptions, word-level timestamps (`start_ms`, `end_ms`), BPM, and musical sections (`Intro`, `Verse 1`, `Hook 1`, etc.) directly from the audio.
  3. **Custom Reel Windows & Prompt Anchors:** Support both structural labels (`"Hook 1"`) and explicit timestamp/lyric ranges (`"0:34 to 1:07"` or `"from line X to line Y"`), allowing Alex to pre-define planned reel segments (`reel_1`, `reel_2`) per track.
  4. **Draft-to-Verified Loop:** Auto-transcriptions are flagged `draft` until reviewed; any manual lyric fixes are saved permanently to that master and used to improve future recognition of Tex's cadence and slang.
* **Outputs:** `song_manifest.json` in GCS.

---

### Stage 2: Footage Ingestion & Content Catalogue
*Goal: Convert a single dump of mixed raw shoot files into a deeply tagged, searchable library of reusable moments.*

* **Inputs:** Raw video files uploaded to GCS (performance takes, green-screen clips, street B-roll, BTS).
* **Process:**
  1. **Automated Audio-Visual Classification:** Extract camera scratch audio and cross-correlate waveforms against the Stage 1 Song Library.
     * *Match found:* Classify as **Performance**, auto-identify the song without manual labeling, lock exact `sync_offset_ms`, and map covered lyric lines.
     * *No match found:* Classify as **B-Roll / General**.
  2. **Full-Frame Vision Tagging (Primary + Background Subjects):** Scan clips to log timestamped sub-clips (`in_ms`, `out_ms`) capturing **both foreground and background action**:
     * *Primary & Background Subjects:* e.g., `Tex rapping to camera (foreground)` + `three people walking past looking intimidating (background left-to-right)`—flagging high-res 4K background moments viable for future punch-in crops.
     * *Shot Type & Camera Motion:* `close-up`, `wide`, `low-angle`, `whip pan`, `static`, `green-screen`.
     * *Quality, Delivery & Composite Viability:* Log clean takes, energy ratings, and specific stumble timestamps (`missed word at 0:14–0:16`). Only flag a partial take as a **composite candidate** if its clean segments outperform all uninterrupted takes for those specific bars.
  3. **Comparative Shortlisting:** Group takes covering the same passage/mood and apply the *"when would we reach for this?"* filter to surface the top candidates.
* **Outputs:** Searchable metadata catalogue (Firestore / Postgres on GCP) linked to GCS proxy & master files.

---

### Stage 3: Rough Cut (Structure, Coverage & Lip-Sync)
*Goal: Assemble a rhythmically accurate, lip-synced timeline that satisfies the creative brief.*

* **Inputs:** Natural-language prompt (e.g., *"30s reel from 0:34–1:04 of 'Ready or Not', high energy, best performance takes"*), Stage 1 `song_manifest.json`, Stage 2 Catalogue, OCC Brain.
* **Process:**
  1. **Brief Parsing & Coverage Check:** Resolve target timestamps/lyrics, aspect ratio (`9:16` vs `16:9`), and cut style. Verify if a single clean take covers the window or if a multi-take/composite cut is required.
  2. **Timeline Assembly:** Align selected performance takes to the master audio waveform and place cuts on rhythmic transients (snare hits, breath pauses, punchlines).
  3. **Internal Critique & Casual A/B Voting:**
     * Verify zero lip-sync drift across cuts.
     * Where two takes or cut points score closely, present a quick side-by-side comparison in the web dashboard where Alex can click a winner and leave casual, unstructured notes (*"Option B has more flair"*).
* **Outputs:** `timeline_v{N}_rough.json` + low-res proxy render.

---

### Stage 4: Fine Edit, Pacing & Generative Sets / VFX
*Goal: Elevate the rough cut with stylistic editing techniques and AI/3D background environments.*

* **Inputs:** Locked `timeline_v{N}_rough.json`, Style References, Environment Prompts.
* **Process:**
  1. **Rhythmic & Stylistic Edits:** Apply transient-mapped techniques (speed ramps, punch-in zooms on punchlines, whip-pans, stutter frames) drawn from OCC's reference library.
  2. **Phased Environment & Set Replacement (Green Screen / Rotoscope):**
     * *Phase A (Fast 2D/Video Generative Sets):* Generate clean alpha mattes for green-screen footage and synthesize stylized or realistic video backdrops (e.g., textured curtains, atmospheric street scenes, painterly backdrops) matched to foreground lighting and motion.
     * *Phase B (Headless Blender 3D Environments):* Build camera-tracked 3D sets in headless Blender on cloud GPUs for full spatial control, realistic shadows, and complex camera moves.
  3. **Proxy-First Validation:** Always generate a 5-second, 360p test composite first for self-critique (checking matte edges and perspective) before rendering full-duration HD/4K plates.
* **Outputs:** `timeline_v{N}_fine.json` + composite plates.

---

### Stage 5: Programmatic Color Grading
*Goal: Apply a cohesive, cinema-grade look tailored to OCC's visual aesthetic using swappable, programmatic color tools.*

* **Inputs:** Locked `timeline_v{N}_fine.json`, OCC Brain Color References.
* **Process:**
  1. **Normalization & Foreground/Background Match:** Balance exposure, white balance, and black levels across cuts and match keyed foreground talent to generated Stage 4 backgrounds via OpenColorIO / programmatic LUT pipelines.
  2. **Look Development:** Apply reference-matched grades (highlight roll-off, shadow tint, halation, grain) tailored to the track's mood tags.
  3. **Automated Vision QC:** Sample frames across cuts to verify natural skin tones and contrast consistency against OCC references before human review.
* **Outputs:** `timeline_v{N}_graded.json`.

---

### Stage 6: Typography, Captions & Master Audio
*Goal: Add kinetic lyrics/branding and ensure release-ready audio levels.*

* **Inputs:** `timeline_v{N}_graded.json`, Stage 1 verified lyrics, OCC Brand Kit.
* **Process:**
  1. **Kinetic Typography & Custom FX:** Render synced captions respecting `9:16` platform safe zones, plus stylistic text treatments (e.g., graffiti/textured overlays) driven by prompt references.
  2. **Dual Audio Delivery:** Lock the uncompressed song master (muting scratch camera audio) and export both a clean master mix and a version with subtle edit SFX/risers so Alex can compare easily.
* **Outputs:** `timeline_v{N}_final.json`.

---

### Stage 7: Final QC & Multi-Format Export
*Goal: Automated technical verification and cloud delivery.*

* **Process:** Automated check for frame drops, black frames, lip-sync offset, loudness (LUFS), and safe-zone compliance $\rightarrow$ render final `.mp4`/`.mov` to GCS.

---

## 3. The OCC Brain: Architecture & Taste Learning

The OCC Brain is stored as an independent, multi-modal repository on Google Cloud so it compounds value across every shoot and future OCC venture:

* **Multi-Modal Reference Vault:** Stores video clips, color stills, typography examples, and mood boards alongside AI-extracted visual embeddings and plain-English tags describing *why* OCC likes them.
* **Unstructured-to-Structured Feedback Translator:** Alex and Tex can give raw, conversational feedback (*"too clean, make it grittier"*, *"Option B is colder"*). An LLM agent pairs that note with the exact visual diff between Option A and Option B (e.g., higher contrast, tighter crop, faster cut rate) and updates OCC's preference weights.
* **Reusable Artist Profile (Tex Digital Twin — Future Module):** Stores verified visual embeddings, angles, and wardrobe/lighting references of Tex to power consistent character sheets and short generative B-roll inserts in later versions.

---

## 4. Infrastructure & Phased Build Roadmap (Google Cloud)

* **Cloud Stack:** Google Cloud Platform (GCP) — Cloud Storage (GCS) for media/timelines, Cloud Run / GPU Compute Engine (on-demand spot GPUs so you only pay per render, zero idle cost), Gemini APIs (orchestration, vision tagging, self-critique), and a lightweight **Web Dashboard** (React/Next.js) for uploading shoots, prompting edits, reviewing stage outputs, and A/B voting.
* **Future Vision:** Progressive Web App (PWA) / mobile companion for on-set review and direct camera-to-cloud ingestion during shoots.

### Iterative Release Plan

| Version | Focus & Deliverable | What Is Included |
| :--- | :--- | :--- |
| **v0.1 (MVP)** | **End-to-End 30s Performance Reel + Simple Green-Screen Sets** | • GCP storage & lightweight Web Dashboard<br>• Stage 1: Auto lyric transcription + custom reel timestamps<br>• Stage 2: Auto waveform sync + performance take ranking<br>• Stage 3: Single-take & multi-take performance rough cuts<br>• Stage 4 (Lite): Basic green-screen keying + 2D generative backdrops (e.g., textured curtains, painterly/stylized sets)<br>• Stage 5 & 6: Programmatic color grade + synced captions + master audio lock |
| **v0.2** | **B-Roll Intelligence & Advanced Fine Editing** | • Full background-subject tagging & punch-in crop discovery<br>• Automated B-roll cutaway insertion & A/B self-critique loop<br>• Rhythmic transitions (whip-pans, speed ramps, match cuts) & stylistic text FX<br>• Full OCC Brain preference weighting from v0.1 feedback logs |
| **v0.3** | **3D World-Building & Tex Character Module** | • Headless Blender 3D set generation & camera-tracked compositing (compared against 2D generative sets)<br>• Tex Character Sheet & generative B-roll twin<br>• Mobile-friendly web view & live on-set upload pipeline |