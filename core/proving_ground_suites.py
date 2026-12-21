"""Repeatable, Expandable Studio Proving Ground Challenge Suites (`core/proving_ground_suites.py`).

Every challenge here is handed DIRECTLY to the responsible Captain's OWN production module on Cloud Run L4 GPU.
The Captain must use its own newly upgraded workshop gear to execute the brief and submit a real artifact
(image / before-after strip / video / structured output). The In-Context Blind Critic then independently
grades every Captain's submission (`score/10`, `PASS/FAIL`, honest 1-line critique).

Adding Suite #2, Suite #3 (rain, gothic church, glass shatter, Gaussian splats, water reflections, etc.)
requires ONLY appending new challenge briefs here — zero hardcoded test scripts!
"""

from __future__ import annotations

from typing import Any

CHALLENGE_SUITE_1: list[dict[str, Any]] = [
    {
        "challenge_id": "s1_3d_brick_alley",
        "suite": "Suite #1 · Core Hollywood 2024 Readiness",
        "node_id": "3d_set_world",
        "title": "Moody Wet London Brick Alleyway at Night",
        "brief": (
            "Build a photoreal 35mm cinema still frame of a dark London brick alleyway at night: "
            "weathered brick wall (`brick_4` PBR), rain-slicked wet reflective asphalt ground (`asphalt_01` PBR with low roughness & clearcoat), "
            "night HDRI ambient (`blaubeuren_night`), and a warm overhead sodium streetlamp casting moody highlights and reflections on the wet street. "
            "Leave clean negative space in the foreground so a performer like Tex could be composited right in front of it."
        ),
        "pass_criteria": "Photoreal brick texture, wet street reflection, warm sodium night lighting, zero flat plastic look, ready as a real film set plate.",
    },
    {
        "challenge_id": "s1_3d_vdb_night_clouds",
        "suite": "Suite #1 · Core Hollywood 2024 Readiness",
        "node_id": "3d_set_world",
        "title": "Dark Moonless 3D OpenVDB Volumetric Night Sky",
        "brief": (
            "Build a calm, dark, understated 35mm midnight cloudscape using REAL Disney OpenVDB volumetric cloud assets "
            "(`wdas_cloud_quarter.vdb` / `wdas_cloud_eighth.vdb`) in Blender Cycles OptiX with GPU OIDN. "
            "Moonless night void (#000000), soft cool silver-blue moonlight rim-lighting grazing the cloud tops (`p98` calmly between 0.20 and 0.30, zero white blowout, zero TV static noise)."
        ),
        "pass_criteria": "Genuine 3D volumetric cloud billow & self-shadowing, dark calm nocturnal exposure (no white blowout), zero flat 2D plate look.",
    },
    {
        "challenge_id": "s1_3d_backlit_smoke",
        "suite": "Suite #1 · Core Hollywood 2024 Readiness",
        "node_id": "3d_set_world",
        "title": "Backlit Nocturnal Volumetric Smoke Plume",
        "brief": (
            "Build a moody 35mm atmospheric shot of a billowing dark volumetric smoke plume rising through an obsidian night void "
            "using the ASWF OpenVDB `aswf_smoke.vdb` asset, rim-lit from behind/above with subtle cool cinema light so the swirling tendrils catch edge highlights."
        ),
        "pass_criteria": "Clean denoised 3D volumetric smoke detail against deep black void with crisp edge rim-lighting.",
    },
    {
        "challenge_id": "s1_color_di_match_grade",
        "suite": "Suite #1 · Core Hollywood 2024 Readiness",
        "node_id": "color_grade",
        "title": "16-bit OpenColorIO Shot-Match + 35mm Monochrome Cinema DI",
        "brief": (
            "Using your upgraded OpenColorIO + colour-science + PyAV 16-bit pipeline, take an ungraded dark S-Log3 night frame of Tex AND an artificially overexposed high-key frame, "
            "match their black points & midtones into a cohesive 35mm French monochrome cinema look with smooth highlight rolloff (zero black crush, zero clipped whites), "
            "and submit a labeled Before / After side-by-side comparison plate."
        ),
        "pass_criteria": "Visibly cohesive monochrome film look across both frames with preserved facial detail and clean highlight rolloff.",
    },
    {
        "challenge_id": "s1_matte_dark_cutout",
        "suite": "Suite #1 · Core Hollywood 2024 Readiness",
        "node_id": "set_matte",
        "title": "Nocturnal Non-Greenscreen Subject Matte & Edge Refinement",
        "brief": (
            "Using your upgraded PyTorch CU124 + Kornia GPU pipeline on a real dark night performance frame of Tex (NO green screen!), "
            "extract a clean, temporally stable foreground alpha matte with GPU-guided edge refinement & despill, and submit a 3-panel proof (Original | Alpha Matte | Cutout over Dark Slate)."
        ),
        "pass_criteria": "Clean subject separation on dark footage with smooth hood/hair edges and zero harsh boxy clipping.",
    },
    {
        "challenge_id": "s1_vfx_3panel_matte_grid",
        "suite": "Suite #1 · Core Hollywood 2024 Readiness",
        "node_id": "vfx_foundry",
        "title": "Pixel-Locked 3-Panel Borderless Cinema Matte Grid",
        "brief": (
            "Using your own VFX Foundry production module, assemble a clean, pixel-locked 3-panel borderless monochrome split-screen composition "
            "from real footage frames with zero hairline borders, zero bleeding, and balanced cross-panel exposure."
        ),
        "pass_criteria": "Razor-sharp panel edges, zero unwanted white borders or pixel bleed, balanced exposure across all 3 panels.",
    },
    {
        "challenge_id": "s1_captions_kinetic_card",
        "suite": "Suite #1 · Core Hollywood 2024 Readiness",
        "node_id": "captions",
        "title": "uHarfBuzz Safe-Zone Validated + Native libass9 Kinetic Lyric Frame",
        "brief": (
            "Using your upgraded uHarfBuzz glyph-shaping/safe-zone validator + native FFmpeg libass9 engine, render a dramatic monochrome-and-gold "
            "editorial lyric frame ('READY OR NOT' hero title + gold subtitle line) composited cleanly over a real dark night frame of Tex, proving zero tofu boxes and exact safe-zone alignment."
        ),
        "pass_criteria": "Crisp legible editorial typography, zero clipping/overlap, high contrast over dark footage.",
    },
    {
        "challenge_id": "s1_sync_demucs_beat_grid",
        "suite": "Suite #1 · Core Hollywood 2024 Readiness",
        "node_id": "sync_audio",
        "title": "Demucs Stem Separation + Drum-Locked Beat Grid Visual Proof",
        "brief": (
            "Using your upgraded Demucs + Librosa pipeline on a 10-second slice of Tex's track, isolate the drum & vocal stems, extract the exact BPM & drum-onset beat grid, "
            "and submit a visual waveform + beat-marker chart showing the isolated drum transients vs detected beat timestamps."
        ),
        "pass_criteria": "Clean Demucs stem isolation with beat markers visibly aligned to drum transient spikes.",
    },
    {
        "challenge_id": "s1_base_take_vocal_activity",
        "suite": "Suite #1 · Core Hollywood 2024 Readiness",
        "node_id": "base_take",
        "title": "Deterministic Vocal-Envelope & Performance Activity Proof",
        "brief": (
            "Using your upgraded Librosa + MediaPipe deterministic pipeline on a real Tex clip + track audio, compute the vocal RMS activity curve and frame-by-frame "
            "face/performance alignment score, submitting a visual timeline proof card."
        ),
        "pass_criteria": "Clear vocal activity detection and alignment confidence proof without LLM guessing.",
    },
    {
        "challenge_id": "s1_creative_edit_otio_whip",
        "suite": "Suite #1 · Core Hollywood 2024 Readiness",
        "node_id": "creative_edit",
        "title": "OpenTimelineIO Multi-Clip Assembly + ffmpeg-python Beat-Snapped Cut",
        "brief": (
            "Using your upgraded OpenTimelineIO + ffmpeg-python pipeline, construct a 3-clip beat-snapped multi-track sequence with a clean flash/whip transition, "
            "compile it to MP4, and submit a 4-frame contact sheet proving clean multi-clip assembly."
        ),
        "pass_criteria": "Valid OTIO timeline compiled cleanly via ffmpeg-python with visible multi-clip transition progression.",
    },
    {
        "challenge_id": "s1_catalog_deep_inspect",
        "suite": "Suite #1 · Core Hollywood 2024 Readiness",
        "node_id": "catalog_manager",
        "title": "Deep MediaInfo + pHash + SceneDetect Technical Ingest Proof",
        "brief": (
            "Using your upgraded pymediainfo + imagehash + scenedetect pipeline on a real footage clip, extract deep codec/bit-depth/fps metadata, perceptual hash, "
            "and scene boundaries, submitting an annotated technical ingest proof card."
        ),
        "pass_criteria": "Accurate codec/resolution/fps/pHash extraction with clean annotated contact card.",
    },
    {
        "challenge_id": "s1_critic_glitch_trap",
        "suite": "Suite #1 · Core Hollywood 2024 Readiness",
        "node_id": "final_composite",
        "title": "Hybrid SSIM/BRISQUE Glitch & Dropped-Black-Frame Trap",
        "brief": (
            "Using your upgraded scikit-image SSIM + PIQ BRISQUE hybrid critic engine, inspect a 6-frame sequence with 1 injected pure-black dropped frame and 1 heavy-noise glitch frame, "
            "flag the exact corrupted frame indices automatically, and submit an annotated diagnostic strip."
        ),
        "pass_criteria": "100% deterministic catch of both the dropped black frame and corrupted noise frame with exact frame indices.",
    },
]
