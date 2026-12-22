"""Differentiation Ladder (L0-L5), Budgeted Veo VFX Plate Foundry & Top-3 VFX Showdown Engine.

Implements:
  - L0 Clean Raw Replica (all 7 chapters + full 3:10 master)
  - L1 Cinema Polish (motivated luma-bleed/silver-halation/eased-push transitions + editorial Title/Exit cards)
  - L2 Top-3 Curated VFX Showdown Lab across all 5 signature set-pieces (Intro, Bullet Shatter, Skull Strobe,
    Smoke Echo, PiP/Split-Screens) — internally renders & critiques multiple candidates, surfacing Top 3!
  - L3 Kinetic Rhythm Showcase (beat-locked micro-pushes, editorial PiP frames, kinetic glow)
  - Hard £20 spend ledger for targeted Vertex AI Veo / Imagen VFX plates.
"""

from __future__ import annotations

import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pydantic import BaseModel, Field

from core.config import OCCSettings
from core.gemini_client import GeminiRouter
from core.schemas import (
    DifferentiationLadderState,
    LadderLevelArtifact,
    SpendLedgerEntry,
    VFXCandidateResult,
    VFXSetPieceShowdown,
    utc_now,
)
from core.storage import StorageBackend, build_storage
from nodes.creative_edit.timeline import (
    OCCTimeline,
    build_rebuilt_only_sheet,
    render_timeline_segment,
)

MAIN_EDIT_CHAPTERS: list[dict[str, Any]] = [
    {"id": "ch1_intro", "label": "Ch 1 · Intro & Title Reveal", "start_s": 0.0, "end_s": 11.0},
    {"id": "ch2_collage", "label": "Ch 2 · Verse 1 & 4-Way PiP Collage", "start_s": 18.0, "end_s": 25.0},
    {"id": "ch3_splits", "label": "Ch 3 · Split-Screens, Mirror & Smoke", "start_s": 37.5, "end_s": 50.5},
    {"id": "ch4_bullet", "label": "Ch 4 · Bullet Shatter Burst (1:10)", "start_s": 69.0, "end_s": 73.5},
    {"id": "ch5_skull", "label": "Ch 5 · Skull / Zombie Strobe (1:41)", "start_s": 100.0, "end_s": 103.5},
    {"id": "ch6_smoke_echo", "label": "Ch 6 · Nested Smoke Echo & Split (2:10)", "start_s": 129.0, "end_s": 134.8},
    {"id": "ch7_outro", "label": "Ch 7 · Outro Sky Push & Exit Card", "start_s": 161.0, "end_s": 180.5},
]


class _CandidateCriticLLM(BaseModel):
    """Dual-Track Critic Schema:
    - Track A (`score`, `defects_found`, `summary`): Strictly BLIND Artistic Director judgment of final pixels ONLY.
    - Track B (`tech_post_mortem`): Separate internal engineering note for the Node Captain's next iteration (NEVER inflates Track A!).
    """

    score: float = Field(default=6.0, ge=0.0, le=10.0)
    defects_found: list[str] = Field(default_factory=list)
    summary: str = ""
    best_strength: str = ""
    remaining_weakness: str = ""
    tech_post_mortem: str = ""


class LadderService:
    """Persists `DifferentiationLadderState` in GCS (`creative_edit/{project_id}/differentiation_ladder.json`)."""

    def __init__(self, settings: OCCSettings, storage: StorageBackend | None = None) -> None:
        self.settings = settings
        self.storage = storage or build_storage(settings)

    def _key(self, project_id: str) -> str:
        return f"creative_edit/{project_id}/differentiation_ladder.json"

    def load(self, project_id: str) -> DifferentiationLadderState:
        key = self._key(project_id)
        if self.storage.exists(self.settings.bucket_proxies, key):
            return DifferentiationLadderState.model_validate(
                self.storage.get_json(self.settings.bucket_proxies, key)
            )
        return DifferentiationLadderState(
            project_id=project_id,
            budget_cap_gbp=20.0,
            levels=[
                LadderLevelArtifact(
                    level="L0_replica",
                    title="L0 · Clean Raw Replica",
                    description="100% raw 4K GCS reconstruction with DaVinci geometry, seamless sky & Tier 2 matte.",
                ),
                LadderLevelArtifact(
                    level="L1_cinema_polish",
                    title="L1 · Cinema Polish",
                    description="Motivated 35mm luma-bleed/silver-halation/eased-push transitions + editorial Title & Exit cards.",
                ),
                LadderLevelArtifact(
                    level="L2_vfx_showdown",
                    title="L2 · Top-3 Curated VFX Showdown",
                    description="5–6 internal approaches per signature moment, self-ranked down to the Top 3 contenders.",
                ),
                LadderLevelArtifact(
                    level="L3_kinetic_rhythm",
                    title="L3 · Kinetic Rhythm & Depth",
                    description="Beat-locked camera micro-pushes, editorial framed PiP snap builds & kinetic halation.",
                ),
                LadderLevelArtifact(
                    level="L4_blender_3d_suite",
                    title="L4 · Blender 5.3 Gothic 3D Cinema Suite",
                    description="Negative-space framed Cycles 3D sets (Cathedral 2.0, Candlelit Crypt, Ruined Abbey) — flythrough + Tex proof.",
                ),
                LadderLevelArtifact(
                    level="L5_director_reimagine",
                    title="L5 · AI Director Re-Imagination",
                    description="Unlocks after L1–L3 taste picks seed OCC Brain — full alternate editorial cut from your 520-clip vault.",
                ),
            ],
        )

    def save(self, state: DifferentiationLadderState) -> str:
        state = state.model_copy(update={"updated_at": utc_now()})
        state.total_spent_gbp = round(sum(e.estimated_gbp for e in state.spend_ledger), 2)
        return self.storage.put_json(
            state.model_dump(mode="json"),
            self.settings.bucket_proxies,
            self._key(state.project_id),
        )

    def upsert_level(self, state: DifferentiationLadderState, artifact: LadderLevelArtifact) -> DifferentiationLadderState:
        levels = [lv for lv in state.levels if lv.level != artifact.level]
        levels.append(artifact)
        order = [
            "L0_replica",
            "L1_cinema_polish",
            "L2_vfx_showdown",
            "L3_kinetic_rhythm",
            "L4_blender_3d_suite",
            "L5_director_reimagine",
        ]
        levels.sort(key=lambda x: order.index(x.level) if x.level in order else 99)
        state.levels = levels
        self.save(state)
        return state

    def upsert_showdown(
        self, state: DifferentiationLadderState, showdown: VFXSetPieceShowdown
    ) -> DifferentiationLadderState:
        items = [s for s in state.vfx_showdowns if s.set_piece_id != showdown.set_piece_id]
        items.append(showdown)
        state.vfx_showdowns = items
        self.save(state)
        return state

    def record_spend(
        self,
        state: DifferentiationLadderState,
        *,
        model: str,
        purpose: str,
        estimated_gbp: float,
        artifact_uri: str | None = None,
    ) -> DifferentiationLadderState:
        state.spend_ledger.append(
            SpendLedgerEntry(
                entry_id=f"sp_{uuid.uuid4().hex[:8]}",
                model=model,
                purpose=purpose,
                estimated_gbp=round(float(estimated_gbp), 3),
                artifact_uri=artifact_uri,
            )
        )
        state.total_spent_gbp = round(sum(e.estimated_gbp for e in state.spend_ledger), 2)
        self.save(state)
        return state


def generate_budgeted_veo_vfx_plate(
    *,
    project_id: str,
    plate_id: str,
    prompt: str,
    settings: OCCSettings,
    storage: StorageBackend,
    ladder_svc: LadderService,
    estimated_gbp: float = 0.85,
    aspect_ratio: str = "16:9",
    duration_seconds: int = 4,
    reference_image_path: Path | None = None,
    last_frame_image_path: Path | None = None,
) -> str | None:
    """Generate a short photoreal monochrome VFX plate via Vertex AI Veo (strictly guarded by £20 budget cap!)."""
    gcs_key = f"creative_edit/{project_id}/veo_vfx/{plate_id}.mp4"
    if storage.exists(settings.bucket_proxies, gcs_key):
        return storage.uri_for(settings.bucket_proxies, gcs_key)

    state = ladder_svc.load(project_id)
    if state.total_spent_gbp + estimated_gbp > state.budget_cap_gbp:
        print(
            f"[veo_foundry] Budget cap reached (£{state.total_spent_gbp:.2f}/£{state.budget_cap_gbp:.2f}); skipping {plate_id}.",
            flush=True,
        )
        return None
    if settings.offline_no_llm:
        return None

    from google import genai
    from google.genai import types

    client = genai.Client(
        vertexai=True,
        project=settings.gcp_project_id,
        location="us-central1",
    )
    output_gcs_prefix = f"gs://{settings.bucket_proxies}/creative_edit/{project_id}/veo_vfx/raw_{plate_id}/"
    model_candidates = ("veo-3.1-fast-generate-001", "veo-3.1-generate-001")

    for model_id in model_candidates:
        try:
            print(f"[veo_foundry] Generating '{plate_id}' with {model_id} (~£{estimated_gbp:.2f})...", flush=True)
            img_arg = None
            if reference_image_path and reference_image_path.exists():
                mime = "image/png" if reference_image_path.suffix.lower() == ".png" else "image/jpeg"
                img_arg = types.Image(image_bytes=reference_image_path.read_bytes(), mime_type=mime)

            last_img_arg = None
            if last_frame_image_path and last_frame_image_path.exists():
                lmime = "image/png" if last_frame_image_path.suffix.lower() == ".png" else "image/jpeg"
                last_img_arg = types.Image(image_bytes=last_frame_image_path.read_bytes(), mime_type=lmime)

            cfg_kwargs: dict[str, Any] = {
                "aspect_ratio": aspect_ratio,
                "duration_seconds": duration_seconds,
                "output_gcs_uri": output_gcs_prefix,
                "number_of_videos": 1,
            }
            if last_img_arg is not None:
                cfg_kwargs["last_frame"] = last_img_arg
            cfg = types.GenerateVideosConfig(**cfg_kwargs)
            op = (
                client.models.generate_videos(model=model_id, prompt=prompt, image=img_arg, config=cfg)
                if img_arg is not None
                else client.models.generate_videos(model=model_id, prompt=prompt, config=cfg)
            )
            t0 = time.time()
            while not op.done:
                if time.time() - t0 > 360:
                    raise TimeoutError("Veo generation timed out after 360s")
                time.sleep(8)
                op = client.operations.get(op)
            resp = getattr(op, "response", None) or getattr(op, "result", None)
            vids = getattr(resp, "generated_videos", None) or []
            if not vids:
                raise RuntimeError(f"Veo returned no generated_videos: {getattr(op, 'error', None)}")
            v0 = vids[0]
            vid_obj = getattr(v0, "video", None)
            uri = getattr(vid_obj, "uri", None)
            if uri and str(uri).startswith("gs://"):
                # Copy/normalize to canonical gcs_key
                import tempfile

                with tempfile.TemporaryDirectory(prefix="occ_veo_") as tmp_s:
                    local_p = storage.materialize_uri(str(uri), Path(tmp_s))
                    final_uri = storage.upload_file(local_p, settings.bucket_proxies, gcs_key)
                ladder_svc.record_spend(
                    state,
                    model=model_id,
                    purpose=f"Veo VFX Plate: {plate_id}",
                    estimated_gbp=estimated_gbp,
                    artifact_uri=final_uri,
                )
                print(f"[veo_foundry] SUCCESS {plate_id} -> {final_uri}", flush=True)
                return final_uri
            raw_bytes = getattr(vid_obj, "video_bytes", None)
            if raw_bytes:
                final_uri = storage.put_bytes(raw_bytes, settings.bucket_proxies, gcs_key, content_type="video/mp4")
                ladder_svc.record_spend(
                    state,
                    model=model_id,
                    purpose=f"Veo VFX Plate: {plate_id}",
                    estimated_gbp=estimated_gbp,
                    artifact_uri=final_uri,
                )
                return final_uri
        except Exception as exc:
            print(f"[veo_foundry] {model_id} failed for {plate_id}: {exc}", flush=True)
            continue
    return None


def build_l1_cinema_polish_timeline(tl: OCCTimeline) -> OCCTimeline:
    """Create the L1 Cinema Polish timeline variant from a converged L0 timeline:
    - Replaces clunky stock dissolves/pushes with luma_bleed_dissolve, silver_halation_fade & eased_cinema_push
    - Upgrades Outro sky (`tl_071`) to the Set Captain's verified seamless sky plate
    - Switches titles/exit card to `cinema_editorial` (golden halation + letter-spaced TEX & @ONLYONETEX)
    - Feathers nested smoke boxes (`tl_057`, `tl_066`) so smoke flows seamlessly instead of hard rectangles
    - Ensures all Runway Kling bullet layers use `luma_key_screen` cleanly!
    """
    polished = OCCTimeline.model_validate(tl.model_dump(mode="json"))
    polished.title_style_tier = "cinema_editorial"

    # Find the verified seamless sky plate URI from tl_040 if already repaired by Set Captain
    seamless_sky_uri = next(
        (c.replaced_by_set_uri or c.raw_uri for c in polished.clips if c.clip_uid == "tl_040" and c.replaced_by_set_uri),
        None,
    )

    for i, c in enumerate(polished.clips):
        upd: dict[str, Any] = {}
        if c.clip_uid == "tl_067":
            upd["matte_tier"] = "tier2_isnet_fused"
            upd["owner_node"] = "set_matte"
            upd["fade_out_ms"] = 360  # Smooth cross-blend into tl_006 so shadow/edge transition is invisible!
        if c.clip_uid == "tl_071" and seamless_sky_uri:
            # Upgrade Outro sky push with the same 10/10 seamless sky plate (no 40% crop seam!)
            upd["raw_uri"] = seamless_sky_uri
            upd["replaced_by_set_uri"] = seamless_sky_uri
            upd["crop_bottom_pct"] = 0.0
            upd["owner_node"] = "3d_set_world"
        if "kling" in c.filename.lower() and c.lane >= 4:
            upd["matte_mode"] = "luma_key_screen"
            upd["blend_mode"] = "screen"
        if c.clip_uid in ("tl_057", "tl_066", "tl_074", "tl_070"):
            # Soft feather around nested smoke echo boxes so cigarette smoke blends organically!
            upd["crop_feather_px"] = 22.0
            if c.clip_uid in ("tl_057", "tl_066"):
                upd["blend_mode"] = "screen"
        if c.clip_uid == "tl_041":
            # Strip DaVinci stop-and-go double-zoom & downward pan keyframes (causes top black bar & jerky zoom!)
            upd["keyframes_scale"] = []
            upd["keyframes_pos"] = []
            upd["pos_x"] = 0.0
            upd["pos_y"] = 0.0
            upd["zoom_end_scale"] = 1.12
        if c.clip_uid == "tl_004":
            # Keep road night trees crushed into deep velvet noir matching intro mood
            upd["grade_black_floor_override"] = 0.115
            upd["grade_gamma_override"] = 1.15
        if upd:
            polished.clips[i] = c.model_copy(update=upd)

    for i, tr in enumerate(polished.transitions):
        if tr.transition_uid == "tr_000":
            polished.transitions[i] = tr.model_copy(
                update={"upgrade_style": "luma_bleed_dissolve", "notes": "L1: Organic 35mm dark-to-light luma-bleed sky transition."}
            )
        elif tr.transition_uid == "tr_001":
            polished.transitions[i] = tr.model_copy(
                update={"upgrade_style": "silver_halation_fade", "notes": "L1: Subtle 35mm silver-halide halation breath."}
            )
        elif tr.transition_uid in ("tr_002", "tr_003") or "push" in tr.original_name.lower():
            polished.transitions[i] = tr.model_copy(
                update={"upgrade_style": "eased_cinema_push", "notes": "L1: Cubic-eased vertical cinema push."}
            )
    return polished


def build_clean_native_occ_timeline(tl: OCCTimeline) -> OCCTimeline:
    """Create a 100% clean Native OCC Master Timeline (`occ_master_v1`) from raw 4K camera clips ONLY.

    Stops patching on top of the imported DaVinci timeline:
    - Quarantines / strips ALL 13 imported legacy `Runway_Kling` & `Runway_Gemini` overlay clips
      (bullet holes `tl_047/055/061/069/073/075/076/077`, old skull PNGs `tl_062..065`, old outro sky `tl_071`)
      so zero legacy DaVinci junk can EVER leak into `L1`!
    - Keeps ONLY real 4K camera clips (`C0xxx.MP4`) + verified OCC Intro set (`tl_040/tl_005/tl_058` using the
      verified seamless sky plate & `"READY OR NOT"` title) + clean `tl_067` matte pedestal & `tl_041` single zoom.
    - Raw DaVinci XML remains strictly archived for `L0 Replica` historical comparison.
    """
    native = build_l1_cinema_polish_timeline(tl)
    native.name = "OCC Native Master v1 (Clean 4K Camera Timeline)"
    # Physically remove all legacy Runway_Kling bullet overlays, old skull PNGs, 4th PiP panel & old outro sky PNG!
    quarantined_uids = {
        "tl_047", "tl_055", "tl_061", "tl_069", "tl_073", "tl_075", "tl_076", "tl_077",  # 8 old Kling bullet overlays
        "tl_062", "tl_063", "tl_064", "tl_065",  # 4 old Gemini skull PNG flashes
        "tl_068",  # 4th PiP panel dropped for clean 3-panel beat grid
        "tl_071",  # Old Runway_Gemini outro sky PNG (replaced cleanly by native proof_242_outro_sky!)
    }
    native.clips = [
        c for c in native.clips
        if c.clip_uid not in quarantined_uids and "runway_kling" not in (c.filename or "").lower()
    ]
    # Remove legacy outro transition tied to deleted tl_071 so clean native outro owns 161.9s..190s!
    native.transitions = [tr for tr in native.transitions if tr.transition_uid != "tr_002"]
    return native


def build_l3_kinetic_rhythm_timeline(tl: OCCTimeline) -> OCCTimeline:
    """Create the L3 Kinetic Rhythm timeline from L1: beat-locked zoom pushes, editorial PiP frames & kinetic glow."""
    kin = build_l1_cinema_polish_timeline(tl)
    kin.title_style_tier = "kinetic_glow"
    for i, c in enumerate(kin.clips):
        upd: dict[str, Any] = {}
        # Subtle 35mm push-in motion on performance & road establishing shots
        if c.clip_uid in ("tl_003", "tl_004", "tl_006", "tl_007", "tl_009", "tl_012"):
            upd["zoom_end_scale"] = 1.055
        # Borderless micro-drift ONLY (OCC Brain hard rule: ZERO artificial white/silver borders on PiP collages!)
        if c.clip_uid in ("tl_042", "tl_050", "tl_059", "tl_068", "tl_043", "tl_060"):
            upd["border_px"] = 0
            upd["zoom_end_scale"] = 1.045
            upd["fade_in_ms"] = 60
        if upd:
            kin.clips[i] = c.model_copy(update=upd)
    return kin


def apply_optical_post_vfx(
    *,
    input_mp4: Path,
    output_mp4: Path,
    vfx_mode: str,
    window_start_s: float,
    overlay_video_path: Path | None = None,
    impact_times_abs_s: list[float] | None = None,
) -> Path:
    """Apply high-craft optical post-VFX (recoil, chromatic shockwave, silver-halide strobe, Veo screen plate)
    to a rendered segment MP4 while preserving exact audio sync!
    """
    cap = cv2.VideoCapture(str(input_mp4))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {input_mp4}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)

    ov_cap = cv2.VideoCapture(str(overlay_video_path)) if (overlay_video_path and overlay_video_path.exists()) else None
    impacts = impact_times_abs_s or []

    tmp_vid = output_mp4.with_name(f"{output_mp4.stem}_vfx_noaudio.mp4")
    enc = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            f"{fps:.3f}",
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(tmp_vid),
        ],
        stdin=subprocess.PIPE,
    )

    f_i = 0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            abs_t = window_start_s + (f_i / fps)

            # Check proximity to any impact timestamp (0.0 -> peak, decays over 0.22s)
            impact_env = 0.0
            for it in impacts:
                dt = abs_t - it
                if -0.02 <= dt <= 0.26:
                    impact_env = max(impact_env, float(np.exp(-max(0.0, dt) * 14.0)))

            if vfx_mode == "bullet_recoil_muzzle" and impact_env > 0.03:
                # 2-frame gunshot exposure spike + sharp camera recoil jolt + zoom punch!
                zoom = 1.0 + 0.075 * impact_env
                rng = np.random.default_rng(f_i * 97 + 13)
                jx = float(rng.uniform(-14.0, 14.0) * impact_env)
                jy = float(rng.uniform(-10.0, 10.0) * impact_env)
                M = np.float32([[zoom, 0, (w * 0.5) * (1 - zoom) + jx], [0, zoom, (h * 0.5) * (1 - zoom) + jy]])
                rgb = cv2.warpAffine(rgb, M, (w, h), borderMode=cv2.BORDER_REFLECT)
                flash = min(0.55, impact_env * 0.50)
                f = rgb.astype(np.float32) / 255.0
                rgb = np.clip((f + flash * (0.28 + 0.72 * f)) * 255.0, 0, 255).astype(np.uint8)

            elif vfx_mode == "bullet_chromatic_shockwave" and impact_env > 0.03:
                # Radial zoom shockwave + crisp cinema cyan/silver chromatic channel split!
                shift = max(2, int(round(12 * impact_env)))
                out = rgb.copy()
                out[:, shift:, 0] = rgb[:, :-shift, 0]
                out[:, :-shift, 2] = rgb[:, shift:, 2]
                zoom = 1.0 + 0.09 * impact_env
                M = np.float32([[zoom, 0, (w * 0.5) * (1 - zoom)], [0, zoom, (h * 0.5) * (1 - zoom)]])
                rgb = cv2.warpAffine(out, M, (w, h), borderMode=cv2.BORDER_REFLECT)
                # Subtle radial impact bloom
                blur = cv2.GaussianBlur(rgb, (0, 0), sigmaX=8.0)
                rgb = np.clip(rgb.astype(np.float32) + blur.astype(np.float32) * (0.35 * impact_env), 0, 255).astype(np.uint8)

            elif vfx_mode == "bullet_veo_plate_screen" and ov_cap is not None and impacts:
                # Screen our Veo 3.1 photoreal glass-shatter plate directly over the exact bullet window!
                t0_imp = min(impacts)
                if t0_imp - 0.05 <= abs_t <= t0_imp + 1.35:
                    ok_o, bgr_o = ov_cap.read()
                    if ok_o and bgr_o is not None:
                        ov_g = cv2.cvtColor(cv2.resize(bgr_o, (w, h)), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
                        ov_a = np.clip((ov_g - 0.14) / 0.36, 0.0, 1.0)
                        env = min(1.0, (abs_t - (t0_imp - 0.05)) / 0.08) * min(1.0, ((t0_imp + 1.35) - abs_t) / 0.35)
                        ov_rgb = np.stack([ov_g, ov_g, ov_g], axis=-1)
                        bf = rgb.astype(np.float32) / 255.0
                        screened = 1.0 - (1.0 - bf) * (1.0 - ov_rgb)
                        a3 = np.clip(ov_a * env * 0.92, 0.0, 1.0)[..., None]
                        rgb = np.clip((bf * (1.0 - a3) + screened * a3) * 255.0, 0, 255).astype(np.uint8)
                if impact_env > 0.05:
                    zoom = 1.0 + 0.055 * impact_env
                    M = np.float32([[zoom, 0, (w * 0.5) * (1 - zoom)], [0, zoom, (h * 0.5) * (1 - zoom)]])
                    rgb = cv2.warpAffine(rgb, M, (w, h), borderMode=cv2.BORDER_REFLECT)

            elif vfx_mode == "skull_xray_punch" and impact_env > 0.04:
                # Silver-halide X-ray micro-punch + high-contrast solarized bone glint!
                zoom = 1.0 + 0.08 * impact_env
                M = np.float32([[zoom, 0, (w * 0.5) * (1 - zoom)], [0, zoom, (h * 0.5) * (1 - zoom)]])
                rgb = cv2.warpAffine(rgb, M, (w, h), borderMode=cv2.BORDER_REFLECT)
                f = rgb.astype(np.float32) / 255.0
                blur = cv2.GaussianBlur(f, (0, 0), sigmaX=7.0)
                f = np.clip(f * (1.0 + 0.25 * impact_env) + blur * (0.42 * impact_env), 0.0, 1.0)
                rgb = (f * 255.0).astype(np.uint8)

            elif vfx_mode == "skull_veo_morph" and ov_cap is not None and impacts:
                t0_imp = min(impacts)
                if t0_imp - 0.15 <= abs_t <= t0_imp + 1.05:
                    ok_o, bgr_o = ov_cap.read()
                    if ok_o and bgr_o is not None:
                        ov_g = cv2.cvtColor(cv2.resize(bgr_o, (w, h)), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
                        env = float(np.sin(np.pi * max(0.0, min(1.0, (abs_t - (t0_imp - 0.15)) / 1.20))))
                        ov_rgb = np.stack([ov_g, ov_g, ov_g], axis=-1)
                        bf = rgb.astype(np.float32) / 255.0
                        # Luminance-driven bone bleed: skull highlights burn organically onto Tex's face!
                        bone_a = np.clip((ov_g - 0.18) / 0.48, 0.0, 1.0) * env * 0.78
                        screened = 1.0 - (1.0 - bf) * (1.0 - ov_rgb)
                        a3 = bone_a[..., None]
                        rgb = np.clip((bf * (1.0 - a3) + screened * a3) * 255.0, 0, 255).astype(np.uint8)

            elif vfx_mode == "smoke_veo_veil" and ov_cap is not None:
                ok_o, bgr_o = ov_cap.read()
                if not ok_o:
                    ov_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok_o, bgr_o = ov_cap.read()
                if ok_o and bgr_o is not None:
                    ov_g = cv2.cvtColor(cv2.resize(bgr_o, (w, h)), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
                    ov_rgb = np.stack([ov_g, ov_g, ov_g], axis=-1)
                    bf = rgb.astype(np.float32) / 255.0
                    # Subtle atmospheric billowing smoke veil uniting all nested frames seamlessly
                    smoke_a = np.clip((ov_g - 0.12) / 0.55, 0.0, 1.0) * 0.42
                    screened = 1.0 - (1.0 - bf) * (1.0 - ov_rgb)
                    a3 = smoke_a[..., None]
                    rgb = np.clip((bf * (1.0 - a3) + screened * a3) * 255.0, 0, 255).astype(np.uint8)

            elif vfx_mode == "smoke_halation_drift":
                f = rgb.astype(np.float32) / 255.0
                blur = cv2.GaussianBlur(f, (0, 0), sigmaX=11.0)
                f = np.clip(f + blur * 0.24, 0.0, 1.0)
                rgb = (f * 255.0).astype(np.uint8)

            elif vfx_mode == "veo_hero_replace" and ov_cap is not None and len(impacts) >= 2:
                # Full AI-native hero replacement of [impacts[0], impacts[1]] with Veo 3.1 frame-seeded monochrome shot!
                t_start, t_end = float(impacts[0]), float(impacts[1])
                if t_start <= abs_t <= t_end:
                    ov_tot = max(1, int(ov_cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
                    prog = max(0.0, min(1.0, (abs_t - t_start) / max(0.25, t_end - t_start)))
                    ov_idx = min(ov_tot - 1, int(round(prog * (ov_tot - 1))))
                    ov_cap.set(cv2.CAP_PROP_POS_FRAMES, ov_idx)
                    ok_o, bgr_o = ov_cap.read()
                    if ok_o and bgr_o is not None:
                        ov_g = cv2.cvtColor(cv2.resize(bgr_o, (w, h)), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
                        # Match high-contrast 35mm noir S-curve cleanly
                        ov_g = np.clip((ov_g - 0.05) / 0.92, 0.0, 1.0)
                        ov_g = np.clip(ov_g + 0.045 * np.sin(2.0 * np.pi * ov_g - np.pi), 0.0, 1.0)
                        ov_rgb = np.stack([ov_g, ov_g, ov_g], axis=-1)
                        # Preserve vibrant yellow subtitles/exit text from the base frame (y > 82% yellow pixels!)
                        bf = rgb.astype(np.float32) / 255.0
                        yellow_mask = np.clip(((bf[..., 0] + bf[..., 1]) * 0.5 - bf[..., 2] - 0.25) * 4.0, 0.0, 1.0)
                        # Smooth 0.16s crossfade at entry & exit so the AI shot locks seamlessly onto Tex's live take
                        fade_s = min(0.16, (t_end - t_start) * 0.18)
                        env_in = min(1.0, (abs_t - t_start) / max(0.04, fade_s))
                        env_out = min(1.0, (t_end - abs_t) / max(0.04, fade_s))
                        env = min(env_in, env_out)
                        comp = bf * (1.0 - env) + ov_rgb * env
                        ym3 = yellow_mask[..., None]
                        comp = comp * (1.0 - ym3) + bf * ym3
                        rgb = np.clip(comp * 255.0 + 0.5, 0, 255).astype(np.uint8)

            assert enc.stdin is not None
            enc.stdin.write(rgb.tobytes())
            f_i += 1
    finally:
        cap.release()
        if ov_cap is not None:
            ov_cap.release()
        if enc.stdin:
            enc.stdin.close()
        rc = enc.wait()
        if rc != 0:
            raise RuntimeError(f"Post-VFX FFmpeg encode failed (rc={rc})")

    # Mux exact original audio back cleanly
    mux = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(tmp_vid),
            "-i",
            str(input_mp4),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0?",
            "-c:v",
            "copy",
            "-c:a",
            "copy",
            "-shortest",
            "-movflags",
            "+faststart",
            str(output_mp4),
        ],
        capture_output=True,
        check=False,
    )
    tmp_vid.unlink(missing_ok=True)
    if mux.returncode != 0:
        raise RuntimeError(f"Post-VFX audio mux failed: {mux.stderr.decode('utf-8', errors='replace')}")
    return output_mp4


def splice_vfx_passes_into_master(
    *,
    base_mp4: Path,
    splices: list[tuple[float, float, Path]],
    output_mp4: Path,
) -> Path:
    """Frame-accurately splice one or more pre-verified VFX Captain passes `(start_s, end_s, vfx_mp4)`
    into a full master video stream while keeping the continuous original master audio track untouched!
    """
    valid = [(float(s), float(e), p) for s, e, p in splices if p is not None and p.exists()]
    if not valid:
        import shutil

        shutil.copy2(base_mp4, output_mp4)
        return output_mp4

    cap = cv2.VideoCapture(str(base_mp4))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {base_mp4}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)

    # Pre-open splice VideoCaptures
    splice_caps: list[tuple[float, float, cv2.VideoCapture, float]] = []
    for s_s, e_s, vp in valid:
        vc = cv2.VideoCapture(str(vp))
        vfps = float(vc.get(cv2.CAP_PROP_FPS) or fps)
        splice_caps.append((s_s, e_s, vc, vfps))

    tmp_vid = output_mp4.with_name(f"{output_mp4.stem}_spliced_noaudio.mp4")
    enc = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{w}x{h}",
            "-r",
            f"{fps:.3f}",
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(tmp_vid),
        ],
        stdin=subprocess.PIPE,
    )

    fi = 0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            t_s = fi / fps
            out_bgr = bgr
            for s_s, e_s, vc, vfps in splice_caps:
                if s_s <= t_s < e_s:
                    rel_f = max(0, int(round((t_s - s_s) * vfps)))
                    vc.set(cv2.CAP_PROP_POS_FRAMES, rel_f)
                    vok, vbgr = vc.read()
                    if vok and vbgr is not None:
                        if vbgr.shape[1] != w or vbgr.shape[0] != h:
                            vbgr = cv2.resize(vbgr, (w, h), interpolation=cv2.INTER_AREA)
                        # 3-frame soft blend at splice entry/exit for zero jump cuts
                        fade_in = min(1.0, (t_s - s_s) / 0.12)
                        fade_out = min(1.0, (e_s - t_s) / 0.12)
                        a = max(0.0, min(1.0, min(fade_in, fade_out)))
                        if a >= 0.99:
                            out_bgr = vbgr
                        else:
                            out_bgr = cv2.addWeighted(bgr, 1.0 - a, vbgr, a, 0.0)
                    break
            assert enc.stdin is not None
            enc.stdin.write(out_bgr.tobytes())
            fi += 1
    finally:
        cap.release()
        for _, _, vc, _ in splice_caps:
            vc.release()
        if enc.stdin:
            enc.stdin.close()
        rc = enc.wait()
        if rc != 0:
            raise RuntimeError(f"Master VFX splice encode failed (rc={rc})")

    mux = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(tmp_vid),
            "-i",
            str(base_mp4),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0?",
            "-c:v",
            "copy",
            "-c:a",
            "copy",
            "-shortest",
            "-movflags",
            "+faststart",
            str(output_mp4),
        ],
        capture_output=True,
        check=False,
    )
    tmp_vid.unlink(missing_ok=True)
    if mux.returncode != 0:
        raise RuntimeError(f"Master VFX splice audio mux failed: {mux.stderr.decode('utf-8', errors='replace')}")
    return output_mp4


def critique_vfx_candidate(
    *,
    video_gcs_uri: str,
    sheet_path: Path | None,
    set_piece_title: str,
    candidate_title: str,
    technique: str,
    gemini: GeminiRouter | None,
    offline: bool = False,
    review_video_mp4: Path | None = None,
    director_brief: str = "",
    taste_calibrations: list[str] | None = None,
) -> _CandidateCriticLLM:
    if offline or gemini is None:
        return _CandidateCriticLLM(score=7.5, summary=f"Offline evaluation for {candidate_title}.")
    # TRACK A (BLIND ARTISTIC DIRECTOR): NEVER expose buzzwords/engine names ("MediaPipe", "Blender 5.3", "478-pt")
    # so the critic CANNOT be seduced by technical claims and MUST judge the actual pixels honestly —
    # calibrated to Director Alex's exact 1–10 OCC Cinema Scale and Approved Brief!
    has_video = bool(review_video_mp4 and review_video_mp4.exists())
    video_note = (
        "\nIMPORTANT: You are watching the ACTUAL 24fps IN-CONTEXT VIDEO CLIP (including 1.5s of INCOMING PRE-CUT footage "
        "immediately before the shot, labeled in the top-left corner) PLUS the 6-panel contact sheet. "
        "WATCH THE VIDEO CAREFULLY IN MOTION: check the exact cut boundary for any 1–2 frame forehead/face brightness flash "
        "or jump, judge whether camera motion feels smooth and motivated from start to finish, and judge whether the final "
        "pixels genuinely deliver the Director's Approved Brief!\n"
        if has_video
        else ""
    )
    brief_block = (
        f"\nDIRECTOR'S APPROVED STUDIO BRIEF & GRADING RUBRIC (AUTHORITATIVE — GRADE AGAINST THIS!):\n"
        f"{director_brief.strip()}\n"
        "BRIEF ALIGNMENT LAW: Grade honestly on craft & realism, ONLY against what the Director actually asked for! "
        "If the Director explicitly asked for a quiet, dark, simple, or cloud-free sky/shot, NEVER penalize it for "
        "being understated or lacking unrequested clouds/drama.\n"
        if director_brief.strip()
        else ""
    )
    cal_lines = [str(x).strip() for x in (taste_calibrations or []) if str(x).strip()]
    taste_block = (
        "\nDIRECTOR'S PERMANENT TASTE CALIBRATIONS (LEARNED FROM PRIOR REVIEWS — OBEY THESE!):\n"
        + "\n".join(f"  - {x}" for x in cal_lines[-10:])
        + "\n"
        if cal_lines
        else ""
    )
    prompt = f"""You are the In-Context Blind Critic & Senior Cinema Editor at One Creed Collective conducting a BLIND pixel-only review for: '{set_piece_title}'.
You are NOT told what software, AI, or VFX stack made this clip — judge ONLY what your eyes actually see on screen.{video_note}{brief_block}{taste_block}

MUSIC-VIDEO FORMAT COMMON SENSE (DO NOT NITPICK STANDARD FORMAT ELEMENTS!):
- Standard bottom lyric captions and artist outro cards (e.g. `@ONLYONETEX`) are normal music-video overlays. NEVER treat standard lyrics or an end card as an "unrequested logo" or "untracked caption defect" unless the Director explicitly asked for a textless frame or 3D-tracked diegetic text.
- Be honest, grounded, and constructive — call out REAL visual flaws clearly without inventing fake crimes to punish a clean shot.

DIRECTOR ALEX'S OFFICIAL 1–10 OCC CINEMA SCALE (USE THE FULL RANGE ACCURATELY!):
- 1.0–2.9 (Broken / Catastrophic): Unrequested AI morphing of the performer's face/body (HARD CAP <= 2.0), corrupted/glitched frames, completely missing/wrong footage, or completely ignored the brief.
- 3.0–3.9 (Amateur / Visibly Broken): Distracting seams, ugly pasted stock overlays, obvious exposure/color flash at the cut, or broken motion — worse than a DIY edit.
- 4.0–4.9 (Below Baseline): Directionally right idea, but a distracting technical flaw pulls you out of the video; needs another pass before shipping.
- 5.0–5.9 (Alex / GRM Daily Baseline): Competent, passable entry-pro UK rap edit — gets the job done cleanly enough if you had to ship it, our bare-minimum floor to beat.
- 6.0–6.9 (Decent UK Music Video — Minimum Move-On Bar): Better than solo DIY; clean, respectable UK music video delivery with no jarring defects, hits the brief cleanly (not yet feature-cinematographer tier, but solid and usable).
- 7.0–7.9 (Cinematographer Hired — French / Lemonade / Larry June Tier): Clearly crafted by a real cinematographer & colorist — cohesive filmic texture, motivated camera feel, real visual taste.
- 8.0–8.9 (Serious Craft — "How did they cook that up?"): Standout, impressive cinema execution where seasoned editors pause and rewind to figure out how it was pulled off.
- 9.0–9.4 (Feature-Film Grade): Indistinguishable from a big-budget theatrical movie.
- 9.5–10.0 (Grammy / All-Timer): Benchmark-defining, iconic cinema craft.

OUTPUT TWO SEPARATE TRACKS IN JSON:
- Track A (`score`, `defects_found`, `summary`, `best_strength`, `remaining_weakness`): Brutally honest, well-calibrated artistic verdict using the exact 1–10 scale above (tell the Director plainly where it sits on the scale, what genuinely works, and what specific craft upgrade would push it to the next tier — e.g. from 6.5 -> 8.0).
- Track B (`tech_post_mortem`): Specific, actionable craft diagnosis naming ONLY the exact lane(s) that actually have a defect (NEVER tell clean departments to make random changes!)."""
    media: list[Path] = []
    if has_video and review_video_mp4 is not None:
        media.append(review_video_mp4)
    if sheet_path and sheet_path.exists():
        media.append(sheet_path)
    try:
        # Prefer reliable inline local video bytes over GCS URI (avoids Vertex IAM silent fallback to stills!)
        return gemini.generate_structured(
            capability="visual_critic",
            prompt=prompt,
            response_schema=_CandidateCriticLLM,
            media_paths=media or None,
            gcs_media_uris=None if has_video else ([video_gcs_uri] if video_gcs_uri else None),
            temperature=0.10,
        )
    except Exception as exc:
        if sheet_path and sheet_path.exists():
            try:
                return gemini.generate_structured(
                    capability="visual_critic",
                    prompt=prompt + f" (Fallback sheet-only: {exc})",
                    response_schema=_CandidateCriticLLM,
                    media_paths=[sheet_path],
                    temperature=0.10,
                )
            except Exception:
                pass
        return _CandidateCriticLLM(score=6.0, summary=f"Fallback critique ({exc}).")


def run_vfx_showdown_for_set_piece(
    *,
    set_piece_id: str,
    title: str,
    description: str,
    start_s: float,
    end_s: float,
    base_timeline: OCCTimeline,
    candidate_specs: list[dict[str, Any]],
    clip_local_paths: dict[str, Path],
    audio_source_path: Path | None,
    work_dir: Path,
    models_dir: Path,
    settings: OCCSettings,
    storage: StorageBackend,
    gemini: GeminiRouter | None,
    target_height: int = 720,
) -> VFXSetPieceShowdown:
    """Render ALL internal candidates for one VFX set-piece, critique each natively in Gemini Pro,
    rank them descending, and curate ONLY the Top 3 winners!
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    start_ms = int(round(start_s * 1000))
    end_ms = int(round(end_s * 1000))
    results: list[VFXCandidateResult] = []

    for idx, spec in enumerate(candidate_specs, start=1):
        cand_id = f"{set_piece_id}_c{idx}_{uuid.uuid4().hex[:5]}"
        c_dir = work_dir / cand_id
        c_dir.mkdir(parents=True, exist_ok=True)
        raw_mp4 = c_dir / "base.mp4"
        final_mp4 = c_dir / "final.mp4"
        sheet_jpg = c_dir / "sheet.jpg"

        prebuilt = spec.get("prebuilt_video_path")
        if prebuilt and Path(prebuilt).exists():
            print(f"[vfx_showdown] Using pre-verified Hollywood VFX Captain pass for {set_piece_id} candidate {idx}/{len(candidate_specs)}: {spec['title']}...", flush=True)
            import shutil

            shutil.copy2(Path(prebuilt), final_mp4)
        else:
            tl_mut: OCCTimeline = spec["timeline"]
            print(f"[vfx_showdown] Rendering {set_piece_id} candidate {idx}/{len(candidate_specs)}: {spec['title']}...", flush=True)
            render_timeline_segment(
                timeline=tl_mut,
                start_ms=start_ms,
                end_ms=end_ms,
                clip_local_paths=clip_local_paths,
                audio_source_path=audio_source_path,
                output_mp4=raw_mp4,
                models_dir=models_dir,
                storage=storage,
                gemini=None,  # Already verified matte tier in L0/L1; skip redundant matte VLM calls inside showdown speed loop
                target_height=target_height,
                grade_mode=spec.get("grade_mode") or tl_mut.default_grade_mode,
                title_style_tier=spec.get("title_style_tier") or tl_mut.title_style_tier,
            )

            post_mode = spec.get("post_vfx_mode")
            if post_mode:
                apply_optical_post_vfx(
                    input_mp4=raw_mp4,
                    output_mp4=final_mp4,
                    vfx_mode=str(post_mode),
                    window_start_s=start_s,
                    overlay_video_path=spec.get("overlay_video_path"),
                    impact_times_abs_s=spec.get("impact_times_abs_s"),
                )
            else:
                raw_mp4.replace(final_mp4)

        build_rebuilt_only_sheet(
            rebuilt_video_path=final_mp4,
            start_ms=start_ms,
            end_ms=end_ms,
            out_jpg=sheet_jpg,
            sample_count=6,
        )
        prefix = f"creative_edit/{base_timeline.project_id}/showdowns/{set_piece_id}/{cand_id}"
        vid_uri = storage.upload_file(final_mp4, settings.bucket_proxies, f"{prefix}/clip.mp4")
        sheet_uri = (
            storage.upload_file(sheet_jpg, settings.bucket_proxies, f"{prefix}/sheet.jpg")
            if sheet_jpg.exists()
            else None
        )
        crit = critique_vfx_candidate(
            video_gcs_uri=vid_uri,
            sheet_path=sheet_jpg if sheet_jpg.exists() else None,
            set_piece_title=title,
            candidate_title=str(spec["title"]),
            technique=str(spec["technique"]),
            gemini=gemini,
            offline=settings.offline_no_llm,
        )
        results.append(
            VFXCandidateResult(
                candidate_id=cand_id,
                set_piece_id=set_piece_id,
                title=str(spec["title"]),
                technique=str(spec["technique"]),
                engine_used=str(spec.get("engine_used") or "occ_optical_vfx_v5.1"),
                video_uri=vid_uri,
                contact_sheet_uri=sheet_uri,
                critic_score=round(float(crit.score), 1),
                critic_summary=(
                    f"{crit.summary}"
                    + (f" | Internal Captain Note: {crit.tech_post_mortem}" if crit.tech_post_mortem else "")
                ).strip()
                or str(spec["technique"]),
                params=dict(spec.get("apply_params") or {}),
            )
        )

    results.sort(key=lambda r: r.critic_score, reverse=True)
    # QUALITY FLOOR GATE (v5.1): Drop catastrophically broken/AI-mutated contenders (< 2.5/10),
    # while surfacing up to 3 serious craft variations with their honest ruthless Blind Artistic Critic scores!
    passing = [r for r in results if r.critic_score >= 2.5]
    top3 = passing[:3] if passing else results[:1]
    for r in top3:
        r.selected_for_top3 = True
    if top3:
        top3[0].is_winner = True

    return VFXSetPieceShowdown(
        set_piece_id=set_piece_id,
        title=title,
        window_start_s=start_s,
        window_end_s=end_s,
        description=description,
        total_internal_candidates=len(results),
        top3=top3,
        winner_candidate_id=top3[0].candidate_id if top3 else None,
    )
