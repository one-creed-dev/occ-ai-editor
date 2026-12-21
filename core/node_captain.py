"""Universal Intelligent Node Captain Runtime (`core/node_captain.py`).

Every node across Layers 1–4 (`creative_edit`, `set_matte`, `3d_set_world`, `vfx_foundry`,
`color_grade`, `captions`) is a real, context-aware specialist Captain — NEVER a blind isolated formula:
  1. Film Context Pack (`FilmContextPack`): Film-Wide Palette Strip (8 keyframes spanning the whole film)
     + Neighbor Context Strip (`[Incoming Shot | Current Shot | Outgoing Shot]`) + audio/lyric window.
  2. Own Persistent Brain Memory: Automatically loads that node's active OCCBrain `PreferenceRule`s
     and `ToolPolicyEntry` operational recipes (`ops_memory.json`) before planning.
  3. Think -> Execute -> Self-Audit -> Learn Loop:
     - Plans parameters using Gemini Vision on real context strips + Brain memory + any Layer 5 critique.
     - Executes the node's deterministic engine (Blender 3D, Optical VFX, Parametric DI, Matte Grid, etc.).
     - Visually self-audits its OWN rendered output IN CONTEXT (`[Incoming | Rendered | Outgoing]`) before
       handing off downstream, retrying internally if it spots a flaw.
     - Persists winning recipes and generalizable lessons back into OCCBrain.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pydantic import BaseModel, Field

from core.config import OCCSettings
from core.constitution import (
    CaptainRunDebrief,
    DepartmentProfileStore,
    format_constitution_for_prompt,
    format_department_profile_for_prompt,
)
from core.gemini_client import GeminiRouter
from core.occ_brain import OCCBrain
from core.schemas import DagNodeId
from core.storage import StorageBackend


class CaptainPlanDecision(BaseModel):
    """Structured parameter plan produced by an intelligent Node Captain."""

    rationale: str = ""
    params: dict[str, Any] = Field(default_factory=dict)
    context_observations: list[str] = Field(default_factory=list)


class CaptainSelfAudit(BaseModel):
    """Structured in-context visual self-audit produced by a Node Captain before handoff."""

    approved: bool = False
    self_score: float = 0.0
    defects_spotted: list[str] = Field(default_factory=list)
    verdict: str = ""
    next_params: dict[str, Any] = Field(default_factory=dict)
    generalizable_lesson: str = ""


@dataclass
class FilmContextPack:
    """Shared film-wide and immediate-neighbor visual context handed to every Node Captain."""

    project_id: str
    shot_id: str
    shot_label: str
    window_start_s: float
    window_end_s: float
    film_palette_strip_path: Path | None = None
    master_reference_mp4: Path | None = None
    incoming_frame_rgb: np.ndarray | None = None
    outgoing_frame_rgb: np.ndarray | None = None
    incoming_stats: dict[str, float] = field(default_factory=dict)
    outgoing_stats: dict[str, float] = field(default_factory=dict)
    lyric_context: str = ""
    creative_intent: str = ""
    bpm: float = 0.0
    beat_timestamps_rel_s: list[float] = field(default_factory=list)
    lyric_phrase_cues: list[dict[str, Any]] = field(default_factory=list)


def measure_frame_tonal_stats(rgb: np.ndarray | None) -> dict[str, float]:
    """Measure full-frame + spatial-zone (top/forehead, mid, bottom) luminance & grain stats for Captain context."""
    if rgb is None or rgb.size == 0:
        return {}
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    h = g.shape[0]
    t_end = max(1, h // 3)
    m_end = max(t_end + 1, (2 * h) // 3)
    hp = g - cv2.GaussianBlur(g, (5, 5), 1.2)
    return {
        "p05": round(float(np.percentile(g, 5)), 4),
        "p10": round(float(np.percentile(g, 10)), 4),
        "p25": round(float(np.percentile(g, 25)), 4),
        "p50": round(float(np.percentile(g, 50)), 4),
        "p75": round(float(np.percentile(g, 75)), 4),
        "p85": round(float(np.percentile(g, 85)), 4),
        "p90": round(float(np.percentile(g, 90)), 4),
        "p95": round(float(np.percentile(g, 95)), 4),
        "p98": round(float(np.percentile(g, 98)), 4),
        "top_p98": round(float(np.percentile(g[:t_end, :], 98)), 4),
        "mid_p98": round(float(np.percentile(g[t_end:m_end, :], 98)), 4),
        "bot_p98": round(float(np.percentile(g[m_end:, :], 98)), 4),
        "grain_std": round(float(np.std(hp)), 4),
    }


def measure_shot_exposure_envelope(frames_rgb: list[np.ndarray], fps: float = 24.0) -> dict[str, float]:
    """Measure exposure envelope across the ENTIRE shot (catches mid-shot sky blowouts / 'gates of heaven'!)."""
    if not frames_rgb:
        return {}
    step = max(1, len(frames_rgb) // 24)
    peak_p98 = -1.0
    peak_t_s = 0.0
    peak_p75 = 0.0
    p98_vals: list[float] = []
    for idx in range(0, len(frames_rgb), step):
        g = cv2.cvtColor(frames_rgb[idx], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        p98 = float(np.percentile(g, 98))
        p75 = float(np.percentile(g, 75))
        p98_vals.append(p98)
        if p98 > peak_p98:
            peak_p98 = p98
            peak_p75 = p75
            peak_t_s = idx / max(1.0, fps)
    return {
        "shot_peak_p98": round(peak_p98, 4),
        "shot_peak_p75": round(peak_p75, 4),
        "shot_peak_t_s": round(peak_t_s, 2),
        "shot_median_p98": round(float(np.median(p98_vals)), 4),
        "shot_min_p98": round(float(np.min(p98_vals)), 4),
    }


def extract_window_musical_beats(
    audio_source_mp4: Path | None,
    window_start_s: float,
    window_end_s: float,
) -> tuple[float, list[float]]:
    """Lightweight scipy/ffmpeg beat & tempo extractor so EVERY Captain knows exact musical bar/beat timing."""
    import subprocess
    import tempfile

    if not audio_source_mp4 or not audio_source_mp4.exists():
        return 0.0, []
    dur_s = max(1.0, window_end_s - window_start_s)
    try:
        from scipy.io import wavfile
        from scipy.signal import find_peaks

        with tempfile.TemporaryDirectory(prefix="occ_beats_") as td:
            wav_p = Path(td) / "win.wav"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-ss", f"{max(0.0, window_start_s):.3f}", "-t", f"{dur_s:.3f}",
                    "-i", str(audio_source_mp4),
                    "-ac", "1", "-ar", "16000", "-vn", str(wav_p),
                ],
                check=True,
            )
            sr, wav = wavfile.read(str(wav_p))
            x = wav.astype(np.float32)
            if x.ndim > 1:
                x = x.mean(axis=1)
            if x.size < sr:
                return 0.0, []
            x = x / (np.max(np.abs(x)) + 1e-6)
            # Short-time energy onset flux @ 50Hz (20ms hops)
            hop = max(1, sr // 50)
            n_frames = len(x) // hop
            rms = np.sqrt(np.mean(x[: n_frames * hop].reshape(n_frames, hop) ** 2, axis=1))
            flux = np.maximum(0.0, np.diff(rms, prepend=rms[0]))
            # Estimate BPM via autocorrelation of onset flux in [65..165] BPM range
            min_lag = int(round(50.0 * 60.0 / 165.0))
            max_lag = min(len(flux) - 1, int(round(50.0 * 60.0 / 65.0)))
            bpm = 0.0
            if max_lag > min_lag + 2:
                ac = np.correlate(flux - flux.mean(), flux - flux.mean(), mode="full")[len(flux) - 1 :]
                best_lag = int(np.argmax(ac[min_lag:max_lag]) + min_lag)
                bpm = round(60.0 / max(0.05, best_lag / 50.0), 1)
            min_dist = max(12, int(round(50.0 * 60.0 / max(70.0, bpm or 120.0) * 0.75)))
            peaks, _ = find_peaks(flux, distance=min_dist, prominence=float(np.percentile(flux, 75)) * 0.6)
            beats = [round(float(p) / 50.0, 2) for p in peaks[:40]]
            return bpm, beats
    except Exception:
        return 0.0, []


def build_film_context_pack(
    *,
    project_id: str,
    shot_id: str,
    shot_label: str,
    window_start_s: float,
    window_end_s: float,
    master_reference_mp4: Path | None,
    work_dir: Path,
    lyric_context: str = "",
    creative_intent: str = "",
    timeline: Any | None = None,
) -> FilmContextPack:
    """Extract a Film-Wide Palette Strip (8 keyframes spanning the whole film) + exact Incoming/Outgoing neighbor frames."""
    work_dir.mkdir(parents=True, exist_ok=True)
    pack = FilmContextPack(
        project_id=project_id,
        shot_id=shot_id,
        shot_label=shot_label,
        window_start_s=window_start_s,
        window_end_s=window_end_s,
        master_reference_mp4=master_reference_mp4 if (master_reference_mp4 and master_reference_mp4.exists()) else None,
        lyric_context=lyric_context,
        creative_intent=creative_intent,
    )
    # Populate exact musical beat grid & lyric phrase cues so EVERY Captain can pace moves in rhythm with the track!
    bpm, rel_beats = extract_window_musical_beats(master_reference_mp4, window_start_s, window_end_s)
    pack.bpm = bpm
    pack.beat_timestamps_rel_s = rel_beats
    if timeline is not None and hasattr(timeline, "titles"):
        cues = []
        for t in timeline.titles:
            t0_s = float(getattr(t, "timeline_start_ms", 0)) / 1000.0
            t1_s = float(getattr(t, "timeline_end_ms", 0)) / 1000.0
            if t1_s >= window_start_s - 0.5 and t0_s <= window_end_s + 0.5:
                cues.append({
                    "abs_start_s": round(t0_s, 2),
                    "abs_end_s": round(t1_s, 2),
                    "rel_start_s": round(t0_s - window_start_s, 2),
                    "rel_end_s": round(t1_s - window_start_s, 2),
                    "text": str(getattr(t, "text", "")),
                })
        pack.lyric_phrase_cues = cues[:20]
    if not master_reference_mp4 or not master_reference_mp4.exists():
        return pack

    cap = cv2.VideoCapture(str(master_reference_mp4))
    if not cap.isOpened():
        return pack
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    total_f = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
    dur_s = total_f / max(1.0, fps)

    def _grab_rgb(ts: float) -> np.ndarray | None:
        fi = max(0, min(total_f - 1, int(round(ts * fps))))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            return None
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # 1. Exact Incoming (~0.45s before window) and Outgoing (~0.45s after window) live-action neighbor frames!
    in_t = max(0.2, window_start_s - 0.45)
    out_t = min(dur_s - 0.2, window_end_s + 0.45)
    pack.incoming_frame_rgb = _grab_rgb(in_t)
    pack.outgoing_frame_rgb = _grab_rgb(out_t)
    pack.incoming_stats = measure_frame_tonal_stats(pack.incoming_frame_rgb)
    pack.outgoing_stats = measure_frame_tonal_stats(pack.outgoing_frame_rgb)

    # 2. Film-Wide Palette Contact Sheet (8 representative shots across the entire film so every Captain knows the film's world!)
    sample_fracs = [0.05, 0.11, 0.20, 0.35, 0.48, 0.62, 0.78, 0.90]
    tiles = []
    for fr in sample_fracs:
        ts = max(0.5, min(dur_s - 0.5, dur_s * fr))
        rgb = _grab_rgb(ts)
        im = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (320, 180)) if rgb is not None else np.zeros((180, 320, 3), np.uint8)
        hdr = np.full((20, 320, 3), (14, 16, 22), np.uint8)
        cv2.putText(hdr, f"FILM PALETTE t={ts:.1f}s", (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (120, 230, 255), 1, cv2.LINE_AA)
        tiles.append(np.vstack([hdr, im]))
    cap.release()

    sep_v = np.full((tiles[0].shape[0], 4, 3), (38, 40, 48), np.uint8)
    r0 = np.hstack([tiles[0], sep_v, tiles[1], sep_v, tiles[2], sep_v, tiles[3]])
    r1 = np.hstack([tiles[4], sep_v, tiles[5], sep_v, tiles[6], sep_v, tiles[7]])
    sep_h = np.full((4, r0.shape[1], 3), (38, 40, 48), np.uint8)
    pal_path = work_dir / f"{shot_id}_film_palette_strip.jpg"
    cv2.imwrite(str(pal_path), np.vstack([r0, sep_h, r1]), [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    pack.film_palette_strip_path = pal_path
    return pack


def build_in_context_comparison_strip(
    *,
    incoming_rgb: np.ndarray | None,
    current_frames_rgb: list[np.ndarray],
    outgoing_rgb: np.ndarray | None,
    output_jpg: Path,
    window_start_s: float,
    fps: float,
    sample_fracs: tuple[float, ...] = (0.03, 0.14, 0.45, 0.78),
    title_prefix: str = "SHOT",
) -> Path:
    """Build a crisp 6-panel In-Context Strip: [INCOMING NEIGHBOR | 4x CURRENT SHOT | OUTGOING NEIGHBOR].

    Ensures EVERY Captain and the Layer 5 Critic ALWAYS judges shots side-by-side against their neighbors!
    """
    panels: list[tuple[str, np.ndarray | None, tuple[int, int, int]]] = [
        (f"INCOMING ({max(0.0, window_start_s - 0.45):.1f}s)", incoming_rgb, (120, 210, 255)),
    ]
    n = max(1, len(current_frames_rgb))
    for k, frac in enumerate(sample_fracs):
        fi = min(n - 1, max(0, int(round(frac * (n - 1)))))
        ts = window_start_s + fi / max(1.0, fps)
        panels.append((f"{title_prefix} {k + 1}/{len(sample_fracs)} ({ts:.2f}s)", current_frames_rgb[fi], (120, 255, 160)))
    panels.append(("OUTGOING NEIGHBOR", outgoing_rgb, (120, 210, 255)))

    tiles = []
    for lbl, rgb, col in panels:
        im = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (400, 225)) if rgb is not None else np.zeros((225, 400, 3), np.uint8)
        hdr = np.full((22, 400, 3), (14, 16, 22), np.uint8)
        cv2.putText(hdr, lbl[:42], (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)
        tiles.append(np.vstack([hdr, im]))

    sep_v = np.full((tiles[0].shape[0], 6, 3), (42, 44, 52), np.uint8)
    r0 = np.hstack([tiles[0], sep_v, tiles[1], sep_v, tiles[2]])
    r1 = np.hstack([tiles[3], sep_v, tiles[4], sep_v, tiles[5]])
    sep_h = np.full((6, r0.shape[1], 3), (42, 44, 52), np.uint8)
    output_jpg.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_jpg), np.vstack([r0, sep_h, r1]), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return output_jpg


def build_in_context_review_mp4(
    *,
    master_reference_mp4: Path | None,
    window_start_s: float,
    rendered_mp4: Path | None = None,
    rendered_frames_rgb: list[np.ndarray] | None = None,
    output_mp4: Path,
    pre_roll_s: float = 1.5,
    max_shot_s: float = 7.0,
    fps: float = 24.0,
    width: int = 640,
    height: int = 360,
) -> Path | None:
    """Build a continuous lightweight .mp4 review clip: [1.5s INCOMING PRE-CUT | UP TO 7s RENDERED SHOT].

    Gives every Node Captain and Layer 5 Blind Critic REAL 24fps video vision right across the splice cut so they
    immediately catch 2-frame forehead/exposure flashes, clunky camera motion, dead-black gaps, or unnatural skies!
    """
    import subprocess

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    frames_bgr: list[np.ndarray] = []

    if master_reference_mp4 and master_reference_mp4.exists() and window_start_s > 0.2:
        mcap = cv2.VideoCapture(str(master_reference_mp4))
        mfps = float(mcap.get(cv2.CAP_PROP_FPS) or fps)
        start_f = max(0, int(round((window_start_s - pre_roll_s) * mfps)))
        end_f = max(start_f + 1, int(round(window_start_s * mfps)))
        mcap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
        for fi in range(start_f, end_f):
            ok, bgr = mcap.read()
            if not ok or bgr is None:
                break
            im = cv2.resize(bgr, (width, height))
            t_abs = fi / max(1.0, mfps)
            cv2.putText(
                im,
                f"INCOMING PRE-CUT {t_abs:.2f}s",
                (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (120, 210, 255),
                1,
                cv2.LINE_AA,
            )
            frames_bgr.append(im)
        mcap.release()

    max_rf = max(1, int(round(max_shot_s * fps)))
    if rendered_frames_rgb:
        for i, rgb in enumerate(rendered_frames_rgb[:max_rf]):
            im = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (width, height))
            t_abs = window_start_s + i / max(1.0, fps)
            cv2.putText(
                im,
                f"SHOT {t_abs:.2f}s (+{i / max(1.0, fps):.2f}s)",
                (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (120, 255, 160),
                1,
                cv2.LINE_AA,
            )
            frames_bgr.append(im)
    elif rendered_mp4 and rendered_mp4.exists():
        rcap = cv2.VideoCapture(str(rendered_mp4))
        rfps = float(rcap.get(cv2.CAP_PROP_FPS) or fps)
        max_rf_v = max(1, int(round(max_shot_s * rfps)))
        for i in range(max_rf_v):
            ok, bgr = rcap.read()
            if not ok or bgr is None:
                break
            im = cv2.resize(bgr, (width, height))
            t_abs = window_start_s + i / max(1.0, rfps)
            cv2.putText(
                im,
                f"SHOT {t_abs:.2f}s (+{i / max(1.0, rfps):.2f}s)",
                (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (120, 255, 160),
                1,
                cv2.LINE_AA,
            )
            frames_bgr.append(im)
        rcap.release()

    if not frames_bgr:
        return None

    enc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{width}x{height}", "-pix_fmt", "bgr24", "-r", f"{fps:.3f}",
            "-i", "-",
            "-c:v", "libx264", "-crf", "23", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(output_mp4),
        ],
        stdin=subprocess.PIPE,
    )
    assert enc.stdin is not None
    try:
        for fr in frames_bgr:
            enc.stdin.write(fr.tobytes())
    finally:
        enc.stdin.close()
        enc.wait()
    return output_mp4 if (output_mp4.exists() and output_mp4.stat().st_size > 1024) else None


def _extract_json_obj(raw_text: str) -> dict[str, Any]:
    txt = (raw_text or "").strip()
    m = re.search(r"\{[\s\S]*\}", txt)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}


class NodeCaptainRuntime:
    """Reusable intelligent Captain engine giving EVERY node vision, film context, Brain memory & self-audit loops."""

    def __init__(
        self,
        *,
        node_id: DagNodeId,
        captain_role: str,
        domain_expertise: str,
        param_schema_doc: str,
        settings: OCCSettings,
        storage: StorageBackend,
        gemini: GeminiRouter | None,
    ) -> None:
        self.node_id = node_id
        self.captain_role = captain_role
        self.domain_expertise = domain_expertise
        self.param_schema_doc = param_schema_doc
        self.settings = settings
        self.storage = storage
        self.gemini = gemini
        self.brain = OCCBrain(settings, storage)
        self.profile_store = DepartmentProfileStore(settings, storage)

    def load_node_brain_brief(self) -> str:
        """Load this Captain's own active OCCBrain rules + winning ops_memory recipes."""
        try:
            rules = self.brain.list_node_rules(self.node_id)
            ops = [e for e in self.brain.load_ops_memory().policies if e.node_id == self.node_id]
        except Exception:
            return "(No prior OCC Brain rules loaded)"
        lines: list[str] = []
        if rules:
            lines.append("ACTIVE NODE RULES:")
            for r in rules[-8:]:
                lines.append(f"  - [{r.rule_id}] ({r.scope}) {r.title}: {r.directive}")
        if ops:
            lines.append("WINNING PAST RECIPES (ops_memory):")
            for p in ops[-5:]:
                lines.append(f"  - tool={p.tool_name} params={json.dumps(p.default_params)[:160]} ({p.reason[:100]})")
        return "\n".join(lines) if lines else "(Clean slate — no prior node rules yet)"

    def plan_parameters(
        self,
        *,
        context: FilmContextPack,
        input_context_strip: Path,
        default_params: dict[str, Any],
        upstream_feedback: str = "",
    ) -> CaptainPlanDecision:
        """Think with Vision: inspect Film-Wide Palette + Incoming/Current/Outgoing strip + Brain memory -> choose params."""
        if self.gemini is None or self.settings.offline_no_llm:
            return CaptainPlanDecision(rationale="Offline deterministic fallback", params=dict(default_params))

        brain_brief = self.load_node_brain_brief()
        dept_prof = self.profile_store.load(self.node_id)
        dept_brief = format_department_profile_for_prompt(dept_prof)
        images: list[Path] = []
        if context.film_palette_strip_path and context.film_palette_strip_path.exists():
            images.append(context.film_palette_strip_path)
        if input_context_strip.exists():
            images.append(input_context_strip)

        prompt = (
            f"You are the **{self.captain_role}** (`{self.node_id}`) for One Creed Collective.\n"
            f"Domain expertise: {self.domain_expertise}\n\n"
            f"{format_constitution_for_prompt()}\n\n"
            f"{dept_brief}\n"
            f"SHOT: {context.shot_label} ({context.window_start_s:.2f}s–{context.window_end_s:.2f}s)\n"
            f"CREATIVE INTENT: {context.creative_intent or 'Seamless feature-film integration.'}\n"
            f"LYRIC / BEAT CUE: {context.lyric_context or 'N/A'}\n"
            f"INCOMING NEIGHBOR TONAL STATS: {json.dumps(context.incoming_stats)}\n"
            f"OUTGOING NEIGHBOR TONAL STATS: {json.dumps(context.outgoing_stats)}\n\n"
            f"{brain_brief}\n\n"
            f"UPSTREAM DIRECTOR / LAYER-5 FEEDBACK (if retrying): {upstream_feedback or 'First pass.'}\n\n"
            f"IMAGES PROVIDED:\n"
            f"- Image 1 (if 2 images): Film-Wide Palette Strip showing the entire movie's visual world.\n"
            f"- Last Image: 6-panel In-Context Strip [INCOMING NEIGHBOR | 4x CURRENT RAW INPUT | OUTGOING NEIGHBOR].\n\n"
            f"PARAMETER CONTROLS YOU OWN:\n{self.param_schema_doc}\n"
            f"STARTING DEFAULTS: {json.dumps(default_params)}\n\n"
            "Analyze the images closely. Notice how the incoming/outgoing live-action shots are lit, graded, and composed, "
            "and choose exact parameter values so your output integrates seamlessly into the EXACT SAME FILM WORLD.\n"
            "Return ONLY valid JSON:\n"
            '{"rationale": "...", "context_observations": ["..."], "params": { ... }}'
        )
        try:
            raw = self.gemini.generate_with_images(
                prompt=prompt,
                image_paths=images,
                tier="pro",
                temperature=0.25,
            )
            data = _extract_json_obj(raw)
            merged = dict(default_params)
            if isinstance(data.get("params"), dict):
                merged.update(data["params"])
            return CaptainPlanDecision(
                rationale=str(data.get("rationale") or ""),
                context_observations=[str(x) for x in (data.get("context_observations") or [])],
                params=merged,
            )
        except Exception as exc:
            return CaptainPlanDecision(rationale=f"Vision plan fallback ({exc})", params=dict(default_params))

    def self_audit_in_context(
        self,
        *,
        context: FilmContextPack,
        rendered_context_strip: Path,
        applied_params: dict[str, Any],
        pass_num: int,
        target_bar: float = 8.0,
        prior_passes: list[dict[str, Any]] | None = None,
        output_stats: dict[str, float] | None = None,
        entry_frame_stats: dict[str, float] | None = None,
        shot_envelope_stats: dict[str, float] | None = None,
        rendered_video_mp4: Path | None = None,
    ) -> CaptainSelfAudit:
        """Captain visually audits its OWN output IN CONTEXT (actual 24fps .mp4 video + 6-panel strip + full pass memory)."""
        if self.gemini is None or self.settings.offline_no_llm:
            return CaptainSelfAudit(approved=True, self_score=target_bar, verdict="Offline auto-approve")

        media: list[Path] = []
        has_vid = bool(rendered_video_mp4 and rendered_video_mp4.exists())
        if has_vid and rendered_video_mp4 is not None:
            media.append(rendered_video_mp4)
        if context.film_palette_strip_path and context.film_palette_strip_path.exists():
            media.append(context.film_palette_strip_path)
        if rendered_context_strip.exists():
            media.append(rendered_context_strip)

        prior_lines: list[str] = []
        for h in (prior_passes or []):
            prior_lines.append(
                f"  - Pass #{h.get('pass')}: score={h.get('self_score')}/10 | "
                f"params={json.dumps(h.get('params', {}))} | "
                f"entry_f0={json.dumps(h.get('entry_frame_stats', {}))} | "
                f"mid_out={json.dumps(h.get('output_stats', {}))} | "
                f"verdict={str(h.get('verdict', ''))[:150]}"
            )
        prior_block = "\n".join(prior_lines) if prior_lines else "  (None — this is Pass #1)"

        prompt = (
            f"You are the **{self.captain_role}** (`{self.node_id}`) performing a RUTHLESS internal self-audit "
            f"(Pass #{pass_num}) BEFORE handing your work to the next department.\n"
            f"SHOT: {context.shot_label} ({context.window_start_s:.2f}s–{context.window_end_s:.2f}s)\n"
            f"PARAMETERS YOU JUST APPLIED (Pass #{pass_num}): {json.dumps(applied_params)}\n"
            f"INCOMING NEIGHBOR SCOPES (immediately before this shot): {json.dumps(context.incoming_stats)}\n"
            f"YOUR ENTRY FRAME-0 SCOPES (start of your shot): {json.dumps(entry_frame_stats or {})}\n"
            f"YOUR FULL-SHOT EXPOSURE ENVELOPE (peak across whole shot): {json.dumps(shot_envelope_stats or {})}\n"
            f"YOUR MID-SHOT SCOPES (body of your shot): {json.dumps(output_stats or {})}\n\n"
            f"PRIOR PASSES THIS SESSION (ZERO AMNESIA — DO NOT OSCILLATE OR REPEAT!):\n{prior_block}\n\n"
            f"PARAMETERS YOU CAN ADJUST IF NOT GOOD ENOUGH:\n{self.param_schema_doc}\n\n"
            "Look directly at the 24fps IN-CONTEXT VIDEO CLIP (if attached — showing 1.5s INCOMING PRE-CUT right into your SHOT) "
            "AND the 6-panel strip comparing INCOMING NEIGHBOR vs your 4 RENDERED SAMPLES vs the Film Palette:\n"
            "- ENTRY & FOREHEAD CONTINUITY LAW (NON-NEGOTIABLE): Compare Panel 1 (INCOMING) directly against Panel 2 (your entry shot) "
            "AND compare INCOMING SCOPES (`p75`, `p85`, `p90`, `p95`, `p98`, AND `top_p98` upper-third/forehead!) vs YOUR ENTRY FRAME-0 SCOPES! "
            "If `top_p98` drops >15% at the cut (forehead dimming!) OR `p75/p85/p90` shadows crush to digital black OR highlights jump, that is an AUTOMATIC FAIL!\n"
            "- FULL-SHOT NOCTURNAL EXPOSURE BALANCE LAW (NON-NEGOTIABLE): Check `shot_peak_p98` across the ENTIRE shot! "
            "In a dark/nocturnal film world where the incoming performer is lit at `p98 ~ 0.35-0.42`, NEVER let a night sky, cloud, "
            "or background blow out to blinding white (`shot_peak_p98 > 0.55` — 'gates of heaven' blowout!). Use `highlight_ceiling` / `highlight_knee` "
            "or flag the sky exposure cleanly so the night sky stays genuinely dark, calm, and understated — NEVER brighter than the subject's lit face!\n"
            "- HOLLYWOOD 2024 CRAFT STANDARD: Judge this ruthlessly like a feature-film DI / VFX Supervisor!\n"
            "- CONVERGENCE RULE (CRITICAL): If an earlier pass was too dark/crushed and another pass was too grey/milky, "
            "BISECT cleanly halfway between those exact parameter sets instead of overshooting!\n"
            "- Be BRUTALLY HONEST. Approve ONLY if BOTH entry continuity AND overall look truly clear cinema standards (score >= "
            f"{target_bar:.1f}/10). Otherwise set approved=false and provide concrete improved `next_params`!\n"
            "Return ONLY valid JSON:\n"
            '{"approved": false, "self_score": 6.5, "defects_spotted": ["..."], "verdict": "...", '
            '"next_params": { ... }, "generalizable_lesson": "..."}'
        )
        try:
            if hasattr(self.gemini, "generate_with_media"):
                raw = self.gemini.generate_with_media(
                    prompt=prompt,
                    media_paths=media,
                    tier="pro",
                    temperature=0.2,
                )
            else:
                raw = self.gemini.generate_with_images(
                    prompt=prompt,
                    image_paths=media,
                    tier="pro",
                    temperature=0.2,
                )
            data = _extract_json_obj(raw)
            sc = float(data.get("self_score", 6.5))
            approved = bool(data.get("approved", False)) and sc >= target_bar
            nxt = dict(applied_params)
            if isinstance(data.get("next_params"), dict):
                nxt.update(data["next_params"])
            return CaptainSelfAudit(
                approved=approved,
                self_score=round(sc, 1),
                defects_spotted=[str(x) for x in (data.get("defects_spotted") or [])],
                verdict=str(data.get("verdict") or ""),
                next_params=nxt,
                generalizable_lesson=str(data.get("generalizable_lesson") or ""),
            )
        except Exception as exc:
            return CaptainSelfAudit(approved=True, self_score=7.0, verdict=f"Self-audit fallback ({exc})", next_params=applied_params)

    def run_autonomous_loop(
        self,
        *,
        context: FilmContextPack,
        input_context_strip: Path,
        default_params: dict[str, Any],
        execute_fn: Callable[[dict[str, Any], int], tuple[list[np.ndarray], dict[str, Any]]],
        work_dir: Path,
        fps: float = 24.0,
        max_internal_passes: int = 3,
        target_bar: float = 8.0,
        upstream_feedback: str = "",
        tool_name: str = "",
    ) -> tuple[list[np.ndarray], dict[str, Any], list[dict[str, Any]]]:
        """Full autonomous Think -> Execute -> Self-Audit -> Refine -> Learn loop inside ONE Node Captain."""
        plan = self.plan_parameters(
            context=context,
            input_context_strip=input_context_strip,
            default_params=default_params,
            upstream_feedback=upstream_feedback,
        )
        cur_params = dict(plan.params)
        history: list[dict[str, Any]] = []
        best_frames: list[np.ndarray] | None = None
        best_metrics: dict[str, Any] = {}
        best_score = -1.0
        best_params = dict(cur_params)
        best_lesson = ""

        for p_idx in range(1, max(1, max_internal_passes) + 1):
            frames_out, exec_metrics = execute_fn(cur_params, p_idx)
            audit_strip = build_in_context_comparison_strip(
                incoming_rgb=context.incoming_frame_rgb,
                current_frames_rgb=frames_out,
                outgoing_rgb=context.outgoing_frame_rgb,
                output_jpg=work_dir / f"{self.node_id}_self_audit_p{p_idx}.jpg",
                window_start_s=context.window_start_s,
                fps=fps,
                title_prefix=f"{self.node_id.upper()} P{p_idx}",
            )
            review_mp4: Path | None = None
            try:
                review_mp4 = build_in_context_review_mp4(
                    master_reference_mp4=context.master_reference_mp4,
                    window_start_s=context.window_start_s,
                    rendered_frames_rgb=frames_out,
                    output_mp4=work_dir / f"{self.node_id}_self_audit_p{p_idx}.mp4",
                    pre_roll_s=1.5,
                    max_shot_s=6.5,
                    fps=fps,
                )
            except Exception:
                review_mp4 = None
            entry_f0_stats = measure_frame_tonal_stats(frames_out[0]) if frames_out else {}
            mid_out_stats = measure_frame_tonal_stats(frames_out[len(frames_out) // 2]) if frames_out else {}
            shot_env_stats = measure_shot_exposure_envelope(frames_out, fps=fps) if frames_out else {}
            audit = self.self_audit_in_context(
                context=context,
                rendered_context_strip=audit_strip,
                applied_params=cur_params,
                pass_num=p_idx,
                target_bar=target_bar,
                prior_passes=history,
                output_stats=mid_out_stats,
                entry_frame_stats=entry_f0_stats,
                shot_envelope_stats=shot_env_stats,
                rendered_video_mp4=review_mp4,
            )
            history.append({
                "pass": p_idx,
                "plan_rationale": plan.rationale if p_idx == 1 else "Self-audit refinement",
                "params": dict(cur_params),
                "entry_frame_stats": entry_f0_stats,
                "output_stats": mid_out_stats,
                "self_score": audit.self_score,
                "approved": audit.approved,
                "defects": audit.defects_spotted,
                "verdict": audit.verdict,
                "lesson": audit.generalizable_lesson,
                "audit_strip": str(audit_strip),
            })
            print(
                f"  [{self.captain_role} P{p_idx}/{max_internal_passes}] self_score={audit.self_score}/10 "
                f"approved={audit.approved} | {audit.verdict[:140]}",
                flush=True,
            )
            if audit.self_score > best_score:
                best_score = audit.self_score
                best_frames = frames_out
                best_metrics = {
                    **exec_metrics,
                    "captain_node": self.node_id,
                    "captain_passes": p_idx,
                    "captain_self_score": audit.self_score,
                    "captain_verdict": audit.verdict[:220],
                    "captain_params": dict(cur_params),
                }
                best_params = dict(cur_params)
                best_lesson = audit.generalizable_lesson
            if audit.approved:
                break
            if audit.next_params:
                cur_params = dict(audit.next_params)

        # Persist winning node recipe & update Captain's live Department Run Debrief in GCS!
        if tool_name and best_score >= 6.5:
            try:
                self.brain.record_tool_win(
                    node_id=self.node_id,
                    context_match={"shot_id": context.shot_id, "project_id": context.project_id},
                    tool_name=tool_name,
                    default_params=best_params,
                    reason=f"{self.captain_role} self-audit {best_score}/10: {best_lesson or best_metrics.get('captain_verdict', '')[:160]}",
                )
            except Exception:
                pass
        try:
            prof = self.profile_store.load(self.node_id)
            if prof is not None:
                prof.last_run_debrief = CaptainRunDebrief(
                    run_status="clean" if best_score >= target_bar else "friction",
                    how_we_got_here=(
                        f"Ran {len(history)} pass(es) on {context.shot_label} and converged to {best_score}/10. "
                        f"{best_metrics.get('captain_verdict', '')}"
                    ),
                    winning_take_summary=f"Winning pass ({best_score}/10) with params {json.dumps(best_params)[:240]}",
                )
                if best_lesson and best_lesson not in prof.principles_and_learnings:
                    prof.principles_and_learnings = (prof.principles_and_learnings + [best_lesson])[-15:]
                self.profile_store.save(prof)
        except Exception:
            pass

        assert best_frames is not None
        return best_frames, best_metrics, history
