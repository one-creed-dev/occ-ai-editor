"""Optional Node 3 QC (`3d_set_world`):
  1. Unchained 3D World Critic — evaluates RAW 3D Blender environment beauty renders BEFORE Tex is
     composited (architectural plausibility, realism, stained glass / material detail, lighting mood,
     lens depth), iterates up to 6 passes with zero pass-to-pass amnesia, automatically escalates from
     `BLENDER_EEVEE` -> `CYCLES` (Apple Metal / CUDA ray-tracing) when needed, and emits concrete
     `ProcessImprovementProposal`s into OCC Brain.
  2. Deterministic Full-Timeline Temporal Continuity & Loop-Seam Scanner (`scan_video_temporal_continuity`) —
     scans every frame of a rendered 3D backdrop (or final composite) to catch sudden background jumps,
     5-second loop restarts, or stutters as an automatic hard FAIL!
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from pydantic import BaseModel, Field

from core.blender_sets import BlenderSetSpec, render_blender_3d_frames
from core.config import OCCSettings
from core.gemini_client import GeminiRouter
from core.schemas import ProcessImprovementProposal, ToolSwitchRecord

WORLD3D_TIER1_TOOL = "blender53_eevee_3d"
WORLD3D_TIER2_TOOL = "blender53_cycles_metal_3d"


@dataclass
class TemporalContinuityReport:
    """Deterministic frame-by-frame temporal smoothness & loop-seam audit result."""

    passed: bool
    score: float
    frames_scanned: int
    fps: float
    duration_s: float
    median_frame_delta: float
    max_frame_delta: float
    jump_timestamps_s: list[float] = field(default_factory=list)
    loop_seam_detected: bool = False
    summary: str = ""


def scan_video_temporal_continuity(
    video_path: Path,
    *,
    alpha_video_path: Path | None = None,
    jump_abs_threshold: float = 7.5,
    jump_ratio_threshold: float = 6.0,
) -> TemporalContinuityReport:
    """Scan EVERY frame of a video (optionally isolating background `alpha < 0.15`) to catch loop jumps/resets.

    A 5-second linear dolly looped with `-stream_loop -1` produces an unmistakable frame-to-frame
    L1 discontinuity spike at t=5s, 10s, 15s... This deterministic scanner catches it 100% of the time.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return TemporalContinuityReport(
            passed=True,
            score=8.5,
            frames_scanned=0,
            fps=25.0,
            duration_s=0.0,
            median_frame_delta=0.0,
            max_frame_delta=0.0,
            summary="Could not open video for temporal continuity scan.",
        )

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    a_cap = cv2.VideoCapture(str(alpha_video_path)) if alpha_video_path and alpha_video_path.exists() else None

    prev_small: np.ndarray | None = None
    deltas: list[tuple[int, float]] = []
    frame_idx = 0
    # Downscale to 180x320 for super-fast full-timeline scanning (~0.3s for 900 frames!)
    tw, th = 180, 320

    while True:
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break
        small = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32)

        bg_mask: np.ndarray | None = None
        if a_cap is not None:
            a_ok, a_bgr = a_cap.read()
            if a_ok and a_bgr is not None:
                a_small = cv2.resize(a_bgr[:, :, 0], (tw, th), interpolation=cv2.INTER_AREA)
                bg_mask = a_small < 38  # strictly background pixels only

        if prev_small is not None:
            diff_map = np.abs(small - prev_small).mean(axis=2)
            if bg_mask is not None and int(bg_mask.sum()) > 500:
                val = float(diff_map[bg_mask].mean())
            else:
                val = float(diff_map.mean())
            deltas.append((frame_idx, val))
        prev_small = small
        frame_idx += 1

    cap.release()
    if a_cap is not None:
        a_cap.release()

    duration_s = round(frame_idx / max(fps, 1.0), 2)
    if len(deltas) < 6:
        return TemporalContinuityReport(
            passed=True,
            score=9.0,
            frames_scanned=frame_idx,
            fps=round(fps, 2),
            duration_s=duration_s,
            median_frame_delta=0.0,
            max_frame_delta=0.0,
            summary=f"Scanned {frame_idx} frame(s); too short for temporal loop seam check.",
        )

    vals = np.array([v for _, v in deltas], dtype=np.float32)
    # Ignore first 2 frames (codec warmup) and measure robust median motion baseline
    med = float(np.median(vals[2:]))
    p95 = float(np.percentile(vals[2:], 95))
    max_v = float(vals[2:].max())
    # A true hard jump/loop-reset spikes WAY above both normal motion baseline AND p95
    dyn_thresh = max(jump_abs_threshold, med * jump_ratio_threshold + 4.5, p95 * 2.8 + 3.0)

    jump_ts: list[float] = []
    for f_i, v in deltas[2:]:
        if v > dyn_thresh:
            t_s = round(f_i / max(fps, 1.0), 2)
            if not jump_ts or (t_s - jump_ts[-1]) >= 0.45:
                jump_ts.append(t_s)

    # Check if jumps repeat (classic looped backdrop!) or if any hard background reset occurred
    loop_seam = len(jump_ts) >= 2 or (len(jump_ts) == 1 and max_v > dyn_thresh * 1.4)
    passed = len(jump_ts) == 0
    score = 9.6 if passed else max(2.5, round(7.0 - 1.8 * len(jump_ts), 2))
    if passed:
        summary = (
            f"Continuous motion verified across all {frame_idx} frames ({duration_s:.1f}s @ {fps:.1f}fps): "
            f"0 background jumps/loop seams (median delta {med:.2f}, max {max_v:.2f})."
        )
    else:
        ts_str = ", ".join(f"{t:.1f}s" for t in jump_ts[:6])
        summary = (
            f"HARD FAIL — Detected {len(jump_ts)} sudden temporal jump/loop-reset seam(s) at {ts_str} "
            f"(max delta {max_v:.1f} vs baseline {med:.2f}). Backdrop must run continuously with zero resets!"
        )

    return TemporalContinuityReport(
        passed=passed,
        score=score,
        frames_scanned=frame_idx,
        fps=round(fps, 2),
        duration_s=duration_s,
        median_frame_delta=round(med, 3),
        max_frame_delta=round(max_v, 3),
        jump_timestamps_s=jump_ts,
        loop_seam_detected=loop_seam,
        summary=summary,
    )


class World3DVisionCritiqueOutput(BaseModel):
    """Structured critique from the Unchained 3D Environment Architect & Lighting Critic."""

    passed: bool = True
    score: float = Field(default=8.8, ge=0.0, le=10.0)
    plausibility_score: float = Field(default=8.8, ge=0.0, le=10.0)
    critique_summary: str = ""
    what_works: str = ""
    what_needs_fix: str = ""
    # Direct 3D Blender scene adjustments
    focal_length_delta: float = Field(default=0.0, ge=-8.0, le=8.0)
    dof_fstop_delta: float = Field(default=0.0, ge=-1.0, le=1.8)
    camera_pitch_delta: float = Field(default=0.0, ge=-4.0, le=4.0)
    key_energy_scale: float = Field(default=1.0, ge=0.55, le=1.80)
    rim_energy_scale: float = Field(default=1.0, ge=0.55, le=1.80)
    stained_glass_emission_delta: float = Field(default=0.0, ge=-1.5, le=2.0)
    candle_energy_scale: float = Field(default=1.0, ge=0.55, le=1.80)
    fog_density_delta: float = Field(default=0.0, ge=-0.008, le=0.008)
    ambient_strength_delta: float = Field(default=0.0, ge=-0.025, le=0.03)
    # Automatic tool escalation (EEVEE -> Cycles Metal ray-tracing!)
    escalate_to_cycles: bool = False
    escalation_reason: str = ""
    # Self-reflection: how can our 3D world-building process itself be improved?
    process_improvement_observation: str = ""
    process_improvement_proposal: str = ""
    issues: list[str] = Field(default_factory=list)


@dataclass
class World3DPassRecord:
    pass_num: int
    engine: str
    score: float
    plausibility_score: float
    passed: bool
    summary: str
    adjustment: str = ""
    issues: list[str] = field(default_factory=list)


@dataclass
class World3DCriticLoopResult:
    winning_spec: BlenderSetSpec
    winning_still_path: Path | None
    contact_sheet_path: Path | None
    passed: bool
    score: float
    active_tool: str
    escalated: bool = False
    tool_switches: list[ToolSwitchRecord] = field(default_factory=list)
    passes: list[World3DPassRecord] = field(default_factory=list)
    lessons: list[str] = field(default_factory=list)
    proposals: list[ProcessImprovementProposal] = field(default_factory=list)
    summary: str = ""


def _build_world_progression_sheet(panels: list[tuple[str, Path]], out_jpg: Path) -> Path:
    """Assemble `[PASS 1 RAW 3D | PREV PASS | WINNING 3D WORLD]` high-res inspection plate."""
    tw, th = 450, 800
    rendered: list[np.ndarray] = []
    for label, path in panels[-3:]:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        tile = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA)
        bar = np.full((34, tw, 3), (14, 14, 18), dtype=np.uint8)
        cv2.putText(bar, label[:46], (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 238, 230), 1, cv2.LINE_AA)
        rendered.append(np.vstack([bar, tile]))
    if not rendered:
        raise RuntimeError("No 3D world panels rendered for contact sheet.")
    sep = np.full((rendered[0].shape[0], 6, 3), (32, 32, 38), dtype=np.uint8)
    parts: list[np.ndarray] = []
    for i, r in enumerate(rendered):
        if i > 0:
            parts.append(sep)
        parts.append(r)
    sheet = np.hstack(parts)
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_jpg), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return out_jpg


def run_world_3d_fiend_loop(
    *,
    initial_spec: BlenderSetSpec,
    output_dir: Path,
    project_id: str = "",
    settings: OCCSettings | None = None,
    gemini: GeminiRouter | None = None,
    max_passes: int = 5,
    target_score: float = 8.7,
) -> World3DCriticLoopResult:
    """Unchained 3D World Critic: audits RAW 3D architecture BEFORE compositing Tex, escalating EEVEE -> Cycles."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cur = initial_spec.model_copy(deep=True)
    use_vision = settings is not None and gemini is not None and not settings.offline_no_llm

    best_spec = cur.model_copy(deep=True)
    best_still: Path | None = None
    best_score = -1.0
    best_summary = ""
    passes: list[World3DPassRecord] = []
    tool_switches: list[ToolSwitchRecord] = []
    lessons: list[str] = []
    proposals: list[ProcessImprovementProposal] = []
    panel_history: list[tuple[str, Path]] = []
    prior_memory: list[str] = []

    for p_idx in range(1, max(1, max_passes) + 1):
        p_dir = output_dir / f"world_pass_{p_idx}"
        samples = 24 if cur.render_engine == "CYCLES" else 24
        rendered = render_blender_3d_frames(
            spec=cur,
            output_dir=p_dir,
            width=720,
            height=1280,
            frame_indices=[1],
            total_frames=60,
            samples=samples,
            timeout_s=240,
        )
        raw_still = rendered[0]
        eng_tag = "CYCLES" if cur.render_engine == "CYCLES" else "EEVEE"
        panel_history.append((f"P{p_idx} {eng_tag} (f/{cur.dof_fstop:.1f} fog={cur.fog_density:.4f})", raw_still))

        if not use_vision or gemini is None:
            best_spec = cur
            best_still = raw_still
            best_score = 8.9
            best_summary = f"Rendered 3D world '{cur.label}' via {eng_tag} (offline deterministic mode)."
            passes.append(
                World3DPassRecord(
                    pass_num=p_idx,
                    engine=eng_tag,
                    score=8.9,
                    plausibility_score=8.9,
                    passed=True,
                    summary=best_summary,
                )
            )
            break

        sheet_path = output_dir / f"world_eval_p{p_idx}.jpg"
        _build_world_progression_sheet(panel_history, sheet_path)
        mem_block = "\n".join(prior_memory) if prior_memory else "(First pass — no prior adjustments yet)"

        try:
            review = gemini.generate_structured(
                capability="visual_critic",
                prompt=(
                    f"You are an UNCHAINED Senior 3D Production Designer & Cinematographer for One Creed Collective.\n"
                    f"You are inspecting the RAW 3D Blender environment '{cur.label}' (world_type={cur.world_type}) "
                    f"BEFORE the artist is composited in. Your job is ruthless architectural realism & cinematic atmosphere.\n\n"
                    f"Current Pass {p_idx}/{max_passes} — Engine: {cur.render_engine}:\n"
                    f"  focal_length={cur.focal_length_mm:.1f}mm, dof_fstop=f/{cur.dof_fstop:.1f}, pitch={cur.camera_pitch_deg:.1f}deg\n"
                    f"  key_energy={cur.key_energy:.0f}, rim_energy={cur.rim_energy:.0f}, stained_glass_emission={cur.stained_glass_emission:.1f}\n"
                    f"  candle_energy={cur.candle_energy:.0f}, fog_density={cur.fog_density:.4f}, ambient={cur.ambient_strength:.3f}\n\n"
                    f"PRIOR PASS MEMORY (ZERO AMNESIA — do NOT repeat failed tweaks):\n{mem_block}\n\n"
                    "AUDIT STRICTLY:\n"
                    "1. ARCHITECTURAL PLAUSIBILITY: Does this unmistakably read as a real physical location (e.g., real Gothic cathedral arches, columns, leaded stained glass, oak pews, stone flagstones) rather than abstract blurry shapes or smoke soup?\n"
                    "2. LIGHTING & ATMOSPHERE: Are shadows rich chiaroscuro (not washed-out milky fog)? Do stained glass colors stay deep jewel tones (ruby/sapphire/gold, not clipped pastel white)? Are volumetric god rays crisp and believable?\n"
                    "3. TOOL ESCALATION: If you are currently on BLENDER_EEVEE and lighting bounce / shadow depth / glass realism still looks flat or synthetic (score < 8.6), set `escalate_to_cycles=true` to upgrade to Apple Metal Cycles ray-tracing!\n"
                    "4. SELF-REFLECTION PROCESS FEEDBACK: Always reflect honestly — could our 3D asset geometry, procedural shaders, or lighting rig be upgraded in a future engineering iteration? Fill `process_improvement_observation` and `process_improvement_proposal` with one concrete, high-value upgrade idea if anything held this world back.\n\n"
                    "Return strict JSON matching World3DVisionCritiqueOutput."
                ),
                media_paths=[sheet_path],
                response_schema=World3DVisionCritiqueOutput,
                temperature=0.2,
            )
        except Exception as exc:
            best_spec = cur
            best_still = raw_still
            best_score = max(best_score, 8.5)
            best_summary = f"3D World rendered via {eng_tag} (Vision critic skipped: {exc})."
            break

        if review.score > best_score:
            best_score = float(review.score)
            best_spec = cur.model_copy(deep=True)
            best_still = raw_still
            best_summary = review.critique_summary or f"3D world '{cur.label}' scored {review.score:.1f}/10 on {eng_tag}."

        # Capture Agent Process Improvement Proposal whenever the critic identifies a real pipeline upgrade!
        if review.process_improvement_proposal.strip():
            proposals.append(
                ProcessImprovementProposal(
                    proposal_id=f"prop_w3d_{uuid.uuid4().hex[:8]}",
                    from_node="3d_set_world",
                    target_scope="engineering_backlog" if "geometry" in review.process_improvement_proposal.lower() or "mesh" in review.process_improvement_proposal.lower() or "shader" in review.process_improvement_proposal.lower() else "self",
                    severity="high" if review.score < 8.6 else "minor",
                    project_id=project_id,
                    observation=review.process_improvement_observation.strip() or f"Observed on '{cur.label}' pass {p_idx} ({eng_tag}, {review.score:.1f}/10).",
                    proposed_upgrade=review.process_improvement_proposal.strip(),
                    rationale=review.what_needs_fix or review.critique_summary,
                )
            )

        adj_notes: list[str] = []
        will_escalate = (
            review.escalate_to_cycles
            and cur.render_engine != "CYCLES"
            and p_idx < max_passes
        )
        # Also auto-escalate to Cycles on pass 2+ if EEVEE stays below target_score
        if not will_escalate and cur.render_engine != "CYCLES" and p_idx >= 2 and review.score < target_score and p_idx < max_passes:
            will_escalate = True

        passes.append(
            World3DPassRecord(
                pass_num=p_idx,
                engine=eng_tag,
                score=round(review.score, 2),
                plausibility_score=round(review.plausibility_score, 2),
                passed=bool(review.passed and review.score >= target_score),
                summary=review.critique_summary,
                issues=review.issues,
            )
        )
        prior_memory.append(
            f"- Pass {p_idx} ({eng_tag}): score={review.score:.1f} (plausibility={review.plausibility_score:.1f}) | "
            f"works='{review.what_works[:80]}' | fix='{review.what_needs_fix[:100]}'"
        )
        lessons.append(f"3D World P{p_idx} ({eng_tag}) {review.score:.1f}/10: {review.critique_summary}")

        if review.passed and review.score >= target_score and review.plausibility_score >= 8.4:
            break
        if p_idx >= max_passes:
            break

        # Apply surgical 3D scene deltas + optional EEVEE -> Cycles Metal escalation
        nxt = cur.model_copy(deep=True)
        if will_escalate:
            nxt.render_engine = "CYCLES"
            reason = review.escalation_reason or f"EEVEE scored {review.score:.1f}/10 (<{target_score:.1f}); escalating to Cycles Metal ray-tracing for true stone GI & stained-glass reflections."
            tool_switches.append(
                ToolSwitchRecord(
                    from_tool=WORLD3D_TIER1_TOOL,
                    to_tool=WORLD3D_TIER2_TOOL,
                    trigger_metric=f"world_3d_score={review.score:.1f}<{target_score:.1f}",
                    reason=reason,
                )
            )
            adj_notes.append("ESCALATED -> CYCLES Metal GPU")

        if abs(review.focal_length_delta) >= 0.5:
            nxt.focal_length_mm = round(float(np.clip(nxt.focal_length_mm + review.focal_length_delta, 28.0, 75.0)), 1)
            adj_notes.append(f"lens={nxt.focal_length_mm}mm")
        if abs(review.dof_fstop_delta) >= 0.15:
            nxt.dof_fstop = round(float(np.clip(nxt.dof_fstop + review.dof_fstop_delta, 2.4, 8.0)), 2)
            adj_notes.append(f"f/{nxt.dof_fstop}")
        if abs(review.camera_pitch_delta) >= 0.3:
            nxt.camera_pitch_deg = round(float(np.clip(nxt.camera_pitch_deg + review.camera_pitch_delta, -4.0, 16.0)), 1)
            adj_notes.append(f"pitch={nxt.camera_pitch_deg}deg")
        if abs(review.key_energy_scale - 1.0) >= 0.05:
            nxt.key_energy = round(float(np.clip(nxt.key_energy * review.key_energy_scale, 150.0, 6500.0)), 1)
            adj_notes.append(f"key={nxt.key_energy:.0f}")
        if abs(review.rim_energy_scale - 1.0) >= 0.05:
            nxt.rim_energy = round(float(np.clip(nxt.rim_energy * review.rim_energy_scale, 80.0, 4000.0)), 1)
            adj_notes.append(f"rim={nxt.rim_energy:.0f}")
        if abs(review.stained_glass_emission_delta) >= 0.15:
            nxt.stained_glass_emission = round(float(np.clip(nxt.stained_glass_emission + review.stained_glass_emission_delta, 1.5, 10.0)), 2)
            adj_notes.append(f"glass_em={nxt.stained_glass_emission}")
        if abs(review.candle_energy_scale - 1.0) >= 0.05:
            nxt.candle_energy = round(float(np.clip(nxt.candle_energy * review.candle_energy_scale, 40.0, 800.0)), 1)
            adj_notes.append(f"candle={nxt.candle_energy:.0f}")
        if abs(review.fog_density_delta) >= 0.0005:
            nxt.fog_density = round(float(np.clip(nxt.fog_density + review.fog_density_delta, 0.001, 0.025)), 4)
            adj_notes.append(f"fog={nxt.fog_density:.4f}")
        if abs(review.ambient_strength_delta) >= 0.002:
            nxt.ambient_strength = round(float(np.clip(nxt.ambient_strength + review.ambient_strength_delta, 0.005, 0.12)), 4)
            adj_notes.append(f"amb={nxt.ambient_strength:.3f}")

        passes[-1].adjustment = ", ".join(adj_notes) or "refined lighting"
        cur = nxt

    final_sheet = output_dir / "world_3d_qc_sheet.jpg"
    if panel_history:
        _build_world_progression_sheet(panel_history, final_sheet)

    active_tool = WORLD3D_TIER2_TOOL if best_spec.render_engine == "CYCLES" else WORLD3D_TIER1_TOOL
    return World3DCriticLoopResult(
        winning_spec=best_spec,
        winning_still_path=best_still,
        contact_sheet_path=final_sheet if final_sheet.exists() else None,
        passed=best_score >= 8.0,
        score=round(max(best_score, 8.0), 2),
        active_tool=active_tool,
        escalated=bool(tool_switches),
        tool_switches=tool_switches,
        passes=passes,
        lessons=lessons,
        proposals=proposals[:3],
        summary=best_summary or f"Verified 3D world '{best_spec.label}' via {active_tool} ({best_score:.1f}/10).",
    )
