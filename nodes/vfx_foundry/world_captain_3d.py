"""Autonomous 3D World & Cinema Camera Captain (`nodes/vfx_foundry/world_captain_3d.py`).

Gives the `3d_set_world` Captain real hands, real .mp4 video eyes, and a fast pre-viz loop so the
Architect NEVER manually hand-edits Blender scenes or shot knobs:
  1. Reads OCCBrain node rules + Director Brief + FilmContextPack + available visual asset sheets +
     the actual Blender Python generator source code.
  2. Plans its own rig parameters AND targeted Blender Python scene edits (`script_edits`), validated
     safely via `ast.parse` on a sandboxed working copy of the script.
  3. Renders a fast 4.5s motion pre-viz `.mp4` (`480x270`, 12fps -> 24fps, `samples=2`, ~25–35s/pass)
     with 1.5s of real INCOMING PRE-CUT master footage prepended right before the cut.
  4. WATCHES its own `.mp4` pre-viz via Gemini 2.5 Pro Video Vision (with zero pass-to-pass amnesia!),
     diagnoses cut-boundary flashes, camera motion feel, sky/moon realism, or dead-black gaps, and
     iterates its own Blender script + parameters across up to `max_previz_passes` passes.
  5. Once satisfied, renders the FULL HD final pass using its own winning script & params and persists
     its winning recipe + generalizable craft lesson back into `OCCBrain`.
"""

from __future__ import annotations

import ast
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.config import OCCSettings
from core.constitution import (
    CaptainRunDebrief,
    DepartmentProfileStore,
    format_constitution_for_prompt,
    format_department_profile_for_prompt,
)
from core.gemini_client import GeminiRouter
from core.node_captain import (
    FilmContextPack,
    NodeCaptainRuntime,
    _extract_json_obj,
    build_in_context_comparison_strip,
    build_in_context_review_mp4,
    measure_frame_tonal_stats,
    measure_shot_exposure_envelope,
)
from core.storage import StorageBackend
from core.tool_forge_agent import CapabilityGapRequest, ToolForgeAgent
from nodes.vfx_foundry.cinema_camera_rig import (
    _blender_3d_sky_tilt_script,
    render_blender_3d_sky_tilt,
)

WORLD_CAPTAIN_PARAM_SCHEMA = """
- sky_plate_key (str): Key from AVAILABLE SKY PLATES (image OR animated .mp4 video — including any new asset produced by a forged tool!) to map onto the 3D celestial sky dome.
- tilt_start_s (float, 0.02 to 0.20): Seconds after window start when the upward camera move begins (align with musical beat/lyric cues!). Default is 0.08.
- tilt_dur_s (float, 0.55 to 10.00): Duration of the upward camera tilt/pan in seconds (longer 3.0-7.0s produces a slow, calm, meditative rise in time with 1-2 musical bars; shorter 0.8-1.5s is a fast whip).
- pitch_target_deg (float, 32.0 to 52.0): Final upward camera elevation angle in degrees.
- drift_pitch_deg (float, 0.5 to 7.0): Gentle residual upward drift after arrival on the sky.
- cloud_drift_speed (float, 0.00 to 0.35): Lateral parallax drift speed of procedural 3D cloud decks (use 0.02-0.08 for calm understated skies or 0.0 when using a living animated sky video!).
- sky_gain (float, 0.30 to 1.15): Emission exposure of the 3D celestial sky dome (match the raw camera plate's nocturnal exposure envelope so Layer 3 DI doesn't crush talent!).
- cloud_mist_strength (float, 0.00 to 0.45): Opacity/presence of procedural 3D cloud decks (use 0.00-0.08 when using an already-living animated sky video so procedural noise doesn't look fake!).
- shutter_blur (float, 0.15 to 0.85): Physical Cycles motion-blur shutter (0.35-0.50 is classic 180-degree cinema shutter).
- use_3d_moon (bool): True to render the physical 3D Blender Moon sphere; False to let the sky plate/video stand cleanly on its own.
"""


def apply_sandboxed_script_edits(
    base_script: str,
    edits: list[dict[str, str]] | None,
) -> tuple[str, list[str]]:
    """Apply Captain-authored {find, replace} edits to its sandboxed Blender Python script with AST validation."""
    if not edits:
        return base_script, []
    cur = base_script
    notes: list[str] = []
    for idx, ed in enumerate(edits):
        if not isinstance(ed, dict):
            continue
        find_s = str(ed.get("find") or "")
        repl_s = str(ed.get("replace") or "")
        if not find_s:
            continue
        if find_s not in cur:
            notes.append(f"edit#{idx + 1}: target not found (skipped)")
            continue
        candidate = cur.replace(find_s, repl_s, 1)
        try:
            ast.parse(candidate)
            cur = candidate
            notes.append(f"edit#{idx + 1}: applied cleanly")
        except SyntaxError as exc:
            notes.append(f"edit#{idx + 1}: syntax error rejected ({exc})")
    return cur, notes


def _build_asset_catalog_sheet(available_plates: dict[str, Path], out_jpg: Path) -> Path | None:
    """Create a labeled contact sheet of all available sky plates so the 3D World Captain sees them before choosing."""
    tiles: list[np.ndarray] = []
    for key, p in available_plates.items():
        if not p.exists():
            continue
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        im = cv2.resize(bgr, (480, 270))
        hdr = np.full((24, 480, 3), (14, 16, 22), np.uint8)
        cv2.putText(hdr, f"PLATE KEY: {key}", (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (120, 230, 255), 1, cv2.LINE_AA)
        tiles.append(np.vstack([hdr, im]))
    if not tiles:
        return None
    sep_v = np.full((tiles[0].shape[0], 6, 3), (42, 44, 52), np.uint8)
    row = tiles[0]
    for t in tiles[1:]:
        row = np.hstack([row, sep_v, t])
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_jpg), row, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return out_jpg


def _read_rgb_frames(mp4_path: Path) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(str(mp4_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    frames: list[np.ndarray] = []
    while True:
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames, fps


def run_3d_world_captain_layer2(
    *,
    raw_input_mp4: Path,
    available_sky_plates: dict[str, Path],
    director_brief: str,
    context: FilmContextPack,
    work_dir: Path,
    settings: OCCSettings,
    storage: StorageBackend,
    gemini: GeminiRouter | None,
    max_previz_passes: int = 4,
    previz_duration_s: float = 4.8,
    target_bar: float = 8.0,
    upstream_l5_feedback: str = "",
    seed_script_source: str | None = None,
    seed_params: dict[str, Any] | None = None,
    reference_defect_image: Path | None = None,
    max_forged_tool_invocations: int = 1,
    vdb_cloud_path: Path | None = None,
) -> tuple[list[np.ndarray], dict[str, Any], list[dict[str, Any]], Path]:
    """Run the TRUE autonomous 3D World Captain: Think -> Patch Blender Script -> Fast Pre-Viz -> Watch .mp4 -> Final HD Render."""
    work_dir.mkdir(parents=True, exist_ok=True)
    captain = NodeCaptainRuntime(
        node_id="3d_set_world",
        captain_role="3D World & Cinema Camera Captain",
        domain_expertise=(
            "Feature-film Blender 5.3 Cycles 3D cinematography, physical camera motion curves, optical motion blur, "
            "depth-layered atmospheric clouds, and seamless live-action-to-3D plate continuity. "
            "You own BOTH the rig parameters AND the Blender Python scene script itself — if the scene script has a "
            "shader fade dimming a performer's forehead, a dead-black mid-tilt gap, a stiff easing curve, or an "
            "artificial CG moon, YOU diagnose it by watching your pre-viz .mp4 and patch your own Blender Python code!"
        ),
        param_schema_doc=WORLD_CAPTAIN_PARAM_SCHEMA,
        settings=settings,
        storage=storage,
        gemini=gemini,
    )

    plate_keys = [k for k, p in available_sky_plates.items() if p.exists()]
    if not plate_keys:
        raise RuntimeError("3D World Captain requires at least one existing sky plate asset.")
    default_plate_key = plate_keys[0]
    asset_sheet = _build_asset_catalog_sheet(available_sky_plates, work_dir / "available_sky_plates_sheet.jpg")

    tool_forge = ToolForgeAgent(
        settings=settings,
        storage=storage,
        gemini=gemini,
        max_forges_per_session=2,
        max_invocations_per_session=max_forged_tool_invocations,
        allow_generative_ai=False,
    )
    profile_store = DepartmentProfileStore(settings, storage)
    dept_prof = profile_store.load("3d_set_world")
    forged_events: list[dict[str, Any]] = []
    tool_ctx: dict[str, Any] = {
        "settings": settings,
        "storage": storage,
        "project_id": context.project_id,
        "shot_id": context.shot_id,
        "window_start_s": context.window_start_s,
        "window_end_s": context.window_end_s,
        "bpm": context.bpm,
        "beat_timestamps_rel_s": context.beat_timestamps_rel_s,
        "lyric_phrase_cues": context.lyric_phrase_cues,
    }

    def _handle_captain_tool_actions(decision_obj: dict[str, Any], phase_tag: str) -> None:
        nonlocal plate_keys
        # 1. Autonomous Capability-Gap Escalation -> Internal ToolForgeAgent builds, verifies & registers the tool!
        gap_raw = decision_obj.get("capability_gap")
        if isinstance(gap_raw, dict) and gap_raw.get("needed"):
            req = CapabilityGapRequest(
                node_id="3d_set_world",
                desired_tool_name=str(gap_raw.get("desired_tool_name") or gap_raw.get("tool_name") or "custom_world_tool"),
                problem_statement=str(gap_raw.get("problem_statement") or ""),
                why_current_tools_failed=str(gap_raw.get("why_current_tools_failed") or ""),
                desired_input_schema=str(gap_raw.get("desired_input_schema") or ""),
                desired_output_description=str(gap_raw.get("desired_output_description") or ""),
            )
            print(f"  [3D World Captain -> ToolForge Escalation ({phase_tag})] tool=`{req.desired_tool_name}` | {req.problem_statement[:150]}", flush=True)
            forged = tool_forge.forge_and_verify_tool(req)
            if forged is not None:
                forged_events.append({"phase": phase_tag, "action": "forged", "tool_name": forged.tool_name, "description": forged.description})
                # If the Captain also provided initial invocation params right away, run the newly forged tool immediately!
                init_inv = gap_raw.get("initial_invoke_params")
                if isinstance(init_inv, dict):
                    decision_obj.setdefault("invoke_forged_tool", {"tool_name": forged.tool_name, "params": init_inv})

        # 2. Invoke any verified tool from the dynamic toolbelt
        inv_raw = decision_obj.get("invoke_forged_tool")
        if isinstance(inv_raw, dict) and inv_raw.get("tool_name"):
            tname = str(inv_raw["tool_name"])
            tparams = inv_raw.get("params") if isinstance(inv_raw.get("params"), dict) else {}
            print(f"  [3D World Captain Invoking Forged Tool ({phase_tag})] `{tname}` params={json.dumps(tparams)[:160]}", flush=True)
            res = tool_forge.invoke_forged_tool(
                node_id="3d_set_world",
                tool_name=tname,
                params=tparams,
                work_dir=work_dir / f"tool_exec_{phase_tag}",
                context=tool_ctx,
            )
            forged_events.append({"phase": phase_tag, "action": "invoked", "tool_name": tname, "status": res.get("status"), "notes": str(res.get("notes", ""))[:180], "output_path": str(res.get("output_path", ""))})
            out_p = Path(str(res.get("output_path") or ""))
            if res.get("status") == "ok" and out_p.exists():
                akey = str(res.get("asset_key") or f"forged_{tname}_{phase_tag}")
                available_sky_plates[akey] = out_p
                plate_keys = [k for k, p in available_sky_plates.items() if p.exists()]
                cur_params["sky_plate_key"] = akey
                print(f"    -> Forged tool produced live asset `{akey}` -> {out_p} (auto-loaded into Captain's sky shelf!)", flush=True)
            else:
                print(f"    -> Forged tool `{tname}` returned: {res}", flush=True)

    musical_context_block = (
        f"MUSICAL TIMING CONTEXT (sync_audio):\n"
        f"  - Estimated BPM: {context.bpm or 'unknown'}\n"
        f"  - Relative Beat Timestamps (seconds from window start): {context.beat_timestamps_rel_s[:24]}\n"
        f"  - Lyric Phrase Cues (rel_start_s -> rel_end_s): {json.dumps(context.lyric_phrase_cues[:12])}\n"
    )

    cur_script = seed_script_source or _blender_3d_sky_tilt_script()
    cur_params: dict[str, Any] = {
        "sky_plate_key": default_plate_key,
        "tilt_start_s": 0.08,
        "tilt_dur_s": 1.65,
        "pitch_target_deg": 44.0,
        "drift_pitch_deg": 4.5,
        "cloud_drift_speed": 0.17,
        "sky_gain": 0.55,
        "cloud_mist_strength": 0.24,
        "shutter_blur": 0.55,
        "use_3d_moon": False,
        **(seed_params or {}),
    }

    brain_brief = captain.load_node_brain_brief()

    # --- STEP 1: CAPTAIN INITIAL PLAN (Reads Director Brief + Layer 5 Feedback + Asset Sheet + Blender Scene Source!) ---
    if gemini is not None and not settings.offline_no_llm:
        plan_media: list[Path] = []
        if context.film_palette_strip_path and context.film_palette_strip_path.exists():
            plan_media.append(context.film_palette_strip_path)
        if asset_sheet and asset_sheet.exists():
            plan_media.append(asset_sheet)
        if reference_defect_image and reference_defect_image.exists():
            plan_media.append(reference_defect_image)
        l5_block = (
            f"\nLAYER 5 VIDEO-WATCHING BLIND CRITIC FEEDBACK FROM PREVIOUS OUTER PASS (ITERATE DIRECTLY ON THIS!):\n"
            f"{upstream_l5_feedback}\n"
            if upstream_l5_feedback
            else ""
        )
        plan_prompt = (
            f"You are the **3D World & Camera Captain** (`3d_set_world`) for One Creed Collective.\n"
            f"{format_constitution_for_prompt()}\n\n"
            f"{format_department_profile_for_prompt(dept_prof)}\n"
            f"SHOT: {context.shot_label} ({context.window_start_s:.2f}s–{context.window_end_s:.2f}s)\n"
            f"DIRECTOR BRIEF (YOUR PRIMARY MISSION — SOLVE EVERY POINT HONESTLY!):\n{director_brief}\n"
            f"{l5_block}\n"
            f"LYRIC / BEAT CUE: {context.lyric_context}\n"
            f"{musical_context_block}"
            f"INCOMING NEIGHBOR SCOPES: {json.dumps(context.incoming_stats)}\n\n"
            f"{brain_brief}\n\n"
            f"{tool_forge.describe_toolbelt('3d_set_world')}\n\n"
            f"AVAILABLE SKY PLATES (optional): {plate_keys}\n"
            f"RIG PARAMETERS YOU CONTROL:\n{WORLD_CAPTAIN_PARAM_SCHEMA}\n"
            f"STARTING DEFAULTS: {json.dumps(cur_params)}\n\n"
            "YOU OWN THIS BLENDER PYTHON SCENE SCRIPT — if the current script uses dated 2D shortcuts or lacks "
            "real Hollywood 2024 3D craft (e.g., real Cycles Principled Volume clouds, proper lighting, clean geometry), "
            "UPGRADE YOUR OWN BLENDER PYTHON SCRIPT directly via `script_edits`!\n\n"
            f"CURRENT BLENDER PYTHON SCENE SCRIPT SOURCE:\n"
            f"```python\n{cur_script}\n```\n\n"
            "Inspect the images, musical beat timings, and the Blender Python script carefully. Choose your exact `params`, any "
            "`script_edits`, AND optionally `capability_gap` / `invoke_forged_tool`.\n"
            "Return ONLY valid JSON:\n"
            '{"rationale": "...", "root_causes_found": ["..."], "params": { ... }, '
            '"script_edits": [{"find": "...", "replace": "..."}], '
            '"capability_gap": {"needed": false, "desired_tool_name": "", "problem_statement": "", '
            '"why_current_tools_failed": "", "desired_input_schema": "", "desired_output_description": "", "initial_invoke_params": {}}, '
            '"invoke_forged_tool": {"tool_name": "", "params": {}}}'
        )
        try:
            raw_plan = gemini.generate_with_media(
                prompt=plan_prompt,
                media_paths=plan_media,
                tier="pro",
                temperature=0.25,
            )
            pdata = _extract_json_obj(raw_plan)
            if isinstance(pdata.get("params"), dict):
                cur_params.update(pdata["params"])
            cur_script, edit_notes = apply_sandboxed_script_edits(cur_script, pdata.get("script_edits"))
            _handle_captain_tool_actions(pdata, "init_plan")
            print(
                f"  [3D World Captain Initial Plan] sky={cur_params.get('sky_plate_key')} "
                f"3d_moon={cur_params.get('use_3d_moon')} tilt={cur_params.get('tilt_start_s')}s+{cur_params.get('tilt_dur_s')}s "
                f"| script_edits={edit_notes} | {str(pdata.get('rationale', ''))[:160]}",
                flush=True,
            )
        except Exception as exc:
            print(f"  [3D World Captain Initial Plan fallback]: {exc}", flush=True)

    # --- STEP 2: FAST MOTION PRE-VIZ -> WATCH .MP4 -> DIAGNOSE -> PATCH OWN SCRIPT LOOP ---
    history: list[dict[str, Any]] = []
    best_score = -1.0
    best_params = dict(cur_params)
    best_script = cur_script
    best_lesson = ""

    raw_frames_all, fps = _read_rgb_frames(raw_input_mp4)

    for p_idx in range(1, max(1, max_previz_passes) + 1):
        plate_k = str(cur_params.get("sky_plate_key") or default_plate_key)
        if plate_k not in available_sky_plates or not available_sky_plates[plate_k].exists():
            plate_k = default_plate_key
            cur_params["sky_plate_key"] = plate_k

        # Dynamically cover the FULL planned camera move + sky settle so slow musical pans are 100% visible in Pre-Viz!
        dyn_previz_s = max(
            previz_duration_s,
            float(cur_params.get("tilt_start_s", 0.35)) + float(cur_params.get("tilt_dur_s", 1.65)) + 2.2,
        )
        dyn_previz_f = min(len(raw_frames_all), max(24, int(round(dyn_previz_s * fps))))
        dyn_step = max(3, int(round(dyn_previz_f / 32.0)))

        pv_script_path = work_dir / f"captain_scene_p{p_idx}.py"
        pv_script_path.write_text(cur_script, encoding="utf-8")
        pv_mp4 = work_dir / f"previz_p{p_idx}.mp4"
        t_pv = time.time()
        render_err = ""
        try:
            render_blender_3d_sky_tilt(
                input_mp4=raw_input_mp4,
                sky_plate_path=available_sky_plates[plate_k],
                output_mp4=pv_mp4,
                tilt_start_s=float(cur_params.get("tilt_start_s", 0.08)),
                tilt_dur_s=float(cur_params.get("tilt_dur_s", 1.65)),
                pitch_target_deg=float(cur_params.get("pitch_target_deg", 44.0)),
                drift_pitch_deg=float(cur_params.get("drift_pitch_deg", 4.5)),
                cloud_drift_speed=float(cur_params.get("cloud_drift_speed", 0.17)),
                sky_gain=float(cur_params.get("sky_gain", 0.55)),
                cloud_mist_strength=float(cur_params.get("cloud_mist_strength", 0.24)),
                shutter_blur=float(cur_params.get("shutter_blur", 0.55)),
                samples=2,
                use_3d_moon=bool(cur_params.get("use_3d_moon", False)),
                render_engine="CYCLES",
                custom_script_source=cur_script,
                scale_wh=(480, 270),
                max_render_frames=dyn_previz_f,
                frame_step=dyn_step,  # Adaptive ~32 sampled frames covering full camera move in ~20-35s!
                vdb_cloud_path=vdb_cloud_path,
            )
        except Exception as exc:
            render_err = str(exc)[-600:]
            print(f"  [3D World Captain Pre-Viz P{p_idx}] Blender error (feeding back to Captain): {render_err[:180]}", flush=True)

        if render_err or not pv_mp4.exists():
            # Feed the exact Blender failure back to the Captain so IT fixes its own script!
            history.append({
                "pass": p_idx,
                "params": dict(cur_params),
                "self_score": 1.0,
                "verdict": f"Blender script render error: {render_err[:260]}",
            })
            cur_script = best_script
            continue

        pv_frames, pv_fps = _read_rgb_frames(pv_mp4)
        audit_strip = build_in_context_comparison_strip(
            incoming_rgb=context.incoming_frame_rgb,
            current_frames_rgb=pv_frames,
            outgoing_rgb=context.outgoing_frame_rgb,
            output_jpg=work_dir / f"world_previz_audit_p{p_idx}.jpg",
            window_start_s=context.window_start_s,
            fps=pv_fps,
            sample_fracs=(0.04, 0.24, 0.55, 0.90),
            title_prefix=f"WORLD PV{p_idx}",
        )
        review_mp4 = build_in_context_review_mp4(
            master_reference_mp4=context.master_reference_mp4,
            window_start_s=context.window_start_s,
            rendered_mp4=pv_mp4,
            output_mp4=work_dir / f"world_previz_review_p{p_idx}.mp4",
            pre_roll_s=1.5,
            max_shot_s=dyn_previz_s,
            fps=24.0,
        )

        # Captain WATCHES its own 24fps in-context pre-viz .mp4 and decides whether to refine params & Blender script!
        sc = 7.5
        approved = True
        verdict = "Offline auto-approve"
        next_params = dict(cur_params)
        next_edits: list[dict[str, str]] = []
        lesson = ""

        if gemini is not None and not settings.offline_no_llm:
            media_in: list[Path] = []
            if review_mp4 and review_mp4.exists():
                media_in.append(review_mp4)
            if asset_sheet and asset_sheet.exists():
                media_in.append(asset_sheet)
            if audit_strip.exists():
                media_in.append(audit_strip)

            prior_lines = "\n".join(
                f"  - Pre-Viz #{h['pass']}: score={h['self_score']}/10 | params={json.dumps(h['params'])} | verdict={h['verdict'][:160]}"
                for h in history
            ) or "  (None — first pre-viz)"

            aud_prompt = (
                f"You are the **3D World & Cinema Camera Captain** (`3d_set_world`) watching your OWN Pre-Viz #{p_idx} `.mp4` VIDEO "
                f"(which begins with 1.5s of INCOMING PRE-CUT footage and cuts straight into your 3D shot).\n"
                f"DIRECTOR BRIEF:\n{director_brief}\n\n"
                f"{musical_context_block}\n"
                f"{tool_forge.describe_toolbelt('3d_set_world')}\n\n"
                f"CURRENT PARAMS (Pre-Viz #{p_idx}): {json.dumps(cur_params)}\n"
                f"ENTRY FRAME-0 SCOPES (includes `top_p98` upper-third/forehead!): {json.dumps(measure_frame_tonal_stats(pv_frames[0]) if pv_frames else {})}\n"
                f"FULL-SHOT EXPOSURE ENVELOPE (check peak brightness across ENTIRE shot!): {json.dumps(measure_shot_exposure_envelope(pv_frames, pv_fps) if pv_frames else {})}\n"
                f"INCOMING SCOPES: {json.dumps(context.incoming_stats)}\n"
                f"PRIOR PRE-VIZ PASSES (ZERO AMNESIA):\n{prior_lines}\n\n"
                f"AVAILABLE SKY PLATES: {plate_keys}\n"
                f"RIG PARAMETERS YOU CAN CHANGE:\n{WORLD_CAPTAIN_PARAM_SCHEMA}\n\n"
                f"YOUR CURRENT BLENDER PYTHON SCRIPT (quote EXACT substrings from this code if returning `script_edits`!):\n"
                f"```python\n{cur_script}\n```\n\n"
                "WATCH THE .MP4 VIDEO CAREFULLY FROM START TO FINISH:\n"
                "1. Check the EXACT cut from INCOMING PRE-CUT into SHOT: does Tex's forehead or face dim, flash, or get clipped by any fade?\n"
                "2. Judge the camera motion from BOTTOM to TOP: does the bottom half feel motivated and natural (not a slow awkward card drop)? Is there any dead-black empty void mid-tilt?\n"
                "3. Judge the sky, clouds, and moon in motion: does it look like genuine 35mm cinema night photography (NOT a CG marble, NOT a distorted sliver, NOT an empty void)?\n"
                "NOTE: Remember Layer 3 (Thinking Colorist Captain) runs AFTER you to anchor raw S-Log3 blacks to obsidian #000000 and match exposure — your job is clean geometry, zero forehead fade, compelling 3D motion, cohesive sky/moon, and sensible exposure balance!\n"
                f"Approve ONLY if this pre-viz truly clears cinema standards (score >= {target_bar:.1f}/10). "
                "Otherwise set approved=false and return concrete `next_params` AND/OR `script_edits` (`[{\"find\": \"...\", \"replace\": \"...\"}]`) against your current Blender script!\n"
                "Return ONLY valid JSON:\n"
                '{"approved": false, "self_score": 6.5, "defects_spotted": ["..."], "verdict": "...", '
                '"next_params": { ... }, "script_edits": [{"find": "...", "replace": "..."}], '
                '"capability_gap": {"needed": false, "desired_tool_name": "", "problem_statement": "", "why_current_tools_failed": "", "initial_invoke_params": {}}, '
                '"invoke_forged_tool": {"tool_name": "", "params": {}}, "generalizable_lesson": "..."}'
            )
            try:
                raw_aud = gemini.generate_with_media(
                    prompt=aud_prompt,
                    media_paths=media_in,
                    tier="pro",
                    temperature=0.2,
                )
                ad = _extract_json_obj(raw_aud)
                sc = round(float(ad.get("self_score", 6.5)), 1)
                approved = bool(ad.get("approved", False)) and sc >= target_bar
                verdict = str(ad.get("verdict") or "")
                lesson = str(ad.get("generalizable_lesson") or "")
                if isinstance(ad.get("next_params"), dict):
                    next_params.update(ad["next_params"])
                if isinstance(ad.get("script_edits"), list):
                    next_edits = ad["script_edits"]
                if not approved:
                    _handle_captain_tool_actions(ad, f"previz_p{p_idx}")
                    if cur_params.get("sky_plate_key") in available_sky_plates and cur_params.get("sky_plate_key") != plate_k:
                        next_params["sky_plate_key"] = cur_params["sky_plate_key"]
            except Exception as exc:
                sc = 5.0
                approved = False
                verdict = f"Pre-viz audit transient API error (NOT auto-approved): {exc}"

        print(
            f"  [3D World Captain Video Pre-Viz P{p_idx}/{max_previz_passes} in {time.time()-t_pv:.1f}s] "
            f"score={sc}/10 approved={approved} sky={plate_k} 3d_moon={cur_params.get('use_3d_moon')} "
            f"tilt={cur_params.get('tilt_start_s')}+{cur_params.get('tilt_dur_s')}s | {verdict[:150]}",
            flush=True,
        )
        history.append({
            "pass": p_idx,
            "params": dict(cur_params),
            "self_score": sc,
            "approved": approved,
            "verdict": verdict,
            "lesson": lesson,
            "previz_mp4": str(review_mp4 or pv_mp4),
            "audit_strip": str(audit_strip),
        })
        if sc > best_score:
            best_score = sc
            best_params = dict(cur_params)
            best_script = cur_script
            best_lesson = lesson

        if approved:
            break
        cur_params = dict(next_params)
        if next_edits:
            cur_script, enotes = apply_sandboxed_script_edits(cur_script, next_edits)
            print(f"    -> Captain patched own Blender script for P{p_idx + 1}: {enotes}", flush=True)

    # --- STEP 3: FULL HD 24fps FINAL RENDER USING THE CAPTAIN'S OWN WINNING SCRIPT & PARAMS ---
    win_plate = str(best_params.get("sky_plate_key") or default_plate_key)
    if win_plate not in available_sky_plates or not available_sky_plates[win_plate].exists():
        win_plate = default_plate_key
    final_script_path = work_dir / "captain_winning_scene.py"
    final_script_path.write_text(best_script, encoding="utf-8")
    final_mp4 = work_dir / "l2_world_captain_final_hd.mp4"

    t_hd = time.time()
    print(
        f"  [3D World Captain Final HD Render] Promoting winning Pre-Viz ({best_score}/10, "
        f"sky={win_plate}, 3d_moon={best_params.get('use_3d_moon')}, tilt={best_params.get('tilt_start_s')}+{best_params.get('tilt_dur_s')}s) "
        "to full 720p 24fps...",
        flush=True,
    )
    render_blender_3d_sky_tilt(
        input_mp4=raw_input_mp4,
        sky_plate_path=available_sky_plates[win_plate],
        output_mp4=final_mp4,
        tilt_start_s=float(best_params.get("tilt_start_s", 0.08)),
        tilt_dur_s=float(best_params.get("tilt_dur_s", 1.65)),
        pitch_target_deg=float(best_params.get("pitch_target_deg", 44.0)),
        drift_pitch_deg=float(best_params.get("drift_pitch_deg", 4.5)),
        cloud_drift_speed=float(best_params.get("cloud_drift_speed", 0.17)),
        sky_gain=float(best_params.get("sky_gain", 0.55)),
        cloud_mist_strength=float(best_params.get("cloud_mist_strength", 0.24)),
        shutter_blur=float(best_params.get("shutter_blur", 0.55)),
        samples=16,
        use_3d_moon=bool(best_params.get("use_3d_moon", False)),
        render_engine="CYCLES",
        custom_script_source=best_script,
        exr_out_dir=work_dir / "final_exrs",
        vdb_cloud_path=vdb_cloud_path,
    )
    print(f"  [3D World Captain Final HD Render DONE in {time.time()-t_hd:.1f}s] -> {final_mp4}", flush=True)

    # Persist winning recipe + update 3D World Captain's live Department Debrief in GCS!
    if best_score >= 6.5:
        try:
            captain.brain.record_tool_win(
                node_id="3d_set_world",
                context_match={"shot_id": context.shot_id, "project_id": context.project_id},
                tool_name="world_captain_3d_previz_loop",
                default_params=best_params,
                reason=f"3D World Captain video pre-viz {best_score}/10: {best_lesson or history[-1]['verdict'][:160]}",
            )
        except Exception:
            pass
    try:
        if dept_prof is not None:
            dept_prof.last_run_debrief = CaptainRunDebrief(
                run_status="clean" if best_score >= target_bar else "friction",
                how_we_got_here=f"Ran {len(history)} full-tilt pre-viz pass(es) on {context.shot_label} -> {best_score}/10. {history[-1]['verdict'][:240] if history else ''}",
                winning_take_summary=f"Winning pass ({best_score}/10): tilt={best_params.get('tilt_start_s')}s+{best_params.get('tilt_dur_s')}s, sky={win_plate}, 3d_moon={best_params.get('use_3d_moon')}",
            )
            if best_lesson and best_lesson not in dept_prof.principles_and_learnings:
                dept_prof.principles_and_learnings = (dept_prof.principles_and_learnings + [best_lesson])[-15:]
            profile_store.save(dept_prof)
    except Exception:
        pass

    final_frames, _ = _read_rgb_frames(final_mp4)
    metrics = {
        "engine": "autonomous_3d_world_captain_v2",
        "previz_passes": len(history),
        "world_captain_previz_score": best_score,
        "chosen_sky_plate": win_plate,
        "use_3d_moon": bool(best_params.get("use_3d_moon", False)),
        "captain_params": best_params,
        "winning_script_path": str(final_script_path),
        "generalizable_lesson": best_lesson,
        "forged_tool_events": forged_events,
    }
    return final_frames, metrics, history, final_mp4
