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
from core.gemini_client import GeminiRouter
from core.node_captain import (
    FilmContextPack,
    NodeCaptainRuntime,
    _extract_json_obj,
    build_in_context_comparison_strip,
    build_in_context_review_mp4,
    measure_frame_tonal_stats,
)
from core.storage import StorageBackend
from nodes.vfx_foundry.cinema_camera_rig import (
    _blender_3d_sky_tilt_script,
    render_blender_3d_sky_tilt,
)

WORLD_CAPTAIN_PARAM_SCHEMA = """
- sky_plate_key (str): Key from AVAILABLE SKY PLATES to map onto the 3D celestial sky dome.
- tilt_start_s (float, 0.05 to 1.20): Seconds after window start when the upward camera move begins.
- tilt_dur_s (float, 0.55 to 3.20): Duration of the upward camera tilt/whip (shorter 0.7-1.3s feels snappier and avoids lingering on a flat card; longer 2.0-2.6s is a slower crane lift).
- pitch_target_deg (float, 32.0 to 52.0): Final upward camera elevation angle in degrees.
- drift_pitch_deg (float, 1.5 to 7.0): Gentle residual upward drift after arrival on the sky.
- cloud_drift_speed (float, 0.08 to 0.35): Lateral parallax drift speed of the 3D volumetric cloud decks.
- sky_gain (float, 0.30 to 1.15): Emission exposure of the 3D celestial sky dome (match the raw camera plate's nocturnal exposure envelope so Layer 3 DI doesn't crush talent!).
- cloud_mist_strength (float, 0.05 to 0.45): Opacity/presence of the parallax drifting 3D cloud decks.
- shutter_blur (float, 0.25 to 0.85): Physical Cycles motion-blur shutter (0.55-0.75 sells fast whip-tilts organically!).
- use_3d_moon (bool): True to render the physical 3D Blender Moon sphere behind translucent clouds; False to use the chosen sky plate's own sky/moon directly without adding a CG sphere.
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

    cur_script = seed_script_source or _blender_3d_sky_tilt_script()
    cur_params: dict[str, Any] = {
        "sky_plate_key": default_plate_key,
        "tilt_start_s": 0.35,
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
            f"You are the **3D World & Cinema Camera Captain** (`3d_set_world`) for One Creed Collective.\n"
            f"SHOT: {context.shot_label} ({context.window_start_s:.2f}s–{context.window_end_s:.2f}s)\n"
            f"DIRECTOR BRIEF (YOUR PRIMARY MISSION — SOLVE EVERY POINT HONESTLY!):\n{director_brief}\n"
            f"{l5_block}\n"
            f"LYRIC / BEAT CUE: {context.lyric_context}\n"
            f"INCOMING NEIGHBOR SCOPES: {json.dumps(context.incoming_stats)}\n\n"
            f"{brain_brief}\n\n"
            f"AVAILABLE SKY PLATES (shown in the Asset Sheet image): {plate_keys}\n"
            f"RIG PARAMETERS YOU CONTROL:\n{WORLD_CAPTAIN_PARAM_SCHEMA}\n"
            f"STARTING DEFAULTS: {json.dumps(cur_params)}\n\n"
            f"CURRENT BLENDER PYTHON SCENE SCRIPT SOURCE (YOU OWN THIS — INSPECT IT FOR BUGS LIKE TOP-EDGE FADES OVER TALENT FOREHEADS, DEAD-BLACK GAPS, OR BAD EASING AND FIX THEM WITH `script_edits`!):\n"
            f"```python\n{cur_script}\n```\n\n"
            "Inspect the images and the Blender Python script carefully. Choose your exact `params` AND any exact "
            "`script_edits` (`[{\"find\": \"exact substring\", \"replace\": \"replacement\"}]`) to fix every issue in the Director Brief.\n"
            "Return ONLY valid JSON:\n"
            '{"rationale": "...", "root_causes_found": ["..."], "params": { ... }, "script_edits": [{"find": "...", "replace": "..."}]}'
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
    previz_max_f = min(len(raw_frames_all), max(24, int(round(previz_duration_s * fps))))

    for p_idx in range(1, max(1, max_previz_passes) + 1):
        plate_k = str(cur_params.get("sky_plate_key") or default_plate_key)
        if plate_k not in available_sky_plates or not available_sky_plates[plate_k].exists():
            plate_k = default_plate_key
            cur_params["sky_plate_key"] = plate_k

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
                tilt_start_s=float(cur_params.get("tilt_start_s", 0.35)),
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
                max_render_frames=previz_max_f,
                frame_step=3,  # 8fps -> 24fps fast motion pre-viz (~35-45s/pass!)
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
            max_shot_s=previz_duration_s,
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
                f"CURRENT PARAMS (Pre-Viz #{p_idx}): {json.dumps(cur_params)}\n"
                f"ENTRY FRAME-0 SCOPES: {json.dumps(measure_frame_tonal_stats(pv_frames[0]) if pv_frames else {})}\n"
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
                '"next_params": { ... }, "script_edits": [{"find": "...", "replace": "..."}], "generalizable_lesson": "..."}'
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
        tilt_start_s=float(best_params.get("tilt_start_s", 0.35)),
        tilt_dur_s=float(best_params.get("tilt_dur_s", 1.65)),
        pitch_target_deg=float(best_params.get("pitch_target_deg", 44.0)),
        drift_pitch_deg=float(best_params.get("drift_pitch_deg", 4.5)),
        cloud_drift_speed=float(best_params.get("cloud_drift_speed", 0.17)),
        sky_gain=float(best_params.get("sky_gain", 0.55)),
        cloud_mist_strength=float(best_params.get("cloud_mist_strength", 0.24)),
        shutter_blur=float(best_params.get("shutter_blur", 0.55)),
        samples=4,
        use_3d_moon=bool(best_params.get("use_3d_moon", False)),
        render_engine="CYCLES",
        custom_script_source=best_script,
    )
    print(f"  [3D World Captain Final HD Render DONE in {time.time()-t_hd:.1f}s] -> {final_mp4}", flush=True)

    # Persist winning recipe + generalizable lesson into OCCBrain!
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
    }
    return final_frames, metrics, history, final_mp4
