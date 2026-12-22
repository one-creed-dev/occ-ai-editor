"""Cloud Run L4 GPU Autonomous Captain Worker (`nodes/vfx_foundry/cloud_captain_worker.py`).

Runs the COMPLETE closed 5-Layer autonomous Node Captains loop (`L2 3D World Captain <-> L3 Colorist
Captain <-> L4 Captions <-> L5 Video-Watching Blind Critic`) 100% on GCP Cloud Run NVIDIA L4 GPU
with ZERO CPU/GPU load on the Director's local laptop.

Configured via env var `OCC_CAPTAIN_JOB_URI` pointing to a JSON job spec in GCS.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from core.config import OCCSettings
from core.full_master_4layer import (
    fast_resplice_shot_into_master,
    sync_shot_contenders_to_l2_showdown,
)
from core.gemini_client import GeminiRouter
from core.layer_pipeline import _read_video_frames, run_strict_4stage_shot_pipeline
from core.node_captain import build_film_context_pack, measure_frame_tonal_stats
from core.storage import build_storage
from core.studio_activity import record_studio_activity
from nodes.creative_edit.showdown import build_clean_native_occ_timeline
from nodes.creative_edit.timeline import TimelineService
from nodes.vfx_foundry.world_captain_3d import run_3d_world_captain_layer2


def _prepare_unslid_raw_plate(
    *,
    raw_clip_path: Path,
    source_in_s: float,
    duration_s: float,
    exact_frames: int,
    output_mp4: Path,
) -> Path:
    """Extract untouched, un-slid 1280x720 24fps raw camera frames (padded cleanly to exact_frames)."""
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{source_in_s:.3f}", "-i", str(raw_clip_path),
            "-t", f"{duration_s + 1.0:.3f}",
            "-vf", "scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720,tpad=stop_mode=clone:stop_duration=14,fps=24",
            "-frames:v", str(exact_frames),
            "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-an",
            str(output_mp4),
        ],
        check=True,
    )
    return output_mp4


def run_cloud_captain_job(job_uri: str) -> dict[str, Any]:
    load_dotenv(override=False)
    s = OCCSettings()
    st = build_storage(s)
    gem = GeminiRouter(s)
    cache = s.workspace_dir.resolve() / "cache"
    cache.mkdir(parents=True, exist_ok=True)

    job_path = st.materialize_uri(job_uri, cache)
    job: dict[str, Any] = json.loads(job_path.read_text(encoding="utf-8"))

    project_id = str(job.get("project_id", "little_history_reel_3"))
    shot_id = str(job["shot_id"])
    shot_label = str(job.get("shot_label", shot_id))
    win_start = float(job["window_start_s"])
    win_end = float(job["window_end_s"])
    director_brief = str(job["director_brief"])
    # ALWAYS prefer the live Director-Approved Studio PM Brief from GCS when present (zero hidden JSON drift!)
    try:
        from core.studio_pm import load_active_studio_brief

        live_brief = load_active_studio_brief(project_id, s, st)
        if live_brief and live_brief.shot_id == shot_id and live_brief.status in ("approved", "dispatched"):
            director_brief = live_brief.format_for_captains()
            shot_label = live_brief.title or shot_label
            print(f"[Cloud GPU Captain Worker] Loaded APPROVED Studio PM Brief: {live_brief.brief_id} ({shot_label})", flush=True)
    except Exception as br_exc:
        print(f"[Cloud GPU Captain Worker] Active PM brief check note: {br_exc}", flush=True)
    lyric_context = str(job.get("lyric_context", ""))
    max_critic_passes = int(job.get("max_critic_passes", 3))
    max_previz_passes = int(job.get("max_previz_passes", 3))
    colorist_internal_passes = int(job.get("colorist_internal_passes", 5))
    pass_threshold = float(job.get("pass_threshold", 7.5))
    max_forged_tool_invocations = int(job.get("max_forged_tool_invocations", 1))

    work = Path("/tmp/occ_cloud_captain_job") / shot_id
    work.mkdir(parents=True, exist_ok=True)

    print(f"[Cloud GPU Captain Worker] Starting {shot_id} ({win_start:.3f}s-{win_end:.3f}s) max_critic_passes={max_critic_passes}", flush=True)
    record_studio_activity(
        settings=s,
        storage=st,
        phase="Layer 1 · Raw Plate & Beat Prep",
        message=f"Extracting untouched 4K plate ({shot_label}) & musical beat grid on NVIDIA L4 GPU...",
        status="running",
        node_id="creative_edit",
    )

    tl = TimelineService(s, st).load_timeline(project_id)
    tl_native = build_clean_native_occ_timeline(tl)
    ref_p = st.materialize_uri(tl.reference_video_uri, cache)

    master_uri = str(job.get(
        "master_reference_uri",
        f"gs://{s.bucket_proxies}/creative_edit/{project_id}/lineage/full_301_master/full_301_layer4_final_master.mp4",
    ))
    master_ref = st.materialize_uri(master_uri, cache)

    raw_clip_uri = str(job["raw_clip_uri"])
    raw_clip_local = st.materialize_uri(raw_clip_uri, cache)
    
    vdb_cloud_uri = job.get("vdb_cloud_uri", f"gs://{s.bucket_proxies}/studio_workshop/vdb/wdas_cloud_quarter.vdb")
    vdb_cloud_local = None
    try:
        vdb_cloud_local = st.materialize_uri(vdb_cloud_uri, cache)
    except Exception:
        pass
    exact_frames = int(round(win_end * 24.0)) - int(round(win_start * 24.0))
    s1_raw_mp4 = _prepare_unslid_raw_plate(
        raw_clip_path=raw_clip_local,
        source_in_s=float(job["raw_source_in_s"]),
        duration_s=win_end - win_start,
        exact_frames=exact_frames,
        output_mp4=work / "stage1_raw_unslid_720p.mp4",
    )

    sky_plates: dict[str, Path] = {}
    for k, uri in (job.get("available_sky_plate_uris") or {}).items():
        sky_plates[str(k)] = st.materialize_uri(str(uri), cache)

    ref_defect_img: Path | None = None
    if job.get("reference_defect_uri"):
        ref_defect_img = st.materialize_uri(str(job["reference_defect_uri"]), cache)

    film_ctx = build_film_context_pack(
        project_id=project_id,
        shot_id=shot_id,
        shot_label=shot_label,
        window_start_s=win_start,
        window_end_s=win_end,
        master_reference_mp4=master_ref,
        work_dir=work / "film_context",
        lyric_context=lyric_context,
        creative_intent=director_brief,
        timeline=tl_native,
    )
    print(f"[Cloud GPU Captain Worker] Musical context: bpm={film_ctx.bpm} beats={film_ctx.beat_timestamps_rel_s[:10]} lyrics={len(film_ctx.lyric_phrase_cues)}", flush=True)

    # Carry the 3D World Captain's winning script & params cumulatively across outer L5 critic passes (ZERO amnesia!)
    outer_state: dict[str, Any] = {"script": None, "params": None, "history": []}

    def stg2_cloud_world_captain(raw_frames, fps, vp):
        outer_attempt = int(vp.get("outer_attempt", 1))
        l5_fb = str(vp.get("l5_critic_feedback") or "")
        record_studio_activity(
            settings=s,
            storage=st,
            phase=f"Layer 2 · 3D World Captain (Pass {outer_attempt}/{max_critic_passes})",
            message=f"3D World Captain planning Blender Cycles rig, running Pre-Viz + HD GPU render (Pass {outer_attempt}/{max_critic_passes})...",
            status="running",
            node_id="3d_set_world",
        )
        frames_out, wc_metrics, wc_hist, _ = run_3d_world_captain_layer2(
            raw_input_mp4=s1_raw_mp4,
            available_sky_plates=sky_plates,
            director_brief=director_brief,
            context=film_ctx,
            work_dir=work / f"world_captain_outer_p{outer_attempt}",
            settings=s,
            storage=st,
            gemini=gem,
            max_previz_passes=max_previz_passes,
            previz_duration_s=4.5,
            target_bar=8.0,
            upstream_l5_feedback=l5_fb,
            seed_script_source=outer_state["script"],
            seed_params=outer_state["params"],
            reference_defect_image=ref_defect_img if outer_attempt == 1 else None,
            max_forged_tool_invocations=max_forged_tool_invocations,
            vdb_cloud_path=vdb_cloud_local,
        )
        win_script_p = Path(wc_metrics["winning_script_path"])
        if win_script_p.exists():
            outer_state["script"] = win_script_p.read_text(encoding="utf-8")
        outer_state["params"] = dict(wc_metrics.get("captain_params") or {})
        outer_state["history"].append({
            "outer_attempt": outer_attempt,
            "l5_feedback_received": l5_fb[:240],
            "metrics": wc_metrics,
            "previz_passes": wc_hist,
        })
        need_f = int(round(win_end * fps)) - int(round(win_start * fps))
        while len(frames_out) < need_f:
            frames_out.append(frames_out[-1])
        return frames_out[:need_f], wc_metrics

    t0 = time.time()
    run = run_strict_4stage_shot_pipeline(
        shot_id=shot_id,
        label=shot_label,
        project_id=project_id,
        timeline=tl_native,
        window_start_s=win_start,
        window_end_s=win_end,
        stage1_raw_mp4=s1_raw_mp4,
        stage2_vfx_fn=stg2_cloud_world_captain,
        vfx_node_owner="3d_set_world",
        vfx_title="Cloud L4 GPU Autonomous 3D World Captain (Self-Patched + Video Pre-Viz)",
        color_params_init={},
        vfx_params_init={},
        work_dir=work / "pipeline_run",
        settings=s,
        storage=st,
        gemini=gem,
        probe_rel_s=3.20,
        audio_source_mp4=ref_p,
        max_critic_passes=max_critic_passes,
        pass_threshold=pass_threshold,
        critic_sample_window_rel=(0.05, 13.80),
        film_context=film_ctx,
        use_thinking_colorist_l3=True,
        colorist_internal_passes=colorist_internal_passes,
    )

    s4_mp4 = work / "pipeline_run" / f"stage4_final_p{run.best_attempt}.mp4"
    fr4, _, _, _ = _read_video_frames(s4_mp4)
    f0_stats = measure_frame_tonal_stats(fr4[0]) if fr4 else {}
    f12_stats = measure_frame_tonal_stats(fr4[min(12, len(fr4) - 1)]) if fr4 else {}

    t_sp = time.time()
    # Read previous L2/L1 winner score BEFORE overwriting L2 so the L1 promotion gate knows whether
    # this run is strictly better than what is currently sitting in L1 Master (never downgrade L1, always upgrade!).
    from core.full_master_4layer import _SHOT_TO_SHOWDOWN_MAP
    from nodes.creative_edit.showdown import LadderService

    prev_l1_score = 0.0
    try:
        _target_sd = _SHOT_TO_SHOWDOWN_MAP.get(shot_id)
        if _target_sd:
            _prev_lad = LadderService(s, st).load(project_id)
            _sd = next((x for x in (_prev_lad.vfx_showdowns or []) if x.set_piece_id == _target_sd), None)
            if _sd and _sd.top3:
                _win = next((c for c in _sd.top3 if c.is_winner), _sd.top3[0])
                prev_l1_score = float(_win.critic_score or 0.0)
    except Exception:
        prev_l1_score = 0.0

    # ALWAYS publish P1..P3 contenders into Studio L2 Showdown even when L1 Master gate holds!
    sync_shot_contenders_to_l2_showdown(
        project_id=project_id,
        shot_id=shot_id,
        settings=s,
        storage=st,
        mark_active_attempt=run.best_attempt,
    )
    min_floor = float(job.get("min_splice_score", 4.0))
    should_promote_l1 = (run.final_score >= min_floor) and (run.final_score >= prev_l1_score or bool(job.get("force_promote_l1", False)))
    if should_promote_l1:
        new_master_uri = fast_resplice_shot_into_master(
            project_id=project_id,
            shot_id=shot_id,
            attempt=run.best_attempt,
            settings=s,
            storage=st,
        )
        print(
            f"[Cloud GPU Captain Worker L1 PROMOTED] Score {run.final_score}/10 >= prev_l1={prev_l1_score}/10 "
            f"(floor={min_floor}/10) -> spliced P{run.best_attempt} into L1 Master!",
            flush=True,
        )
    else:
        new_master_uri = None
        print(
            f"[Cloud GPU Captain Worker GATE] Score {run.final_score}/10 did NOT beat prev_l1={prev_l1_score}/10 "
            f"(floor={min_floor}/10) — NOT overwriting L1 Master (P1..P3 synced safely into Studio L2).",
            flush=True,
        )

    summary = {
        "project_id": project_id,
        "shot_id": shot_id,
        "elapsed_s": round(time.time() - t0, 1),
        "splice_elapsed_s": round(time.time() - t_sp, 1),
        "best_attempt": run.best_attempt,
        "final_score": run.final_score,
        "prev_l1_score": prev_l1_score,
        "score_trajectory": run.score_trajectory,
        "plateau_reason": run.plateau_reason,
        "bpm": film_ctx.bpm,
        "beat_timestamps_rel_s": film_ctx.beat_timestamps_rel_s[:24],
        "incoming_stats": film_ctx.incoming_stats,
        "outro_frame0_stats": f0_stats,
        "outro_frame12_stats": f12_stats,
        "new_master_uri": new_master_uri,
        "critic_attempts": [a.model_dump(mode="json") for a in run.critic_loop],
        "world_captain_outer_history": outer_state["history"],
    }

    result_key = str(job.get("result_gcs_key", f"jobs/results/{shot_id}_cloud_run_result.json"))
    st.put_json(summary, s.bucket_proxies, result_key)

    # Auto-refresh participating Captains' Pipeline cards with THIS real run's Blind Critic score & verdict!
    record_studio_activity(
        settings=s,
        storage=st,
        phase="Post-Run · Captain & PM Debriefs",
        message=f"Syncing Studio L2 contenders (best P{run.best_attempt}: {run.final_score}/10) & refreshing all Captain + Studio PM cards...",
        status="running",
        node_id="studio_pm",
    )
    try:
        from core.department_audit import refresh_post_run_debriefs

        refresh_post_run_debriefs(
            project_id=project_id,
            shot_id=shot_id,
            run_summary=summary,
            settings=s,
            storage=st,
            gemini=gem,
        )
    except Exception as deb_exc:
        print(f"[Cloud GPU Captain Worker] Post-run debrief refresh warning: {deb_exc}", flush=True)
    record_studio_activity(
        settings=s,
        storage=st,
        phase="Sprint Complete",
        message=(
            f"Finished in {summary['elapsed_s']}s · Blind Critic best P{run.best_attempt} ({run.final_score}/10) "
            + ("— promoted to L1 Master & Studio L2!" if new_master_uri else "— synced to Studio L2 contenders (L1 Master protected).")
        ),
        status="succeeded",
        node_id="",
    )
    print(
        f"[Cloud GPU Captain Worker DONE in {summary['elapsed_s']}s] "
        f"trajectory={run.score_trajectory} best=P{run.best_attempt} ({run.final_score}/10) "
        f"| incoming_p75={film_ctx.incoming_stats.get('p75')} f0_p75={f0_stats.get('p75')} "
        f"| incoming_p98={film_ctx.incoming_stats.get('p98')} f0_p98={f0_stats.get('p98')} "
        f"| result=gs://{s.bucket_proxies}/{result_key}",
        flush=True,
    )
    return summary


def main() -> None:
    if os.environ.get("OCC_PROVING_GROUND_MODE", "").strip().lower() in ("1", "true", "yes"):
        from core.studio_proving_ground import run_studio_proving_ground

        run_studio_proving_ground()
        return
    training_uri = os.environ.get("OCC_TRAINING_JOB_URI", "").strip()
    if training_uri:
        from nodes.vfx_foundry.cloud_training_worker import run_cloud_training_job

        run_cloud_training_job(training_uri)
        return
    job_uri = os.environ.get("OCC_CAPTAIN_JOB_URI", "").strip()
    if not job_uri:
        raise SystemExit("OCC_CAPTAIN_JOB_URI env var is required.")
    run_cloud_captain_job(job_uri)


if __name__ == "__main__":
    main()
