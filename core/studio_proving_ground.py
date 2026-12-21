"""Captain-Driven Studio Proving Ground Engine (`core/studio_proving_ground.py`).

Repeatable, expandable quiz & proof engine running 100% on GCP Cloud Run NVIDIA L4 GPU (`0%` local load):
  1. Ensures the permanent GCS Workshop Vault (`studio_workshop/manifest.json`: Disney OpenVDB clouds,
     ASWF smoke/fire VDBs, Poly Haven CC0 Night HDRIs & PBR textures) is stocked and materialized locally.
  2. Hands every challenge in the active Challenge Suite (`core/proving_ground_suites.py`) DIRECTLY to the
     responsible Captain's OWN production `run_proving_challenge(...)` module — ZERO hardcoded fake renders!
  3. Hands EVERY Captain's actual submission (proof image + Captain notes + metrics) to the In-Context Blind
     Critic (Gemini Vision) to grade independently (`critic_score / 10`, `PASS / FAIL`, honest 1-line critique).
  4. Saves the complete graded Submissions Board + proof images to GCS (`studio/proving_ground_latest.json`)
     for `Pipeline → Workshop Proving Ground`.
"""

from __future__ import annotations

import importlib
import json
import os
import re
import subprocess
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from core.config import OCCSettings
from core.gemini_client import GeminiRouter
from core.proving_ground_suites import CHALLENGE_SUITE_1
from core.storage import StorageBackend, build_storage

WORKSHOP_PREFIX = "studio_workshop"
PROVING_RESULT_KEY = "studio/proving_ground_latest.json"

CAPTAIN_RUNNER_MODULES: dict[str, str] = {
    "3d_set_world": "nodes.world_3d.proving_runner",
    "color_grade": "nodes.color_grade.proving_runner",
    "set_matte": "nodes.set_matte.proving_runner",
    "vfx_foundry": "nodes.vfx_foundry.matte_grid",
    "captions": "nodes.captions.proving_runner",
    "sync_audio": "nodes.sync_audio.proving_runner",
    "base_take": "nodes.base_take.proving_runner",
    "creative_edit": "nodes.creative_edit.proving_runner",
    "catalog_manager": "nodes.catalog_manager.proving_runner",
    "final_composite": "nodes.final_composite.proving_runner",
}


def _download_file(url: str, dest: Path, timeout: int = 120) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "OCC-Studio-Workshop/1.0"}
    with requests.get(url, headers=headers, stream=True, timeout=timeout, allow_redirects=True) as r:
        r.raise_for_status()
        with dest.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
    return dest


def stock_studio_workshop_vault(settings: OCCSettings, storage: StorageBackend) -> dict[str, Any]:
    """Idempotently ensure real CC0 OpenVDB clouds/smoke/fire + Poly Haven Night HDRIs & PBRs exist in GCS."""
    bucket = settings.bucket_proxies
    manifest_key = f"{WORKSHOP_PREFIX}/manifest.json"
    manifest: dict[str, Any] = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "vdbs": {},
        "hdris": {},
        "pbr_materials": {},
        "errors": [],
    }
    if storage.exists(bucket, manifest_key):
        try:
            old = storage.get_json(bucket, manifest_key)
            for k in ("vdbs", "hdris", "pbr_materials"):
                if isinstance(old.get(k), dict):
                    manifest[k].update(old[k])
        except Exception:
            pass

    work = Path(tempfile.mkdtemp(prefix="occ_workshop_stock_"))

    # 1. Official Walt Disney Animation Studios Production Volumetric Cloud OpenVDB
    disney_targets = {
        "wdas_cloud_quarter": f"{WORKSHOP_PREFIX}/vdb/wdas_cloud_quarter.vdb",
        "wdas_cloud_eighth": f"{WORKSHOP_PREFIX}/vdb/wdas_cloud_eighth.vdb",
    }
    if not all(storage.exists(bucket, k) for k in disney_targets.values()):
        try:
            zpath = _download_file("https://assets.disneyanimation.com/wdas_cloud.zip", work / "wdas_cloud.zip", timeout=240)
            with zipfile.ZipFile(zpath) as zf:
                for member in zf.namelist():
                    base = Path(member).name
                    for tag, gkey in disney_targets.items():
                        if base == f"{tag}.vdb":
                            out_p = work / base
                            with zf.open(member) as src, out_p.open("wb") as dst:
                                dst.write(src.read())
                            uri = storage.upload_file(out_p, bucket, gkey)
                            manifest["vdbs"][tag] = {"uri": uri, "bytes": out_p.stat().st_size, "source": "WDAS CC0 Cloud"}
        except Exception as exc:
            manifest["errors"].append(f"disney_cloud: {exc}")
    else:
        for tag, gkey in disney_targets.items():
            manifest["vdbs"].setdefault(tag, {"uri": storage.uri_for(bucket, gkey), "source": "WDAS CC0 Cloud"})

    # 2. Official ASWF OpenVDB Smoke & Fire Volumetrics
    aswf_files = {
        "aswf_smoke": "https://media.githubusercontent.com/media/AcademySoftwareFoundation/openvdb-website/master/download/models/smoke.vdb",
        "aswf_smoke2": "https://media.githubusercontent.com/media/AcademySoftwareFoundation/openvdb-website/master/download/models/smoke2.vdb",
        "aswf_fire": "https://media.githubusercontent.com/media/AcademySoftwareFoundation/openvdb-website/master/download/models/fire.vdb",
    }
    for tag, url in aswf_files.items():
        gkey = f"{WORKSHOP_PREFIX}/vdb/{tag}.vdb"
        if storage.exists(bucket, gkey):
            manifest["vdbs"].setdefault(tag, {"uri": storage.uri_for(bucket, gkey), "source": "ASWF OpenVDB"})
            continue
        try:
            lp = _download_file(url, work / f"{tag}.vdb", timeout=120)
            uri = storage.upload_file(lp, bucket, gkey)
            manifest["vdbs"][tag] = {"uri": uri, "bytes": lp.stat().st_size, "source": "ASWF OpenVDB"}
        except Exception as exc:
            manifest["errors"].append(f"{tag}: {exc}")

    # 3. Poly Haven CC0 Night HDRIs (2K EXR)
    headers = {"User-Agent": "OCC-Studio-Workshop/1.0"}
    for hdri_id in ("blaubeuren_night", "blaubeuren_church_square", "clarens_night_01"):
        gkey = f"{WORKSHOP_PREFIX}/polyhaven/hdris/{hdri_id}_2k.exr"
        if storage.exists(bucket, gkey):
            manifest["hdris"].setdefault(hdri_id, {"uri": storage.uri_for(bucket, gkey), "source": "Poly Haven CC0"})
            continue
        try:
            meta = requests.get(f"https://api.polyhaven.com/files/{hdri_id}", headers=headers, timeout=20).json()
            exr_url = meta["hdri"]["2k"]["exr"]["url"]
            lp = _download_file(exr_url, work / f"{hdri_id}_2k.exr", timeout=120)
            uri = storage.upload_file(lp, bucket, gkey)
            manifest["hdris"][hdri_id] = {"uri": uri, "bytes": lp.stat().st_size, "source": "Poly Haven CC0"}
        except Exception as exc:
            manifest["errors"].append(f"hdri_{hdri_id}: {exc}")

    # 4. Poly Haven CC0 PBR Materials (Brick Wall & Wet Asphalt)
    for mat_id in ("brick_4", "asphalt_01"):
        existing_maps = manifest["pbr_materials"].get(mat_id) or {}
        if existing_maps.get("diffuse") and existing_maps.get("roughness"):
            continue
        try:
            meta = requests.get(f"https://api.polyhaven.com/files/{mat_id}", headers=headers, timeout=20).json()
            maps_out: dict[str, str] = {}
            for mtype, api_keys in (
                ("diffuse", ("Diffuse", "diff", "col")),
                ("roughness", ("Rough", "rough")),
                ("normal", ("nor_gl", "Normal")),
            ):
                chosen_k = next((k for k in api_keys if k in meta), None)
                if not chosen_k:
                    continue
                res_dict = meta[chosen_k].get("2k") or meta[chosen_k].get("1k") or {}
                fmt_dict = res_dict.get("jpg") or res_dict.get("png") or {}
                url = fmt_dict.get("url")
                if not url:
                    continue
                ext = Path(url.split("?")[0]).suffix or ".jpg"
                gkey = f"{WORKSHOP_PREFIX}/polyhaven/pbr/{mat_id}/{mtype}_2k{ext}"
                if not storage.exists(bucket, gkey):
                    lp = _download_file(url, work / f"{mat_id}_{mtype}{ext}", timeout=90)
                    uri = storage.upload_file(lp, bucket, gkey)
                else:
                    uri = storage.uri_for(bucket, gkey)
                maps_out[mtype] = uri
            if maps_out:
                manifest["pbr_materials"][mat_id] = maps_out
        except Exception as exc:
            manifest["errors"].append(f"pbr_{mat_id}: {exc}")

    storage.put_json(manifest, bucket, manifest_key)
    return manifest


def _grade_submission_with_blind_critic(
    *,
    challenge: dict[str, Any],
    proof_image: Path | None,
    captain_notes: str,
    metrics: dict[str, Any],
    gemini: GeminiRouter,
) -> tuple[float, bool, str]:
    """Have the In-Context Blind Critic independently watch the Captain's actual submission and score it honestly."""
    if not proof_image or not proof_image.exists():
        return 0.0, False, "Submission failed: Captain produced no visual proof artifact."
    prompt = (
        "You are the **In-Context Blind Critic** grading a Department Captain's Proving Ground quiz submission.\n"
        f"DEPARTMENT: `{challenge['node_id']}`\n"
        f"CHALLENGE TITLE: {challenge['title']}\n"
        f"CHALLENGE BRIEF: {challenge['brief']}\n"
        f"PASS CRITERIA: {challenge['pass_criteria']}\n"
        f"CAPTAIN'S SUBMISSION NOTES: {captain_notes[:500]}\n"
        f"MEASURED METRICS: {json.dumps(metrics, default=str)[:500]}\n\n"
        "Inspect the submitted proof image strictly as a ruthless Hollywood Director / Technical Supervisor:\n"
        "- Did the Captain ACTUALLY fulfill the brief with cinema-grade craft (NOT black/blank, NOT broken, NOT amateurish)?\n"
        "- Score honestly 0.0 to 10.0 (`passed: true` ONLY if score >= 6.5 and the core challenge genuinely succeeded).\n"
        "- Give a crisp, blunt 1-2 sentence verdict telling Director Alex what works and what still needs work.\n"
        "Return ONLY valid JSON:\n"
        '{"score": 7.5, "passed": true, "verdict": "..."}'
    )
    try:
        raw = gemini.generate_with_media(prompt=prompt, media_paths=[proof_image], tier="pro", temperature=0.15)
        m = re.search(r"\{[\s\S]*\}", raw or "")
        data = json.loads(m.group(0)) if m else {}
        sc = max(0.0, min(10.0, float(data.get("score", 0.0))))
        passed = bool(data.get("passed", sc >= 6.5)) and sc >= 6.0
        verdict = str(data.get("verdict") or "Graded by Blind Critic.").strip()
        return round(sc, 1), passed, verdict
    except Exception as exc:
        return 5.0, False, f"Blind Critic grading error: {exc}"


def run_studio_proving_ground(
    settings: OCCSettings | None = None,
    suite: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run the Captain-Driven Studio Proving Ground on Cloud Run L4 GPU and grade every Captain's submission."""
    s = settings or OCCSettings()
    st = build_storage(s)
    gem = GeminiRouter(s)
    cache = s.workspace_dir.resolve() / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="occ_captain_proving_"))

    t_all = time.time()
    print("=== [CAPTAIN PROVING GROUND] PHASE 1: MATERIALIZING WORKSHOP VAULT ===", flush=True)
    manifest = stock_studio_workshop_vault(s, st)

    # Materialize all Workshop Vault assets into clean local Paths for the Captains
    workshop_assets: dict[str, Any] = {"vdbs": {}, "hdris": {}, "pbr_materials": {}}
    for tag, info in (manifest.get("vdbs") or {}).items():
        if info.get("uri"):
            workshop_assets["vdbs"][tag] = st.materialize_uri(info["uri"], cache)
    for tag, info in (manifest.get("hdris") or {}).items():
        if info.get("uri"):
            workshop_assets["hdris"][tag] = st.materialize_uri(info["uri"], cache)
    for mat_id, maps in (manifest.get("pbr_materials") or {}).items():
        workshop_assets["pbr_materials"][mat_id] = {
            mtype: st.materialize_uri(uri, cache) for mtype, uri in maps.items() if uri
        }

    # Materialize authentic Tex footage + track audio for real-world department challenges
    sample_frame_p = work / "tex_sample_frame.jpg"
    sample_audio_p = work / "song_10s.wav"
    sample_video_p: Path | None = None
    sample_perf_video_p: Path | None = None
    blazeface_model_p: Path | None = None
    try:
        raw_k = "creative_edit/little_history_reel_3/lineage/proof_242_outro_sky/stage1_raw.mp4"
        if st.exists(s.bucket_proxies, raw_k):
            sample_video_p = st.materialize_uri(st.uri_for(s.bucket_proxies, raw_k), cache)
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", str(sample_video_p), "-vframes", "1", str(sample_frame_p)],
                check=True,
            )
        perf_k = "creative_edit/little_history_reel_3/lineage/proof_110_bullet_shatter/stage1_raw.mp4"
        if st.exists(s.bucket_proxies, perf_k):
            sample_perf_video_p = st.materialize_uri(st.uri_for(s.bucket_proxies, perf_k), cache)
        master_k = "creative_edit/little_history_reel_3/lineage/full_301_master/full_301_layer4_final_master.mp4"
        if st.exists(s.bucket_proxies, master_k):
            master_loc = st.materialize_uri(st.uri_for(s.bucket_proxies, master_k), cache)
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-ss", "20", "-t", "10", "-i", str(master_loc), "-vn", "-ar", "44100", "-ac", "2", str(sample_audio_p)],
                check=True,
            )
        # Ensure MediaPipe BlazeFace Tasks model is cached in GCS Workshop Vault
        bf_key = f"{WORKSHOP_PREFIX}/models/blaze_face_short_range.tflite"
        if not st.exists(s.bucket_proxies, bf_key):
            lp_bf = _download_file(
                "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
                work / "blaze_face_short_range.tflite",
                timeout=60,
            )
            st.upload_file(lp_bf, s.bucket_proxies, bf_key)
        blazeface_model_p = st.materialize_uri(st.uri_for(s.bucket_proxies, bf_key), cache)
    except Exception as exc:
        print(f"  [PROVING GROUND WARN] sample media prep: {exc}", flush=True)

    workshop_assets["sample_frame"] = sample_frame_p
    workshop_assets["sample_video"] = sample_video_p
    workshop_assets["sample_performance_video"] = sample_perf_video_p or sample_video_p
    workshop_assets["sample_audio"] = sample_audio_p
    workshop_assets["blazeface_model"] = blazeface_model_p

    active_suite = suite or CHALLENGE_SUITE_1
    only_failed = os.environ.get("OCC_PROVING_ONLY_FAILED", "").strip().lower() in ("1", "true", "yes")
    prev_by_id: dict[str, dict[str, Any]] = {}
    if only_failed and st.exists(s.bucket_proxies, PROVING_RESULT_KEY):
        try:
            prev_rep = st.get_json(s.bucket_proxies, PROVING_RESULT_KEY)
            for pt in prev_rep.get("tests") or []:
                if pt.get("test_id") and pt.get("status") == "passed":
                    prev_by_id[str(pt["test_id"])] = pt
        except Exception:
            pass

    results: list[dict[str, Any]] = []
    print(f"=== [CAPTAIN PROVING GROUND] PHASE 2: DISPATCHING {len(active_suite)} CAPTAIN CHALLENGES (skipping {len(prev_by_id)} already passed) ===", flush=True)

    for ch in active_suite:
        cid = ch["challenge_id"]
        if cid in prev_by_id:
            results.append(prev_by_id[cid])
            print(f"  [KEPT PASS] {ch['node_id']}/{cid} ({prev_by_id[cid].get('critic_score')}/10)", flush=True)
            continue
        nid = ch["node_id"]
        title = ch["title"]
        mod_name = CAPTAIN_RUNNER_MODULES.get(nid)
        ch_dir = work / cid
        ch_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        print(f"  -> Dispatching [{nid}] '{title}' ({cid})...", flush=True)
        try:
            if not mod_name:
                raise RuntimeError(f"No proving runner registered for Captain '{nid}'")
            mod = importlib.import_module(mod_name)
            fn = getattr(mod, "run_proving_challenge", None)
            if fn is None:
                raise RuntimeError(f"{mod_name} does not expose run_proving_challenge")
            sub = fn(challenge=ch, work_dir=ch_dir, workshop_assets=workshop_assets, gemini=gem)
            elapsed = round(time.time() - t0, 2)
            proof_str = sub.get("proof_image") if isinstance(sub, dict) else None
            proof_p = Path(proof_str) if proof_str else None
            captain_notes = str((sub or {}).get("captain_notes") or "Submitted by Captain.")
            metrics = (sub or {}).get("metrics") or {}

            critic_score, critic_passed, critic_verdict = _grade_submission_with_blind_critic(
                challenge=ch,
                proof_image=proof_p,
                captain_notes=captain_notes,
                metrics=metrics,
                gemini=gem,
            )
            proof_uri = None
            if proof_p and proof_p.exists():
                ext = proof_p.suffix or ".png"
                gkey = f"{WORKSHOP_PREFIX}/proving_ground/{cid}{ext}"
                proof_uri = st.upload_file(proof_p, s.bucket_proxies, gkey)

            rec = {
                "test_id": cid,
                "suite": ch.get("suite", "Suite #1"),
                "node_id": nid,
                "title": title,
                "brief": ch["brief"],
                "status": "passed" if critic_passed else "failed",
                "elapsed_s": elapsed,
                "captain_notes": captain_notes[:500],
                "critic_score": critic_score,
                "critic_verdict": critic_verdict,
                "details": f"Blind Critic {critic_score}/10 — {critic_verdict}",
                "metrics": metrics,
                "proof_uri": proof_uri,
                "tested_at": datetime.now(timezone.utc).isoformat(),
            }
            results.append(rec)
            print(
                f"  [{'PASS' if critic_passed else 'FAIL'}] {nid}/{cid} ({elapsed:.1f}s) "
                f"| Blind Critic={critic_score}/10 | {critic_verdict[:140]}",
                flush=True,
            )
        except Exception as exc:
            elapsed = round(time.time() - t0, 2)
            rec = {
                "test_id": cid,
                "suite": ch.get("suite", "Suite #1"),
                "node_id": nid,
                "title": title,
                "brief": ch["brief"],
                "status": "failed",
                "elapsed_s": elapsed,
                "captain_notes": "",
                "critic_score": 0.0,
                "critic_verdict": f"Captain execution failed: {exc}",
                "details": f"Execution error: {exc}",
                "metrics": {},
                "proof_uri": None,
                "tested_at": datetime.now(timezone.utc).isoformat(),
            }
            results.append(rec)
            print(f"  [ERROR] {nid}/{cid} ({elapsed:.1f}s): {exc}", flush=True)

    passed_n = sum(1 for r in results if r["status"] == "passed")
    avg_sc = round(sum(float(r.get("critic_score") or 0.0) for r in results) / max(1, len(results)), 1)
    report = {
        "suite_name": "Suite #1 · Core Hollywood 2024 Readiness (Captain-Submitted & Blind-Critic Graded)",
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.time() - t_all, 1),
        "passed_count": passed_n,
        "total_count": len(results),
        "avg_critic_score": avg_sc,
        "workshop_manifest": manifest,
        "tests": results,
    }
    st.put_json(report, s.bucket_proxies, PROVING_RESULT_KEY)
    print(
        f"=== [CAPTAIN PROVING GROUND DONE] {passed_n}/{len(results)} PASSED | avg Blind Critic={avg_sc}/10 in {report['elapsed_s']}s ===",
        flush=True,
    )
    return report
