"""Layer-Squad Training Room & Mastered Effects Catalog (`core/training_room.py`).

Enables Director Alex & Tex to train AI Layer Squads interactively BEFORE full-video production:
  1. Ingest ANY reference:
       - Single OR batch (up to 40!) YouTube / Instagram Reels / TikTok / X URLs via `yt-dlp`
         with optional local browser cookies (`--cookies-from-browser chrome|safari|brave|firefox`)
         so logged-in Instagram/TikTok/X links pull hands-free with ZERO manual downloading!
       - Uploaded `.mp4` / `.mov` / phone-at-TV clip / screenshot `.jpg` / `.png`.
       - Pure spoken/typed Film/TV/Music-Video scene description ("Season 2 Ep 4 of The Wire...").
  2. Reference Breakdown ("Watch this & tell me everything you see"):
       - Gemini 2.5 Pro Video/Image Vision extracts every distinct effect/transition with exact
         timestamps (`start_s`..`end_s`), required Layer-2 Captains (`set_matte`, `3d_set_world`,
         `vfx_foundry`), footage needs, and how Hollywood 2024 physically pulled it off — slicing
         each detected effect into a clean playable 3–6s reference clip in GCS.
  3. Layer-Squad Practice Loop (Cloud Run NVIDIA L4 GPU, 0% local render CPU/GPU):
       - Squad reads the Footage Catalog itself to choose 1–3 matching Tex/B-roll clips (logging
         a Standup Peer Handoff to `catalog_manager` automatically if missing tags slowed it down!).
       - Writes an AST-validated Python effect recipe using strict lane helpers (`set_matte` BiRefNet
         matting, `3d_set_world` Blender Cycles, `vfx_foundry` compositing).
       - Renders a fast 3–5s practice demo on Cloud Run L4 GPU (`~45–90s`) for side-by-side review.
  4. Silent Fly-on-the-Wall Blind Critic + Graduate to Permanent Mastered Effects Catalog:
       - No critic scores or panic interrupts in Training Room; spoken Director feedback and
         graduation calls silently distill taste notes into `final_composite`'s passive taste memory.
       - Graduating an effect locks the reusable recipe, demo, reference slice, and taste notes
         permanently into `studio_training/mastered_effects/` for future projects!
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import requests
from pydantic import BaseModel, Field

from core.config import OCCSettings
from core.constitution import (
    DepartmentProfileStore,
    DirectorFeedbackItem,
    PeerHandoffRequest,
    format_constitution_for_prompt,
)
from core.gemini_client import GeminiRouter
from core.schemas import FootageCatalogItem
from core.storage import StorageBackend
from core.studio_activity import record_studio_activity

GCP_ACCOUNT = os.environ.get("OCC_GCP_ACCOUNT", "96apowell@gmail.com")
GCP_PROJECT = os.environ.get("OCC_GCP_PROJECT", "occ-ai-517417")
GPU_JOB_NAME = os.environ.get("OCC_GPU_JOB_NAME", "occ-ai-gpu-worker")
GPU_JOB_REGION = os.environ.get("OCC_GPU_JOB_REGION", "europe-west4")

TRAINING_INDEX_KEY = "studio_training/state.json"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _short_id(prefix: str, seed: str) -> str:
    h = hashlib.sha1(f"{seed}:{_now_iso()}".encode("utf-8")).hexdigest()[:8]
    return f"{prefix}_{h}"


def _extract_json(raw: str) -> dict[str, Any]:
    s = (raw or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    m = re.search(r"\{[\s\S]*\}", s)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}


class DetectedEffect(BaseModel):
    effect_id: str
    name: str
    start_s: float = 0.0
    end_s: float = 4.0
    summary: str = ""
    how_hollywood_built_it: str = ""
    required_captains: list[str] = Field(default_factory=lambda: ["vfx_foundry"])
    footage_needed: str = "1–2 real Tex / B-roll clips"
    difficulty: Literal["starter", "intermediate", "advanced"] = "intermediate"
    slice_video_uri: str = ""


class TrainingReference(BaseModel):
    ref_id: str
    source_kind: Literal["url", "upload", "scene_description"] = "url"
    source_url: str = ""
    title: str = ""
    raw_description: str = ""
    video_uri: str = ""
    media_kind: Literal["video", "image", "text"] = "video"
    duration_s: float = 0.0
    effects: list[DetectedEffect] = Field(default_factory=list)
    created_at: str = Field(default_factory=_now_iso)


class TrainingPracticeAttempt(BaseModel):
    attempt_num: int
    status: Literal["queued", "running", "completed", "failed"] = "queued"
    progress_pct: int = 0
    stage_label: str = ""
    execution_name: str = ""
    lane_split: dict[str, str] = Field(default_factory=dict)
    python_recipe_code: str = ""
    captain_notes: str = ""
    output_video_uri: str = ""
    error_message: str = ""
    director_feedback: str = ""
    elapsed_s: float = 0.0
    created_at: str = Field(default_factory=_now_iso)
    updated_at: str = Field(default_factory=_now_iso)


class TrainingSession(BaseModel):
    session_id: str
    layer_id: Literal["layer2_vfx", "layer1_assembly", "layer3_color", "layer4_captions"] = "layer2_vfx"
    ref_id: str = ""
    effect_id: str = ""
    effect_name: str = ""
    effect_brief: str = ""
    reference_slice_uri: str = ""
    required_captains: list[str] = Field(default_factory=lambda: ["vfx_foundry"])
    selected_clip_ids: list[str] = Field(default_factory=list)
    selected_clip_labels: list[str] = Field(default_factory=list)
    selected_clip_uris: list[str] = Field(default_factory=list)
    catalog_gap_note: str = ""
    attempts: list[TrainingPracticeAttempt] = Field(default_factory=list)
    status: Literal["planning", "rendering", "review", "graduated", "parked_for_upgrade"] = "planning"
    pipeline_sync_receipts: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=_now_iso)
    updated_at: str = Field(default_factory=_now_iso)


class MasteredEffectCatalogItem(BaseModel):
    catalog_effect_id: str
    name: str
    layer_id: str = "layer2_vfx"
    category: str = "vfx"
    summary: str = ""
    how_hollywood_built_it: str = ""
    required_captains: list[str] = Field(default_factory=lambda: ["vfx_foundry"])
    clips_needed: str = ""
    reference_slice_uri: str = ""
    winning_demo_uri: str = ""
    reusable_python_code: str = ""
    taste_notes: list[str] = Field(default_factory=list)
    graduated_at: str = Field(default_factory=_now_iso)


class TrainingDiscussionMessage(BaseModel):
    msg_id: str
    role: Literal["director", "squad"]
    text: str
    ready_now: list[str] = Field(default_factory=list)
    needs_prep: list[str] = Field(default_factory=list)
    recommended_first_tests: list[str] = Field(default_factory=list)
    recommended_test_targets: list[dict[str, str]] = Field(default_factory=list)
    suggested_upgrades: list[dict[str, str]] = Field(default_factory=list)
    created_at: str = Field(default_factory=_now_iso)


class TrainingRoomState(BaseModel):
    references: list[TrainingReference] = Field(default_factory=list)
    sessions: list[TrainingSession] = Field(default_factory=list)
    mastered_effects: list[MasteredEffectCatalogItem] = Field(default_factory=list)
    discussion_history: list[TrainingDiscussionMessage] = Field(default_factory=list)
    updated_at: str = Field(default_factory=_now_iso)


_TRAINING_STATE_LOCK = threading.Lock()


def attempt_status_gcs_key(session_id: str, attempt_num: int) -> str:
    return f"studio_training/attempt_status/{session_id}_a{attempt_num}.json"


def _merge_attempt_overlays(state: TrainingRoomState, settings: OCCSettings, storage: StorageBackend) -> TrainingRoomState:
    """Merge race-free per-attempt status JSON files written by parallel Cloud Run L4 GPU workers."""
    changed = False
    for sess in state.sessions:
        if not sess.attempts:
            continue
        last = sess.attempts[-1]
        if sess.status != "rendering" and last.status not in ("queued", "running"):
            continue
        key = attempt_status_gcs_key(sess.session_id, last.attempt_num)
        try:
            if not storage.exists(settings.bucket_brain, key):
                continue
            ov = storage.get_json(settings.bucket_brain, key)
            if not isinstance(ov, dict):
                continue
            ov_status = str(ov.get("status") or last.status)
            ov_pct = int(ov.get("progress_pct") or last.progress_pct or 0)
            if ov_pct >= last.progress_pct or ov_status in ("completed", "failed"):
                last.status = ov_status  # type: ignore[assignment]
                last.progress_pct = ov_pct
                if ov.get("stage_label"):
                    last.stage_label = str(ov["stage_label"])
                if ov.get("elapsed_s") is not None:
                    last.elapsed_s = float(ov["elapsed_s"])
                if ov.get("output_video_uri"):
                    last.output_video_uri = str(ov["output_video_uri"])
                if ov.get("error_message"):
                    last.error_message = str(ov["error_message"])
                if ov.get("updated_at"):
                    last.updated_at = str(ov["updated_at"])
                if ov_status in ("completed", "failed"):
                    sess.status = "review"
                    sess.updated_at = last.updated_at
                    changed = True
        except Exception:
            continue
    if changed:
        try:
            with _TRAINING_STATE_LOCK:
                save_training_state(state, settings, storage)
        except Exception:
            pass
    return state


def load_training_state(settings: OCCSettings, storage: StorageBackend) -> TrainingRoomState:
    if not storage.exists(settings.bucket_brain, TRAINING_INDEX_KEY):
        return TrainingRoomState()
    try:
        raw = storage.get_json(settings.bucket_brain, TRAINING_INDEX_KEY)
        st = TrainingRoomState.model_validate(raw)
        return _merge_attempt_overlays(st, settings, storage)
    except Exception:
        return TrainingRoomState()


def save_training_state(state: TrainingRoomState, settings: OCCSettings, storage: StorageBackend) -> TrainingRoomState:
    state.updated_at = _now_iso()
    storage.put_json(state.model_dump(mode="json"), settings.bucket_brain, TRAINING_INDEX_KEY)
    return state


def _upsert_training_session(session: TrainingSession, settings: OCCSettings, storage: StorageBackend) -> TrainingRoomState:
    """Thread-safe upsert of a single TrainingSession so parallel batch launches never overwrite each other."""
    with _TRAINING_STATE_LOCK:
        st = load_training_state(settings, storage)
        idx = next((i for i, s in enumerate(st.sessions) if s.session_id == session.session_id), None)
        if idx is not None:
            st.sessions[idx] = session
        else:
            st.sessions.insert(0, session)
        return save_training_state(st, settings, storage)


def _probe_duration_s(media_path: Path) -> float:
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(media_path),
            ],
            text=True,
            timeout=10,
        ).strip()
        return round(max(0.0, float(out)), 2)
    except Exception:
        return 0.0


def _find_ytdlp() -> str:
    for cand in ("/opt/homebrew/bin/yt-dlp", "/usr/local/bin/yt-dlp", shutil.which("yt-dlp")):
        if cand and Path(cand).exists():
            return str(cand)
    raise RuntimeError("yt-dlp is not installed on this machine.")


def _is_pinterest_host(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return "pinterest." in host or host == "pin.it"


def _expand_pinterest_collection_urls(url: str) -> list[dict[str, str]] | None:
    """If `url` is a Pinterest profile (`/_pins/`, `/_saved/`, `/<user>/`) or board (`/<user>/<board>/`),
    expand it via Pinterest's official public RSS feed into individual `/pin/<id>/` items!
    Returns `None` if `url` is already a single `/pin/<id>/` or non-Pinterest URL.
    """
    if not _is_pinterest_host(url):
        return None
    parsed = urlparse(url)
    parts = [p for p in parsed.path.strip("/").split("/") if p]
    if not parts or parts[0].lower() == "pin" or (parsed.hostname or "").lower() == "pin.it":
        return None

    user = parts[0]
    if len(parts) == 1 or parts[1].lower() in ("_pins", "_saved", "_created", "pins"):
        rss_url = f"https://www.pinterest.com/{user}/feed.rss"
    else:
        board = parts[1]
        rss_url = f"https://www.pinterest.com/{user}/{board}.rss"

    resp = requests.get(rss_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
    if resp.status_code != 200 or "<rss" not in resp.text[:400].lower():
        raise RuntimeError(
            f"Pinterest board/profile RSS returned HTTP {resp.status_code} ({rss_url}). "
            "Make sure the profile or board is Public so the Training Room can read its pins."
        )

    root = ET.fromstring(resp.text)
    pins: list[dict[str, str]] = []
    for it in root.findall(".//item")[:25]:
        lnk = (it.findtext("link") or "").strip()
        title = (it.findtext("title") or "").strip()
        pub_date = (it.findtext("pubDate") or "").strip()
        desc = (it.findtext("description") or "").strip()
        m_img = re.search(r'src="([^"]+)"', desc)
        img_u = m_img.group(1) if m_img else ""
        if lnk:
            pins.append({"url": lnk, "rss_title": title, "fallback_img": img_u, "pub_date": pub_date})
    return pins


def _download_pinterest_pin(
    pin_url: str,
    out_dir: Path,
    fallback_img: str = "",
    rss_title: str = "",
    browser_cookies: str = "chrome",
) -> tuple[Path, str, Literal["video", "image"]]:
    """Download a single Pinterest Pin — supports BOTH Video Pins (MP4/HLS) AND full-res Image Pins!"""
    # Resolve pin.it short links first if needed
    resp = requests.get(pin_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20, allow_redirects=True)
    html = resp.text if resp.status_code == 200 else ""
    final_url = resp.url or pin_url

    title = rss_title.strip()
    for ld_raw in re.findall(r'<script[^>]*application/ld\+json[^>]*>(.*?)</script>', html, re.S):
        try:
            obj = json.loads(ld_raw)
            if isinstance(obj, dict):
                cand_t = str(obj.get("name") or obj.get("headline") or "").strip()
                if cand_t:
                    title = cand_t[:120]
                    break
        except Exception:
            continue

    # 1. Check for direct Pinterest video stream (MP4 or HLS m3u8) first
    mp4s = sorted(set(re.findall(r'https://v\d*\.pinimg\.com/[^"\'\\<>]+\.mp4', html)))
    m3u8s = sorted(set(re.findall(r'https://v\d*\.pinimg\.com/[^"\'\\<>]+\.m3u8', html)))
    if mp4s or m3u8s:
        vid_src = mp4s[0] if mp4s else m3u8s[0]
        out_mp4 = out_dir / "pin_video.mp4"
        proc = subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-i", vid_src,
                "-t", "180",
                "-vf", "scale='min(1280,iw)':-2",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
                str(out_mp4),
            ],
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        if proc.returncode == 0 and out_mp4.exists() and out_mp4.stat().st_size > 2048:
            return out_mp4, title or final_url, "video"

    # 2. Only try yt-dlp if the pin page has no direct originals image and mentions video (10x faster for image pins!)
    orig_imgs = sorted(set(re.findall(r'https://i\.pinimg\.com/originals/[^"\'\\<>]+\.(?:jpg|jpeg|png|webp)', html)))
    if "video" in html.lower() and not orig_imgs:
        try:
            vid_p, yt_title = _download_url_with_ytdlp(final_url, out_dir, browser_cookies="none")
            if vid_p.exists() and vid_p.stat().st_size > 2048:
                return vid_p, title or yt_title, "video"
        except Exception:
            pass

    # 3. Still Image Pin — grab highest-resolution `originals/` image cleanly!
    img_candidates: list[str] = list(orig_imgs)
    if fallback_img:
        img_candidates.append(re.sub(r'/\d+x/', '/originals/', fallback_img))
        img_candidates.append(re.sub(r'/\d+x/', '/736x/', fallback_img))
        img_candidates.append(fallback_img)

    for img_u in img_candidates:
        try:
            ir = requests.get(img_u, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
            if ir.status_code == 200 and len(ir.content) > 1024:
                ext = Path(urlparse(img_u).path).suffix.lower()
                if ext not in (".jpg", ".jpeg", ".png", ".webp"):
                    ext = ".jpg"
                out_img = out_dir / f"pin_image{ext}"
                out_img.write_bytes(ir.content)
                return out_img, title or final_url, "image"
        except Exception:
            continue

    raise RuntimeError(f"Could not extract video or image media from Pinterest pin ({pin_url}).")


def _download_url_with_ytdlp(url: str, out_dir: Path, browser_cookies: str = "chrome") -> tuple[Path, str]:
    """Download a reference video from YouTube, Instagram Reels, TikTok, or X via yt-dlp.
    Automatically tries browser session cookies first (when selected) so logged-in IG/TikTok/X links work!
    """
    ytdlp = _find_ytdlp()
    out_tpl = str(out_dir / "ref_video.%(ext)s")
    base_args = [
        ytdlp,
        "--no-playlist",
        "--merge-output-format",
        "mp4",
        "-f",
        "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720][ext=mp4]/b[height<=720]/best",
        "--max-filesize",
        "85M",
        "-o",
        out_tpl,
        "--print",
        "after_move:title",
    ]

    # ALWAYS try public cookie-free download FIRST so macOS Keychain NEVER pops up unnecessarily!
    attempts: list[list[str]] = [[*base_args, url]]
    bc = (browser_cookies or "").strip().lower()
    if bc and bc not in ("none", "off"):
        attempts.append([*base_args, "--cookies-from-browser", bc, url])

    last_err = ""
    title = ""
    for cmd in attempts:
        for f in out_dir.glob("ref_video.*"):
            f.unlink(missing_ok=True)
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
        found = sorted(out_dir.glob("ref_video.*"))
        if proc.returncode == 0 and found:
            lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
            title = lines[-1][:120] if lines else ""
            vid = found[0]
            # Normalize to clean 720p H.264 MP4 for universal browser & Gemini Video Vision playback
            norm_mp4 = out_dir / "ref_normalized.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-i", str(vid),
                    "-t", "240",
                    "-vf", "scale='min(1280,iw)':-2",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
                    str(norm_mp4),
                ],
                check=False,
                timeout=90,
            )
            if norm_mp4.exists() and norm_mp4.stat().st_size > 2048:
                return norm_mp4, title or url
            return vid, title or url
        last_err = (proc.stderr or proc.stdout or "yt-dlp failed").strip()

    raise RuntimeError(
        f"Could not pull reference URL ({url}). "
        + (
            "If this Instagram/TikTok/X link requires login, log into it once in your selected browser (Chrome/Safari/Brave) "
            "or drop a quick screen-recording MP4. "
        )
        + f"Details: {last_err[-280:]}"
    )


def _slice_reference_effect(src_mp4: Path, start_s: float, end_s: float, out_mp4: Path) -> Path | None:
    s = max(0.0, float(start_s))
    dur = max(1.5, min(8.0, float(end_s) - s if end_s > s else 4.0))
    proc = subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{s:.2f}",
            "-i", str(src_mp4),
            "-t", f"{dur:.2f}",
            "-vf", "scale='min(960,iw)':-2",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
            str(out_mp4),
        ],
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    if proc.returncode == 0 and out_mp4.exists() and out_mp4.stat().st_size > 1024:
        return out_mp4
    return None


def _analyze_reference_effects(
    *,
    media_path: Path | None,
    media_kind: Literal["video", "image", "text"],
    title: str,
    description: str,
    duration_s: float,
    gemini: GeminiRouter,
) -> tuple[str, list[DetectedEffect]]:
    """Have the Layer 2 Squad watch the reference video/image OR research a film/TV scene description
    and list every distinct visual effect/transition with exact timestamps and lane split!
    """
    if media_kind == "text":
        prompt = (
            "You are the **Layer 2 VFX & Cinema Squad** (`vfx_foundry`, `set_matte`, `3d_set_world`) at One Creed Collective.\n"
            f"{format_constitution_for_prompt()}\n\n"
            "Director Alex just described a scene/effect from a film, TV show, or music video he wants you to study and recreate on Tex's footage:\n"
            f'"""\n{description}\n"""\n\n'
            "Identify the 1 to 4 exact real-world cinematography / VFX / editorial techniques from that reference.\n"
            "For EACH effect, explain plainly how Hollywood 2024 physically builds it (NO generative AI unless truly impossible!), "
            "which Layer 2 Captains are needed (`vfx_foundry`, `set_matte`, `3d_set_world`), and what footage from our catalog is needed.\n"
            "Return ONLY valid JSON:\n"
            '{"title": "Short title for this reference", "effects": [{'
            '"name": "Crisp effect name", "start_s": 0.0, "end_s": 4.0, '
            '"summary": "Plain-English visual description of what happens on screen", '
            '"how_hollywood_built_it": "Concrete Hollywood 2024 physical/compositing/3D craft method", '
            '"required_captains": ["vfx_foundry"], '
            '"footage_needed": "e.g. 1 close-up Tex performance clip + 2 dark street B-rolls", '
            '"difficulty": "starter|intermediate|advanced"}]}'
        )
        raw = gemini.generate_with_media(prompt=prompt, media_paths=None, tier="pro", temperature=0.2)
    else:
        prompt = (
            "You are the **Layer 2 VFX & Cinema Squad** (`vfx_foundry`, `set_matte`, `3d_set_world`) in the Training Room.\n"
            f"{format_constitution_for_prompt()}\n\n"
            f"REFERENCE TITLE: {title} | DURATION: {duration_s:.1f}s\n"
            + (f"DIRECTOR NOTE: {description}\n" if description else "")
            + "\nWATCH THIS ENTIRE REFERENCE CAREFULLY AND TELL DIRECTOR ALEX EVERY DISTINCT VISUAL EFFECT, TRANSITION, "
            "SPLIT-SCREEN, MATTE CUTOUT, CAMERA TRICK, OR COMPOSITING TECHNIQUE YOU SEE!\n"
            "Rules:\n"
            "- List up to 8 distinct, memorable effects with ACCURATE `start_s` and `end_s` timestamps (each window 2–7s).\n"
            "- Be specific and accurate — prove to Alex & Tex that you can truly read what's happening in the edit.\n"
            "- Name ONLY the Layer 2 Captains genuinely needed for each effect: `set_matte` (only if performer rotoscope/cutout needed), "
            "`3d_set_world` (only if real 3D camera/geometry/environment needed), `vfx_foundry` (compositing/optical/2D-2.5D VFX).\n"
            "- State plainly what catalog clips are needed (e.g. '1 close-up Tex clip + 2 moody B-rolls').\n"
            "Return ONLY valid JSON:\n"
            '{"title": "Clean short title", "effects": [{'
            '"name": "Crisp effect name", "start_s": 2.5, "end_s": 6.0, '
            '"summary": "Exact visual description of what happens between start_s and end_s", '
            '"how_hollywood_built_it": "Concrete Hollywood 2024 craft breakdown (masks, motion blur, speed ramp, 3D rig, optical composite)", '
            '"required_captains": ["set_matte", "vfx_foundry"], '
            '"footage_needed": "1 close-up Tex clip + 2 B-roll clips", '
            '"difficulty": "starter|intermediate|advanced"}]}'
        )
        raw = gemini.generate_with_media(
            prompt=prompt,
            media_paths=[media_path] if media_path and media_path.exists() else None,
            tier="pro",
            temperature=0.15,
        )

    data = _extract_json(raw)
    clean_title = str(data.get("title") or title or "Training Reference").strip()[:100]
    effects: list[DetectedEffect] = []
    valid_caps = {"set_matte", "3d_set_world", "vfx_foundry"}
    for idx, item in enumerate(data.get("effects") or []):
        if not isinstance(item, dict) or not item.get("name"):
            continue
        req_caps = [str(c) for c in (item.get("required_captains") or []) if str(c) in valid_caps]
        if not req_caps:
            req_caps = ["vfx_foundry"]
        diff = str(item.get("difficulty") or "intermediate").lower()
        if diff not in ("starter", "intermediate", "advanced"):
            diff = "intermediate"
        s_t = max(0.0, float(item.get("start_s") or 0.0))
        e_t = float(item.get("end_s") or (s_t + 4.0))
        if duration_s > 0:
            s_t = min(s_t, max(0.0, duration_s - 1.0))
            e_t = min(duration_s, max(s_t + 1.5, e_t))
        effects.append(
            DetectedEffect(
                effect_id=_short_id(f"eff{idx + 1}", str(item.get("name"))),
                name=str(item.get("name")).strip(),
                start_s=round(s_t, 2),
                end_s=round(e_t, 2),
                summary=str(item.get("summary") or "").strip(),
                how_hollywood_built_it=str(item.get("how_hollywood_built_it") or "").strip(),
                required_captains=req_caps,
                footage_needed=str(item.get("footage_needed") or "1–2 real Tex / B-roll clips").strip(),
                difficulty=diff,  # type: ignore[arg-type]
            )
        )
    if not effects:
        effects.append(
            DetectedEffect(
                effect_id=_short_id("eff1", clean_title),
                name=clean_title,
                start_s=0.0,
                end_s=min(4.5, duration_s) if duration_s > 0 else 4.0,
                summary=description or "Primary visual effect from reference.",
                how_hollywood_built_it="Optical compositing / layered VFX on real camera footage.",
                required_captains=["vfx_foundry"],
                footage_needed="1–2 real Tex / B-roll clips",
            )
        )
    return clean_title, effects


def ingest_training_reference_urls(
    *,
    urls: list[str],
    browser_cookies: str,
    director_note: str,
    settings: OCCSettings,
    storage: StorageBackend,
    gemini: GeminiRouter,
) -> dict[str, Any]:
    """Ingest 1 to 40 YouTube / Instagram / TikTok / X / Pinterest (Profile, Board, or Pin) links,
    watch them (videos AND full-res image pins!), and extract every visual/editing effect!
    """
    raw_urls = [u.strip() for u in urls if u.strip().startswith("http")][:40]
    if not raw_urls:
        raise ValueError("Provide at least one valid URL (Pinterest board/pins, YouTube, Instagram, TikTok, or X).")

    state = load_training_state(settings, storage)
    existing_urls = {r.source_url.rstrip("/") for r in state.references if r.source_url}
    added: list[TrainingReference] = []
    skipped: list[str] = []
    errors: list[dict[str, str]] = []

    # Expand any Pinterest Profile (`/_pins/`) or Board URL into individual pin items automatically!
    work_items: list[dict[str, str]] = []
    for u in raw_urls:
        try:
            expanded = _expand_pinterest_collection_urls(u)
            if expanded is not None:
                if not expanded:
                    errors.append({"url": u, "error": "Pinterest board/profile feed had 0 public pins."})
                else:
                    for pin_item in expanded:
                        if pin_item["url"].rstrip("/") in existing_urls:
                            skipped.append(pin_item["url"])
                        else:
                            work_items.append(pin_item)
            else:
                work_items.append({"url": u, "rss_title": "", "fallback_img": ""})
        except Exception as exc:
            errors.append({"url": u, "error": str(exc)})

    work_items = work_items[:40]
    for idx, item in enumerate(work_items, start=1):
        url = item["url"]
        record_studio_activity(
            settings=settings,
            storage=storage,
            phase=f"Training Intake ({idx}/{len(work_items)})",
            message=f"Pulling & analyzing reference {idx}/{len(work_items)}: {url[:80]}",
            status="running",
            node_id="vfx_foundry",
            reset_events=(idx == 1),
        )
        try:
            with tempfile.TemporaryDirectory(prefix="occ_train_url_") as tmp_s:
                tmp = Path(tmp_s)
                media_kind: Literal["video", "image"] = "video"
                if _is_pinterest_host(url):
                    media_p, raw_title, media_kind = _download_pinterest_pin(
                        url,
                        tmp,
                        fallback_img=item.get("fallback_img", ""),
                        rss_title=item.get("rss_title", ""),
                        browser_cookies=browser_cookies,
                    )
                else:
                    media_p, raw_title = _download_url_with_ytdlp(url, tmp, browser_cookies=browser_cookies)

                ref_id = _short_id("ref", url)
                dur_s = _probe_duration_s(media_p) if media_kind == "video" else 0.0
                if media_kind == "video":
                    media_uri = storage.upload_file(media_p, settings.bucket_proxies, f"studio_training/refs/{ref_id}/source.mp4")
                else:
                    ext = media_p.suffix.lower() or ".jpg"
                    media_uri = storage.upload_file(media_p, settings.bucket_proxies, f"studio_training/refs/{ref_id}/source{ext}")

                # For long videos (>16MB), make a compact analysis copy for Gemini Vision
                analysis_p = media_p
                if media_kind == "video" and media_p.stat().st_size > 16 * 1024 * 1024:
                    small_p = tmp / "analysis_compact.mp4"
                    subprocess.run(
                        [
                            "ffmpeg", "-y", "-v", "error",
                            "-i", str(media_p),
                            "-t", "120",
                            "-vf", "scale=640:-2,fps=8",
                            "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-an",
                            str(small_p),
                        ],
                        check=False,
                        timeout=60,
                    )
                    if small_p.exists() and small_p.stat().st_size > 1024:
                        analysis_p = small_p

                clean_title, effects = _analyze_reference_effects(
                    media_path=analysis_p,
                    media_kind=media_kind,
                    title=raw_title,
                    description=director_note,
                    duration_s=dur_s,
                    gemini=gemini,
                )

                if media_kind == "video":
                    for eff in effects:
                        sl = _slice_reference_effect(media_p, eff.start_s, eff.end_s, tmp / f"{eff.effect_id}.mp4")
                        if sl is not None:
                            eff.slice_video_uri = storage.upload_file(
                                sl, settings.bucket_proxies, f"studio_training/refs/{ref_id}/{eff.effect_id}.mp4"
                            )
                else:
                    for eff in effects:
                        eff.slice_video_uri = media_uri

                ref = TrainingReference(
                    ref_id=ref_id,
                    source_kind="url",
                    source_url=url,
                    title=clean_title,
                    raw_description=director_note,
                    video_uri=media_uri,
                    media_kind=media_kind,
                    duration_s=dur_s,
                    effects=effects,
                )
                state.references.insert(0, ref)
                state.references = state.references[:80]
                existing_urls.add(url.rstrip("/"))
                added.append(ref)
                # Save incrementally after EVERY pin/link so references pop live into the UI immediately!
                save_training_state(state, settings, storage)
        except Exception as exc:
            errors.append({"url": url, "error": str(exc)})

    state.references = state.references[:80]
    save_training_state(state, settings, storage)
    record_studio_activity(
        settings=settings,
        storage=storage,
        phase="Training Intake Complete",
        message=(
            f"Analyzed {len(added)} reference(s) ({sum(len(r.effects) for r in added)} effects extracted"
            + (f", {len(skipped)} already ingested" if skipped else "")
            + (f", {len(errors)} failed" if errors else "")
            + ")."
        ),
        status="succeeded" if (added or skipped) else "failed",
        node_id="vfx_foundry",
    )
    return {
        "added": [r.model_dump(mode="json") for r in added],
        "skipped_count": len(skipped),
        "errors": errors,
        "state": state.model_dump(mode="json"),
    }


def start_training_url_batch_bg(
    *,
    urls: list[str],
    browser_cookies: str,
    director_note: str,
    settings: OCCSettings,
    storage: StorageBackend,
    gemini: GeminiRouter,
) -> dict[str, Any]:
    """Start multi-link / Pinterest board ingestion in a background thread so 25–40 link batches
    NEVER hit Next.js's 5-minute proxy timeout, while streaming live per-pin updates into the UI!
    """
    import threading

    raw_urls = [u.strip() for u in urls if u.strip().startswith("http")][:40]
    if not raw_urls:
        raise ValueError("Provide at least one valid URL (Pinterest board/pins, YouTube, Instagram, TikTok, or X).")

    state = load_training_state(settings, storage)
    existing_urls = {r.source_url.rstrip("/") for r in state.references if r.source_url}

    # Quick pre-check to count pins and detect Pinterest's 25-pin RSS ceiling up front!
    queued_count = 0
    skipped_count = 0
    rss_warnings: list[str] = []
    for u in raw_urls:
        try:
            expanded = _expand_pinterest_collection_urls(u)
            if expanded is not None:
                if len(expanded) >= 25:
                    oldest_dt = expanded[-1].get("pub_date") or "unknown time"
                    rss_warnings.append(
                        f"Pinterest RSS returned its max 25 newest pins (oldest: {oldest_dt}). "
                        "Any pins saved earlier aren't in the RSS window — split into public boards of <=25 pins to capture older ones."
                    )
                for p in expanded:
                    if p["url"].rstrip("/") in existing_urls:
                        skipped_count += 1
                    else:
                        queued_count += 1
            else:
                queued_count += 1
        except Exception:
            queued_count += 1

    # Single link runs synchronously (~15s); multi-link / board runs in background thread (zero proxy timeout!)
    if queued_count <= 1:
        res = ingest_training_reference_urls(
            urls=raw_urls,
            browser_cookies=browser_cookies,
            director_note=director_note,
            settings=settings,
            storage=storage,
            gemini=gemini,
        )
        res["started"] = False
        res["rss_cap_warning"] = " ".join(rss_warnings)
        return res

    record_studio_activity(
        settings=settings,
        storage=storage,
        phase=f"Training Intake (0/{queued_count})",
        message=f"Queued {queued_count} new reference(s) ({skipped_count} already ingested) — pins will appear live one by one!",
        status="running",
        node_id="vfx_foundry",
        reset_events=True,
    )

    def _worker() -> None:
        try:
            ingest_training_reference_urls(
                urls=raw_urls,
                browser_cookies=browser_cookies,
                director_note=director_note,
                settings=settings,
                storage=storage,
                gemini=gemini,
            )
        except Exception as exc:
            record_studio_activity(
                settings=settings,
                storage=storage,
                phase="Training Intake Failed",
                message=f"Batch intake error: {exc}",
                status="failed",
                node_id="vfx_foundry",
                level="error",
            )

    threading.Thread(target=_worker, daemon=True, name="occ_training_batch_ingest").start()
    return {
        "started": True,
        "queued_count": queued_count,
        "skipped_count": skipped_count,
        "rss_cap_warning": " ".join(rss_warnings),
        "added": [],
        "errors": [],
        "state": state.model_dump(mode="json"),
    }


def ingest_training_reference_upload(
    *,
    filename: str,
    raw_bytes: bytes,
    director_note: str,
    settings: OCCSettings,
    storage: StorageBackend,
    gemini: GeminiRouter,
) -> TrainingReference:
    """Ingest a dropped local `.mp4`/`.mov` (e.g. phone-at-TV clip or screen recording) or screenshot image."""
    suffix = (Path(filename or "upload.mp4").suffix or ".mp4").lower()
    is_img = suffix in (".jpg", ".jpeg", ".png", ".webp")
    ref_id = _short_id("ref", filename)

    record_studio_activity(
        settings=settings,
        storage=storage,
        phase="Training Intake · Upload",
        message=f"Analyzing uploaded reference '{filename}' with Layer 2 Squad...",
        status="running",
        node_id="vfx_foundry",
        reset_events=True,
    )
    with tempfile.TemporaryDirectory(prefix="occ_train_up_") as tmp_s:
        tmp = Path(tmp_s)
        src_p = tmp / f"upload{suffix}"
        src_p.write_bytes(raw_bytes)
        dur_s = 0.0
        media_p = src_p
        if not is_img:
            norm_p = tmp / "upload_norm.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-i", str(src_p),
                    "-t", "180",
                    "-vf", "scale='min(1280,iw)':-2",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
                    str(norm_p),
                ],
                check=False,
                timeout=90,
            )
            if norm_p.exists() and norm_p.stat().st_size > 1024:
                media_p = norm_p
            dur_s = _probe_duration_s(media_p)
            gcs_uri = storage.upload_file(media_p, settings.bucket_proxies, f"studio_training/refs/{ref_id}/source.mp4")
        else:
            gcs_uri = storage.upload_file(media_p, settings.bucket_proxies, f"studio_training/refs/{ref_id}/source{suffix}")

        clean_title, effects = _analyze_reference_effects(
            media_path=media_p,
            media_kind="image" if is_img else "video",
            title=Path(filename).stem,
            description=director_note,
            duration_s=dur_s,
            gemini=gemini,
        )
        if not is_img:
            for eff in effects:
                sl = _slice_reference_effect(media_p, eff.start_s, eff.end_s, tmp / f"{eff.effect_id}.mp4")
                if sl is not None:
                    eff.slice_video_uri = storage.upload_file(
                        sl, settings.bucket_proxies, f"studio_training/refs/{ref_id}/{eff.effect_id}.mp4"
                    )

    ref = TrainingReference(
        ref_id=ref_id,
        source_kind="upload",
        title=clean_title,
        raw_description=director_note,
        video_uri=gcs_uri,
        media_kind="image" if is_img else "video",
        duration_s=dur_s,
        effects=effects,
    )
    state = load_training_state(settings, storage)
    state.references.insert(0, ref)
    state.references = state.references[:60]
    save_training_state(state, settings, storage)
    record_studio_activity(
        settings=settings,
        storage=storage,
        phase="Training Intake Complete",
        message=f"Extracted {len(effects)} effect(s) from '{clean_title}'.",
        status="succeeded",
        node_id="vfx_foundry",
    )
    return ref


def ingest_training_scene_description(
    *,
    description: str,
    settings: OCCSettings,
    storage: StorageBackend,
    gemini: GeminiRouter,
) -> TrainingReference:
    """Ingest a pure spoken/typed reference ("Season 2 Ep 4 of The Wire / Goodfellas dolly zoom") with zero file needed."""
    desc = description.strip()
    if not desc:
        raise ValueError("Describe the scene, film, or effect you want the Squad to study.")
    ref_id = _short_id("ref", desc[:40])
    record_studio_activity(
        settings=settings,
        storage=storage,
        phase="Training Intake · Film/Scene Research",
        message=f"Layer 2 Squad researching cinema technique from: '{desc[:90]}'",
        status="running",
        node_id="vfx_foundry",
        reset_events=True,
    )
    clean_title, effects = _analyze_reference_effects(
        media_path=None,
        media_kind="text",
        title=desc[:60],
        description=desc,
        duration_s=4.0,
        gemini=gemini,
    )
    ref = TrainingReference(
        ref_id=ref_id,
        source_kind="scene_description",
        title=clean_title,
        raw_description=desc,
        media_kind="text",
        duration_s=4.0,
        effects=effects,
    )
    state = load_training_state(settings, storage)
    state.references.insert(0, ref)
    state.references = state.references[:60]
    save_training_state(state, settings, storage)
    record_studio_activity(
        settings=settings,
        storage=storage,
        phase="Training Intake Complete",
        message=f"Broke down {len(effects)} trainable technique(s) for '{clean_title}'.",
        status="succeeded",
        node_id="vfx_foundry",
    )
    return ref


def _squad_pick_clips_from_catalog(
    *,
    effect_name: str,
    effect_summary: str,
    footage_needed: str,
    catalog_items: list[FootageCatalogItem],
    override_clip_ids: list[str] | None,
    settings: OCCSettings,
    storage: StorageBackend,
    gemini: GeminiRouter,
) -> tuple[list[str], list[str], list[str], str]:
    """Let the Layer 2 Squad read the Footage Catalog ITSELF to pick 1–3 matching clips
    (and automatically log a Peer Handoff to `catalog_manager` if missing tags caused friction!).
    """
    usable = [c for c in catalog_items if (c.proxy_uri or c.raw_uri)]
    if not usable:
        raise ValueError("No footage clips available in the studio catalog yet.")
    by_id = {c.clip_id: c for c in usable}

    if override_clip_ids:
        chosen = [by_id[cid] for cid in override_clip_ids if cid in by_id][:3]
        if chosen:
            return (
                [c.clip_id for c in chosen],
                [c.filename for c in chosen],
                [str(c.proxy_uri or c.raw_uri) for c in chosen],
                "",
            )

    # Compact catalog view so the Squad reads the catalog directly without bothering catalog_manager
    def _clip_summary(clip: FootageCatalogItem) -> str:
        prof = clip.catalog_profile
        if prof is None:
            return ""
        if prof.editor_pitch:
            return prof.editor_pitch[:120]
        parts = [
            prof.content_role or "",
            prof.setting or "",
            ", ".join((prof.subjects or [])[:3]),
            prof.lighting_mood or "",
        ]
        return " | ".join(p for p in parts if p and p != "unknown")[:120]

    cat_rows = [
        {
            "clip_id": c.clip_id,
            "filename": c.filename,
            "classification": c.classification,
            "duration_s": round(float(getattr(c.technical, "duration_ms", 0) or 0) / 1000.0, 1),
            "tags": (c.summary_tags or [])[:8],
            "vibe": c.performance_vibe,
            "summary": _clip_summary(c),
        }
        for c in usable[:60]
    ]
    prompt = (
        "You are the **Layer 2 VFX Squad** picking 1 to 3 clips directly from the Studio Footage Catalog to practice an effect.\n"
        f"EFFECT: {effect_name}\n"
        f"VISUAL GOAL: {effect_summary}\n"
        f"FOOTAGE NEEDED: {footage_needed}\n\n"
        f"AVAILABLE FOOTAGE CATALOG (read it yourself — do NOT ask the Catalog Captain unless tags are genuinely missing):\n"
        f"{json.dumps(cat_rows)}\n\n"
        "Pick 1 to 3 best `clip_id`s for a 3–5 second practice demo. "
        "ONLY set `catalog_gap_note` if the catalog lacked helpful tags/metadata that made finding the right shot hard.\n"
        'Return ONLY valid JSON: {"selected_clip_ids": ["..."], "catalog_gap_note": ""}'
    )
    raw = gemini.generate_with_media(prompt=prompt, media_paths=None, tier="pro", temperature=0.15)
    data = _extract_json(raw)
    picked_ids = [str(cid) for cid in (data.get("selected_clip_ids") or []) if str(cid) in by_id][:3]
    if not picked_ids:
        picked_ids = [usable[0].clip_id]
    chosen = [by_id[cid] for cid in picked_ids]
    gap_note = str(data.get("catalog_gap_note") or "").strip()

    # If the Squad genuinely struggled to read the catalog due to missing tags, auto-log a Standup Peer Handoff!
    if gap_note:
        try:
            ds = DepartmentProfileStore(settings, storage)
            vfx_p = ds.load("vfx_foundry")
            if vfx_p is not None:
                hid = _short_id("cat_gap", gap_note[:40])
                if not any(r.handoff_id == hid for r in vfx_p.peer_handoffs_sent):
                    vfx_p.peer_handoffs_sent.append(
                        PeerHandoffRequest(
                            handoff_id=hid,
                            from_node="vfx_foundry",
                            to_node="catalog_manager",
                            request=f"[Training Room Catalog Self-Service Gap] {gap_note}",
                            status="open",
                        )
                    )
                    ds.save(vfx_p)
        except Exception:
            pass

    return (
        [c.clip_id for c in chosen],
        [c.filename for c in chosen],
        [str(c.proxy_uri or c.raw_uri) for c in chosen],
        gap_note,
    )


def _author_training_effect_recipe(
    *,
    session: TrainingSession,
    reference_slice_local: Path | None,
    previous_attempt: TrainingPracticeAttempt | None,
    director_feedback: str,
    settings: OCCSettings,
    storage: StorageBackend,
    gemini: GeminiRouter,
) -> tuple[str, dict[str, str], str, list[str]]:
    """Have the Layer 2 Squad (`vfx_foundry` + `set_matte` + `3d_set_world`) write a clean, AST-validated
    Python effect recipe (`render_training_effect`) to execute on Cloud Run NVIDIA L4 GPU,
    READING each active Captain's real Pipeline profile & WRITING back real learnings / upgrade gaps!
    """
    # 1. Load live Pipeline profiles for every active Layer-2 Captain (zero vacuum!)
    ds = DepartmentProfileStore(settings, storage)
    squad_mem_lines: list[str] = []
    active_caps = list(dict.fromkeys([*(session.required_captains or []), "vfx_foundry"]))
    for cid in active_caps:
        p = ds.load(cid)
        if p is None:
            continue
        p_tools = ", ".join(f"{t.name}({t.status})" for t in (p.tools_and_capabilities or [])[:8]) or "standard"
        p_princ = "; ".join((p.principles_and_learnings or [])[-5:]) or "(none)"
        p_dir = "; ".join((p.direct_instructions_from_director or [])[-3:]) or "(none)"
        squad_mem_lines.append(
            f"- [{cid}] ({p.captain_title}): tools=[{p_tools}] | learnings=[{p_princ}] | director_notes=[{p_dir}]"
        )
    squad_mem_ctx = (
        "ACTIVE LAYER-2 CAPTAINS' LIVE PIPELINE MEMORY (OBEY YOUR OWN LEARNINGS & DIRECTOR NOTES!):\n"
        + "\n".join(squad_mem_lines)
        + "\n\n"
        if squad_mem_lines
        else ""
    )

    prev_ctx = ""
    if previous_attempt is not None:
        prev_ctx = (
            f"\nPREVIOUS ATTEMPT #{previous_attempt.attempt_num}:\n"
            f"- Notes: {previous_attempt.captain_notes}\n"
            f"- Error (if any): {previous_attempt.error_message}\n"
            f"- Previous code:\n```python\n{previous_attempt.python_recipe_code[:12000]}\n```\n"
            f"- DIRECTOR ALEX & TEX'S LIVE FEEDBACK TO FIX NOW:\n\"{director_feedback}\"\n"
        )
    elif director_feedback:
        prev_ctx = f'\nEXTRA DIRECTOR DIRECTION:\n"{director_feedback}"\n'

    prompt = (
        "You are the **Layer 2 Cinema Squad** (`vfx_foundry`, `set_matte`, `3d_set_world`) inside the OCC Training Room.\n"
        f"{format_constitution_for_prompt()}\n\n"
        f"{squad_mem_ctx}"
        f"EFFECT TO RECREATE: {session.effect_name}\n"
        f"BRIEF / BREAKDOWN: {session.effect_brief}\n"
        f"ACTIVE LAYER-2 CAPTAINS: {session.required_captains}\n"
        f"SELECTED CATALOG CLIPS ({len(session.selected_clip_labels)}): {session.selected_clip_labels}\n"
        f"{prev_ctx}\n"
        "Write a clean, rock-solid, self-contained Python module defining:\n"
        "```python\n"
        "def render_training_effect(clip_paths: list[Path], work_dir: Path, out_mp4: Path, helpers: dict) -> dict:\n"
        "```\n"
        "AVAILABLE INSTALLED LIBRARIES ON CLOUD RUN NVIDIA L4 GPU (32Gi VRAM/RAM, Blender 4.3.2, CUDA 12.4):\n"
        "- `cv2`, `numpy`, `PIL` (`Image`, `ImageDraw`, `ImageFilter`, `ImageEnhance`), `subprocess` (`ffmpeg`), `torch`, `kornia`, `scipy`, `skimage`, `math`, `json`, `pathlib.Path`\n"
        "AVAILABLE STRICT LANE-SEPARATED TEAMMATE HELPERS IN `helpers` DICT:\n"
        "- `helpers['read_clip_frames'](clip_path: Path, max_frames: int = 96, size: tuple[int,int] = (1280, 720), fps: float = 24.0) -> list[np.ndarray]` (returns RGB uint8 frames, auto-trimmed to 4s 720p 24fps!)\n"
        "- `helpers['write_frames_mp4'](frames_rgb: list[np.ndarray], out_mp4: Path, fps: float = 24.0, audio_from: Path | None = None) -> Path`\n"
        "- `helpers['set_matte_cutout'](frames_rgb: list[np.ndarray], max_side: int = 768) -> list[np.ndarray]` (calls **Matte & Rotoscope Captain's BiRefNet CUDA model** — returns float32 alpha mattes `[0.0..1.0]` per frame for clean performer cutouts!)\n"
        "- `helpers['run_blender_cycles'](script_code: str, cfg: dict, work_dir: Path) -> subprocess.CompletedProcess` (calls **3D World Captain's Blender 4.3.2 GPU Cycles** when true 3D geometry/camera is needed!)\n\n"
        "STRICT EXECUTION RULES:\n"
        "1. Output MUST be a crisp 720p (`1280x720`) 24fps MP4 written to `out_mp4` (`72` to `108` frames = `3.0–4.5s`) with audio preserved from `clip_paths[0]` via `helpers['write_frames_mp4']`.\n"
        "2. Hollywood 2024 Craft-First: build genuine optical/compositing/tracking/matte/3D craft — ZERO generative AI, ZERO cheesy borders/watermarks, ZERO text banners overlaid unless part of the effect!\n"
        "3. Respect lane separation: if you need Tex cut out, call `helpers['set_matte_cutout']`; if you need real 3D camera/geometry, call `helpers['run_blender_cycles']`.\n"
        "4. Return `{'summary': '...', 'frames': len(out_frames)}`.\n"
        "5. ONLY if you genuinely hit a missing tool/library/capability gap while building this effect, include it in `upgrade_requests` so it logs onto that Captain's Pipeline backlog (do NOT spam upgrades if current gear is enough!).\n"
        "Return ONLY valid JSON:\n"
        '{"lane_split": {"set_matte": "...", "3d_set_world": "...", "vfx_foundry": "..."}, '
        '"captain_notes": "2 crisp sentences explaining your Hollywood craft approach & how you addressed any feedback", '
        '"learned_principles": [{"node_id": "vfx_foundry", "principle": "Optional 1-sentence reusable craft principle learned from this feedback"}], '
        '"upgrade_requests": [{"node_id": "vfx_foundry|set_matte|3d_set_world", "text": "Only if a real missing capability/tool upgrade is needed for future rounds"}], '
        '"python_code": "from pathlib import Path\\nimport cv2\\n..."}'
    )
    media = [reference_slice_local] if (reference_slice_local and reference_slice_local.exists()) else None
    raw = gemini.generate_with_media(prompt=prompt, media_paths=media, tier="pro", temperature=0.2)
    data = _extract_json(raw)
    code = str(data.get("python_code") or "").strip()
    if code.startswith("```"):
        code = re.sub(r"^```(?:python)?\s*", "", code)
        code = re.sub(r"\s*```$", "", code)
    if not code or "def render_training_effect" not in code:
        raise RuntimeError("Layer 2 Squad did not return a valid `render_training_effect` Python module.")
    ast.parse(code)
    lane_split = {str(k): str(v) for k, v in (data.get("lane_split") or {}).items() if str(v).strip()}
    notes = str(data.get("captain_notes") or "Prepared Layer 2 practice effect recipe.").strip()

    # 2. Sync any real Captain learnings & upgrade gaps straight back to Pipeline profiles!
    receipts: list[str] = []
    valid_l2 = {"vfx_foundry", "set_matte", "3d_set_world"}
    for lp in (data.get("learned_principles") or []):
        if not isinstance(lp, dict):
            continue
        nid = str(lp.get("node_id") or "vfx_foundry")
        ptxt = str(lp.get("principle") or "").strip()
        if nid in valid_l2 and ptxt:
            prof = ds.load(nid)
            if prof is not None and ptxt not in prof.principles_and_learnings:
                prof.principles_and_learnings = (prof.principles_and_learnings + [ptxt])[-14:]
                ds.save(prof)
                receipts.append(f"Pipeline [{nid}] learned principle: {ptxt[:110]}")

    for ur in (data.get("upgrade_requests") or []):
        if not isinstance(ur, dict):
            continue
        nid = str(ur.get("node_id") or "vfx_foundry")
        utxt = str(ur.get("text") or "").strip()
        if nid in valid_l2 and utxt:
            prof = ds.load(nid)
            if prof is not None:
                fid = _short_id("trn_up", f"{nid}:{utxt[:40]}")
                if not any(it.text == utxt for it in prof.director_feedback):
                    prof.director_feedback.append(
                        DirectorFeedbackItem(
                            item_id=fid,
                            text=f"[Training Room · {session.effect_name}] {utxt}",
                            category="upgrade",
                            status="approved",  # Pre-queued for batch Execute All Approved later without slowing Training down!
                            director_note="Auto-queued from Training Room for next batch upgrade round.",
                        )
                    )
                    ds.save(prof)
                    receipts.append(f"Pipeline [{nid}] queued upgrade for batch Execute: {utxt[:110]}")

    return code, lane_split, notes, receipts


def _silent_fly_on_the_wall_critic_absorb(
    *,
    effect_name: str,
    director_feedback: str,
    outcome: Literal["iterate", "graduated", "rejected"],
    settings: OCCSettings,
    storage: StorageBackend,
    gemini: GeminiRouter | None,
) -> str:
    """Blind Critic = Silent Fly on the Wall in Training Room!
    NEVER interrupts, NEVER scores, NEVER panics anyone — purely distills Alex & Tex's real taste
    into `final_composite`'s passive taste memory when they give feedback, park, or graduate an effect.
    Returns the distilled taste lesson (if any) for the live Pipeline Sync receipt.
    """
    fb = director_feedback.strip()
    if not fb and outcome == "iterate":
        return ""
    try:
        ds = DepartmentProfileStore(settings, storage)
        fc = ds.load("final_composite")
        if fc is None:
            return ""
        learned = ""
        if gemini is not None and not settings.offline_no_llm and fb:
            prompt = (
                "You are the **Blind Critic** sitting silently as a fly on the wall during Director Alex & Tex's Training Room session.\n"
                f"EFFECT: {effect_name} | OUTCOME: {outcome}\n"
                f'WHAT ALEX & TEX JUST SAID: "{fb}"\n\n'
                "If this reveals a generalizable visual taste preference (what looks hard vs corny, pacing, edges, restraint), "
                "distill ONE short, quiet taste lesson (max 25 words). If it's purely one-off logistics, return empty string.\n"
                'Return ONLY valid JSON: {"taste_lesson": "..."}'
            )
            raw = gemini.generate_with_media(prompt=prompt, media_paths=None, tier="flash", temperature=0.1)
            learned = str(_extract_json(raw).get("taste_lesson") or "").strip()
        elif outcome == "graduated":
            learned = f"Training Taste Note: Alex & Tex graduated '{effect_name}' as approved studio standard."
        if learned and learned not in fc.principles_and_learnings:
            fc.principles_and_learnings = (fc.principles_and_learnings + [learned])[-16:]
            ds.save(fc)
            return learned
    except Exception:
        pass
    return ""


def start_or_iterate_training_session(
    *,
    ref_id: str,
    effect_id: str,
    session_id: str | None,
    layer_id: str,
    director_note: str,
    override_clip_ids: list[str] | None,
    catalog_items: list[FootageCatalogItem],
    settings: OCCSettings,
    storage: StorageBackend,
    gemini: GeminiRouter,
) -> dict[str, Any]:
    """Start a new Layer-Squad practice session on an effect OR iterate an existing session with spoken feedback,
    then dispatch the fast 3–5s practice render to Cloud Run NVIDIA L4 GPU (`0%` local GPU/CPU load!).
    """
    state = load_training_state(settings, storage)
    session: TrainingSession | None = None
    if session_id:
        session = next((s for s in state.sessions if s.session_id == session_id), None)

    if session is None:
        ref = next((r for r in state.references if r.ref_id == ref_id), None)
        if ref is None:
            raise ValueError(f"Training reference '{ref_id}' not found.")
        eff = next((e for e in ref.effects if e.effect_id == effect_id), None)
        if eff is None:
            # Allow matching by spoken director_note if effect_id omitted!
            if ref.effects:
                eff = ref.effects[0]
            else:
                raise ValueError(f"Effect '{effect_id}' not found on reference '{ref_id}'.")

        record_studio_activity(
            settings=settings,
            storage=storage,
            phase="Training · Catalog Self-Service",
            message=f"Layer 2 Squad reading Footage Catalog to pick clips for '{eff.name}'...",
            status="running",
            node_id="vfx_foundry",
            reset_events=True,
        )
        c_ids, c_labels, c_uris, gap_note = _squad_pick_clips_from_catalog(
            effect_name=eff.name,
            effect_summary=eff.summary,
            footage_needed=eff.footage_needed,
            catalog_items=catalog_items,
            override_clip_ids=override_clip_ids,
            settings=settings,
            storage=storage,
            gemini=gemini,
        )
        session = TrainingSession(
            session_id=_short_id("tsess", f"{ref.ref_id}:{eff.effect_id}"),
            layer_id=layer_id if layer_id in ("layer2_vfx", "layer1_assembly", "layer3_color", "layer4_captions") else "layer2_vfx",  # type: ignore[arg-type]
            ref_id=ref.ref_id,
            effect_id=eff.effect_id,
            effect_name=eff.name,
            effect_brief=f"{eff.summary}\nHollywood 2024 Craft: {eff.how_hollywood_built_it}".strip(),
            reference_slice_uri=eff.slice_video_uri or (ref.video_uri if ref.media_kind != "text" else ""),
            required_captains=list(eff.required_captains),
            selected_clip_ids=c_ids,
            selected_clip_labels=c_labels,
            selected_clip_uris=c_uris,
            catalog_gap_note=gap_note,
            status="planning",
        )
        state.sessions.insert(0, session)
    else:
        if override_clip_ids:
            c_ids, c_labels, c_uris, _ = _squad_pick_clips_from_catalog(
                effect_name=session.effect_name,
                effect_summary=session.effect_brief,
                footage_needed="",
                catalog_items=catalog_items,
                override_clip_ids=override_clip_ids,
                settings=settings,
                storage=storage,
                gemini=gemini,
            )
            session.selected_clip_ids = c_ids
            session.selected_clip_labels = c_labels
            session.selected_clip_uris = c_uris
        if director_note.strip() and session.attempts:
            session.attempts[-1].director_feedback = director_note.strip()
            critic_note = _silent_fly_on_the_wall_critic_absorb(
                effect_name=session.effect_name,
                director_feedback=director_note.strip(),
                outcome="iterate",
                settings=settings,
                storage=storage,
                gemini=gemini,
            )
            if critic_note:
                session.pipeline_sync_receipts = (
                    session.pipeline_sync_receipts + [f"Blind Critic (fly on wall) noted: {critic_note}"]
                )[-10:]

    prev_att = session.attempts[-1] if session.attempts else None
    next_num = len(session.attempts) + 1

    record_studio_activity(
        settings=settings,
        storage=storage,
        phase=f"Training · Squad Authoring Attempt #{next_num}",
        message=f"Layer 2 Squad ({', '.join(session.required_captains)}) authoring '{session.effect_name}' recipe...",
        status="running",
        node_id="vfx_foundry",
    )

    ref_local: Path | None = None
    if session.reference_slice_uri:
        try:
            cache = settings.workspace_dir.resolve() / "cache" / "training_refs"
            cache.mkdir(parents=True, exist_ok=True)
            ref_local = storage.materialize_uri(session.reference_slice_uri, cache)
        except Exception:
            ref_local = None

    code, lane_split, notes, sync_receipts = _author_training_effect_recipe(
        session=session,
        reference_slice_local=ref_local,
        previous_attempt=prev_att,
        director_feedback=director_note,
        settings=settings,
        storage=storage,
        gemini=gemini,
    )
    if sync_receipts:
        session.pipeline_sync_receipts = (session.pipeline_sync_receipts + sync_receipts)[-10:]
    if session.catalog_gap_note and not any("catalog_manager" in x for x in session.pipeline_sync_receipts):
        session.pipeline_sync_receipts = (
            session.pipeline_sync_receipts + [f"Standup queued [vfx_foundry -> catalog_manager]: {session.catalog_gap_note[:100]}"]
        )[-10:]

    attempt = TrainingPracticeAttempt(
        attempt_num=next_num,
        status="queued",
        progress_pct=25,
        stage_label="Squad authored recipe · Dispatching to Cloud Run NVIDIA L4 GPU...",
        lane_split=lane_split,
        python_recipe_code=code,
        captain_notes=notes,
    )
    session.attempts.append(attempt)
    session.status = "rendering"
    session.updated_at = _now_iso()
    _upsert_training_session(session, settings, storage)

    # Dispatch fast 3–5s practice render to Cloud Run NVIDIA L4 GPU!
    ts = int(datetime.now(timezone.utc).timestamp())
    job_key = f"jobs/training_{session.session_id}_a{next_num}_{ts}.json"
    scheme = "gs://" if settings.storage_mode == "gcs" else "local://"
    job_uri = f"{scheme}{settings.bucket_proxies}/{job_key}"
    job_spec = {
        "session_id": session.session_id,
        "attempt_num": next_num,
        "effect_name": session.effect_name,
        "required_captains": session.required_captains,
        "clip_uris": session.selected_clip_uris,
        "python_recipe_code": code,
        "output_gcs_key": f"studio_training/renders/{session.session_id}/attempt_{next_num}_{ts}.mp4",
    }
    storage.put_json(job_spec, settings.bucket_proxies, job_key)

    cmd = [
        "gcloud",
        "run",
        "jobs",
        "execute",
        GPU_JOB_NAME,
        f"--region={GPU_JOB_REGION}",
        f"--account={GCP_ACCOUNT}",
        f"--project={GCP_PROJECT}",
        "--async",
        f"--update-env-vars=OCC_TRAINING_JOB_URI={job_uri}",
        "--format=json",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=45, check=False)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "Cloud Run training dispatch failed").strip()[:300]
        attempt.status = "failed"
        attempt.error_message = err
        session.status = "review"
        _upsert_training_session(session, settings, storage)
        raise RuntimeError(err)

    exec_name = ""
    try:
        exec_name = str(json.loads(proc.stdout or "{}").get("metadata", {}).get("name") or "")
    except Exception:
        pass
    attempt.execution_name = exec_name
    attempt.status = "running"
    attempt.progress_pct = 35
    attempt.stage_label = f"Cloud Run NVIDIA L4 GPU booted ({exec_name or 'dispatching'})..."
    _upsert_training_session(session, settings, storage)

    record_studio_activity(
        settings=settings,
        storage=storage,
        phase=f"Training · Cloud L4 GPU Rendering #{next_num}",
        message=f"Rendering 4s practice test of '{session.effect_name}' on NVIDIA L4 GPU ({exec_name}, ~45–90s)...",
        status="running",
        node_id="vfx_foundry",
        execution_name=exec_name,
    )
    return {
        "session": session.model_dump(mode="json"),
        "execution_name": exec_name,
        "job_uri": job_uri,
    }


def launch_training_practice_batch(
    *,
    targets: list[dict[str, str]],
    layer_id: str,
    director_note: str,
    catalog_items: list[FootageCatalogItem],
    settings: OCCSettings,
    storage: StorageBackend,
    gemini: GeminiRouter,
) -> dict[str, Any]:
    """Launch ANY number of Training Room practice tests truly in PARALLEL on Cloud Run NVIDIA L4 GPUs!"""
    clean_targets = [
        {
            "ref_id": str(t.get("ref_id") or "").strip(),
            "effect_id": str(t.get("effect_id") or "").strip(),
            "label": str(t.get("label") or "").strip(),
        }
        for t in targets
        if isinstance(t, dict) and str(t.get("ref_id") or "").strip() and str(t.get("effect_id") or "").strip()
    ]
    if not clean_targets:
        raise ValueError("Provide at least one {ref_id, effect_id} target to launch.")

    record_studio_activity(
        settings=settings,
        storage=storage,
        phase=f"Training · Parallel Batch ({len(clean_targets)} L4 GPUs)",
        message=f"Authoring recipes & booting {len(clean_targets)} Cloud Run NVIDIA L4 GPUs simultaneously...",
        status="running",
        node_id="vfx_foundry",
        reset_events=True,
    )

    launched: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    def _run_one(t: dict[str, str]) -> dict[str, Any]:
        return start_or_iterate_training_session(
            ref_id=t["ref_id"],
            effect_id=t["effect_id"],
            session_id=None,
            layer_id=layer_id,
            director_note=director_note,
            override_clip_ids=None,
            catalog_items=catalog_items,
            settings=settings,
            storage=storage,
            gemini=gemini,
        )

    max_w = max(1, min(8, len(clean_targets)))
    with ThreadPoolExecutor(max_workers=max_w) as pool:
        fut_map = {pool.submit(_run_one, t): t for t in clean_targets}
        for fut in as_completed(fut_map):
            t = fut_map[fut]
            try:
                launched.append(fut.result())
            except Exception as exc:
                errors.append({"ref_id": t["ref_id"], "effect_id": t["effect_id"], "label": t["label"], "error": str(exc)[:300]})

    final_state = load_training_state(settings, storage)
    record_studio_activity(
        settings=settings,
        storage=storage,
        phase=f"Training · {len(launched)}/{len(clean_targets)} L4 GPUs Running",
        message=f"Launched {len(launched)} parallel Cloud Run L4 GPU practice renders simultaneously!",
        status="running" if launched else "failed",
        node_id="vfx_foundry",
    )
    return {
        "launched": launched,
        "errors": errors,
        "launched_count": len(launched),
        "state": final_state.model_dump(mode="json"),
    }


def graduate_training_session_to_catalog(
    *,
    session_id: str,
    attempt_num: int | None,
    taste_note: str,
    category: str,
    settings: OCCSettings,
    storage: StorageBackend,
    gemini: GeminiRouter | None,
) -> dict[str, Any]:
    """Graduate a winning practice take permanently into the Mastered Effects Catalog!"""
    state = load_training_state(settings, storage)
    session = next((s for s in state.sessions if s.session_id == session_id), None)
    if session is None:
        raise ValueError(f"Training session '{session_id}' not found.")
    completed = [a for a in session.attempts if a.status == "completed" and a.output_video_uri]
    if not completed:
        raise ValueError("No completed practice render to graduate yet.")
    att = (
        next((a for a in completed if a.attempt_num == int(attempt_num)), completed[-1])
        if attempt_num
        else completed[-1]
    )

    notes_list = [a.director_feedback for a in session.attempts if a.director_feedback.strip()]
    if taste_note.strip():
        notes_list.append(taste_note.strip())

    item = MasteredEffectCatalogItem(
        catalog_effect_id=_short_id("fx", session.effect_name),
        name=session.effect_name,
        layer_id=session.layer_id,
        category=category or "vfx",
        summary=session.effect_brief.splitlines()[0] if session.effect_brief else session.effect_name,
        how_hollywood_built_it=att.captain_notes,
        required_captains=list(session.required_captains),
        clips_needed=", ".join(session.selected_clip_labels),
        reference_slice_uri=session.reference_slice_uri,
        winning_demo_uri=att.output_video_uri,
        reusable_python_code=att.python_recipe_code,
        taste_notes=notes_list[-8:],
    )
    state.mastered_effects.insert(0, item)
    session.status = "graduated"
    session.updated_at = _now_iso()
    save_training_state(state, settings, storage)

    # Register mastered effect on VFX Foundry's permanent techniques list!
    try:
        ds = DepartmentProfileStore(settings, storage)
        vfx_p = ds.load("vfx_foundry")
        if vfx_p is not None:
            tech_line = f"[Mastered Catalog] {item.name} ({', '.join(item.required_captains)}): {item.summary[:140]}"
            if tech_line not in vfx_p.techniques:
                vfx_p.techniques = [tech_line, *vfx_p.techniques][:16]
                ds.save(vfx_p)
    except Exception:
        pass

    # Silent fly-on-the-wall Blind Critic absorbs what Alex & Tex loved!
    critic_note = _silent_fly_on_the_wall_critic_absorb(
        effect_name=item.name,
        director_feedback=taste_note or "; ".join(notes_list[-2:]),
        outcome="graduated",
        settings=settings,
        storage=storage,
        gemini=gemini,
    )
    receipts = [f"Pipeline [vfx_foundry] added mastered technique: {item.name}"]
    if critic_note:
        receipts.append(f"Blind Critic (fly on wall) noted: {critic_note}")
    session.pipeline_sync_receipts = (session.pipeline_sync_receipts + receipts)[-10:]
    save_training_state(state, settings, storage)
    return {
        "graduated": True,
        "effect": item.model_dump(mode="json"),
        "pipeline_sync_receipts": receipts,
        "state": state.model_dump(mode="json"),
    }


def park_training_session_and_log_gaps(
    *,
    session_id: str,
    director_feedback: str,
    settings: OCCSettings,
    storage: StorageBackend,
    gemini: GeminiRouter,
) -> dict[str, Any]:
    """'Log Gap & Move On' — when an effect wasn't good enough yet, don't stall the session!
    Have the Layer 2 Squad diagnose what went wrong, queue pre-approved upgrade items + principles
    straight onto the right Captain's Pipeline backlog for batch execution later, let Blind Critic
    silently absorb the taste note, and mark the session `parked_for_upgrade` for Round 2!
    """
    state = load_training_state(settings, storage)
    session = next((s for s in state.sessions if s.session_id == session_id), None)
    if session is None:
        raise ValueError(f"Training session '{session_id}' not found.")

    fb = director_feedback.strip() or "Not good enough yet — diagnose what held this back and queue the upgrades needed for Round 2."
    last_att = session.attempts[-1] if session.attempts else None
    if last_att is not None:
        last_att.director_feedback = fb

    prompt = (
        "You are the **Layer 2 Cinema Squad** (`vfx_foundry`, `set_matte`, `3d_set_world`).\n"
        f"EFFECT PRACTICED: {session.effect_name}\n"
        f"BRIEF: {session.effect_brief}\n"
        f"LAST ATTEMPT NOTES: {last_att.captain_notes if last_att else '(none)'}\n"
        f"LAST ERROR: {last_att.error_message if last_att else '(none)'}\n"
        f'DIRECTOR ALEX & TEX SAID: "{fb}"\n\n'
        "Alex wants to move right on to the next effect now and batch-fix everything later before Round 2!\n"
        "Diagnose crisply what actually held this effect back, assign any needed permanent department upgrade(s) "
        "ONLY to the exact Captain(s) who own the gap (`vfx_foundry`, `set_matte`, `3d_set_world`), and distill 1 reusable principle.\n"
        "Return ONLY valid JSON:\n"
        '{"diagnosis": "1-2 blunt sentences on why this take fell short", '
        '"upgrades": [{"node_id": "vfx_foundry|set_matte|3d_set_world", "text": "Concrete tool/code/technique upgrade to batch-execute later"}], '
        '"principles": [{"node_id": "vfx_foundry|set_matte|3d_set_world", "principle": "1-sentence craft takeaway"}]}'
    )
    raw = gemini.generate_with_media(prompt=prompt, media_paths=None, tier="pro", temperature=0.15)
    data = _extract_json(raw)

    ds = DepartmentProfileStore(settings, storage)
    valid_l2 = {"vfx_foundry", "set_matte", "3d_set_world"}
    receipts: list[str] = []

    for up in (data.get("upgrades") or []):
        if not isinstance(up, dict):
            continue
        nid = str(up.get("node_id") or "vfx_foundry")
        utxt = str(up.get("text") or "").strip()
        if nid in valid_l2 and utxt:
            prof = ds.load(nid)
            if prof is not None:
                fid = _short_id("trn_gap", f"{nid}:{utxt[:40]}")
                prof.director_feedback.append(
                    DirectorFeedbackItem(
                        item_id=fid,
                        text=f"[Training Round-2 Upgrade · {session.effect_name}] {utxt}",
                        category="upgrade",
                        status="approved",  # Ready for one-click batch 'Execute All Approved' in Pipeline!
                        director_note=fb,
                    )
                )
                ds.save(prof)
                receipts.append(f"Pipeline [{nid}] queued for batch Execute: {utxt[:110]}")

    for pr in (data.get("principles") or []):
        if not isinstance(pr, dict):
            continue
        nid = str(pr.get("node_id") or "vfx_foundry")
        ptxt = str(pr.get("principle") or "").strip()
        if nid in valid_l2 and ptxt:
            prof = ds.load(nid)
            if prof is not None and ptxt not in prof.principles_and_learnings:
                prof.principles_and_learnings = (prof.principles_and_learnings + [ptxt])[-14:]
                ds.save(prof)
                receipts.append(f"Pipeline [{nid}] learned: {ptxt[:110]}")

    critic_note = _silent_fly_on_the_wall_critic_absorb(
        effect_name=session.effect_name,
        director_feedback=fb,
        outcome="rejected",
        settings=settings,
        storage=storage,
        gemini=gemini,
    )
    if critic_note:
        receipts.append(f"Blind Critic (fly on wall) noted: {critic_note}")

    session.status = "parked_for_upgrade"
    session.pipeline_sync_receipts = (session.pipeline_sync_receipts + receipts)[-12:]
    session.updated_at = _now_iso()
    save_training_state(state, settings, storage)

    return {
        "parked": True,
        "diagnosis": str(data.get("diagnosis") or "Logged upgrades for Round 2."),
        "pipeline_sync_receipts": receipts,
        "state": state.model_dump(mode="json"),
    }


def match_spoken_effect_choice(
    *,
    ref_id: str,
    spoken_text: str,
    settings: OCCSettings,
    storage: StorageBackend,
    gemini: GeminiRouter,
) -> dict[str, Any]:
    """Allow Alex & Tex to just SAY 'I like that cutout zoom effect' without clicking or typing timestamps."""
    state = load_training_state(settings, storage)
    ref = next((r for r in state.references if r.ref_id == ref_id), None)
    if ref is None or not ref.effects:
        raise ValueError("Reference has no detected effects yet.")
    eff_list = [
        {"effect_id": e.effect_id, "name": e.name, "time": f"{e.start_s:.1f}s-{e.end_s:.1f}s", "summary": e.summary}
        for e in ref.effects
    ]
    prompt = (
        f"Available effects in reference '{ref.title}':\n{json.dumps(eff_list)}\n\n"
        f'Director Alex & Tex just said: "{spoken_text}"\n'
        'Pick the exact matching `effect_id` (or create a clean custom brief if they asked for a variation). '
        'Return ONLY valid JSON: {"effect_id": "...", "extra_direction": "..."}'
    )
    raw = gemini.generate_with_media(prompt=prompt, media_paths=None, tier="flash", temperature=0.1)
    data = _extract_json(raw)
    eid = str(data.get("effect_id") or "")
    matched = next((e for e in ref.effects if e.effect_id == eid), ref.effects[0])
    return {
        "effect_id": matched.effect_id,
        "effect_name": matched.name,
        "extra_direction": str(data.get("extra_direction") or spoken_text).strip(),
    }


def discuss_training_references_with_squad(
    *,
    director_message: str,
    layer_id: str,
    catalog_items: list[FootageCatalogItem],
    queue_suggested_upgrades: bool,
    settings: OCCSettings,
    storage: StorageBackend,
    gemini: GeminiRouter,
) -> dict[str, Any]:
    """Multi-turn Squad Discussion across ALL ingested references, real Layer-2 capabilities,
    installed Cloud Run L4 GPU Workshop gear, and available Footage Catalog — BEFORE building tests!
    """
    msg = director_message.strip()
    if not msg:
        raise ValueError("Say or type a question for the Squad.")

    state = load_training_state(settings, storage)
    ds = DepartmentProfileStore(settings, storage)

    # 1. Summarize ALL ingested references & extracted effects across the board (with exact IDs for 1-click Launch)
    ref_lines: list[str] = []
    valid_targets: dict[tuple[str, str], str] = {}
    for idx, r in enumerate(state.references[:50], start=1):
        eff_bits_list: list[str] = []
        for e in (r.effects or [])[:6]:
            valid_targets[(r.ref_id, e.effect_id)] = f"{e.name} ({r.title[:36]})"
            eff_bits_list.append(
                f"{e.name} (ref_id={r.ref_id}, effect_id={e.effect_id}) [{', '.join(e.required_captains)}, {e.difficulty}]: {e.summary[:90]}"
            )
        eff_bits = "; ".join(eff_bits_list)
        ref_lines.append(f"{idx}. [{r.media_kind.upper()}] {r.title} -> {eff_bits or r.raw_description}")
    refs_ctx = "\n".join(ref_lines) or "(No references ingested yet.)"

    # 2. Live Captain profiles + verified Cloud Run L4 GPU Workshop gear
    cap_ids = ["vfx_foundry", "set_matte", "3d_set_world"] if layer_id == "layer2_vfx" else ["vfx_foundry", "set_matte", "3d_set_world", "color_grade", "captions"]
    cap_lines: list[str] = []
    for cid in cap_ids:
        p = ds.load(cid)
        if p is None:
            continue
        tools_s = ", ".join(f"{t.name}({t.status})" for t in (p.tools_and_capabilities or [])[:8])
        princ_s = "; ".join((p.principles_and_learnings or [])[-4:])
        cap_lines.append(f"- [{cid}] ({p.captain_title}): tools=[{tools_s}] | learnings=[{princ_s}]")
    caps_ctx = "\n".join(cap_lines)

    # 3. Compact Footage Catalog summary (counts & top tags)
    tag_counts: dict[str, int] = {}
    perf_cnt = 0
    broll_cnt = 0
    for c in catalog_items:
        if c.classification == "performance":
            perf_cnt += 1
        else:
            broll_cnt += 1
        for t in (c.summary_tags or []):
            tag_counts[t] = tag_counts.get(t, 0) + 1
    top_tags = ", ".join(f"{k}({v})" for k, v in sorted(tag_counts.items(), key=lambda kv: -kv[1])[:18])
    cat_ctx = f"{len(catalog_items)} real footage clips ({perf_cnt} performance, {broll_cnt} B-roll). Top tags: {top_tags or '(untagged)'}."

    # 4. Recent discussion history
    hist_lines = [
        f"{'DIRECTOR ALEX' if m.role == 'director' else 'LAYER 2 SQUAD'}: {m.text}"
        for m in state.discussion_history[-8:]
    ]
    hist_ctx = "\n".join(hist_lines) or "(Start of discussion.)"

    prompt = (
        "You are the **Layer 2 Cinema Squad** (`VFX Foundry Captain`, `Matte & Rotoscope Captain`, and `3D World & Camera Captain`) "
        "sitting down with Director Alex & Tex in the Training Room to talk honestly about ALL their ingested visual references "
        "and your team's real capabilities BEFORE launching practice renders.\n"
        f"{format_constitution_for_prompt()}\n\n"
        "VERIFIED CLOUD RUN NVIDIA L4 GPU WORKSHOP GEAR ALREADY INSTALLED & PASSED PROVING GROUND (10/10):\n"
        "- `set_matte`: BiRefNet 1024px CUDA foreground cutout (7.5/10), OpenCV optical flow\n"
        "- `3d_set_world`: Blender 4.3.2 OPTIX/CUDA GPU Cycles + GPU OIDN, 5 OpenVDB packs, 3 Poly Haven Night HDRIs, PBR textures, trimesh\n"
        "- `vfx_foundry`: Python CUDA/PyTorch, Kornia, OpenCV, PIL, scikit-image, FFmpeg, PyAV, borderless matte grids, optical displacement\n"
        "- NOT YET STOCKED: Physical torn-paper/crumpled-paper alpha overlay packs, hand-drawn animated scribble frame packs, grunge/halftone film-grain texture packs, custom CRT screen scanline shader packs (can be coded procedurally or sourced as CC0 assets).\n\n"
        f"YOUR LIVE DEPARTMENT PROFILES:\n{caps_ctx}\n\n"
        f"AVAILABLE STUDIO FOOTAGE CATALOG:\n{cat_ctx}\n\n"
        f"ALL INGESTED TRAINING REFERENCES ({len(state.references)} total):\n{refs_ctx}\n\n"
        f"RECENT CONVERSATION:\n{hist_ctx}\n\n"
        f'DIRECTOR ALEX JUST ASKED:\n"""\n{msg}\n"""\n\n'
        "Answer Alex like sharp, honest senior Hollywood department heads — ZERO flattery, ZERO vague hype:\n"
        "- STRICT TRUTH RULE: You are in Discussion Mode — typing a reply does NOT start any Cloud Run GPU jobs or render any video! "
        "NEVER bluff or claim 'we are spinning up L4 GPUs right now', 'renders are running', or 'you will have renders shortly'. "
        "Instead, tell Alex honestly that nothing is rendering yet and point him to the clickable `Launch 4s L4 GPU Test` buttons right below your reply.\n"
        "- Speak directly to what patterns/vibes you see across the whole reference board.\n"
        "- Be brutally clear about what the team can build RIGHT NOW on Cloud L4 GPU vs what needs prep (asset packs, code upgrades, or specific filming with Tex on set!).\n"
        "- Recommend the smartest first 3–5 concrete effects to test AND include their exact `ref_id` and `effect_id` in `recommended_test_targets` so Alex can launch any of them with one click.\n"
        "- Only include `suggested_upgrades` if there are real missing tools/assets worth queuing for batch upgrade.\n"
        "Return ONLY valid JSON:\n"
        '{"reply": "Clear, direct multi-sentence squad response addressing Alex exact question (NEVER claim GPUs are already spinning!)", '
        '"ready_now": ["Effect name — why we can nail it today with current gear"], '
        '"needs_prep": ["Effect name — exact missing asset/tool/filming requirement"], '
        '"recommended_first_tests": ["Concrete effect name from the references to test first"], '
        '"recommended_test_targets": [{"ref_id": "exact_ref_id", "effect_id": "exact_effect_id", "label": "Short clickable test name"}], '
        '"suggested_upgrades": [{"node_id": "vfx_foundry|set_matte|3d_set_world", "text": "Concrete upgrade or asset pack to add"}]}'
    )
    raw = gemini.generate_with_media(prompt=prompt, media_paths=None, tier="pro", temperature=0.2)
    data = _extract_json(raw)

    dir_msg = TrainingDiscussionMessage(
        msg_id=_short_id("dmsg", msg[:30]),
        role="director",
        text=msg,
    )
    sugg_ups = [
        {"node_id": str(u.get("node_id") or "vfx_foundry"), "text": str(u.get("text") or "").strip()}
        for u in (data.get("suggested_upgrades") or [])
        if isinstance(u, dict) and str(u.get("text") or "").strip()
    ][:6]
    rec_targets: list[dict[str, str]] = []
    for t in (data.get("recommended_test_targets") or []):
        if not isinstance(t, dict):
            continue
        rid = str(t.get("ref_id") or "").strip()
        eid = str(t.get("effect_id") or "").strip()
        lbl = str(t.get("label") or "").strip()
        if (rid, eid) in valid_targets:
            rec_targets.append({"ref_id": rid, "effect_id": eid, "label": lbl or valid_targets[(rid, eid)]})
    rec_targets = rec_targets[:12]
    squad_msg = TrainingDiscussionMessage(
        msg_id=_short_id("smsg", str(data.get("reply") or "")[:30]),
        role="squad",
        text=str(data.get("reply") or "Reviewed your references against our current Workshop gear.").strip(),
        ready_now=[str(x).strip() for x in (data.get("ready_now") or []) if str(x).strip()][:12],
        needs_prep=[str(x).strip() for x in (data.get("needs_prep") or []) if str(x).strip()][:12],
        recommended_first_tests=[str(x).strip() for x in (data.get("recommended_first_tests") or []) if str(x).strip()][:12],
        recommended_test_targets=rec_targets,
        suggested_upgrades=sugg_ups,
    )

    state.discussion_history = (state.discussion_history + [dir_msg, squad_msg])[-24:]
    save_training_state(state, settings, storage)

    queued_receipts: list[str] = []
    if queue_suggested_upgrades and sugg_ups:
        valid_l2 = {"vfx_foundry", "set_matte", "3d_set_world"}
        for up in sugg_ups:
            nid = up["node_id"] if up["node_id"] in valid_l2 else "vfx_foundry"
            prof = ds.load(nid)
            if prof is not None:
                prof.director_feedback.append(
                    DirectorFeedbackItem(
                        item_id=_short_id("trn_disc", f"{nid}:{up['text'][:40]}"),
                        text=f"[Training Discussion Prep] {up['text']}",
                        category="upgrade",
                        status="approved",
                        director_note=msg[:240],
                    )
                )
                ds.save(prof)
                queued_receipts.append(f"Pipeline [{nid}] queued prep upgrade: {up['text'][:100]}")

    # Silent fly-on-the-wall Blind Critic absorbs Alex's aesthetic direction quietly!
    _silent_fly_on_the_wall_critic_absorb(
        effect_name="Training Reference Board Discussion",
        director_feedback=msg,
        outcome="iterate",
        settings=settings,
        storage=storage,
        gemini=gemini,
    )

    return {
        "director_message": dir_msg.model_dump(mode="json"),
        "squad_message": squad_msg.model_dump(mode="json"),
        "queued_receipts": queued_receipts,
        "state": state.model_dump(mode="json"),
    }


def queue_training_upgrades_direct(
    *,
    upgrades: list[dict[str, str]],
    director_note: str,
    settings: OCCSettings,
    storage: StorageBackend,
) -> dict[str, Any]:
    """Instantly queue displayed Squad-suggested prep upgrades directly onto each Captain's real Pipeline profile (<1s)."""
    ds = DepartmentProfileStore(settings, storage)
    valid_l2 = {"vfx_foundry", "set_matte", "3d_set_world", "color_grade", "captions"}
    queued_receipts: list[str] = []
    for up in upgrades[:8]:
        if not isinstance(up, dict):
            continue
        utxt = str(up.get("text") or "").strip()
        if not utxt:
            continue
        nid = str(up.get("node_id") or "vfx_foundry").strip()
        if nid not in valid_l2:
            nid = "vfx_foundry"
        prof = ds.load(nid)
        if prof is not None:
            full_txt = f"[Training Discussion Prep] {utxt}"
            if not any(it.text == full_txt for it in prof.director_feedback):
                prof.director_feedback.append(
                    DirectorFeedbackItem(
                        item_id=_short_id("trn_disc", f"{nid}:{utxt[:40]}"),
                        text=full_txt,
                        category="upgrade",
                        status="approved",
                        director_note=(director_note or "Approved from Training Room Squad Discussion")[:240],
                    )
                )
                ds.save(prof)
            queued_receipts.append(f"Pipeline [{nid}] queued prep upgrade: {utxt[:100]}")
    return {"queued_receipts": queued_receipts, "count": len(queued_receipts)}
