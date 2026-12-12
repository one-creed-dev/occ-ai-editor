"""Universal Reference Decomposition, Chat-Dump Importer, Tex Character Sheet & Monitor `.cube` Engine.

Powers Pillar 3 of OCC AI Video Editor v2.0:
  - Auto-decomposes uploaded images, video clips, tutorials, or public URLs via Gemini Vision
    into structured OCC Brain signals (palette, color grade targets, lighting, framing, edit rhythm).
  - Parses Instagram DM JSON exports (`message_1.json`) or plain-text link+notes dumps into
    deduplicated references with surrounding conversation context.
  - Builds & persists the consistent `TexCharacterSheet` from Tex's cleanest performance takes.
  - Synthesizes reference-matched `ColorGradeSpec` looks and exports standard 33x33x33 Adobe `.cube`
    files in BOTH Rec.709 and Sony S-Log3 Camera/Monitor formats.
"""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pydantic import BaseModel, Field

from core.config import OCCSettings
from core.gemini_client import GeminiRouter
from core.media_engine import extract_keyframes
from core.schemas import ColorGradeSpec, TexCharacterSheet
from pipeline.stage5_color_grade import bake_cube_lut


class ReferenceDecompositionOutput(BaseModel):
    inferred_category: str = "moodboard"
    summary_descriptors: list[str] = Field(default_factory=list)
    palette_hex: list[str] = Field(default_factory=list)
    lighting_notes: str = ""
    framing_and_motion_notes: str = ""
    edit_rhythm_notes: str = ""
    tutorial_takeaways: list[str] = Field(default_factory=list)
    suggested_tags: list[str] = Field(default_factory=list)
    # Optional color target suggestions (clamped cleanly to ColorGradeSpec bounds)
    exposure_ev: float = 0.0
    contrast: float = 1.12
    saturation: float = 0.90
    temperature_shift: float = 0.0
    tint_shift: float = 0.0
    shadow_lift: float = -0.02
    grain_strength: float = 5.0
    vignette: float = 0.20


class TexSheetVisionOutput(BaseModel):
    summary: str = ""
    appearance_and_wardrobe: list[str] = Field(default_factory=list)
    lighting_profile: list[str] = Field(default_factory=list)
    framing_and_eyeline_rules: list[str] = Field(default_factory=list)
    skin_tone_and_grading_notes: list[str] = Field(default_factory=list)


URL_REGEX = re.compile(r"https?://[^\s<>\"'\)\]]+", re.I)


def extract_palette_and_color_stats(image_path: Path) -> dict[str, Any]:
    """Deterministically extract dominant palette hex colors + exposure/contrast/warmth stats from an image."""
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        return {"palette_hex": [], "color_targets": {}}

    small = cv2.resize(bgr, (160, 160), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    # K-means 5 dominant colors for palette swatches
    pixels = (rgb.reshape(-1, 3) * 255.0).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0)
    _ret, _labels, centers = cv2.kmeans(pixels, 5, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    centers_u8 = np.clip(centers, 0, 255).astype(np.uint8)
    # Sort darkest -> lightest
    order = np.argsort(centers_u8.mean(axis=1))
    palette_hex = [f"#{int(r):02x}{int(g):02x}{int(b):02x}" for r, g, b in centers_u8[order]]

    # Image tonal stats -> gentle ColorGradeSpec targets
    luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    mean_luma = float(np.mean(luma))
    std_luma = float(np.std(luma))
    p05 = float(np.percentile(luma, 5))

    hsv = cv2.cvtColor((rgb * 255.0).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    mean_sat = float(np.mean(hsv[..., 1]) / 255.0)

    warmth = float(np.mean(rgb[..., 0] - rgb[..., 2]))
    green_tint = float(np.mean(rgb[..., 1] - 0.5 * (rgb[..., 0] + rgb[..., 2])))

    exposure_ev = round(float(np.clip((mean_luma - 0.42) * 0.7, -0.35, 0.35)), 3)
    contrast = round(float(np.clip(0.95 + std_luma * 1.15, 0.96, 1.36)), 3)
    # Detect monochrome / black-and-white references accurately (never floor B&W up to 0.65!)
    if mean_sat < 0.075:
        saturation = 0.0
        temp_shift = 0.0
        tint_shift = 0.0
    else:
        saturation = round(float(np.clip(mean_sat * 1.45, 0.15, 1.30)), 3)
        temp_shift = round(float(np.clip(warmth * 1.4, -0.35, 0.35)), 3)
        tint_shift = round(float(np.clip(-green_tint * 0.8, -0.10, 0.10)), 3)
    shadow_lift = round(float(np.clip((p05 - 0.06) * 0.4, -0.06, 0.05)), 3)

    return {
        "palette_hex": palette_hex,
        "color_targets": {
            "exposure_ev": exposure_ev,
            "contrast": contrast,
            "saturation": saturation,
            "temperature_shift": temp_shift,
            "tint_shift": tint_shift,
            "shadow_lift": shadow_lift,
            "highlight_rolloff": 0.92,
            "grain_strength": 5.0,
            "vignette": 0.20,
        },
    }


def decompose_visual_reference(
    *,
    settings: OCCSettings,
    asset_path: Path | None,
    title: str,
    why_occ_likes_it: str,
    conversation_context: str = "",
    hint_category: str = "",
    gemini: GeminiRouter | None = None,
) -> dict[str, Any]:
    """Decompose an image, video clip, or tutorial note into structured OCC Brain signals."""
    image_paths: list[Path] = []
    stats: dict[str, Any] = {"palette_hex": [], "color_targets": {}}

    with tempfile.TemporaryDirectory(prefix="occ_refdec_") as tmp_str:
        tmp_dir = Path(tmp_str)
        if asset_path is not None and asset_path.exists():
            suf = asset_path.suffix.lower()
            if suf in {".png", ".jpg", ".jpeg", ".webp"}:
                image_paths = [asset_path]
                stats = extract_palette_and_color_stats(asset_path)
            elif suf in {".mp4", ".mov", ".mkv", ".webm"}:
                try:
                    frames = extract_keyframes(asset_path, tmp_dir / "kf", count=4)
                    image_paths = frames
                    if frames:
                        stats = extract_palette_and_color_stats(frames[len(frames) // 2])
                except Exception:
                    image_paths = []

        if settings.offline_no_llm:
            return {
                "category": hint_category or "moodboard",
                "extracted_descriptors": [
                    d
                    for d in [
                        why_occ_likes_it.strip() or f"Reference: {title}",
                        f"Palette: {', '.join(stats['palette_hex'][:4])}" if stats["palette_hex"] else "",
                    ]
                    if d
                ],
                "tags": [t for t in [hint_category or "reference", "occ_vault"] if t],
                "structured_signals": {
                    "palette_hex": stats["palette_hex"],
                    "color_targets": stats["color_targets"],
                    "lighting_notes": "Offline heuristic extraction",
                    "framing_and_motion_notes": "",
                    "edit_rhythm_notes": "",
                    "tutorial_takeaways": [],
                },
            }

        router = gemini or GeminiRouter(settings)
        prompt = (
            "You are the Creative Director & Color/VFX Architect for One Creed Collective (UK rap artist Tex).\n"
            f"Reference title: {title}\n"
            f"User note ('Why OCC likes this'): {why_occ_likes_it or 'Not provided'}\n"
            f"Conversation context: {conversation_context or 'None'}\n"
            f"Hint category: {hint_category or 'auto-detect'}\n\n"
            "Analyze the attached visual(s) and/or notes. Decompose what makes this reference valuable into:\n"
            "1. `inferred_category`: one of ['color_grade','set_design','lighting','framing','captions','edit_rhythm','tutorial','tex_character'].\n"
            "2. `summary_descriptors`: 3-5 concise bullets capturing the exact aesthetic/technique.\n"
            "3. `palette_hex`: 4-5 dominant hex colors.\n"
            "4. `lighting_notes`, `framing_and_motion_notes`, `edit_rhythm_notes` (cut pacing/transitions for future v0.3).\n"
            "5. `tutorial_takeaways`: if this is a tutorial or technique demo, list concrete step-by-step takeaways.\n"
            "6. Suggested ColorGradeSpec targets (`exposure_ev`, `contrast`, `saturation`, `temperature_shift`, `tint_shift`, `shadow_lift`, `grain_strength`, `vignette`)."
        )
        try:
            out = router.generate_structured(
                tier="flash",
                prompt=prompt,
                response_schema=ReferenceDecompositionOutput,
                media_paths=image_paths or None,
            )
            valid_cats = {
                "color_grade",
                "set_design",
                "lighting",
                "framing",
                "captions",
                "edit_rhythm",
                "tutorial",
                "tex_character",
            }
            cat = (
                hint_category
                if hint_category in valid_cats
                else (out.inferred_category if out.inferred_category in valid_cats else "moodboard")
            )
            # Blend Gemini's color intent with deterministic image stats when available
            color_targets = dict(stats.get("color_targets") or {})
            if not color_targets:
                color_targets = {
                    "exposure_ev": round(float(np.clip(out.exposure_ev, -0.5, 0.5)), 3),
                    "contrast": round(float(np.clip(out.contrast, 0.9, 1.35)), 3),
                    "saturation": round(float(np.clip(out.saturation, 0.55, 1.35)), 3),
                    "temperature_shift": round(float(np.clip(out.temperature_shift, -0.4, 0.4)), 3),
                    "tint_shift": round(float(np.clip(out.tint_shift, -0.15, 0.15)), 3),
                    "shadow_lift": round(float(np.clip(out.shadow_lift, -0.08, 0.08)), 3),
                    "highlight_rolloff": 0.92,
                    "grain_strength": round(float(np.clip(out.grain_strength, 0.0, 18.0)), 2),
                    "vignette": round(float(np.clip(out.vignette, 0.0, 0.45)), 3),
                }
            return {
                "category": cat,
                "extracted_descriptors": out.summary_descriptors[:6],
                "tags": list(dict.fromkeys([*out.suggested_tags[:6], cat])),
                "structured_signals": {
                    "palette_hex": stats["palette_hex"] or out.palette_hex[:5],
                    "color_targets": color_targets,
                    "lighting_notes": out.lighting_notes,
                    "framing_and_motion_notes": out.framing_and_motion_notes,
                    "edit_rhythm_notes": out.edit_rhythm_notes,
                    "tutorial_takeaways": out.tutorial_takeaways[:6],
                },
            }
        except Exception as exc:
            return {
                "category": hint_category or "moodboard",
                "extracted_descriptors": [
                    why_occ_likes_it.strip() or f"Reference: {title}",
                    f"(Vision decomposition fallback: {exc})",
                ],
                "tags": [hint_category or "reference"],
                "structured_signals": {
                    "palette_hex": stats["palette_hex"],
                    "color_targets": stats["color_targets"],
                },
            }


def fetch_public_url_preview(url: str, output_dir: Path) -> tuple[Path | None, str, str]:
    """Attempt best-effort public metadata + thumbnail fetch via yt-dlp (no login bypass).

    Returns `(local_image_or_video_path, fetched_title, note)`.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    # Try yt-dlp metadata + thumbnail only (fast, tiny, avoids huge downloads)
    try:
        proc = subprocess.run(
            [
                "yt-dlp",
                "--no-playlist",
                "--skip-download",
                "--write-thumbnail",
                "--convert-thumbnails",
                "jpg",
                "--print-json",
                "-o",
                str(output_dir / "ref_%(id)s.%(ext)s"),
                url,
            ],
            capture_output=True,
            text=True,
            timeout=25,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first_line = proc.stdout.strip().splitlines()[0]
            info = json.loads(first_line)
            title = str(info.get("title") or url)
            desc = str(info.get("description") or "")[:300]
            imgs = sorted(output_dir.glob("*.jpg")) + sorted(output_dir.glob("*.png")) + sorted(output_dir.glob("*.webp"))
            return (imgs[0] if imgs else None), title, desc
    except Exception:
        pass
    return None, url, "Public preview unavailable (login-gated or direct page); saved URL + notes cleanly."


def _fix_instagram_mojibake(text: str) -> str:
    """Instagram JSON exports encode UTF-8 bytes as latin-1 escaped strings."""
    try:
        return text.encode("latin-1").decode("utf-8")
    except Exception:
        return text


def parse_chat_dump(raw_text: str) -> list[dict[str, str]]:
    """Parse an Instagram DM JSON export (`message_1.json`) OR plain-text link+notes dump.

    Returns deduplicated items: `[{url, title, context}]`.
    """
    stripped = raw_text.strip()
    if not stripped:
        return []

    items_by_url: dict[str, dict[str, str]] = {}

    # 1. Try Instagram JSON format (`{"messages": [...]}`)
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            data = json.loads(stripped)
            messages = data.get("messages", []) if isinstance(data, dict) else data
            if isinstance(messages, list) and messages and isinstance(messages[0], dict):
                # Instagram stores newest-first; reverse to chronological order
                chrono = list(reversed(messages))
                for idx, msg in enumerate(chrono):
                    urls: list[str] = []
                    content = _fix_instagram_mojibake(str(msg.get("content") or ""))
                    urls.extend(URL_REGEX.findall(content))
                    share = msg.get("share")
                    if isinstance(share, dict) and share.get("link"):
                        urls.append(str(share["link"]))
                    if not urls:
                        continue

                    # Gather ±2 surrounding messages for Alex/Tex context!
                    ctx_lines: list[str] = []
                    for j in range(max(0, idx - 2), min(len(chrono), idx + 3)):
                        m2 = chrono[j]
                        sender = _fix_instagram_mojibake(str(m2.get("sender_name") or ""))
                        txt = _fix_instagram_mojibake(str(m2.get("content") or "")).strip()
                        if txt:
                            ctx_lines.append(f"{sender}: {txt}" if sender else txt)
                    context = " | ".join(ctx_lines)[:500]
                    share_text = (
                        _fix_instagram_mojibake(str(share.get("share_text") or ""))
                        if isinstance(share, dict)
                        else ""
                    )
                    for u in urls:
                        clean_u = u.rstrip(".,;)")
                        if clean_u not in items_by_url:
                            items_by_url[clean_u] = {
                                "url": clean_u,
                                "title": share_text[:80] or clean_u.split("?")[0][-60:],
                                "context": context,
                            }
                if items_by_url:
                    return list(items_by_url.values())
        except Exception:
            pass

    # 2. Fallback: Plain-text / WhatsApp / pasted link list with adjacent commentary
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    for idx, ln in enumerate(lines):
        found = URL_REGEX.findall(ln)
        if not found:
            continue
        ctx_slice = lines[max(0, idx - 1) : min(len(lines), idx + 2)]
        context = " | ".join(ctx_slice)[:500]
        for u in found:
            clean_u = u.rstrip(".,;)")
            if clean_u not in items_by_url:
                note_part = URL_REGEX.sub("", ln).strip(" -:|")
                items_by_url[clean_u] = {
                    "url": clean_u,
                    "title": note_part[:80] or clean_u.split("?")[0][-60:],
                    "context": context,
                }
    return list(items_by_url.values())


def build_tex_character_sheet_from_clips(
    *,
    settings: OCCSettings,
    keyframe_paths: list[Path],
    keyframe_uris: list[str],
    clip_ids: list[str],
    gemini: GeminiRouter | None = None,
) -> TexCharacterSheet:
    """Analyze keyframes from Tex's cleanest takes to build a persistent character & wardrobe sheet."""
    if settings.offline_no_llm or not keyframe_paths:
        return TexCharacterSheet(
            summary="Tex (UK rapper, One Creed Collective) — composed, elusive high-fashion delivery.",
            appearance_and_wardrobe=[
                "Long dark dreads, dark rectangular sunglasses, cream hoodie under olive-green puffer jacket"
            ],
            lighting_profile=[
                "Soft frontal/overhead studio key with moody shadow depth along jawline and jacket folds"
            ],
            framing_and_eyeline_rules=[
                "Waist-up / chest-up eye-level vertical 9:16 portrait framing; clean headroom above crown"
            ],
            skin_tone_and_grading_notes=[
                "Preserve warm natural midtone skin tones; suppress any green-screen bounce on dreads/jawline"
            ],
            reference_clip_ids=clip_ids,
            keyframe_uris=keyframe_uris,
        )

    router = gemini or GeminiRouter(settings)
    out = router.generate_structured(
        tier="flash",
        prompt=(
            "You are building the persistent Character, Wardrobe & Lighting Consistency Sheet for UK rap artist "
            "Tex (One Creed Collective) from these keyframes of his cleanest green-screen performance takes.\n"
            "Return concise, practical production specs covering:\n"
            "- `summary`: 2-sentence visual identity summary\n"
            "- `appearance_and_wardrobe`: hair/dreads, sunglasses, facial hair, hoodie/jacket colors & textures\n"
            "- `lighting_profile`: key light direction, softness, shadow falloff on face/jacket (so future 2D/3D sets match!)\n"
            "- `framing_and_eyeline_rules`: camera height, lens feel, framing, headroom, gaze\n"
            "- `skin_tone_and_grading_notes`: exact skin-tone protection and color/despill notes (especially olive jacket vs green screen!)."
        ),
        media_paths=keyframe_paths[:6],
        response_schema=TexSheetVisionOutput,
    )
    return TexCharacterSheet(
        summary=out.summary,
        appearance_and_wardrobe=out.appearance_and_wardrobe,
        lighting_profile=out.lighting_profile,
        framing_and_eyeline_rules=out.framing_and_eyeline_rules,
        skin_tone_and_grading_notes=out.skin_tone_and_grading_notes,
        reference_clip_ids=clip_ids,
        keyframe_uris=keyframe_uris,
    )


def bake_dual_monitor_cube_luts(
    *,
    spec: ColorGradeSpec,
    output_dir: Path,
    look_id: str,
    size: int = 33,
) -> tuple[Path, Path]:
    """Bake BOTH a Rec.709 33x33x33 `.cube` AND a Sony S-Log3 Camera/Monitor 33x33x33 `.cube`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rec709_spec = spec.model_copy(update={"preset_name": f"{look_id}_rec709", "apply_slog3_to_rec709": False})
    slog3_spec = spec.model_copy(update={"preset_name": f"{look_id}_slog3_monitor", "apply_slog3_to_rec709": True})
    rec_path = bake_cube_lut(rec709_spec, output_dir / f"{look_id}_rec709.cube", size=size)
    slog_path = bake_cube_lut(slog3_spec, output_dir / f"{look_id}_slog3_monitor.cube", size=size)
    return rec_path, slog_path
