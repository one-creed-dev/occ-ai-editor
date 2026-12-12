"""Fast, cached visual preview generator for DAG Node Galleries (Color Grade & Captions).

Generates real portrait still previews from the active base take's mid-passage frame:
  - Color Gallery: applies each COLOR_PRESETS `.cube` 3D LUT + S-Log3 -> Rec.709 curve via FFmpeg.
  - Captions Gallery: composites a real lyric line from the song manifest onto the active
    graded frame using Pillow for each CAPTION_STYLES preset + a clean uncaptioned option.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Any

from core.schemas import CaptionStyleSpec, ColorGradeSpec
from pipeline.stage5_color_grade import COLOR_PRESETS, bake_cube_lut, build_color_filtergraph
from pipeline.stage6_captions_audio import CAPTION_STYLES

COLOR_PRESET_DESCRIPTIONS: dict[str, tuple[str, str]] = {
    "occ_high_fashion_elusive": (
        "High Fashion Elusive",
        "Editorial muted palette, subtle cool tone, soft shadow depth.",
    ),
    "occ_gritty_clean": (
        "Gritty Clean",
        "Balanced punchy contrast, clean natural skin tones, light film grain.",
    ),
    "occ_cold_night": (
        "Cold Night",
        "Deep cool blue-slate shadows, moody high-contrast night vibe.",
    ),
    "occ_warm_cinema": (
        "Warm Cinema",
        "Golden warm highlights, filmic rolloff, richer saturation.",
    ),
    "occ_high_contrast_hood": (
        "High Contrast Hood",
        "Hard crushed blacks, gritty desaturated editorial punch.",
    ),
}

CAPTION_STYLE_DESCRIPTIONS: dict[str, tuple[str, str]] = {
    "occ_bold_clean": (
        "Bold Clean",
        "Uppercase crisp bold white typography in platform safe-zone.",
    ),
    "occ_gritty_minimal": (
        "Gritty Minimal",
        "Lowercase understated Helvetica Neue editorial subtitles.",
    ),
    "occ_punchline_impact": (
        "Punchline Impact",
        "Heavy condensed Impact typography, punchy 3-word chunks.",
    ),
    "no_captions": (
        "No Captions (Clean Master)",
        "Pure uninterrupted visual with locked master audio + fade-out.",
    ),
}


def _extract_mid_portrait_frame(video_path: Path, out_png: Path) -> Path:
    """Extract 1 crisp 360x640 vertical still frame from ~35% into the video."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    if out_png.exists() and out_png.stat().st_size > 1000:
        return out_png

    # Probe duration to seek ~35% in (usually clean mid-verse performance frame)
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        dur = float((probe.stdout or "").strip())
    except ValueError:
        dur = 10.0
    seek_s = max(1.0, min(dur * 0.35, max(dur - 1.0, 1.0)))

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-ss",
            f"{seek_s:.2f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-vf",
            "scale=360:640:force_original_aspect_ratio=increase,crop=360:640",
            str(out_png),
        ],
        check=True,
        capture_output=True,
    )
    return out_png


def generate_color_preview_jpg(
    *,
    base_frame_png: Path,
    preset_name: str,
    is_log: bool,
    out_jpg: Path,
) -> Path:
    """Apply a preset's exact `.cube` 3D LUT + S-Log3 curve to the single portrait frame."""
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    if out_jpg.exists() and out_jpg.stat().st_size > 1000:
        return out_jpg

    raw_params = dict(COLOR_PRESETS.get(preset_name, COLOR_PRESETS["occ_high_fashion_elusive"]))
    spec = ColorGradeSpec(
        preset_name=preset_name,
        apply_slog3_to_rec709=is_log,
        **raw_params,  # type: ignore[arg-type]
    )
    with tempfile.TemporaryDirectory(prefix="occ_colprev_") as tmp_str:
        lut_path = bake_cube_lut(spec, Path(tmp_str) / f"{preset_name}.cube", size=17)
        vf = build_color_filtergraph(baked_lut=lut_path, external_lut=None, spec=spec)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(base_frame_png),
                "-vf",
                vf,
                "-q:v",
                "3",
                str(out_jpg),
            ],
            check=True,
            capture_output=True,
        )
    return out_jpg


def generate_caption_preview_jpg(
    *,
    graded_frame_jpg: Path,
    style_name: str,
    sample_text: str,
    out_jpg: Path,
) -> Path:
    """Composite a real safe-zone caption preview onto the graded 360x640 portrait frame."""
    from PIL import Image, ImageDraw, ImageFont

    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    if out_jpg.exists() and out_jpg.stat().st_size > 1000:
        return out_jpg

    base_img = Image.open(graded_frame_jpg).convert("RGBA")
    if style_name == "no_captions":
        base_img.convert("RGB").save(out_jpg, quality=90)
        return out_jpg

    w, h = base_img.size
    style_cfg = dict(CAPTION_STYLES.get(style_name, CAPTION_STYLES["occ_bold_clean"]))
    spec = CaptionStyleSpec(style_name=style_name, **style_cfg)  # type: ignore[arg-type]

    # Scale font & margins proportionally from 1080x1920 -> 360x640
    scale = h / 1920.0
    font_size = max(14, int(round(spec.font_size * scale)))
    stroke_w = max(1, int(round(spec.outline_width * scale)))

    font_candidates: list[str]
    if "impact" in spec.font_name.lower():
        font_candidates = [
            "/System/Library/Fonts/Supplemental/Impact.ttf",
            "/Library/Fonts/Impact.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        ]
    elif "helvetica" in spec.font_name.lower():
        font_candidates = [
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
        ]
    else:
        font_candidates = [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
        ]

    font_obj = None
    for fc in font_candidates:
        if Path(fc).exists():
            try:
                font_obj = ImageFont.truetype(fc, size=font_size)
                break
            except Exception:
                continue
    if font_obj is None:
        font_obj = ImageFont.load_default()

    words = sample_text.strip().split()[: spec.max_words_per_chunk]
    text = " ".join(words) or "HOW CAN I REASON"
    if spec.uppercase:
        text = text.upper()

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    bbox = draw.textbbox((0, 0), text, font=font_obj, stroke_width=stroke_w)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    x = max(16, (w - tw) // 2)
    y_center = max(60, h - int(round(spec.margin_bottom_px * scale)))
    y = y_center - th // 2

    pad_x, pad_y = 10, 6
    draw.rounded_rectangle(
        [x - pad_x, y - pad_y, x + tw + pad_x, y + th + pad_y],
        radius=8,
        fill=(9, 9, 11, 165),
    )
    draw.text(
        (x, y),
        text,
        font=font_obj,
        fill=(255, 255, 255, 255),
        stroke_width=stroke_w,
        stroke_fill=(0, 0, 0, 255),
    )
    composited = Image.alpha_composite(base_img, overlay).convert("RGB")
    composited.save(out_jpg, quality=90)
    return out_jpg


def build_node_previews_payload(
    *,
    project_id: str,
    base_video_path: Path,
    clip_id: str,
    clip_filename: str,
    is_log: bool,
    active_color_preset: str,
    active_caption_style: str,
    active_burn_captions: bool,
    active_fade_out_ms: int,
    sample_lyric: str,
    rendered_combos: set[tuple[str, str, str, bool]],
    preview_root: Path,
) -> dict[str, Any]:
    """Generate/load all Color & Caption visual gallery previews for a project's active base take."""
    proj_dir = preview_root / project_id
    proj_dir.mkdir(parents=True, exist_ok=True)

    base_png = _extract_mid_portrait_frame(base_video_path, proj_dir / f"{clip_id}_base.png")

    color_options: list[dict[str, Any]] = []
    active_graded_jpg: Path | None = None
    for preset_name in COLOR_PRESETS:
        label, desc = COLOR_PRESET_DESCRIPTIONS.get(
            preset_name, (preset_name.replace("occ_", "").replace("_", " ").title(), "")
        )
        fname = f"{clip_id}_color_{preset_name}.jpg"
        jpg = generate_color_preview_jpg(
            base_frame_png=base_png,
            preset_name=preset_name,
            is_log=is_log,
            out_jpg=proj_dir / fname,
        )
        if preset_name == active_color_preset:
            active_graded_jpg = jpg
        is_cached = (clip_id, preset_name, active_caption_style, active_burn_captions) in rendered_combos
        color_options.append(
            {
                "preset_name": preset_name,
                "label": label,
                "description": desc,
                "preview_url": f"/api/node-preview/{project_id}/{fname}",
                "active": preset_name == active_color_preset,
                "cached_video": is_cached,
            }
        )

    if active_graded_jpg is None:
        active_graded_jpg = proj_dir / f"{clip_id}_color_{next(iter(COLOR_PRESETS))}.jpg"

    caption_options: list[dict[str, Any]] = []
    for style_key in [*CAPTION_STYLES.keys(), "no_captions"]:
        label, desc = CAPTION_STYLE_DESCRIPTIONS.get(
            style_key, (style_key.replace("occ_", "").replace("_", " ").title(), "")
        )
        burn = style_key != "no_captions"
        resolved_style = style_key if burn else active_caption_style
        fname = f"{clip_id}_{active_color_preset}_cap_{style_key}.jpg"
        generate_caption_preview_jpg(
            graded_frame_jpg=active_graded_jpg,
            style_name=style_key,
            sample_text=sample_lyric,
            out_jpg=proj_dir / fname,
        )
        is_active = (
            (not active_burn_captions and style_key == "no_captions")
            or (active_burn_captions and style_key == active_caption_style)
        )
        is_cached = (clip_id, active_color_preset, resolved_style, burn) in rendered_combos
        caption_options.append(
            {
                "style_key": style_key,
                "caption_style": style_key if burn else active_caption_style,
                "burn_captions": burn,
                "label": label,
                "description": desc,
                "preview_url": f"/api/node-preview/{project_id}/{fname}",
                "active": is_active,
                "cached_video": is_cached,
            }
        )

    active_color_label = COLOR_PRESET_DESCRIPTIONS.get(
        active_color_preset, (active_color_preset, "")
    )[0]
    active_cap_label = (
        CAPTION_STYLE_DESCRIPTIONS["no_captions"][0]
        if not active_burn_captions
        else CAPTION_STYLE_DESCRIPTIONS.get(active_caption_style, (active_caption_style, ""))[0]
    )

    return {
        "project_id": project_id,
        "active_recipe": {
            "clip_id": clip_id,
            "clip_filename": clip_filename,
            "color_preset": active_color_preset,
            "color_label": active_color_label,
            "caption_style": active_caption_style,
            "burn_captions": active_burn_captions,
            "caption_label": active_cap_label,
            "fade_out_ms": active_fade_out_ms,
        },
        "color_options": color_options,
        "caption_options": caption_options,
    }
