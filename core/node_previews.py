"""Fast, cached visual preview generator for the 4-Node Composable DAG Galleries:
  - Node 2 (Set / Background): live matted & despilled frame of Tex composited onto every 2D set.
  - Node 3 (Color Grade): every built-in preset + Saved OCC House Look applied via real `.cube` LUT
    onto the active composited Set + Tex frame (WYSIWYG).
  - Node 4 (Captions & Master): word-highlighted kinetic caption previews + clean uncaptioned master
    composited onto the active composited + graded frame.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.cinema_di import (
    COLOR_ENGINE_VERSION,
    FRENCH_CINEMA_PRESETS,
    analyze_scene_and_adapt_spec,
    apply_cinema_di_to_frame,
    resolve_french_preset,
)
from core.matting_engine import (
    MATTE_ENGINE_VERSION,
    _create_rvm_session,
    composite_still_preview,
    ensure_rvm_model,
    refine_greenscreen_alpha,
    slog3_to_neutral_rec709,
    suppress_green_spill,
)
from core.schemas import CaptionStyleSpec, ColorGradeSpec, GeneratedSetAsset, SavedColorLook
from core.set_generator import BYPASS_SET_ID
from pipeline.stage5_color_grade import COLOR_PRESETS
from pipeline.stage6_captions_audio import CAPTION_STYLES

COLOR_PRESET_DESCRIPTIONS: dict[str, tuple[str, str]] = {
    pid: (str(cfg["label"]), str(cfg["description"]))
    for pid, cfg in FRENCH_CINEMA_PRESETS.items()
}

CAPTION_STYLE_DESCRIPTIONS: dict[str, tuple[str, str]] = {
    "occ_freedom_charter": (
        "OCC Freedom Charter (Signature)",
        "Custom hand-inscribed typeface derived directly from the 1955 Freedom Charter wall + punchline emphasis.",
    ),
    "occ_bold_clean": (
        "Bold Clean (Kinetic)",
        "Uppercase crisp bold typography with active-word amber kinetic highlight.",
    ),
    "occ_gritty_minimal": (
        "Gritty Minimal (Kinetic)",
        "Lowercase editorial Helvetica Neue with subtle active-word emphasis.",
    ),
    "occ_punchline_impact": (
        "Punchline Impact (Kinetic)",
        "Heavy condensed Impact typography, 3-word punchline bursts.",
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


def ensure_single_frame_matte(
    *,
    base_frame_png: Path,
    models_dir: Path,
    out_fg_png: Path,
    out_alpha_png: Path,
    is_log: bool = True,
    is_green_screen: bool = True,
) -> tuple[Path, Path]:
    """Run fast (~0.2s) single-frame RVM matte + despill for instant Set Gallery thumbnails."""
    if out_fg_png.exists() and out_alpha_png.exists() and out_alpha_png.stat().st_size > 500:
        return out_fg_png, out_alpha_png

    bgr = cv2.imread(str(base_frame_png), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Could not read base frame: {base_frame_png}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rec709 = slog3_to_neutral_rec709(rgb) if is_log else rgb

    model_path = ensure_rvm_model(models_dir)
    sess = _create_rvm_session(model_path)
    src_tensor = np.transpose(rec709, (2, 0, 1))[None, ...]
    rec = [np.zeros((1, 1, 1, 1), dtype=np.float32) for _ in range(4)]
    ds_ratio = np.array([0.5], dtype=np.float32)

    # Run 2 passes to let recurrent states settle cleanly on a single frame
    pha_out = None
    for _ in range(2):
        _fgr, pha_out, rec[0], rec[1], rec[2], rec[3] = sess.run(
            None,
            {
                "src": src_tensor,
                "r1i": rec[0],
                "r2i": rec[1],
                "r3i": rec[2],
                "r4i": rec[3],
                "downsample_ratio": ds_ratio,
            },
        )
    assert pha_out is not None
    alpha = refine_greenscreen_alpha(pha_out[0, 0], rec709, is_green_screen=is_green_screen)
    fg_clean = suppress_green_spill(rec709, alpha) if is_green_screen else rec709

    out_fg_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(
        str(out_fg_png),
        cv2.cvtColor(np.clip(fg_clean * 255.0 + 0.5, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR),
    )
    cv2.imwrite(str(out_alpha_png), np.clip(alpha * 255.0 + 0.5, 0, 255).astype(np.uint8))
    return out_fg_png, out_alpha_png


def generate_color_preview_jpg(
    *,
    base_frame_path: Path,
    preset_name: str,
    is_log: bool,
    out_jpg: Path,
    custom_spec: ColorGradeSpec | None = None,
    alpha_png_path: Path | None = None,
) -> Path:
    """Apply the exact v4_resolve_di Cinema DI engine (matte-split + 3-way wheels + HSL +
    Kodak 2383 matrix + shadow clarity + optical halation + 35mm grain) to the active frame."""
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    if out_jpg.exists() and out_jpg.stat().st_size > 1000:
        return out_jpg

    bgr = cv2.imread(str(base_frame_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Could not read base frame for color preview: {base_frame_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    alpha_01: np.ndarray | None = None
    if alpha_png_path is not None and alpha_png_path.exists():
        a_gray = cv2.imread(str(alpha_png_path), cv2.IMREAD_GRAYSCALE)
        if a_gray is not None:
            alpha_01 = a_gray.astype(np.float32) / 255.0

    if custom_spec is not None:
        base_spec = custom_spec.model_copy(update={"apply_slog3_to_rec709": is_log})
    else:
        resolved, _ = resolve_french_preset(preset_name)
        raw_params = dict(COLOR_PRESETS.get(resolved, COLOR_PRESETS["french_nocturne_35mm"]))
        base_spec = ColorGradeSpec(
            preset_name=resolved,
            apply_slog3_to_rec709=is_log,
            **raw_params,  # type: ignore[arg-type]
        )

    adapted_spec, _stats = analyze_scene_and_adapt_spec(rgb, base_spec)
    graded_rgb = apply_cinema_di_to_frame(rgb, adapted_spec, alpha_01=alpha_01, add_grain=True)
    graded_bgr = cv2.cvtColor(
        np.clip(graded_rgb * 255.0 + 0.5, 0, 255).astype(np.uint8),
        cv2.COLOR_RGB2BGR,
    )
    cv2.imwrite(str(out_jpg), graded_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return out_jpg


def generate_caption_preview_jpg(
    *,
    graded_frame_jpg: Path,
    style_name: str,
    sample_text: str,
    out_jpg: Path,
) -> Path:
    """Composite a real word-highlighted kinetic safe-zone caption preview onto the graded frame."""
    from PIL import Image, ImageDraw, ImageFont

    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    if out_jpg.exists() and out_jpg.stat().st_size > 1000:
        return out_jpg

    base_img = Image.open(graded_frame_jpg).convert("RGBA")
    if style_name == "no_captions":
        base_img.convert("RGB").save(out_jpg, quality=90)
        return out_jpg

    from core.font_foundry import apply_freedom_charter_variants, ensure_occ_freedom_charter_font

    w, h = base_img.size
    style_cfg = dict(CAPTION_STYLES.get(style_name, CAPTION_STYLES["occ_freedom_charter"]))
    spec = CaptionStyleSpec(style_name=style_name, **style_cfg)  # type: ignore[arg-type]

    scale = h / 1920.0
    font_size = max(14, int(round(spec.font_size * scale)))
    stroke_w = max(1, int(round(spec.outline_width * scale)))

    is_freedom = "freedom" in style_name.lower() or "freedom" in spec.font_name.lower()
    if is_freedom:
        try:
            font_candidates = [str(ensure_occ_freedom_charter_font())]
        except Exception:
            font_candidates = ["/System/Library/Fonts/Supplemental/Arial Bold.ttf"]
    elif "impact" in spec.font_name.lower():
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
    if not words:
        words = ["HOW", "CAN", "I", "REASON"]
    if spec.uppercase:
        words = [wd.upper() for wd in words]
    if is_freedom:
        words = apply_freedom_charter_variants(" ".join(words)).split(" ")

    active_word_idx = min(len(words) - 1, max(0, len(words) // 2))
    highlight_rgb = (251, 191, 36, 255) if style_name != "occ_punchline_impact" else (56, 217, 255, 255)

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    full_text = " ".join(words)
    bbox = draw.textbbox((0, 0), full_text, font=font_obj, stroke_width=stroke_w)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    x_start = max(14, (w - tw) // 2)
    y_center = max(60, h - int(round(spec.margin_bottom_px * scale)))
    y = y_center - th // 2

    pad_x, pad_y = 11, 7
    draw.rounded_rectangle(
        [x_start - pad_x, y - pad_y, x_start + tw + pad_x, y + th + pad_y],
        radius=9,
        fill=(9, 9, 11, 170),
    )

    # Draw word-by-word with active-word kinetic highlight
    cursor_x = x_start
    space_w = draw.textbbox((0, 0), " ", font=font_obj, stroke_width=stroke_w)[2]
    for idx, word in enumerate(words):
        wb = draw.textbbox((0, 0), word, font=font_obj, stroke_width=stroke_w)
        ww = wb[2] - wb[0]
        color = highlight_rgb if idx == active_word_idx else (245, 245, 245, 255)
        draw.text(
            (cursor_x, y),
            word,
            font=font_obj,
            fill=color,
            stroke_width=stroke_w,
            stroke_fill=(0, 0, 0, 255),
        )
        cursor_x += ww + max(4, space_w)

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
    active_set_id: str,
    available_sets: list[GeneratedSetAsset],
    set_local_paths: dict[str, Path],
    saved_looks: list[SavedColorLook],
    active_color_preset: str,
    active_caption_style: str,
    active_burn_captions: bool,
    active_fade_out_ms: int,
    sample_lyric: str,
    rendered_combos: set[tuple[str, str, str, str, bool]],
    preview_root: Path,
    models_dir: Path,
    cached_mid_fg: Path | None = None,
    cached_mid_alpha: Path | None = None,
) -> dict[str, Any]:
    """Generate/load all 4-node DAG visual gallery previews for a project's active base take."""
    proj_dir = preview_root / project_id
    proj_dir.mkdir(parents=True, exist_ok=True)

    base_png = _extract_mid_portrait_frame(base_video_path, proj_dir / f"{clip_id}_base.png")

    # Neutral Rec.709 preview for "Original Green Screen" bypass card
    bypass_jpg = proj_dir / f"{clip_id}_set_{BYPASS_SET_ID}.jpg"
    if not bypass_jpg.exists():
        bgr = cv2.imread(str(base_png), cv2.IMREAD_COLOR)
        if bgr is not None:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            rec = slog3_to_neutral_rec709(rgb) if is_log else rgb
            cv2.imwrite(
                str(bypass_jpg),
                cv2.cvtColor(np.clip(rec * 255.0 + 0.5, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR),
                [int(cv2.IMWRITE_JPEG_QUALITY), 90],
            )

    # Ensure single-frame matte for instant Set Gallery compositing (version-keyed to MATTE_ENGINE_VERSION)
    if cached_mid_fg and cached_mid_fg.exists() and cached_mid_alpha and cached_mid_alpha.exists():
        fg_still, alpha_still = cached_mid_fg, cached_mid_alpha
    else:
        fg_still, alpha_still = ensure_single_frame_matte(
            base_frame_png=base_png,
            models_dir=models_dir,
            out_fg_png=proj_dir / f"{clip_id}_{MATTE_ENGINE_VERSION}_mid_fg.png",
            out_alpha_png=proj_dir / f"{clip_id}_{MATTE_ENGINE_VERSION}_mid_alpha.png",
            is_log=is_log,
            is_green_screen=True,
        )

    # Resolve legacy preset aliases for matching active highlights cleanly
    saved_look_ids = {lk.look_id for lk in saved_looks}
    resolved_active_color = (
        active_color_preset
        if active_color_preset in saved_look_ids
        else resolve_french_preset(active_color_preset)[0]
    )

    # NODE 2: SET / BACKGROUND GALLERY (keyed by MATTE_ENGINE_VERSION so stale clipped previews never persist)
    set_options: list[dict[str, Any]] = [
        {
            "set_id": BYPASS_SET_ID,
            "label": "Original Green Screen",
            "description": "Unkeyed original studio footage (no background replacement).",
            "subtle_motion": False,
            "preview_url": f"/api/node-preview/{project_id}/{bypass_jpg.name}",
            "active": active_set_id == BYPASS_SET_ID,
            "cached_video": (
                clip_id,
                BYPASS_SET_ID,
                resolved_active_color,
                active_caption_style,
                active_burn_captions,
            )
            in rendered_combos,
        }
    ]

    active_set_frame: Path = base_png
    active_set_label = "Original Green Screen"
    for s in available_sets:
        bg_local = set_local_paths.get(s.set_id)
        if bg_local is None or not bg_local.exists():
            continue
        fname = f"{clip_id}_{MATTE_ENGINE_VERSION}_set_{s.set_id}.jpg"
        out_jpg = proj_dir / fname
        if not out_jpg.exists() or out_jpg.stat().st_size < 1000:
            if s.render_mode == "blender_3d" and s.blender_spec:
                from core.blender_sets import BlenderSetSpec, composite_tex_on_blender_3d_still

                composite_tex_on_blender_3d_still(
                    mid_fg_png=fg_still,
                    mid_alpha_png=alpha_still,
                    blender_bg_png=bg_local,
                    spec=BlenderSetSpec.model_validate(s.blender_spec),
                    out_jpg=out_jpg,
                    target_size=(360, 640),
                )
            else:
                composite_still_preview(
                    mid_fg_png=fg_still,
                    mid_alpha_png=alpha_still,
                    background_image_path=bg_local,
                    out_jpg=out_jpg,
                    target_size=(360, 640),
                    light_wrap_strength=s.light_wrap_strength,
                )
        if s.set_id == active_set_id:
            active_set_frame = out_jpg
            active_set_label = s.label
        set_options.append(
            {
                "set_id": s.set_id,
                "label": s.label,
                "description": s.description,
                "render_mode": s.render_mode,
                "subtle_motion": s.subtle_motion,
                "preview_url": f"/api/node-preview/{project_id}/{fname}",
                "active": s.set_id == active_set_id,
                "cached_video": (
                    clip_id,
                    s.set_id,
                    resolved_active_color,
                    active_caption_style,
                    active_burn_captions,
                )
                in rendered_combos,
            }
        )

    # NODE 3: COLOR GRADE GALLERY (100% honest WYSIWYG Cinema DI on active Set + Tex frame!)
    is_log_for_color = is_log and (active_set_id == BYPASS_SET_ID)
    color_options: list[dict[str, Any]] = []
    active_graded_jpg: Path | None = None

    # 5 French Cinematography Cinema DI Styles
    for preset_name in COLOR_PRESETS:
        label, desc = COLOR_PRESET_DESCRIPTIONS.get(
            preset_name, (preset_name.replace("french_", "").replace("_", " ").title(), "")
        )
        fname = f"{clip_id}_{MATTE_ENGINE_VERSION}_{active_set_id}_{COLOR_ENGINE_VERSION}_color_{preset_name}.jpg"
        jpg = generate_color_preview_jpg(
            base_frame_path=active_set_frame,
            preset_name=preset_name,
            is_log=is_log_for_color,
            out_jpg=proj_dir / fname,
            alpha_png_path=alpha_still if active_set_id != BYPASS_SET_ID else None,
        )
        if preset_name == resolved_active_color:
            active_graded_jpg = jpg
        color_options.append(
            {
                "preset_name": preset_name,
                "label": label,
                "description": desc,
                "preview_url": f"/api/node-preview/{project_id}/{fname}",
                "active": preset_name == resolved_active_color,
                "is_saved_look": False,
                "cached_video": (
                    clip_id,
                    active_set_id,
                    preset_name,
                    active_caption_style,
                    active_burn_captions,
                )
                in rendered_combos,
            }
        )

    # Saved OCC House Looks from OCC Brain
    for look in saved_looks:
        if look.look_id in COLOR_PRESETS:
            continue
        fname = f"{clip_id}_{MATTE_ENGINE_VERSION}_{active_set_id}_{COLOR_ENGINE_VERSION}_color_{look.look_id}.jpg"
        jpg = generate_color_preview_jpg(
            base_frame_path=active_set_frame,
            preset_name=look.look_id,
            is_log=is_log_for_color,
            out_jpg=proj_dir / fname,
            custom_spec=look.spec,
            alpha_png_path=alpha_still if active_set_id != BYPASS_SET_ID else None,
        )
        if look.look_id == resolved_active_color:
            active_graded_jpg = jpg
        color_options.append(
            {
                "preset_name": look.look_id,
                "label": look.name,
                "description": look.description or "Saved OCC house color look",
                "preview_url": f"/api/node-preview/{project_id}/{fname}",
                "active": look.look_id == resolved_active_color,
                "is_saved_look": True,
                "cached_video": (
                    clip_id,
                    active_set_id,
                    look.look_id,
                    active_caption_style,
                    active_burn_captions,
                )
                in rendered_combos,
            }
        )

    if active_graded_jpg is None:
        first_preset = next(iter(COLOR_PRESETS))
        active_graded_jpg = (
            proj_dir
            / f"{clip_id}_{MATTE_ENGINE_VERSION}_{active_set_id}_{COLOR_ENGINE_VERSION}_color_{first_preset}.jpg"
        )

    # NODE 4: CAPTIONS & MASTER GALLERY (Kinetic active-word preview on active Set + Cinema DI Grade!)
    caption_options: list[dict[str, Any]] = []
    for style_key in [*CAPTION_STYLES.keys(), "no_captions"]:
        label, desc = CAPTION_STYLE_DESCRIPTIONS.get(
            style_key, (style_key.replace("occ_", "").replace("_", " ").title(), "")
        )
        burn = style_key != "no_captions"
        resolved_style = style_key if burn else active_caption_style
        fname = (
            f"{clip_id}_{MATTE_ENGINE_VERSION}_{active_set_id}_"
            f"{COLOR_ENGINE_VERSION}_{resolved_active_color}_cap_{style_key}.jpg"
        )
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
        caption_options.append(
            {
                "style_key": style_key,
                "caption_style": style_key if burn else active_caption_style,
                "burn_captions": burn,
                "label": label,
                "description": desc,
                "preview_url": f"/api/node-preview/{project_id}/{fname}",
                "active": is_active,
                "cached_video": (
                    clip_id,
                    active_set_id,
                    resolved_active_color,
                    resolved_style,
                    burn,
                )
                in rendered_combos,
            }
        )

    saved_map = {lk.look_id: lk.name for lk in saved_looks}
    active_color_label = (
        saved_map.get(resolved_active_color)
        or COLOR_PRESET_DESCRIPTIONS.get(resolved_active_color, (resolved_active_color, ""))[0]
    )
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
            "set_id": active_set_id,
            "set_label": active_set_label,
            "color_preset": resolved_active_color,
            "color_label": active_color_label,
            "caption_style": active_caption_style,
            "burn_captions": active_burn_captions,
            "caption_label": active_cap_label,
            "fade_out_ms": active_fade_out_ms,
        },
        "set_options": set_options,
        "color_options": color_options,
        "caption_options": caption_options,
    }
