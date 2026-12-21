"""Stage 6: Typography, Safe-Zone Kinetic Captions & Master Audio Lock.

Consumes a locked Stage 5 graded timeline, generates `9:16` platform-safe ASS/libass
kinetic captions synced to Stage 1 word/line timestamps, locks the uncompressed song
master with configurable end-of-reel audio fade-out (muting camera scratch), checks
integrated loudness (LUFS via FFmpeg ebur128), and exports BOTH:
  - `final_clean.mp4` (pure locked master audio)
  - `final_sfx.mp4`   (master audio + subtle cut accents when multi-cut)
into `gs://occ-final-renders` (or local workspace mirror).
"""

from __future__ import annotations

import re
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

from core.config import OCCSettings
from core.font_foundry import (
    FREEDOM_CHARTER_FONT_FAMILY,
    apply_freedom_charter_variants,
    ensure_occ_freedom_charter_font,
)
from core.occ_brain import OCCBrain
from core.qc_reviewer import (
    audit_caption_timing_integrity,
    audit_final_render_exposure,
    repair_word_timestamps,
)
from core.schemas import (
    CaptionEvent,
    CaptionStyleSpec,
    CritiqueResult,
    DecisionOption,
    SongManifest,
    StageDecisionTrail,
    StageSnapshot,
    WordTimestamp,
)
from core.storage import StorageBackend, build_storage
from core.versioning import StageVersionManager
from pipeline.stage1_song_library import SongLibraryService
from pipeline.stage3_rough_cut import render_timeline_video
from pipeline.stage5_color_grade import bake_cube_lut, build_color_filtergraph

CAPTION_ENGINE_VERSION = "v6_freedom_charter_v2_multivariant"

CAPTION_STYLES: dict[str, dict[str, object]] = {
    "occ_freedom_charter": {
        "font_name": FREEDOM_CHARTER_FONT_FAMILY,
        "font_size": 58,
        "primary_color_ass": "&H00F2F2F5",
        "highlight_color_ass": "&H0042C2F5",
        "outline_color_ass": "&H0008080A",
        "outline_width": 4.0,
        "shadow_depth": 2.5,
        "uppercase": True,
        "margin_bottom_px": 430,
        "max_words_per_chunk": 4,
    },
    "occ_bold_clean": {
        "font_name": "Arial",
        "font_size": 60,
        "primary_color_ass": "&H00FFFFFF",
        "highlight_color_ass": "&H0038D9FF",
        "outline_color_ass": "&H00000000",
        "outline_width": 3.5,
        "shadow_depth": 1.5,
        "uppercase": True,
        "margin_bottom_px": 440,
        "max_words_per_chunk": 4,
    },
    "occ_gritty_minimal": {
        "font_name": "Helvetica Neue",
        "font_size": 52,
        "primary_color_ass": "&H00E8E8E8",
        "highlight_color_ass": "&H00455BFF",
        "outline_color_ass": "&H00080808",
        "outline_width": 2.5,
        "shadow_depth": 2.0,
        "uppercase": False,
        "margin_bottom_px": 460,
        "max_words_per_chunk": 5,
    },
    "occ_punchline_impact": {
        "font_name": "Impact",
        "font_size": 68,
        "primary_color_ass": "&H00FFFFFF",
        "highlight_color_ass": "&H0026FFCC",
        "outline_color_ass": "&H00000000",
        "outline_width": 4.5,
        "shadow_depth": 2.0,
        "uppercase": True,
        "margin_bottom_px": 480,
        "max_words_per_chunk": 3,
    },
}


def _ms_to_ass_time(ms: int) -> str:
    ms = max(0, ms)
    cs = (ms // 10) % 100
    secs = (ms // 1000) % 60
    mins = (ms // 60_000) % 60
    hrs = ms // 3_600_000
    return f"{hrs}:{mins:02d}:{secs:02d}.{cs:02d}"


def _escape_ass_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def _escape_ffmpeg_path(path: Path) -> str:
    raw = str(path.resolve())
    return raw.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


_ADLIB_SINGLE_TOKENS = frozenset(
    {"uh", "uhh", "yeah", "yea", "yo", "ay", "ayy", "woo", "skrrt", "brr", "huh", "nah", "mm", "hmm"}
)


def strip_adlib_words(words: list[WordTimestamp]) -> list[WordTimestamp]:
    """Filter parenthetical/bracketed ad-libs and trailing post-question echo ad-libs (e.g. 'You can't')."""
    out: list[WordTimestamp] = []
    in_parens = False
    n = len(words)
    for i, w in enumerate(words):
        raw = w.text.strip()
        if not raw:
            continue
        # Strip (...) or [...] ad-lib spans
        if raw.startswith("(") or raw.startswith("["):
            in_parens = True
        if in_parens:
            if raw.endswith(")") or raw.endswith("]"):
                in_parens = False
            continue
        clean_tok = re.sub(r"[^a-z']", "", raw.lower())
        # Strip trailing short echo ad-lib right at the end of a window after terminal '?' (e.g. "...racists? You can't")
        if (
            out
            and out[-1].text.rstrip().endswith("?")
            and i >= n - 2
            and len(raw) <= 8
        ):
            # Skip remaining 1-2 word trailing ad-lib right after a closing question at reel end
            break
        # Strip isolated standalone vocal filler ad-libs separated by a pause (>350ms gap before & after)
        prev_gap = (w.start_ms - out[-1].end_ms) if out else 999
        next_gap = (words[i + 1].start_ms - w.end_ms) if i + 1 < n else 999
        if clean_tok in _ADLIB_SINGLE_TOKENS and prev_gap > 350 and next_gap > 250:
            continue
        out.append(w)
    return out


def build_caption_events(
    manifest: SongManifest,
    window_start_ms: int,
    window_end_ms: int,
    style: CaptionStyleSpec,
    caption_adlibs: bool = False,
) -> list[CaptionEvent]:
    """Slice Stage 1 word/line timestamps into reel-relative safe-zone caption chunks."""
    # Safety net: guarantee strictly monotonic, non-collapsed word timestamps so unmatched runs never skip!
    clean_words, _ = repair_word_timestamps(manifest.words)
    window_words: list[WordTimestamp] = [
        w
        for w in clean_words
        if w.end_ms > window_start_ms and w.start_ms < window_end_ms
    ]
    if not caption_adlibs and window_words:
        window_words = strip_adlib_words(window_words)
    events: list[CaptionEvent] = []
    if window_words:
        from nodes.sync_audio.song_intel import segment_words_into_editorial_phrases

        # Use persisted SongDramaMap phrases if present, else compute natural breath/punctuation phrases cleanly
        drama = manifest.drama_map
        phrases_in_window = (
            [
                p
                for p in drama.phrases
                if p.end_ms > window_start_ms and p.start_ms < window_end_ms
            ]
            if drama and drama.phrases
            else []
        )

        grouped_chunks: list[tuple[list[WordTimestamp], str, bool]] = []
        if phrases_in_window:
            used_indices: set[int] = set()
            for ph in phrases_in_window:
                ph_words = [
                    (i, w)
                    for i, w in enumerate(window_words)
                    if i not in used_indices
                    and w.end_ms > ph.start_ms - 25
                    and w.start_ms < ph.end_ms + 25
                ]
                if not ph_words:
                    continue
                for i, _ in ph_words:
                    used_indices.add(i)
                words_only = [w for _, w in ph_words]
                # Guard against overly long phrases while keeping solo_impact / tight_pair intact
                if len(words_only) > max(style.max_words_per_chunk, 4):
                    for sub_i in range(0, len(words_only), style.max_words_per_chunk):
                        grouped_chunks.append(
                            (words_only[sub_i : sub_i + style.max_words_per_chunk], "clause", ph.is_punchline)
                        )
                else:
                    grouped_chunks.append((words_only, ph.display_mode, ph.is_punchline))
        else:
            auto_phrases = segment_words_into_editorial_phrases(
                window_words,
                max_clause_words=style.max_words_per_chunk,
            )
            cursor = 0
            for ph in auto_phrases:
                n_toks = max(1, len(ph.text.split()))
                chunk = window_words[cursor : cursor + n_toks]
                cursor += len(chunk)
                if chunk:
                    grouped_chunks.append((chunk, ph.display_mode, ph.is_punchline))
            if cursor < len(window_words):
                grouped_chunks.append((window_words[cursor:], "clause", False))

        for chunk, d_mode, is_punch in grouped_chunks:
            if not chunk:
                continue
            rel_words: list[WordTimestamp] = []
            for w in chunk:
                s = max(0, w.start_ms - window_start_ms)
                e = max(s + 40, min(window_end_ms - window_start_ms, w.end_ms - window_start_ms))
                rel_words.append(w.model_copy(update={"start_ms": s, "end_ms": e}))
            raw_text = " ".join(w.text for w in rel_words)
            events.append(
                CaptionEvent(
                    start_ms=rel_words[0].start_ms,
                    end_ms=rel_words[-1].end_ms,
                    text=raw_text.upper() if style.uppercase else raw_text,
                    words=rel_words,
                    display_mode=d_mode if d_mode in ("normal", "solo_impact", "tight_pair", "clause") else "clause",  # type: ignore[arg-type]
                    is_punchline=is_punch,
                )
            )
        return events

    # Fallback to line-level timestamps if word timestamps are absent
    for ln in manifest.lines:
        if ln.end_ms <= window_start_ms or ln.start_ms >= window_end_ms:
            continue
        s = max(0, ln.start_ms - window_start_ms)
        e = max(s + 200, min(window_end_ms - window_start_ms, ln.end_ms - window_start_ms))
        txt = ln.text.upper() if style.uppercase else ln.text
        events.append(CaptionEvent(start_ms=s, end_ms=e, text=txt))
    return events


def render_ass_file(
    events: list[CaptionEvent],
    style: CaptionStyleSpec,
    *,
    play_res_x: int = 1080,
    play_res_y: int = 1920,
    output_path: Path,
) -> Path:
    """Write an ASS subtitle file with active-word highlight karaoke & 9:16 safe-zone margins."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {play_res_x}
PlayResY: {play_res_y}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: OCCMain,{style.font_name},{style.font_size},{style.highlight_color_ass},{style.primary_color_ass},{style.outline_color_ass},&H80000000,-1,0,0,0,100,100,0,0,1,{style.outline_width},{style.shadow_depth},2,{style.margin_left_px},{style.margin_right_px},{style.margin_bottom_px},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    dialog_lines: list[str] = []
    for ev in events:
        start_s = _ms_to_ass_time(ev.start_ms)
        end_s = _ms_to_ass_time(ev.end_ms)
        if ev.words:
            # Active-word karaoke fill (\kf in centiseconds) highlights each spoken word in time
            pieces: list[str] = []
            for w in ev.words:
                dur_cs = max(4, int(round((w.end_ms - w.start_ms) / 10.0)))
                word_txt = w.text.upper() if style.uppercase else w.text
                pieces.append(f"{{\\kf{dur_cs}}}{_escape_ass_text(word_txt)}")
            text_payload = " ".join(pieces)
        else:
            text_payload = _escape_ass_text(ev.text)
        dialog_lines.append(f"Dialogue: 0,{start_s},{end_s},OCCMain,,0,0,0,,{text_payload}")

    output_path.write_text(header + "\n".join(dialog_lines) + "\n", encoding="utf-8")
    return output_path


@lru_cache(maxsize=8)
def ffmpeg_has_filter(filter_name: str) -> bool:
    """Return True if the installed FFmpeg binary includes `filter_name`."""
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-filters"],
        capture_output=True,
        check=False,
    )
    out = proc.stdout.decode("utf-8", errors="replace")
    return bool(re.search(rf"\s{re.escape(filter_name)}\s+", out))


def resolve_caption_font_path(font_name: str) -> str | None:
    """Resolve a caption font name cleanly, loading OCC's custom Freedom Charter `.ttf` first."""
    fname_lower = font_name.lower()
    if "freedom" in fname_lower or "charter" in fname_lower:
        try:
            return str(ensure_occ_freedom_charter_font())
        except Exception:
            pass
    if "impact" in fname_lower:
        candidates = [
            "/System/Library/Fonts/Supplemental/Impact.ttf",
            "/Library/Fonts/Impact.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
    elif "helvetica" in fname_lower:
        candidates = [
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    else:
        candidates = [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
    for fc in candidates:
        if Path(fc).exists():
            return fc
    return None


def detect_emphasis_words(events: list[CaptionEvent]) -> set[str]:
    """Identify punchline / bar-ending / high-impact words for tasteful subtle emphasis."""
    stop = {
        "THE", "AND", "FOR", "YOU", "YOUR", "THAT", "THIS", "WITH", "FROM", "HAVE",
        "JUST", "LIKE", "WHAT", "WHEN", "THEN", "THEY", "THEM", "INTO", "OVER",
    }
    emph: set[str] = set()
    for ev in events:
        toks = [t.strip() for t in ev.text.split() if t.strip()]
        if not toks:
            continue
        # Bar-ending rhyme word or question/exclamation punchline
        last_clean = re.sub(r"[^A-Za-z0-9']", "", toks[-1]).upper()
        if len(last_clean) >= 4 and last_clean not in stop:
            emph.add(last_clean)
        for tok in toks:
            if tok.endswith(("?", "!")):
                c = re.sub(r"[^A-Za-z0-9']", "", tok).upper()
                if len(c) >= 3:
                    emph.add(c)
    return emph


def clamp_visual_lead_for_cuts(
    raw_start_s: float,
    visual_lead_s: float,
    cut_timestamps_s: list[float] | None,
) -> float:
    """Apply -80ms beat anticipation lead unless it would bleed across a hard B-roll cut boundary."""
    anticipated = max(0.0, raw_start_s - visual_lead_s)
    if not cut_timestamps_s:
        return anticipated
    for cut_s in cut_timestamps_s:
        if anticipated < cut_s <= raw_start_s:
            return max(0.0, cut_s)
    return anticipated


def compute_dynamic_caption_contrast_params(
    bg_luma_0_255: float,
    *,
    is_freedom: bool = False,
) -> dict[str, Any]:
    """Scale caption scrim alpha, drop-shadow alpha, and stroke width dynamically from local background luminance."""
    luma_norm = max(0.0, min(1.0, bg_luma_0_255 / 255.0))
    # Brighter scenes get stronger scrim + drop-shadow + stroke so text stays crisp across rapid B-roll cuts
    base_scrim = 108 if is_freedom else 155
    scrim_alpha = int(round(base_scrim + luma_norm * 78))
    shadow_alpha = int(round(170 + luma_norm * 75))
    stroke_scale = round(1.0 + luma_norm * 0.45, 2)
    return {
        "scrim_alpha": min(230, scrim_alpha),
        "shadow_alpha": min(245, shadow_alpha),
        "stroke_scale": stroke_scale,
    }


def _integrate_caption_film_grain(rgba_img: Any, *, seed: int = 0, grain_sigma: float = 4.5) -> Any:
    """Subtle optical softening + alpha-masked 35mm monochrome grain so captions sit inside the film stock."""
    import numpy as np
    from PIL import Image, ImageFilter  # type: ignore[import-untyped]

    softened = rgba_img.filter(ImageFilter.GaussianBlur(radius=0.32))
    arr = np.asarray(softened, dtype=np.float32).copy()
    alpha_mask = arr[..., 3] > 24.0
    if np.any(alpha_mask):
        rng = np.random.default_rng(seed + 1337)
        noise = rng.normal(0.0, grain_sigma, size=arr[..., 0].shape).astype(np.float32)
        for ch in range(3):
            arr[..., ch] = np.where(alpha_mask, np.clip(arr[..., ch] + noise, 0.0, 255.0), arr[..., ch])
    return Image.fromarray(arr.astype(np.uint8), mode="RGBA")


def render_caption_overlay_pngs(
    events: list[CaptionEvent],
    style: CaptionStyleSpec,
    *,
    width: int,
    height: int,
    output_dir: Path,
    emphasis_words: set[str] | None = None,
    cut_timestamps_s: list[float] | None = None,
    bg_luma_by_event: list[float] | None = None,
    film_integrate: bool = True,
) -> list[tuple[Path, float, float]]:
    """Render word-highlighted kinetic safe-zone RGBA caption PNG overlays via Pillow."""
    try:
        from PIL import Image, ImageDraw, ImageFont  # type: ignore[import-untyped]
    except ImportError:
        return []

    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_font = resolve_caption_font_path(style.font_name)
    is_freedom = "freedom" in style.style_name.lower() or "freedom" in style.font_name.lower()
    emph_set = emphasis_words if emphasis_words is not None else detect_emphasis_words(events)

    # Scale font & margins proportionally to render resolution (reference 1080x1920)
    scale = height / 1920.0
    font_size = max(18, int(round(style.font_size * scale)))
    stroke_w = max(2, int(round(style.outline_width * scale)))

    font_obj = None
    font_emph = None
    font_solo = None
    if resolved_font:
        try:
            font_obj = ImageFont.truetype(resolved_font, size=font_size)
            font_emph = ImageFont.truetype(resolved_font, size=max(font_size + 2, int(round(font_size * 1.10))))
            font_solo = ImageFont.truetype(resolved_font, size=max(font_size + 6, int(round(font_size * 1.24))))
        except Exception:
            font_obj = None
    if font_obj is None:
        font_obj = ImageFont.load_default()
        font_emph = font_obj
        font_solo = font_obj
    assert font_emph is not None and font_solo is not None

    highlight_rgba = (
        (56, 217, 255, 255)
        if style.style_name == "occ_punchline_impact"
        else ((245, 194, 66, 255) if is_freedom else (251, 191, 36, 255))
    )

    overlays: list[tuple[Path, float, float]] = []
    margin_l = int(round(style.margin_left_px * scale))
    margin_r = int(round(style.margin_right_px * scale))
    safe_w = max(180, width - margin_l - margin_r)
    y_center = max(int(round(120 * scale)), height - int(round(style.margin_bottom_px * scale)))

    # Support true 1-word-at-a-time snappy highlighting across full 40s reels (up to 190 words)
    # and apply -80ms visual anticipation lead so highlights snap RIGHT on the beat instead of lagging!
    max_overlays = 190
    visual_lead_s = 0.08
    total_word_slots = sum(max(1, len(ev.words)) for ev in events)
    step_size = 1 if total_word_slots <= max_overlays else 2

    ov_idx = 0
    for ev_idx, ev in enumerate(events):
        if ov_idx >= max_overlays:
            break
        raw_words = [w.text.strip() for w in ev.words if w.text.strip()] if ev.words else ev.text.strip().split()
        if not raw_words:
            continue
        display_words = [w.upper() for w in raw_words] if style.uppercase else raw_words
        if is_freedom:
            joined_var = apply_freedom_charter_variants(" ".join(display_words), seed_offset=ev_idx)
            render_words = joined_var.split(" ")
            if len(render_words) != len(display_words):
                render_words = [
                    apply_freedom_charter_variants(wd, seed_offset=ev_idx + idx)
                    for idx, wd in enumerate(display_words)
                ]
        else:
            render_words = display_words

        # Build per-word time slices with cut-aware -80ms visual lead (clamped at B-roll cut boundaries!)
        slices: list[tuple[int, float, float]] = []
        chunk_end_s = max(0.04, ev.end_ms / 1000.0 - visual_lead_s)
        if ev.words and len(ev.words) == len(display_words):
            for wi in range(0, len(ev.words), step_size):
                raw_ws = ev.words[wi].start_ms / 1000.0
                w_start = clamp_visual_lead_for_cuts(raw_ws, visual_lead_s, cut_timestamps_s)
                end_slot = min(wi + step_size - 1, len(ev.words) - 1)
                w_end = max(w_start + 0.04, ev.words[end_slot].end_ms / 1000.0 - visual_lead_s)
                if wi + step_size < len(ev.words):
                    next_raw = ev.words[wi + step_size].start_ms / 1000.0
                    next_s = clamp_visual_lead_for_cuts(next_raw, visual_lead_s, cut_timestamps_s)
                    w_end = max(w_end, min(next_s, chunk_end_s))
                else:
                    w_end = max(w_end, chunk_end_s)
                if w_end > w_start + 0.02:
                    slices.append((wi, w_start, w_end))
        if not slices:
            s0 = clamp_visual_lead_for_cuts(ev.start_ms / 1000.0, visual_lead_s, cut_timestamps_s)
            slices = [(0, s0, max(s0 + 0.04, chunk_end_s))]

        # Measure full line width & wrap to 2 lines if wider than safe_w (solo_impact renders +24% larger!)
        is_solo_event = ev.display_mode == "solo_impact" and len(render_words) <= 2
        ev_base_font = font_solo if is_solo_event else font_obj
        ev_line_h = int(round(font_size * (1.42 if is_solo_event else 1.28)))
        probe_img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        probe_draw = ImageDraw.Draw(probe_img)
        space_w = max(6, probe_draw.textbbox((0, 0), " ", font=ev_base_font, stroke_width=stroke_w)[2])
        word_widths = [
            probe_draw.textbbox((0, 0), wd, font=ev_base_font, stroke_width=stroke_w)[2]
            - probe_draw.textbbox((0, 0), wd, font=ev_base_font, stroke_width=stroke_w)[0]
            for wd in render_words
        ]
        total_w = sum(word_widths) + space_w * max(0, len(display_words) - 1)
        if total_w > safe_w and len(display_words) >= 3:
            split_at = len(display_words) // 2
            lines_idx = [list(range(0, split_at)), list(range(split_at, len(display_words)))]
        else:
            lines_idx = [list(range(len(display_words)))]

        line_h = ev_line_h
        pad_x = max(12, int(round(22 * scale)))
        pad_y = max(7, int(round(12 * scale)))

        for active_wi, s_sec, e_sec in slices:
            if ov_idx >= max_overlays:
                break
            active_set = set(range(active_wi, min(active_wi + step_size, len(display_words))))
            img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            draw = ImageDraw.Draw(img)

            block_h = line_h * len(lines_idx)
            max_line_w = max(
                sum(word_widths[i] for i in ln) + space_w * max(0, len(ln) - 1)
                for ln in lines_idx
            )
            bx0 = max(margin_l, (width - max_line_w) // 2)
            by0 = y_center - block_h // 2

            # Dynamic luminance-aware scrim & stroke so text stays legible across bright or dark B-roll cuts
            ev_luma = (
                bg_luma_by_event[ev_idx]
                if bg_luma_by_event and ev_idx < len(bg_luma_by_event)
                else (60.0 if is_freedom else 90.0)
            )
            dyn = compute_dynamic_caption_contrast_params(ev_luma, is_freedom=is_freedom)
            bg_alpha = dyn["scrim_alpha"]
            shadow_alpha = dyn["shadow_alpha"]
            eff_stroke_w = max(2, int(round(stroke_w * dyn["stroke_scale"])))
            draw.rounded_rectangle(
                [bx0 - pad_x, by0 - pad_y, bx0 + max_line_w + pad_x, by0 + block_h + pad_y],
                radius=max(8, int(round(14 * scale))),
                fill=(8, 8, 10, bg_alpha),
            )

            shadow_off = max(2, int(round(style.shadow_depth * scale * 1.4)))
            for li, ln in enumerate(lines_idx):
                lw = sum(word_widths[i] for i in ln) + space_w * max(0, len(ln) - 1)
                cx = max(margin_l, (width - lw) // 2)
                cy = by0 + li * line_h
                for wi in ln:
                    wd_clean = re.sub(r"[^A-Za-z0-9']", "", display_words[wi]).upper()
                    is_active = wi in active_set
                    is_punch = is_active and (wd_clean in emph_set or ev.is_punchline)
                    use_font = font_solo if is_solo_event else (font_emph if is_punch else font_obj)
                    y_nudge = -max(1, int(round(font_size * 0.05))) if is_punch else 0
                    fill_col = highlight_rgba if is_active else (246, 244, 236, 255)
                    # Crisp film drop-shadow for editorial legibility against any color grade
                    draw.text(
                        (cx + shadow_off, cy + y_nudge + shadow_off),
                        render_words[wi],
                        font=use_font,
                        fill=(0, 0, 0, shadow_alpha),
                        stroke_width=eff_stroke_w,
                        stroke_fill=(0, 0, 0, shadow_alpha),
                    )
                    draw.text(
                        (cx, cy + y_nudge),
                        render_words[wi],
                        font=use_font,
                        fill=fill_col,
                        stroke_width=eff_stroke_w,
                        stroke_fill=(8, 8, 10, 255),
                    )
                    cx += word_widths[wi] + space_w

            if film_integrate:
                img = _integrate_caption_film_grain(img, seed=ov_idx)
            png_path = output_dir / f"cap_{ov_idx:03d}.png"
            img.save(png_path)
            overlays.append((png_path, s_sec, e_sec))
            ov_idx += 1

    # Strictly enforce monotonic, non-overlapping intervals across ALL word slices & chunk boundaries
    # so two caption blocks can NEVER appear simultaneously on any transition frame.
    cleaned: list[tuple[Path, float, float]] = []
    for png_p, raw_s, raw_e in sorted(overlays, key=lambda x: (x[1], x[2])):
        s_val = round(raw_s, 3)
        e_val = round(raw_e, 3)
        if cleaned:
            prev_p, prev_s, prev_e = cleaned[-1]
            if prev_e >= s_val - 0.004:
                new_prev_e = round(max(prev_s + 0.015, s_val - 0.005), 3)
                cleaned[-1] = (prev_p, prev_s, new_prev_e)
                s_val = round(max(s_val, new_prev_e + 0.005), 3)
        if e_val > s_val + 0.015:
            cleaned.append((png_p, s_val, e_val))
    return cleaned


def measure_integrated_lufs(media_path: Path) -> float | None:
    """Measure integrated loudness (LUFS) using FFmpeg's ebur128 filter."""
    proc = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "info",
            "-i",
            str(media_path),
            "-af",
            "ebur128=peak=true",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        check=False,
    )
    stderr = proc.stderr.decode("utf-8", errors="replace")
    matches = re.findall(r"I:\s*(-?\d+(?:\.\d+)?)\s*LUFS", stderr)
    if not matches:
        return None
    try:
        return round(float(matches[-1]), 2)
    except ValueError:
        return None


class Stage6CaptionsAudioService:
    """Renders safe-zone kinetic captions + locked master audio with fade-out & dual-mix export."""

    def __init__(
        self,
        settings: OCCSettings,
        storage: StorageBackend | None = None,
        song_service: SongLibraryService | None = None,
        versioning: StageVersionManager | None = None,
        brain: OCCBrain | None = None,
    ) -> None:
        self.settings = settings
        self.storage = storage or build_storage(settings)
        self.song_service = song_service or SongLibraryService(settings, storage=self.storage)
        self.versioning = versioning or StageVersionManager(settings, storage=self.storage)
        self.brain = brain or OCCBrain(settings, storage=self.storage)

    def run(
        self,
        *,
        project_id: str,
        caption_style_name: str | None = None,
        burn_captions: bool = True,
        fade_in_ms: int | None = None,
        fade_out_ms: int | None = None,
        stage5_version: int | None = None,
        export_dual_audio: bool = True,
        full_resolution: bool = False,
        effect_id: str | None = None,
    ) -> StageSnapshot:
        """Run Stage 6 ONLY on top of the locked Stage 5 graded timeline."""
        parent_stage: str = "stage5_color"
        parent_snap = self.versioning.get_snapshot(project_id, "stage5_color", stage5_version)
        if parent_snap is None:
            parent_stage = "stage3_rough"
            parent_snap = self.versioning.get_snapshot(project_id, "stage3_rough")
        if parent_snap is None:
            raise FileNotFoundError(
                f"No stage5_color or stage3_rough snapshot found for project '{project_id}'."
            )

        upstream_tl = self.versioning.get_timeline(
            project_id,
            parent_stage,  # type: ignore[arg-type]
            parent_snap.version,
            "A",
        )
        if upstream_tl is None:
            raise FileNotFoundError(f"Missing timeline for {project_id}/{parent_stage}/v{parent_snap.version}.")

        manifest = self.song_service.load_manifest(upstream_tl.song_id)
        brain_ctx = self.brain.get_stage_context("stage6_captions", upstream_tl.prompt)

        style_dict = dict(brain_ctx.get("caption_defaults") or {})  # type: ignore[arg-type]
        if caption_style_name and caption_style_name in CAPTION_STYLES:
            style_dict.update(CAPTION_STYLES[caption_style_name])
            style_dict["style_name"] = caption_style_name
        style = CaptionStyleSpec.model_validate(style_dict)

        resolved_fade_in = (
            fade_in_ms if fade_in_ms is not None else upstream_tl.audio_mix.fade_in_ms
        )
        resolved_fade_out = (
            fade_out_ms
            if fade_out_ms is not None
            else int(brain_ctx.get("default_fade_out_ms", upstream_tl.audio_mix.fade_out_ms))
        )

        caption_events = (
            build_caption_events(
                manifest,
                upstream_tl.window_start_ms,
                upstream_tl.window_end_ms,
                style,
            )
            if burn_captions
            else []
        )

        version = self.versioning.next_version(project_id, "stage6_captions")
        prefix = self.versioning.stage_prefix(project_id, "stage6_captions", version)
        bucket = self.settings.bucket_final_renders
        cache_dir = self.settings.workspace_dir.resolve() / "cache"

        captions_ass_uri: str | None = None
        caption_qc_sheet_uri: str | None = None
        caption_visual_score: float | None = None
        caption_visual_summary: str = ""
        final_clean_uri: str | None = None
        final_sfx_uri: str | None = None
        measured_lufs: float | None = None

        with tempfile.TemporaryDirectory(prefix="occ_s6_") as tmp_str:
            tmp_dir = Path(tmp_str)
            vf_parts: list[str] = []

            # Run Unchained Visual Caption QC Fiend over the graded Stage 5 (or Stage 4 composited) video BEFORE final burn!
            audit_video_uri = parent_snap.preview_uri
            if not audit_video_uri and upstream_tl.background_set is not None:
                s4_snap = self.versioning.get_snapshot(project_id, "stage4_fine")
                if s4_snap and s4_snap.preview_uri:
                    audit_video_uri = s4_snap.preview_uri
            if caption_events and audit_video_uri:
                try:
                    from core.gemini_client import GeminiRouter
                    from nodes.captions.captions_qc import run_caption_visual_fiend_audit

                    graded_vid_local = self.storage.materialize_uri(audit_video_uri, cache_dir)
                    cap_sheet_local = tmp_dir / "caption_qc_contact_sheet.jpg"
                    vis_res = run_caption_visual_fiend_audit(
                        graded_video_path=graded_vid_local,
                        events=caption_events,
                        initial_style=style,
                        contact_sheet_out=cap_sheet_local,
                        settings=self.settings,
                        gemini=GeminiRouter(self.settings),
                        max_passes=3,
                    )
                    style = vis_res.winning_style
                    caption_visual_score = vis_res.score
                    caption_visual_summary = vis_res.summary
                    if vis_res.contact_sheet_path and vis_res.contact_sheet_path.exists():
                        caption_qc_sheet_uri = self.storage.upload_file(
                            vis_res.contact_sheet_path,
                            bucket,
                            f"{prefix}/caption_qc_contact_sheet.jpg",
                        )
                    for cap_prop in getattr(vis_res, "proposals", []):
                        self.brain.record_process_proposal(
                            cap_prop.model_copy(update={"project_id": project_id})
                        )
                except Exception:
                    pass

            # Re-apply Stage 5 deterministic LUT + optional artist LUT cleanly from source footage
            if upstream_tl.color is not None:
                baked_lut = bake_cube_lut(upstream_tl.color, tmp_dir / "stage5_look.cube")
                ext_lut = (
                    self.storage.materialize_uri(upstream_tl.color.lut_path, cache_dir)
                    if upstream_tl.color.lut_path
                    else None
                )
                vf_parts.append(
                    build_color_filtergraph(
                        baked_lut=baked_lut,
                        external_lut=ext_lut,
                        spec=upstream_tl.color,
                    )
                )

            overlay_pngs: list[tuple[Path, float, float]] = []
            caption_burn_mode = "none"
            if caption_events:
                ass_path = render_ass_file(
                    caption_events,
                    style,
                    play_res_x=upstream_tl.width,
                    play_res_y=upstream_tl.height,
                    output_path=tmp_dir / "captions.ass",
                )
                captions_ass_uri = self.storage.upload_file(
                    ass_path, bucket, f"{prefix}/captions.ass"
                )
                if ffmpeg_has_filter("ass") and style.style_name != "occ_freedom_charter":
                    vf_parts.append(f"ass=filename='{_escape_ffmpeg_path(ass_path)}'")
                    caption_burn_mode = "libass"
                else:
                    cut_ts_s = [c.timeline_in_ms / 1000.0 for c in upstream_tl.clips[1:] if c.timeline_in_ms > 0]
                    overlay_pngs = render_caption_overlay_pngs(
                        caption_events,
                        style,
                        width=upstream_tl.width,
                        height=upstream_tl.height,
                        output_dir=tmp_dir / "caption_pngs",
                        cut_timestamps_s=cut_ts_s,
                        film_integrate=True,
                    )
                    caption_burn_mode = "pillow_overlay" if overlay_pngs else "ass_sidecar_only"

            render_h = (
                upstream_tl.height
                if full_resolution
                else (1280 if upstream_tl.aspect_ratio == "9:16" else 720)
            )
            render_w = int(round(render_h * (9.0 / 16.0))) // 2 * 2 if upstream_tl.aspect_ratio == "9:16" else int(round(render_h * (16.0 / 9.0))) // 2 * 2

            # Optional opt-in Effects Library camera-motion / rhythm filter (Clean Single Take 'none' is default!)
            if effect_id and effect_id != "none":
                from effects.registry import build_effect_ffmpeg_vf, extract_audio_beat_times_s

                beat_ts: list[float] = []
                if effect_id == "punchline_zoom_hits":
                    try:
                        m_local = self.storage.materialize_uri(manifest.master_uri, cache_dir)
                        beat_ts = extract_audio_beat_times_s(
                            m_local,
                            start_ms=upstream_tl.window_start_ms,
                            end_ms=upstream_tl.window_end_ms,
                        )
                    except Exception:
                        beat_ts = []
                fx_vf = build_effect_ffmpeg_vf(
                    effect_id,
                    width=render_w,
                    height=render_h,
                    duration_s=max(1.0, (upstream_tl.window_end_ms - upstream_tl.window_start_ms) / 1000.0),
                    fps=upstream_tl.fps,
                    beat_times_s=beat_ts,
                )
                if fx_vf:
                    vf_parts.insert(0, fx_vf)

            extra_vf = ",".join(vf_parts) if vf_parts else None

            cut_sfx_ts = [c.timeline_in_ms for c in upstream_tl.clips[1:]]
            audio_mix = upstream_tl.audio_mix.model_copy(
                update={
                    "fade_in_ms": resolved_fade_in,
                    "fade_out_ms": resolved_fade_out,
                    "sfx_accent_timestamps_ms": cut_sfx_ts,
                }
            )
            final_tl = upstream_tl.model_copy(
                update={
                    "stage": "stage6_captions",
                    "caption_style": style,
                    "captions": caption_events,
                    "audio_mix": audio_mix,
                    "notes": [
                        *upstream_tl.notes,
                        f"Stage 6 final: captions={len(caption_events)} chunks ({style.style_name}, {caption_burn_mode}), "
                        f"master audio locked (fade_out={resolved_fade_out}ms).",
                    ],
                }
            )

            clean_mp4 = render_timeline_video(
                timeline=final_tl,
                storage=self.storage,
                cache_dir=cache_dir,
                output_mp4=tmp_dir / "final_clean.mp4",
                preview_scale_height=render_h,
                extra_vf=extra_vf,
                overlay_pngs=overlay_pngs,
                audio_fade_in_ms=resolved_fade_in,
                audio_fade_out_ms=resolved_fade_out,
                add_cut_sfx=False,
                target_lufs=-14.0,
            )
            measured_lufs = measure_integrated_lufs(clean_mp4)
            exposure_audit = audit_final_render_exposure(clean_mp4)
            final_tl.audio_mix.measured_lufs = measured_lufs
            final_clean_uri = self.storage.upload_file(
                clean_mp4, bucket, f"{prefix}/final_clean.mp4"
            )
            # Mirror into local cache so Studio playback is instant without round-tripping GCS
            local_clean = cache_dir / bucket / f"{prefix}/final_clean.mp4"
            local_clean.parent.mkdir(parents=True, exist_ok=True)
            local_clean.write_bytes(clean_mp4.read_bytes())

            if export_dual_audio:
                sfx_mp4 = render_timeline_video(
                    timeline=final_tl,
                    storage=self.storage,
                    cache_dir=cache_dir,
                    output_mp4=tmp_dir / "final_sfx.mp4",
                    preview_scale_height=render_h,
                    extra_vf=extra_vf,
                    overlay_pngs=overlay_pngs,
                    audio_fade_in_ms=resolved_fade_in,
                    audio_fade_out_ms=resolved_fade_out,
                    add_cut_sfx=True,
                    target_lufs=-14.0,
                )
                final_sfx_uri = self.storage.upload_file(
                    sfx_mp4, bucket, f"{prefix}/final_sfx.mp4"
                )

        issues: list[str] = []
        suggestions: list[str] = []
        issues.extend(audit_caption_timing_integrity(overlay_pngs))
        if not exposure_audit.get("ok", True):
            issues.append(
                f"Final graded frame shows heavy center black-clipping ({exposure_audit.get('black_crush_pct')}% < 1.5% luma)."
            )
            suggestions.append("Review Stage 5 shadow lift or contrast so dark clothing retains texture.")
        if burn_captions and not caption_events:
            suggestions.append(
                "No Stage 1 lyrics were attached yet; add or verify lyrics to burn synced kinetic captions."
            )
        if measured_lufs is not None and (measured_lufs < -24.0 or measured_lufs > -5.0):
            issues.append(f"Integrated loudness ({measured_lufs} LUFS) is outside streaming comfort range.")

        critique = CritiqueResult(
            passed=len(issues) == 0,
            score=9.1 if not issues else 7.2,
            model_used="stage6_technical_qc",
            summary=(
                f"Final clean & SFX masters exported ({len(caption_events)} caption blocks, "
                f"fade-out {resolved_fade_out}ms, loudness={measured_lufs} LUFS)."
            ),
            issues=issues,
            suggestions=suggestions,
        )

        params = {
            "caption_style_name": style.style_name,
            "caption_font_name": style.font_name,
            "caption_engine_version": CAPTION_ENGINE_VERSION,
            "caption_qc_contact_sheet_uri": caption_qc_sheet_uri,
            "caption_visual_score": caption_visual_score,
            "caption_visual_summary": caption_visual_summary,
            "effect_id": effect_id or "none",
            "burn_captions": burn_captions,
            "caption_chunks": len(caption_events),
            "fade_in_ms": resolved_fade_in,
            "fade_out_ms": resolved_fade_out,
            "measured_lufs": measured_lufs,
            "export_dual_audio": export_dual_audio,
            "full_resolution": full_resolution,
        }

        stage6_trail = StageDecisionTrail(
            question="Final delivery: clean master audio, fade-out & safe-zone captions",
            evaluated_count=len(CAPTION_STYLES),
            filtered_out_count=0,
            considered_options=[
                DecisionOption(
                    option_id=style_name,
                    label=style_name.replace("occ_", "").replace("_", " ").title(),
                    category="caption_style",
                    preset_name=style_name,
                    score=9.0 if style_name == style.style_name else 8.0,
                    rationale=(
                        f"Selected caption style ({len(caption_events)} chunks, fade-out {resolved_fade_out}ms)."
                        if style_name == style.style_name
                        else "Considered alternative caption treatment — click to re-export Stage 6 only."
                    ),
                    selected=(style_name == style.style_name),
                    params={"caption_style_name": style_name, "fade_out_ms": resolved_fade_out},
                )
                for style_name in CAPTION_STYLES
            ],
            selected_option_id=style.style_name,
            why_selected=(
                f"Exported primary clean master ({measured_lufs} LUFS, {resolved_fade_out}ms end fade-out). "
                "Single clean output presented by default."
            ),
            has_distinct_ab=False,
        )

        return self.versioning.save_stage_snapshot(
            project_id=project_id,
            stage="stage6_captions",
            version=version,
            timeline=final_tl,
            params=params,
            critique=critique,
            decision_trail=stage6_trail,
            parent_ref={
                "stage": parent_stage,
                "version": parent_snap.version,
                "sha256": parent_snap.sha256,
            },
            brain_version=int(brain_ctx.get("brain_version", 1)),
            preview_uri=final_clean_uri,
            variant_b_preview_uri=final_sfx_uri,
            final_clean_uri=final_clean_uri,
            final_sfx_uri=final_sfx_uri,
            captions_ass_uri=captions_ass_uri,
        )
