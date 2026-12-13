"""OCC Custom Font Foundry — Extracts real hand-inscribed glyphs from historical/reference
artwork (starting with the South African Freedom Charter wall inscription) and compiles
genuine installable TrueType `.ttf` fonts via OpenCV contour tracing + Chaikin B-splines + fontTools.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen

FREEDOM_CHARTER_FONT_FAMILY = "OCC Freedom Charter"
FREEDOM_CHARTER_FILENAME = "OCC_FreedomCharter.ttf"

# Curated bounding boxes (x1, y1, x2, y2) on the 2x upscaled (2048x1324) Freedom Charter wall ink map.
# Every box selects the sharpest, cleanest isolated specimen of that real hand-drawn character.
FREEDOM_CHARTER_GLYPH_BOXES: dict[str, tuple[int, int, int, int]] = {
    # 24 real letters straight off the Freedom Charter wall (pixel-verified against zoom_grid.png)!
    "A": (486, 706, 536, 768),      # Line 5 "ALL"
    "B": (786, 708, 830, 766),      # Line 5 "BE"
    "C": (985, 96, 1085, 212),      # Title "CHARTER" (iconic sweeping C)
    "D": (608, 898, 658, 956),      # Line 8 "DOORS"
    "E": (1328, 138, 1384, 204),    # Title "CHARTER"
    "F": (548, 128, 636, 216),      # Title "FREEDOM" (iconic bold F)
    "G": (1008, 454, 1062, 506),    # Line 1 "GOVERN"
    "H": (1246, 776, 1296, 836),    # Line 6 "HUMAN" (bold capital H)
    "I": (1430, 862, 1456, 916),    # Line 7 "SECURITY" (clean isolated I)
    "J": (856, 774, 889, 842),      # Line 6 "ENJOY" (tight isolated J)
    "K": (1046, 850, 1094, 908),    # Line 7 "WORK"
    "L": (1440, 708, 1488, 768),    # Line 5 "LAW"
    "M": (1342, 784, 1396, 836),    # Line 6 "HUMAN" (upright bold M)
    "N": (1184, 464, 1228, 512),    # Line 1 "GOVERN" (bold 3-stroke N)
    "O": (1012, 858, 1048, 906),    # Line 7 "WORK" (crisp closed oval O)
    "P": (990, 518, 1030, 566),     # Line 2 "GROUPS" (isolated bold P)
    "Q": (928, 718, 970, 772),      # Line 5 "EQUAL" (real Q with tail)
    "R": (1380, 130, 1466, 206),    # Title "CHARTER" (iconic sweeping R)
    "S": (608, 708, 654, 766),      # Line 5 "SHALL"
    "T": (490, 856, 540, 916),      # Line 7 "THERE"
    "U": (972, 718, 1012, 766),     # Line 5 "EQUAL" (clean isolated U)
    "V": (1090, 458, 1134, 504),    # Line 1 "GOVERN"
    "W": (956, 852, 1012, 910),     # Line 7 "WORK"
    "Y": (1492, 862, 1538, 926),    # Line 7 "SECURITY" (bold sweeping Y)
    # Digits 0-9 directly from the numbered clauses 1..10!
    "0": (396, 1128, 434, 1178),    # Clause "10"
    "1": (452, 442, 486, 496),      # Clause "1."
    "2": (438, 514, 486, 560),      # Clause "2."
    "3": (428, 574, 476, 626),      # Clause "3."
    "4": (426, 636, 474, 688),      # Clause "4."
    "5": (404, 704, 456, 762),      # Clause "5."
    "6": (406, 770, 446, 828),      # Clause "6."
    "7": (398, 854, 444, 922),      # Clause "7."
    "8": (418, 908, 462, 962),      # Clause "8."
    "9": (390, 1026, 438, 1094),    # Clause "9."
    # Punctuation
    "!": (1594, 698, 1632, 762),    # Line 5 "LAW!"
    "'": (1482, 572, 1510, 610),    # Line 3 "COUNTRY'S"
}


def extract_clean_wall_ink(source_image: Path) -> np.ndarray:
    """Segment crisp black ink strokes off the textured Freedom Charter plaster wall (2x upscaled)."""
    bgr = cv2.imread(str(source_image))
    if bgr is None:
        raise FileNotFoundError(f"Could not read Freedom Charter image: {source_image}")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)

    kernel_bg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45))
    bg = cv2.morphologyEx(gray2, cv2.MORPH_CLOSE, kernel_bg)
    diff = np.clip(bg.astype(np.int16) - gray2.astype(np.int16), 0, 255).astype(np.uint8)

    h, w = diff.shape
    mask = np.zeros_like(diff)
    mask[int(h * 0.04) : int(h * 0.95), int(w * 0.10) : int(w * 0.97)] = 255
    mask[int(h * 0.80) :, int(w * 0.83) :] = 0
    diff = cv2.bitwise_and(diff, mask)

    ink = (diff > 28).astype(np.uint8) * 255
    return ink


def _isolate_primary_glyph(crop: np.ndarray, *, keep_dots: bool = False) -> np.ndarray:
    """Clean a cropped glyph mask: keep the central character strokes, drop stray edge specks."""
    h, w = crop.shape
    if h == 0 or w == 0:
        return crop
    n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(crop, connectivity=8)
    if n_lbl <= 1:
        return crop

    cx0, cy0 = w * 0.5, h * 0.5
    scored: list[tuple[float, int, int]] = []
    for i in range(1, n_lbl):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 12:
            continue
        bx = int(stats[i, cv2.CC_STAT_LEFT])
        by = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        cx, cy = float(centroids[i][0]), float(centroids[i][1])
        dist = ((cx - cx0) / max(w, 1)) ** 2 + ((cy - cy0) / max(h, 1)) ** 2
        # Penalize tiny slivers glued solely to the outer 2px border
        touches_edge = bx <= 1 or by <= 1 or (bx + bw) >= w - 1 or (by + bh) >= h - 1
        edge_pen = 0.25 if (touches_edge and area < 90) else 1.0
        scored.append((area * edge_pen / (0.18 + dist), i, area))

    if not scored:
        return crop
    scored.sort(reverse=True)
    main_idx = scored[0][1]
    main_area = scored[0][2]

    out = np.zeros_like(crop)
    out[labels == main_idx] = 255

    # Keep genuine secondary strokes (e.g., dot of '!', disconnected bar of 'E'/'T'/'F'/'H')
    for _sc, idx, area in scored[1:]:
        cx, cy = float(centroids[idx][0]), float(centroids[idx][1])
        inside_core = (w * 0.14 <= cx <= w * 0.86) and (h * 0.08 <= cy <= h * 0.94)
        min_ratio = 0.05 if keep_dots else 0.14
        if inside_core and area >= max(16, int(main_area * min_ratio)):
            out[labels == idx] = 255

    # Tight trim around ink
    ys, xs = np.where(out > 0)
    if len(xs) == 0:
        return out
    return out[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]


def _smooth_glyph_mask(mask: np.ndarray, target_h: int = 180) -> np.ndarray:
    """Upscale a glyph mask cleanly with organic brush stroke thickening & smooth anti-aliased edge."""
    h, w = mask.shape
    if h == 0 or w == 0:
        return np.zeros((target_h, max(40, target_h // 2)), dtype=np.uint8)
    scale = target_h / max(h, 1)
    nw = max(24, int(round(w * scale)))
    # Pad before upscaling so strokes never clip at borders
    pad = 6
    padded = cv2.copyMakeBorder(mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    up = cv2.resize(
        padded,
        (nw + int(round(2 * pad * scale)), target_h + int(round(2 * pad * scale))),
        interpolation=cv2.INTER_CUBIC,
    )
    # Gentle morphological close + blur + threshold produces crisp hand-brushed vector edges
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    up = cv2.morphologyEx(up, cv2.MORPH_CLOSE, k)
    up = cv2.GaussianBlur(up, (7, 7), 0)
    clean = (up > 112).astype(np.uint8) * 255

    # Ensure legible bold caption stroke weight (minimum ~9% of cap height)
    ink_ratio = float(np.mean(clean > 0))
    if ink_ratio < 0.19:
        kd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        clean = cv2.dilate(clean, kd, iterations=1)

    ys, xs = np.where(clean > 0)
    if len(xs) == 0:
        return clean
    return clean[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]


def _synthesize_missing_glyph(ch: str, target_h: int = 180) -> np.ndarray:
    """Synthesize X, Z, and basic punctuation matching the exact Freedom Charter hand-brushed style."""
    canvas = np.zeros((target_h + 24, int(target_h * 0.85) + 24), dtype=np.uint8)
    h, w = canvas.shape
    t = max(14, int(target_h * 0.105))  # Authentic hand-painted stroke thickness
    p = 14
    rng = np.random.default_rng(ord(ch) * 31)

    def _brush_stroke(x0: float, y0: float, x1: float, y1: float, steps: int = 18, thick: int = t) -> None:
        for s in range(steps + 1):
            u = s / steps
            # Subtle organic hand tremor & tapered brush nib pressure
            wobble = float(np.sin(u * np.pi) * rng.uniform(-2.2, 2.2))
            px = int(round(x0 + (x1 - x0) * u + wobble))
            py = int(round(y0 + (y1 - y0) * u + wobble * 0.6))
            rad = max(4, int(round(thick * 0.5 * (0.88 + 0.18 * np.sin(u * np.pi)))))
            cv2.circle(canvas, (px, py), rad, 255, -1)

    if ch == "X":
        _brush_stroke(p + 10, p + 8, w - p - 8, h - p - 6)
        _brush_stroke(w - p - 4, p + 4, p + 6, h - p - 8)
    elif ch == "Z":
        _brush_stroke(p + 8, p + 12, w - p - 6, p + 6)
        _brush_stroke(w - p - 8, p + 10, p + 10, h - p - 10)
        _brush_stroke(p + 6, h - p - 8, w - p - 4, h - p - 14)
    elif ch == ".":
        cv2.circle(canvas, (w // 2, h - p - t), int(t * 0.85), 255, -1)
    elif ch == ",":
        cv2.circle(canvas, (w // 2, h - p - t - 4), int(t * 0.78), 255, -1)
        _brush_stroke(w // 2 + 2, h - p - t, w // 2 - 12, h - 4, steps=8, thick=int(t * 0.7))
    elif ch == "-":
        _brush_stroke(p + 12, h // 2 + 2, w - p - 12, h // 2 - 3, steps=12)
    elif ch == ":":
        cv2.circle(canvas, (w // 2, int(h * 0.36)), int(t * 0.78), 255, -1)
        cv2.circle(canvas, (w // 2, int(h * 0.76)), int(t * 0.78), 255, -1)
    elif ch == "?":
        # Hand-brushed question arc + dot
        pts = [
            (w * 0.28, h * 0.24),
            (w * 0.45, h * 0.12),
            (w * 0.68, h * 0.18),
            (w * 0.70, h * 0.36),
            (w * 0.50, h * 0.50),
            (w * 0.48, h * 0.66),
        ]
        for a, b in zip(pts, pts[1:], strict=False):
            _brush_stroke(a[0], a[1], b[0], b[1], steps=8)
        cv2.circle(canvas, (int(w * 0.48), int(h * 0.86)), int(t * 0.75), 255, -1)
    elif ch == '"':
        _brush_stroke(w * 0.34, p + 6, w * 0.28, p + 48, steps=8, thick=int(t * 0.78))
        _brush_stroke(w * 0.62, p + 4, w * 0.56, p + 46, steps=8, thick=int(t * 0.78))

    canvas = cv2.GaussianBlur(canvas, (5, 5), 0)
    clean = (canvas > 110).astype(np.uint8) * 255
    ys, xs = np.where(clean > 0)
    if len(xs) == 0:
        return clean
    return clean[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]


def _chaikin_closed(pts: np.ndarray, iterations: int = 1) -> np.ndarray:
    """Chaikin corner-cutting for smooth organic hand-painted TrueType outlines."""
    p = pts.astype(np.float64)
    for _ in range(iterations):
        if len(p) < 3:
            break
        nxt: list[np.ndarray] = []
        n = len(p)
        for i in range(n):
            p0 = p[i]
            p1 = p[(i + 1) % n]
            nxt.append(0.75 * p0 + 0.25 * p1)
            nxt.append(0.25 * p0 + 0.75 * p1)
        p = np.array(nxt, dtype=np.float64)
    return p


def _signed_area(pts: np.ndarray) -> float:
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _mask_to_tt_glyph(
    mask: np.ndarray,
    *,
    cap_height: int = 720,
    y_offset: int = 0,
    lsb: int = 44,
    rsb: int = 44,
    target_height_override: int | None = None,
) -> tuple[Any, int, int]:
    """Convert a binary glyph mask into a TrueType TTGlyph with proper CW outer / CCW hole winding."""
    pen = TTGlyphPen(None)
    if mask is None or mask.size == 0 or not np.any(mask > 0):
        return pen.glyph(), max(lsb + rsb + 260, 320), lsb

    # Pad 4px so cv2.findContours closes cleanly around border pixels
    padded = cv2.copyMakeBorder(mask, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=0)
    contours, hierarchy = cv2.findContours(padded, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not contours or hierarchy is None:
        return pen.glyph(), 360, lsb

    h_px, w_px = mask.shape
    draw_h = target_height_override if target_height_override is not None else cap_height
    scale = draw_h / max(h_px, 1)
    adv_w = int(round(w_px * scale)) + lsb + rsb

    hier = hierarchy[0]
    for idx, cnt in enumerate(contours):
        area = cv2.contourArea(cnt)
        if area < 18.0:
            continue
        is_hole = int(hier[idx][3]) >= 0
        eps = max(1.1, 0.0045 * cv2.arcLength(cnt, True))
        approx = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2)
        if len(approx) < 3:
            continue
        smooth = _chaikin_closed(approx, iterations=1)

        # Map pixel coords (top-down) -> font design units (y-up, baseline = 0)
        fx = (smooth[:, 0] - 4.0) * scale + lsb
        fy = (h_px - (smooth[:, 1] - 4.0)) * scale + y_offset
        fpts = np.stack([fx, fy], axis=-1)

        # TrueType winding convention: outer contours = clockwise (signed_area < 0), holes = CCW (> 0)
        sa = _signed_area(fpts)
        if (not is_hole and sa > 0) or (is_hole and sa < 0):
            fpts = fpts[::-1]

        ipts = [(int(round(x)), int(round(y))) for x, y in fpts]
        # Deduplicate consecutive identical integer points
        dedup: list[tuple[int, int]] = []
        for pt in ipts:
            if not dedup or pt != dedup[-1]:
                dedup.append(pt)
        if len(dedup) >= 2 and dedup[0] == dedup[-1]:
            dedup.pop()
        if len(dedup) < 3:
            continue

        pen.moveTo(dedup[0])
        for pt in dedup[1:]:
            pen.lineTo(pt)
        pen.closePath()

    return pen.glyph(), max(adv_w, 160), lsb


def build_freedom_charter_ttf(
    *,
    source_wall_image: Path,
    output_ttf: Path,
    specimen_png: Path | None = None,
) -> Path:
    """Extract all Freedom Charter glyphs from `source_wall_image` and compile `OCC_FreedomCharter.ttf`."""
    ink = extract_clean_wall_ink(source_wall_image)
    ih, iw = ink.shape

    glyph_masks: dict[str, np.ndarray] = {}
    for ch, (x1, y1, x2, y2) in FREEDOM_CHARTER_GLYPH_BOXES.items():
        crop = ink[max(0, y1) : min(ih, y2), max(0, x1) : min(iw, x2)]
        iso = _isolate_primary_glyph(crop, keep_dots=(ch in {"!", "I", "J"}))
        glyph_masks[ch] = _smooth_glyph_mask(iso, target_h=180)

    # Synthesize the 2 missing letters (X, Z) + basic punctuation matching the hand-painted stroke style
    for ch in ("X", "Z", ".", ",", "-", ":", "?", '"'):
        glyph_masks[ch] = _synthesize_missing_glyph(ch, target_h=180)

    # Build TrueType Font via fontTools
    upm = 1000
    ascent = 840
    descent = -200

    glyph_order = [".notdef", "space"]
    char_to_gname: dict[str, str] = {}
    for ch in sorted(glyph_masks.keys()):
        gname = f"uni{ord(ch):04X}"
        glyph_order.append(gname)
        char_to_gname[ch] = gname

    glyf_map: dict[str, Any] = {}
    hmtx_map: dict[str, tuple[int, int]] = {}

    # Empty .notdef & space
    empty_pen = TTGlyphPen(None)
    glyf_map[".notdef"] = empty_pen.glyph()
    hmtx_map[".notdef"] = (500, 0)
    glyf_map["space"] = empty_pen.glyph()
    hmtx_map["space"] = (310, 0)

    # Subtle authentic hand-inscribed organic height/baseline variation (keeps it human, never mechanical!)
    rng = np.random.default_rng(1955)  # 1955 — year the Freedom Charter was adopted in Kliptown!
    for ch, mask in glyph_masks.items():
        gname = char_to_gname[ch]
        if ch == ".":
            ttg, adv, lsb = _mask_to_tt_glyph(mask, target_height_override=120, y_offset=0, lsb=35, rsb=45)
        elif ch == ",":
            ttg, adv, lsb = _mask_to_tt_glyph(mask, target_height_override=175, y_offset=-55, lsb=35, rsb=45)
        elif ch == "'":
            ttg, adv, lsb = _mask_to_tt_glyph(mask, target_height_override=210, y_offset=510, lsb=28, rsb=28)
        elif ch == '"':
            ttg, adv, lsb = _mask_to_tt_glyph(mask, target_height_override=210, y_offset=510, lsb=30, rsb=30)
        elif ch == "-":
            ttg, adv, lsb = _mask_to_tt_glyph(mask, target_height_override=100, y_offset=310, lsb=40, rsb=40)
        elif ch == ":":
            ttg, adv, lsb = _mask_to_tt_glyph(mask, target_height_override=460, y_offset=110, lsb=40, rsb=40)
        elif ch in {"!", "?"}:
            ttg, adv, lsb = _mask_to_tt_glyph(mask, target_height_override=730, y_offset=0, lsb=36, rsb=44)
        else:
            # Slight organic +/- 2.5% height & +/- 12u baseline charm just like the Kliptown wall!
            h_var = int(round(710 * float(rng.uniform(0.975, 1.03))))
            y_var = int(round(float(rng.uniform(-10, 12))))
            # Narrower optical sidebearings for tight, punchy display typography
            sb = 26 if ch in {"I", "J", "1"} else 36
            ttg, adv, lsb = _mask_to_tt_glyph(mask, target_height_override=h_var, y_offset=y_var, lsb=sb, rsb=sb)
        glyf_map[gname] = ttg
        hmtx_map[gname] = (adv, lsb)

    # Unicode cmap: map uppercase, digits, punctuation, AND lowercase a-z -> Freedom Charter display caps!
    cmap: dict[int, str] = {32: "space"}
    for ch, gname in char_to_gname.items():
        cmap[ord(ch)] = gname
        if "A" <= ch <= "Z":
            cmap[ord(ch.lower())] = gname
    # Map curly quotes & em-dash cleanly so Whisper/lyrics punctuation never renders missing boxes
    cmap[0x2018] = char_to_gname["'"]
    cmap[0x2019] = char_to_gname["'"]
    cmap[0x201C] = char_to_gname['"']
    cmap[0x201D] = char_to_gname['"']
    cmap[0x2013] = char_to_gname["-"]
    cmap[0x2014] = char_to_gname["-"]

    fb = FontBuilder(upm, isTTF=True)
    fb.setupGlyphOrder(glyph_order)
    fb.setupCharacterMap(cmap)
    fb.setupGlyf(glyf_map)
    fb.setupHorizontalMetrics(hmtx_map)
    fb.setupHorizontalHeader(ascent=ascent, descent=descent)
    fb.setupNameTable(
        {
            "familyName": FREEDOM_CHARTER_FONT_FAMILY,
            "styleName": "Regular",
            "uniqueFontIdentifier": "OCC-FreedomCharter-1.0",
            "fullName": FREEDOM_CHARTER_FONT_FAMILY,
            "psName": "OCCFreedomCharter-Regular",
            "version": "Version 1.0",
            "description": "Custom hand-inscribed display typeface derived from the South African Freedom Charter wall for One Creed Collective (OCC).",
        }
    )
    fb.setupOS2(
        sTypoAscender=ascent,
        sTypoDescender=descent,
        usWinAscent=ascent,
        usWinDescent=abs(descent),
        sxHeight=520,
        sCapHeight=710,
    )
    fb.setupPost()

    output_ttf.parent.mkdir(parents=True, exist_ok=True)
    fb.save(str(output_ttf))

    if specimen_png is not None:
        render_font_specimen(output_ttf, specimen_png)

    return output_ttf


def render_font_specimen(ttf_path: Path, out_png: Path) -> Path:
    """Render a high-res visual proof sheet showing A-Z, 0-9, punctuation & sample Tex lyrics."""
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (1400, 960), (14, 14, 18))
    draw = ImageDraw.Draw(img)

    f_title = ImageFont.truetype(str(ttf_path), 76)
    f_alpha = ImageFont.truetype(str(ttf_path), 66)
    f_lyric = ImageFont.truetype(str(ttf_path), 58)
    f_small = ImageFont.load_default()

    draw.text((60, 34), "OCC FREEDOM CHARTER — TYPE SPECIMEN (CUSTOM .TTF)", fill=(251, 191, 36), font=f_small)
    draw.text((60, 72), "THE FREEDOM CHARTER", fill=(245, 242, 232), font=f_title)
    draw.line([(60, 172), (1340, 172)], fill=(55, 55, 65), width=2)

    draw.text((60, 200), "A B C D E F G H I J K L M", fill=(242, 242, 242), font=f_alpha)
    draw.text((60, 295), "N O P Q R S T U V W X Y Z", fill=(242, 242, 242), font=f_alpha)
    draw.text((60, 390), "0 1 2 3 4 5 6 7 8 9  ! ? ' - : . ,", fill=(195, 200, 210), font=f_alpha)

    draw.line([(60, 492), (1340, 492)], fill=(55, 55, 65), width=2)
    draw.text((60, 515), "TEX — LITTLE HISTORY (CAPTION PREVIEW):", fill=(160, 160, 175), font=f_small)

    draw.text((60, 560), "DOWN NOW IT'S UPWARD FORWARD", fill=(250, 250, 250), font=f_lyric)
    draw.text((60, 650), "HOW CAN I REASON WITH RACISTS?", fill=(251, 191, 36), font=f_lyric)
    draw.text((60, 740), "WATER AND YOUR HAND SOAP", fill=(245, 242, 232), font=f_lyric)
    draw.text((60, 830), "I AIN'T SHOOK, I AIN'T PANDERING!", fill=(225, 225, 235), font=f_lyric)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)
    return out_png


def ensure_occ_freedom_charter_font(
    repo_root: Path | None = None,
    source_wall_image: Path | None = None,
) -> Path:
    """Return path to `assets/fonts/OCC_FreedomCharter.ttf`, building it automatically if needed."""
    root = repo_root or Path(__file__).resolve().parent.parent
    fonts_dir = root / "assets" / "fonts"
    fonts_dir.mkdir(parents=True, exist_ok=True)
    ttf_path = fonts_dir / FREEDOM_CHARTER_FILENAME
    wall_dst = fonts_dir / "freedom_charter_wall.jpg"

    if source_wall_image is not None and source_wall_image.exists() and not wall_dst.exists():
        shutil.copy2(source_wall_image, wall_dst)

    if ttf_path.exists() and ttf_path.stat().st_size > 10_000:
        return ttf_path

    src = source_wall_image if (source_wall_image and source_wall_image.exists()) else wall_dst
    if not src.exists():
        raise FileNotFoundError(f"Freedom Charter source image not found at {src}")
    return build_freedom_charter_ttf(source_wall_image=src, output_ttf=ttf_path)
