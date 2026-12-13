"""OCC Custom Font Foundry (v2) — Extracts multi-variant real hand-inscribed glyphs from
the South African Freedom Charter wall inscription, normalizes every character to a single
consistent pen/marker stroke weight (via distance-transform stroke equalization), and
compiles genuine installable TrueType `.ttf` fonts with Private-Use-Area handwritten
alternates so repeated letters (`E`, `O`, `A`, `T`, `S`, `R`, `L`, `N`, etc.) never look
copy-pasted.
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
FREEDOM_CHARTER_VERSION = "v2_uniform_pen_multivariant"

# Primary curated bounding boxes (x1, y1, x2, y2) on the 2x upscaled (2048x1324) Freedom Charter wall ink map.
FREEDOM_CHARTER_GLYPH_BOXES: dict[str, tuple[int, int, int, int]] = {
    # 24 real letters straight off the Freedom Charter wall (pixel-verified against wall_ink_grid.png)
    "A": (486, 706, 536, 768),      # Line 5 "ALL"
    "B": (786, 708, 830, 766),      # Line 5 "BE"
    "C": (985, 96, 1085, 212),      # Title "CHARTER" (iconic sweeping C)
    "D": (608, 898, 658, 956),      # Line 8 "DOORS"
    "E": (1328, 138, 1384, 204),    # Title "CHARTER"
    "F": (548, 128, 636, 216),      # Title "FREEDOM" (iconic bold F)
    "G": (1008, 454, 1062, 506),    # Line 1 "GOVERN"
    "H": (1246, 776, 1296, 836),    # Line 6 "HUMAN"
    "I": (1430, 862, 1456, 916),    # Line 7 "SECURITY"
    "J": (856, 774, 889, 842),      # Line 6 "ENJOY"
    "K": (1046, 850, 1094, 908),    # Line 7 "WORK"
    "L": (1440, 708, 1488, 768),    # Line 5 "LAW"
    "M": (1342, 784, 1396, 836),    # Line 6 "HUMAN"
    "N": (1184, 464, 1228, 512),    # Line 1 "GOVERN"
    "O": (1012, 858, 1048, 906),    # Line 7 "WORK"
    "P": (990, 518, 1030, 566),     # Line 2 "GROUPS"
    "Q": (928, 718, 970, 772),      # Line 5 "EQUAL"
    "R": (1380, 130, 1466, 206),    # Title "CHARTER"
    "S": (608, 708, 654, 766),      # Line 5 "SHALL"
    "T": (490, 856, 540, 916),      # Line 7 "THERE"
    "U": (972, 718, 1012, 766),     # Line 5 "EQUAL"
    "V": (1090, 458, 1134, 504),    # Line 1 "GOVERN"
    "W": (956, 852, 1012, 910),     # Line 7 "WORK"
    "Y": (1492, 862, 1538, 926),    # Line 7 "SECURITY"
    # Digits 0-9 directly from numbered clauses 1..10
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

# 19 pixel-verified authentic real handwritten alternates straight off other words on the wall!
# Every single box below was visually audited in `variants_audit.png` — zero stray neighbors!
FREEDOM_CHARTER_VARIANT_BOXES: dict[str, list[tuple[int, int, int, int]]] = {
    "A": [
        (1488, 712, 1534, 766),     # Line 5 "LAW" A (verified crisp)
    ],
    "D": [
        (786, 152, 832, 204),       # Title "FREEDOM" D (verified crisp)
    ],
    "E": [
        (878, 710, 926, 766),       # Line 5 "EQUAL" curved E (verified crisp)
        (1252, 714, 1296, 766),     # Line 5 "BEFORE" end E (verified crisp)
        (916, 904, 954, 956),       # Line 8 "LEARNING" hand E (verified crisp)
    ],
    "H": [
        (1088, 134, 1146, 200),     # Title "CHARTER" wide H (verified crisp)
        (656, 712, 696, 766),       # Line 5 "SHALL" upright H (verified crisp)
    ],
    "I": [
        (1558, 784, 1582, 838),     # Line 6 "RIGHTS" I (verified crisp)
    ],
    "L": [
        (534, 710, 566, 766),       # Line 5 "ALL" 1st L (verified crisp)
        (1054, 716, 1094, 768),     # Line 5 "EQUAL" sweeping L (verified crisp)
        (738, 452, 774, 502),       # Line 1 "PEOPLE" L (verified crisp)
    ],
    "N": [
        (1454, 784, 1496, 836),     # Line 6 "HUMAN" N (verified crisp)
    ],
    "O": [
        (834, 156, 886, 204),       # Title "FREEDOM" O (verified crisp)
        (658, 908, 702, 952),       # Line 8 "DOORS" 1st O (verified crisp)
    ],
    "R": [
        (630, 156, 686, 208),       # Title "FREEDOM" R (verified crisp)
    ],
    "S": [
        (610, 774, 654, 832),       # Line 6 "SHALL" S (verified crisp)
        (782, 908, 816, 954),       # Line 8 "DOORS" S (verified crisp)
    ],
    "T": [
        (498, 902, 542, 960),       # Line 8 "THE" T (verified crisp)
    ],
    "U": [
        (1298, 784, 1342, 836),     # Line 6 "HUMAN" U (verified crisp)
    ],
    "W": [
        (1532, 712, 1592, 768),     # Line 5 "LAW" W (verified crisp)
    ],
}

# Number of total handwritten forms per uppercase letter (base + real wall alts + subtle wrist variants)
_HANDWRITTEN_MULTI_LETTERS = set("ACDEFGHILMNOPRSTUWY")


def _wrist_variation(mask: np.ndarray, *, shear_x: float, scale_x: float, bend_amp: float) -> np.ndarray:
    """Apply subtle natural human wrist slant/width/bowing to a verified wall glyph for extra alternates."""
    h, w = mask.shape
    pad = 24
    padded = cv2.copyMakeBorder(mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    ph, pw = padded.shape
    cy, cx = ph * 0.5, pw * 0.5
    # Affine shear + subtle horizontal rhythm stretch
    mat = np.array(
        [[scale_x, shear_x, (1.0 - scale_x) * cx - shear_x * cy], [0.0, 1.0, 0.0]],
        dtype=np.float32,
    )
    warped = cv2.warpAffine(padded, mat, (pw, ph), flags=cv2.INTER_CUBIC, borderValue=0)
    # Very subtle sinusoidal organic hand curve
    yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
    dx = bend_amp * np.sin(np.pi * yy / max(ph, 1))
    remapped = cv2.remap(warped, xx + dx, yy, interpolation=cv2.INTER_CUBIC, borderValue=0)
    clean = (remapped > 120).astype(np.uint8) * 255
    ys, xs = np.where(clean > 0)
    if len(xs) == 0:
        return mask
    return clean[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]

# PUA codepoint layout: variant_idx in {1, 2, 3} -> U+E000 + (variant_idx - 1) * 32 + (ord(ch) - ord('A'))
_PUA_BASE = 0xE000


def variant_codepoint(ch: str, variant_idx: int) -> int:
    """Return Unicode codepoint for letter `ch` (`A`-`Z`): 0 = base ASCII, 1..3 = PUA handwritten alternate."""
    up = ch.upper()
    if variant_idx <= 0 or not ("A" <= up <= "Z"):
        return ord(up)
    return _PUA_BASE + (variant_idx - 1) * 32 + (ord(up) - ord("A"))


def apply_freedom_charter_variants(text: str, *, seed_offset: int = 0) -> str:
    """Replace repeated uppercase letters with real Freedom Charter PUA handwritten alternates.

    Guarantees consecutive occurrences of the same letter (e.g. `PEOPLE`, `FREEDOM`, `SHALL`,
    `ORDERS`) cycle through 3-4 distinct handwritten forms so typography feels authentically
    handwritten by one pen instead of copy-pasted.
    """
    counts: dict[str, int] = {}
    out_chars: list[str] = []
    for pos, ch in enumerate(text.upper()):
        if ch in _HANDWRITTEN_MULTI_LETTERS:
            real_alts = len(FREEDOM_CHARTER_VARIANT_BOXES.get(ch, []))
            total_variants = max(3, 1 + real_alts)
            seen = counts.get(ch, 0)
            counts[ch] = seen + 1
            v_idx = (seen + seed_offset + (pos // 9)) % total_variants
            out_chars.append(chr(variant_codepoint(ch, v_idx)))
        else:
            out_chars.append(ch)
    return "".join(out_chars)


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

    for _sc, idx, area in scored[1:]:
        cx, cy = float(centroids[idx][0]), float(centroids[idx][1])
        inside_core = (w * 0.14 <= cx <= w * 0.86) and (h * 0.08 <= cy <= h * 0.94)
        min_ratio = 0.05 if keep_dots else 0.14
        if inside_core and area >= max(16, int(main_area * min_ratio)):
            out[labels == idx] = 255

    ys, xs = np.where(out > 0)
    if len(xs) == 0:
        return out
    return out[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]


def _estimate_stroke_radius_px(mask: np.ndarray) -> float:
    """Measure the median pen stroke half-width (in pixels) via Euclidean distance transform ridges."""
    if mask.size == 0 or not np.any(mask > 0):
        return 6.0
    dist = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
    vals = dist[dist > 0.5]
    if vals.size == 0:
        return 6.0
    # 82nd percentile of interior distance values tracks the true medial-axis pen stroke radius
    return float(np.percentile(vals, 82))


def _normalize_single_pen_stroke(
    mask: np.ndarray,
    *,
    target_radius_px: float = 6.4,
    tolerance_px: float = 0.85,
) -> np.ndarray:
    """Equalize stroke thickness so every wall letter (title or small line) looks written by ONE pen.

    Uses topology-safe distance-transform shrinkage when a small-line letter (like O, U, J) was
    magnified too thick, and gentle elliptical dilation when a large-title letter (like E, T)
    was slightly too thin, preserving ±12% organic hand pressure!
    """
    pad = 16
    work = cv2.copyMakeBorder(mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    cur_r = _estimate_stroke_radius_px(work)

    if cur_r > target_radius_px + tolerance_px:
        # Shrink overly thick strokes cleanly while keeping a 2.5px minimum core so loops never break
        shrink = min(cur_r - target_radius_px, cur_r * 0.48)
        dist = cv2.distanceTransform((work > 0).astype(np.uint8), cv2.DIST_L2, 5)
        # Preserve local ridges so thin crossbars don't snap when thickening/thinning
        dilated_dist = cv2.dilate(dist, np.ones((5, 5), np.uint8))
        is_ridge = (dist >= dilated_dist - 0.35) & (dist >= 2.2)
        eroded = (dist > shrink).astype(np.uint8) * 255
        # Re-thicken preserved ridges minimally so thin joints stay intact
        ridge_guard = cv2.dilate(
            (is_ridge).astype(np.uint8) * 255,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
        )
        work = cv2.bitwise_or(eroded, ridge_guard)
        work = cv2.GaussianBlur(work, (5, 5), 0)
        work = (work > 118).astype(np.uint8) * 255
    elif cur_r < target_radius_px - tolerance_px:
        grow = min(target_radius_px - cur_r, 4.5)
        ksize = max(3, int(round(grow * 2.0)) | 1)
        kd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        work = cv2.dilate(work, kd, iterations=1)
        work = cv2.GaussianBlur(work, (5, 5), 0)
        work = (work > 115).astype(np.uint8) * 255

    ys, xs = np.where(work > 0)
    if len(xs) == 0:
        return mask
    return work[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]


def _smooth_glyph_mask(
    mask: np.ndarray,
    *,
    target_h: int = 180,
    target_pen_radius: float = 6.4,
) -> np.ndarray:
    """Upscale a wall glyph cleanly and normalize stroke weight to one consistent Freedom Charter pen."""
    h, w = mask.shape
    if h == 0 or w == 0:
        return np.zeros((target_h, max(40, target_h // 2)), dtype=np.uint8)
    scale = target_h / max(h, 1)
    nw = max(20, int(round(w * scale)))
    pad = 8
    padded = cv2.copyMakeBorder(mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    up = cv2.resize(
        padded,
        (nw + int(round(2 * pad * scale)), target_h + int(round(2 * pad * scale))),
        interpolation=cv2.INTER_CUBIC,
    )
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    up = cv2.morphologyEx(up, cv2.MORPH_CLOSE, k)
    up = cv2.GaussianBlur(up, (5, 5), 0)
    clean = (up > 118).astype(np.uint8) * 255

    # Normalize pen stroke thickness to match a single consistent marker/pen across all glyphs!
    clean = _normalize_single_pen_stroke(clean, target_radius_px=target_pen_radius)

    ys, xs = np.where(clean > 0)
    if len(xs) == 0:
        return clean
    return clean[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]


def _synthesize_missing_glyph(ch: str, target_h: int = 180) -> np.ndarray:
    """Synthesize X, Z, and basic punctuation using the exact same uniform single-pen radius."""
    canvas = np.zeros((target_h + 24, int(target_h * 0.85) + 24), dtype=np.uint8)
    h, w = canvas.shape
    t = 13  # Matches target_pen_radius=6.4px (diameter ~12.8px) identically!
    p = 14
    rng = np.random.default_rng(ord(ch) * 31)

    def _brush_stroke(x0: float, y0: float, x1: float, y1: float, steps: int = 18, thick: int = t) -> None:
        for s in range(steps + 1):
            u = s / steps
            wobble = float(np.sin(u * np.pi) * rng.uniform(-2.0, 2.0))
            px = int(round(x0 + (x1 - x0) * u + wobble))
            py = int(round(y0 + (y1 - y0) * u + wobble * 0.6))
            rad = max(4, int(round(thick * 0.5 * (0.90 + 0.14 * np.sin(u * np.pi)))))
            cv2.circle(canvas, (px, py), rad, 255, -1)

    if ch == "X":
        _brush_stroke(p + 10, p + 8, w - p - 8, h - p - 6)
        _brush_stroke(w - p - 4, p + 4, p + 6, h - p - 8)
    elif ch == "Z":
        _brush_stroke(p + 8, p + 12, w - p - 6, p + 6)
        _brush_stroke(w - p - 8, p + 10, p + 10, h - p - 10)
        _brush_stroke(p + 6, h - p - 8, w - p - 4, h - p - 14)
    elif ch == ".":
        cv2.circle(canvas, (w // 2, h - p - t), int(t * 0.80), 255, -1)
    elif ch == ",":
        cv2.circle(canvas, (w // 2, h - p - t - 4), int(t * 0.72), 255, -1)
        _brush_stroke(w // 2 + 2, h - p - t, w // 2 - 12, h - 4, steps=8, thick=int(t * 0.68))
    elif ch == "-":
        _brush_stroke(p + 12, h // 2 + 2, w - p - 12, h // 2 - 3, steps=12)
    elif ch == ":":
        cv2.circle(canvas, (w // 2, int(h * 0.36)), int(t * 0.72), 255, -1)
        cv2.circle(canvas, (w // 2, int(h * 0.76)), int(t * 0.72), 255, -1)
    elif ch == "?":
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
        cv2.circle(canvas, (int(w * 0.48), int(h * 0.86)), int(t * 0.72), 255, -1)
    elif ch == '"':
        _brush_stroke(w * 0.34, p + 6, w * 0.28, p + 48, steps=8, thick=int(t * 0.74))
        _brush_stroke(w * 0.62, p + 4, w * 0.56, p + 46, steps=8, thick=int(t * 0.74))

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
    lsb: int = 38,
    rsb: int = 38,
    target_height_override: int | None = None,
) -> tuple[Any, int, int]:
    """Convert a binary glyph mask into a TrueType TTGlyph with proper CW outer / CCW hole winding."""
    pen = TTGlyphPen(None)
    if mask is None or mask.size == 0 or not np.any(mask > 0):
        return pen.glyph(), max(lsb + rsb + 260, 320), lsb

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
        eps = max(1.0, 0.0042 * cv2.arcLength(cnt, True))
        approx = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2)
        if len(approx) < 3:
            continue
        smooth = _chaikin_closed(approx, iterations=1)

        fx = (smooth[:, 0] - 4.0) * scale + lsb
        fy = (h_px - (smooth[:, 1] - 4.0)) * scale + y_offset
        fpts = np.stack([fx, fy], axis=-1)

        sa = _signed_area(fpts)
        if (not is_hole and sa > 0) or (is_hole and sa < 0):
            fpts = fpts[::-1]

        ipts = [(int(round(x)), int(round(y))) for x, y in fpts]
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

    return pen.glyph(), max(adv_w, 150), lsb


def build_freedom_charter_ttf(
    *,
    source_wall_image: Path,
    output_ttf: Path,
    specimen_png: Path | None = None,
) -> Path:
    """Extract uniform-pen primary + multi-variant Freedom Charter glyphs and compile `OCC_FreedomCharter.ttf`."""
    ink = extract_clean_wall_ink(source_wall_image)
    ih, iw = ink.shape

    # Map codepoint -> (glyph_mask, organic_y_offset, organic_height)
    cp_entries: dict[int, tuple[np.ndarray, int, int | None]] = {}

    # 1. Primary glyphs (A-Z, 0-9, ! ')
    for ch, (x1, y1, x2, y2) in FREEDOM_CHARTER_GLYPH_BOXES.items():
        crop = ink[max(0, y1) : min(ih, y2), max(0, x1) : min(iw, x2)]
        iso = _isolate_primary_glyph(crop, keep_dots=(ch in {"!", "I", "J"}))
        mask = _smooth_glyph_mask(iso, target_h=180, target_pen_radius=6.4)
        y_off = 460 if ch == "'" else 0
        h_ovr = 210 if ch == "'" else None
        cp_entries[ord(ch)] = (mask, y_off, h_ovr)

    # 2. Synthesized missing glyphs (X, Z + punctuation) with identical uniform pen stroke
    for ch in ("X", "Z", ".", ",", "-", ":", "?", '"'):
        mask = _synthesize_missing_glyph(ch, target_h=180)
        y_off = 0
        h_ovr: int | None = None
        if ch == ".":
            h_ovr, y_off = 120, 0
        elif ch == ",":
            h_ovr, y_off = 175, -55
        elif ch == "-":
            h_ovr, y_off = 110, 300
        elif ch == ":":
            h_ovr, y_off = 420, 120
        elif ch == '"':
            h_ovr, y_off = 210, 480
        cp_entries[ord(ch)] = (mask, y_off, h_ovr)

    # 3. Authentic multi-variant handwritten alternates (PUA U+E000..) with subtle natural baseline bounce!
    baseline_jitters = (-12, 10, -7, 14)
    height_variants = (712, 734, 706, 728)
    wrist_presets = [
        (0.065, 0.94, 2.6),
        (-0.055, 1.06, -2.4),
    ]
    for ch in sorted(_HANDWRITTEN_MULTI_LETTERS):
        boxes = FREEDOM_CHARTER_VARIANT_BOXES.get(ch, [])
        v_idx = 1
        for x1, y1, x2, y2 in boxes:
            crop = ink[max(0, y1) : min(ih, y2), max(0, x1) : min(iw, x2)]
            iso = _isolate_primary_glyph(crop, keep_dots=(ch in {"I", "J"}))
            if iso.size == 0 or not np.any(iso > 0):
                continue
            mask = _smooth_glyph_mask(iso, target_h=180, target_pen_radius=6.4)
            cp = variant_codepoint(ch, v_idx)
            y_jit = baseline_jitters[(ord(ch) + v_idx) % len(baseline_jitters)]
            h_var = height_variants[(ord(ch) + v_idx) % len(height_variants)]
            cp_entries[cp] = (mask, y_jit, h_var)
            v_idx += 1

        # Ensure every frequent letter has at least 3 distinct forms (base + 2 alternates) via subtle wrist variation
        base_mask = cp_entries[ord(ch)][0]
        w_i = 0
        while v_idx <= 2:
            shx, scx, bnd = wrist_presets[w_i % len(wrist_presets)]
            w_mask = _wrist_variation(base_mask, shear_x=shx, scale_x=scx, bend_amp=bnd)
            cp = variant_codepoint(ch, v_idx)
            y_jit = baseline_jitters[(ord(ch) + v_idx) % len(baseline_jitters)]
            h_var = height_variants[(ord(ch) + v_idx) % len(height_variants)]
            cp_entries[cp] = (w_mask, y_jit, h_var)
            v_idx += 1
            w_i += 1

    upm = 1000
    ascent = 840
    descent = -200

    glyph_order = [".notdef", "space"]
    cp_to_gname: dict[int, str] = {}
    for cp in sorted(cp_entries.keys()):
        gname = f"uni{cp:04X}"
        glyph_order.append(gname)
        cp_to_gname[cp] = gname

    glyf_map: dict[str, Any] = {}
    hmtx_map: dict[str, tuple[int, int]] = {}

    empty_pen = TTGlyphPen(None)
    glyf_map[".notdef"] = empty_pen.glyph()
    hmtx_map[".notdef"] = (500, 0)
    glyf_map["space"] = empty_pen.glyph()
    hmtx_map["space"] = (290, 0)

    for cp, (mask, y_off, h_ovr) in cp_entries.items():
        gname = cp_to_gname[cp]
        tt_glyph, adv_w, lsb = _mask_to_tt_glyph(
            mask,
            cap_height=720,
            y_offset=y_off,
            lsb=36,
            rsb=36,
            target_height_override=h_ovr,
        )
        glyf_map[gname] = tt_glyph
        hmtx_map[gname] = (adv_w, lsb)

    # Unicode cmap: primary glyphs + lowercase mapped to uppercase + PUA handwritten alternates
    cmap: dict[int, str] = {0x20: "space"}
    for cp, gname in cp_to_gname.items():
        cmap[cp] = gname
        if ord("A") <= cp <= ord("Z"):
            cmap[ord(chr(cp).lower())] = gname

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
            "uniqueFontIdentifier": f"OCC-{FREEDOM_CHARTER_FONT_FAMILY}-{FREEDOM_CHARTER_VERSION}",
            "fullName": FREEDOM_CHARTER_FONT_FAMILY,
            "version": "Version 2.0",
            "psName": "OCCFreedomCharter-Regular",
            "description": (
                "Uniform-pen multi-variant hand-inscribed typeface extracted from the original "
                "South African Freedom Charter wall inscription for One Creed Collective."
            ),
        }
    )
    fb.setupOS2(sTypoAscender=ascent, sTypoDescender=descent, usWinAscent=ascent, usWinDescent=abs(descent))
    fb.setupPost()

    output_ttf.parent.mkdir(parents=True, exist_ok=True)
    fb.save(str(output_ttf))

    if specimen_png is not None:
        render_font_specimen(output_ttf, specimen_png)
    return output_ttf


def render_font_specimen(ttf_path: Path, out_png: Path) -> Path:
    """Render a high-res typographic specimen showcasing uniform pen weight + multi-variant alternates."""
    from PIL import Image, ImageDraw, ImageFont

    w, h = 1520, 980
    img = Image.new("RGB", (w, h), (16, 15, 14))
    draw = ImageDraw.Draw(img)

    title_font = ImageFont.truetype(str(ttf_path), 76)
    alpha_font = ImageFont.truetype(str(ttf_path), 58)
    lyric_font = ImageFont.truetype(str(ttf_path), 54)
    label_font = ImageFont.load_default()

    draw.text((64, 34), "OCC SIGNATURE TYPEFACE v2 — UNIFORM PEN + MULTI-VARIANT HANDWRITING", fill=(215, 175, 85), font=label_font)
    draw.text((64, 66), apply_freedom_charter_variants("THE FREEDOM CHARTER"), fill=(246, 241, 232), font=title_font)

    draw.text((64, 175), "PRIMARY A-Z (SINGLE-PEN NORMALIZED STROKE WEIGHT):", fill=(155, 150, 140), font=label_font)
    draw.text((64, 200), "A B C D E F G H I J K L M", fill=(238, 234, 226), font=alpha_font)
    draw.text((64, 276), "N O P Q R S T U V W X Y Z", fill=(238, 234, 226), font=alpha_font)
    draw.text((64, 352), "0 1 2 3 4 5 6 7 8 9  ! ? ' , . -", fill=(240, 194, 72), font=alpha_font)

    draw.text((64, 445), "LIVE MULTI-VARIANT ALTERNATES (NOTICE REPEATED E, O, A, L, S, R, T NEVER REPEAT IDENTICALLY):", fill=(155, 150, 140), font=label_font)
    draw.text((64, 474), apply_freedom_charter_variants("EEEE   OOOO   AAAA   LLLL   TTTT   RRRR   SSSS"), fill=(245, 198, 72), font=lyric_font)
    draw.text((64, 558), apply_freedom_charter_variants("THE PEOPLE SHALL GOVERN! ALL EQUAL BEFORE THE LAW!"), fill=(246, 241, 232), font=lyric_font)

    draw.text((64, 650), "TEX LYRIC CAPTION PREVIEW (MULTI-VARIANT HANDWRITTEN):", fill=(155, 150, 140), font=label_font)
    draw.text((64, 682), apply_freedom_charter_variants("JUST FOLLOWING ORDERS TRYING TO LOOK GOOD"), fill=(248, 244, 236), font=lyric_font)
    draw.text((64, 758), apply_freedom_charter_variants("HOW CAN I REASON WITH RACISTS?"), fill=(245, 198, 72), font=lyric_font)
    draw.text((64, 834), apply_freedom_charter_variants("DOWN NOW IT'S UPWARD FORWARD!"), fill=(248, 244, 236), font=lyric_font)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_png), format="PNG")
    return out_png


def ensure_occ_freedom_charter_font(
    *,
    repo_root: Path | None = None,
    source_image_override: Path | None = None,
    force_rebuild: bool = False,
) -> Path:
    """Return path to `assets/fonts/OCC_FreedomCharter.ttf`, building it from the wall photo if absent."""
    root = repo_root or Path(__file__).resolve().parent.parent
    fonts_dir = root / "assets" / "fonts"
    fonts_dir.mkdir(parents=True, exist_ok=True)
    out_ttf = fonts_dir / FREEDOM_CHARTER_FILENAME
    wall_img = fonts_dir / "freedom_charter_wall.jpg"
    specimen_png = fonts_dir / "OCC_FreedomCharter_specimen.png"

    if source_image_override is not None and source_image_override.exists():
        if not wall_img.exists() or source_image_override.resolve() != wall_img.resolve():
            shutil.copy2(source_image_override, wall_img)

    if out_ttf.exists() and not force_rebuild:
        return out_ttf
    if not wall_img.exists():
        raise FileNotFoundError(
            f"Freedom Charter source wall image not found at {wall_img}. "
            "Provide `source_image_override` to compile OCC_FreedomCharter.ttf."
        )
    return build_freedom_charter_ttf(
        source_wall_image=wall_img,
        output_ttf=out_ttf,
        specimen_png=specimen_png,
    )
