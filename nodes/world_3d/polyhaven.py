"""Real Poly Haven CC0 Asset Client + Vision-Vetted Asset Scout (`nodes/world_3d/polyhaven.py`).

v5.1 Upgrade (Director Mandate):
- NEVER blindly grab the first API asset ID (which caused bright Afrikaans chapels & living-room chandeliers!).
- `scout_polyhaven_assets_with_vision(...)` queries `api.polyhaven.com/assets`, downloads candidate thumbnails,
  builds a labeled visual contact sheet, and runs Gemini Vision to REJECT anything off-brief and select ONLY
  genuinely dark, moody, on-brief architectural HDRIs, 4K scanned PBR textures, 3D props, and realistic 35mm
  nocturnal skies (NOT cartoon NASA Hubble galaxies!).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import requests
from pydantic import BaseModel, Field

POLYHAVEN_UA = {"User-Agent": "OCC-AI-Editor/5.1 (One Creed Collective)"}


class _AssetScoutChoiceLLM(BaseModel):
    selected_asset_id: str = ""
    rejected_reasons: list[str] = Field(default_factory=list)
    why_chosen: str = ""
    mood_fit_score: float = Field(default=7.5, ge=0.0, le=10.0)


def _download_cached(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024:
        return dest
    resp = requests.get(url, headers=POLYHAVEN_UA, timeout=60, stream=True)
    resp.raise_for_status()
    tmp = dest.with_suffix(dest.suffix + ".part")
    with tmp.open("wb") as fp:
        for chunk in resp.iter_content(chunk_size=131072):
            if chunk:
                fp.write(chunk)
    tmp.replace(dest)
    return dest


def search_polyhaven_catalog(
    *,
    asset_type: Literal["hdris", "textures", "models"],
    keywords: list[str],
    exclude_keywords: list[str] | None = None,
    limit: int = 12,
) -> list[dict[str, Any]]:
    """Query live Poly Haven CC0 catalog filtered by semantic tags/names (excluding off-brief tags)."""
    resp = requests.get(f"https://api.polyhaven.com/assets?t={asset_type}", headers=POLYHAVEN_UA, timeout=25)
    resp.raise_for_status()
    data: dict[str, Any] = resp.json()
    kws = [k.lower() for k in keywords]
    excl = [e.lower() for e in (exclude_keywords or [])]

    scored: list[tuple[int, str, dict[str, Any]]] = []
    for asset_id, meta in data.items():
        if not isinstance(meta, dict):
            continue
        haystack = " ".join(
            [
                asset_id.lower(),
                str(meta.get("name") or "").lower(),
                " ".join(str(t).lower() for t in (meta.get("tags") or [])),
                " ".join(str(c).lower() for c in (meta.get("categories") or [])),
            ]
        )
        if any(ex in haystack for ex in excl):
            continue
        hits = sum(2 if k in asset_id.lower() else 1 for k in kws if k in haystack)
        if hits > 0:
            scored.append((hits, asset_id, meta))

    scored.sort(key=lambda t: (t[0], int(t[2].get("download_count") or 0)), reverse=True)
    out: list[dict[str, Any]] = []
    for _hits, aid, meta in scored[:limit]:
        out.append(
            {
                "asset_id": aid,
                "name": str(meta.get("name") or aid),
                "tags": list(meta.get("tags") or []),
                "categories": list(meta.get("categories") or []),
                "thumbnail_url": f"https://cdn.polyhaven.com/asset_img/thumbs/{aid}.png?width=384",
            }
        )
    return out


def scout_polyhaven_asset_with_vision(
    *,
    asset_type: Literal["hdris", "textures", "models"],
    brief: str,
    keywords: list[str],
    cache_dir: Path,
    gemini: Any | None = None,
    exclude_keywords: list[str] | None = None,
    fallback_id: str = "",
    max_candidates: int = 9,
) -> dict[str, Any]:
    """Real Vision-Vetted Asset Scout:
    1. Searches live Poly Haven CC0 catalog for matching candidates.
    2. Downloads every candidate thumbnail and builds a labeled contact sheet.
    3. Has Gemini Vision visually inspect & REJECT off-brief/cheesy/bright candidates and pick the best match!
    """
    cands = search_polyhaven_catalog(
        asset_type=asset_type,
        keywords=keywords,
        exclude_keywords=exclude_keywords,
        limit=max_candidates,
    )
    if not cands:
        return {"asset_id": fallback_id, "why_chosen": "Fallback (0 catalog hits)", "mood_fit_score": 6.5}

    thumb_dir = cache_dir / "polyhaven" / "scout_thumbs"
    tiles: list[np.ndarray] = []
    valid_cands: list[dict[str, Any]] = []
    for cand in cands:
        aid = cand["asset_id"]
        try:
            tp = _download_cached(cand["thumbnail_url"], thumb_dir / f"{aid}.png")
            bgr = cv2.imread(str(tp), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            tile = cv2.resize(bgr, (320, 180), interpolation=cv2.INTER_AREA)
            cv2.rectangle(tile, (0, 0), (320, 26), (12, 12, 16), -1)
            cv2.putText(tile, aid[:32], (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (80, 255, 190), 1, cv2.LINE_AA)
            tiles.append(tile)
            valid_cands.append(cand)
        except Exception:
            continue

    if not valid_cands:
        return {"asset_id": cands[0]["asset_id"], "why_chosen": "First match (thumbs unavailable)", "mood_fit_score": 7.0}

    cols = 3
    while len(tiles) % cols != 0:
        tiles.append(np.zeros((180, 320, 3), dtype=np.uint8))
    rows = [np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]
    sheet_path = thumb_dir / f"scout_{asset_type}_{abs(hash(brief)) % 100000}.jpg"
    cv2.imwrite(str(sheet_path), np.vstack(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    if gemini is None:
        return {
            "asset_id": valid_cands[0]["asset_id"],
            "why_chosen": "Top catalog hit (offline)",
            "mood_fit_score": 7.5,
            "scout_sheet": str(sheet_path),
        }

    cand_ids = [c["asset_id"] for c in valid_cands]
    prompt = (
        f"You are OCC's 3D Production Design Asset Scout choosing ONE authentic Poly Haven '{asset_type}' asset.\n"
        f"CREATIVE BRIEF: {brief}\n"
        f"CANDIDATE IDS SHOWN ON THE CONTACT SHEET: {cand_ids}\n\n"
        "STRICT REJECTION RULES:\n"
        "- REJECT bright cheerful daytime scenes, whitewashed chapels, suburban living-room lampshades, or sterile studio rooms when the brief asks for dark/moody/gritty/nocturnal/gothic cinema!\n"
        "- REJECT cartoon/exaggerated Milky Way nebulae when the brief asks for a subtle realistic UK night sky.\n"
        "- Pick the SINGLE candidate ID from the list above whose ACTUAL PIXELS best fit the brief.\n"
        "Return strict JSON matching _AssetScoutChoiceLLM."
    )
    try:
        choice: _AssetScoutChoiceLLM = gemini.generate_structured(
            capability="visual_critic",
            prompt=prompt,
            response_schema=_AssetScoutChoiceLLM,
            media_paths=[sheet_path],
            temperature=0.10,
        )
        chosen = choice.selected_asset_id.strip()
        if chosen not in cand_ids:
            chosen = next((cid for cid in cand_ids if cid in chosen or chosen in cid), valid_cands[0]["asset_id"])
        return {
            "asset_id": chosen,
            "why_chosen": choice.why_chosen,
            "rejected_reasons": choice.rejected_reasons,
            "mood_fit_score": round(float(choice.mood_fit_score), 1),
            "scout_sheet": str(sheet_path),
            "candidates_reviewed": cand_ids,
        }
    except Exception as exc:
        return {
            "asset_id": valid_cands[0]["asset_id"],
            "why_chosen": f"Vision scout fallback ({exc})",
            "mood_fit_score": 7.0,
            "scout_sheet": str(sheet_path),
        }


def fetch_polyhaven_hdri(asset_id: str, cache_dir: Path, resolution: str = "4k") -> Path:
    """Download a real photographed 360° HDRI (.hdr) from Poly Haven CC0 API (cached locally)."""
    files = requests.get(f"https://api.polyhaven.com/files/{asset_id}", headers=POLYHAVEN_UA, timeout=20).json()
    hdri_map = files.get("hdri", {})
    res = resolution if resolution in hdri_map else next(iter(hdri_map.keys()))
    fmt = "hdr" if "hdr" in hdri_map[res] else next(iter(hdri_map[res].keys()))
    url = hdri_map[res][fmt]["url"]
    dest = cache_dir / "polyhaven" / "hdris" / f"{asset_id}_{res}.{fmt}"
    return _download_cached(url, dest)


def fetch_polyhaven_pbr_texture(asset_id: str, cache_dir: Path, resolution: str = "2k") -> dict[str, Path]:
    """Download real photogrammetry PBR maps (`diffuse`, `normal`, `roughness`) from Poly Haven CC0 API."""
    files = requests.get(f"https://api.polyhaven.com/files/{asset_id}", headers=POLYHAVEN_UA, timeout=20).json()
    out: dict[str, Path] = {}
    for key_out, api_key in (("diffuse", "Diffuse"), ("normal", "nor_gl"), ("roughness", "Rough")):
        block = files.get(api_key)
        if not isinstance(block, dict) or not block:
            continue
        res = resolution if resolution in block else next(iter(block.keys()))
        fmt = "jpg" if "jpg" in block[res] else ("png" if "png" in block[res] else next(iter(block[res].keys())))
        url = block[res][fmt]["url"]
        dest = cache_dir / "polyhaven" / "textures" / asset_id / f"{key_out}_{res}.{fmt}"
        out[key_out] = _download_cached(url, dest)
    return out


def fetch_polyhaven_gltf_model(asset_id: str, cache_dir: Path, resolution: str = "2k") -> Path:
    """Download a real sculpted 3D GLTF model + all its included PBR texture files from Poly Haven CC0 API."""
    files = requests.get(f"https://api.polyhaven.com/files/{asset_id}", headers=POLYHAVEN_UA, timeout=20).json()
    gltf_block = files.get("gltf", {})
    if not gltf_block:
        raise ValueError(f"Poly Haven asset '{asset_id}' has no gltf payload.")
    res = resolution if resolution in gltf_block else next(iter(gltf_block.keys()))
    entry: dict[str, Any] = gltf_block[res]["gltf"]
    model_dir = cache_dir / "polyhaven" / "models" / f"{asset_id}_{res}"
    main_gltf = _download_cached(entry["url"], model_dir / Path(entry["url"]).name)
    for rel_path, inc_info in (entry.get("include") or {}).items():
        if isinstance(inc_info, dict) and inc_info.get("url"):
            _download_cached(inc_info["url"], model_dir / rel_path)
    return main_gltf
