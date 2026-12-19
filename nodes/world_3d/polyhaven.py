"""Real Poly Haven CC0 Asset Client (`api.polyhaven.com`) for OCC's 3D Set World Captain.

Replaces procedural "college student" Python-cube architecture with:
- Real 4K/8K photographed 360° HDRI light domes (real churches, medieval abbeys, nocturnal cobblestone alleys)
- Real 4K photogrammetry-scanned PBR materials (Diffuse, OpenGL Normal, Roughness)
- Real sculpted 3D hero models (Chandeliers, Brass Candleholders, Gothic Statues) in `.gltf` format ready for Blender 5.3!
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import requests

POLYHAVEN_UA = {"User-Agent": "OCC-AI-Editor/5.0 (One Creed Collective)"}


def _download_cached(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 2048:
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
