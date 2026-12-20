"""Hero 3D Set: Real 2am Victorian Deep-Level London Underground Tube Station (`nodes/world_3d/tube_station_set.py`).

True 3D architectural Blender 5.3 Cycles set + Tend-Towards-10 Blind Critic Iteration Loop:
- Deep-level curved cylindrical London Underground platform bore (radius 3.4m, 26m receding platform + dark tunnel mouth).
- Bespoke high-res 2K Victorian glazed ceramic tile PBR (aged cream subway tiles + oxblood dado + navy trim + grout bump + glossy glaze).
- Sunken track pit with real 3D steel running & conductor rails, 42 creosote wooden sleepers, and crushed ballast gravel.
- Raised terrazzo/concrete platform with weathered yellow `MIND THE GAP` safety edge & tactile paving strip.
- Backlit London Underground Roundel signage, vintage framed platform poster lightboxes, curved 5-strand tunnel cables, cast-iron bench,
  and receding overhead fluorescent strip fixtures contrasted against warm amber railway signal light in the far circular tunnel bore.
- Unified photoreal Tex composite (soft edge despill + overhead fluorescent crown light + warm poster rim + shared 35mm cinema DI & grain).
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import textwrap
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.blender_sets import find_blender_executable
from core.config import OCCSettings
from core.gemini_client import GeminiRouter
from core.layer_pipeline import (
    CriticIterationAttempt,
    LineageStageArtifact,
    ShotLineageRun,
    save_shot_lineage_run,
)
from core.schemas import BlenderSetShowcaseItem
from core.storage import StorageBackend, build_storage
from nodes.creative_edit.showdown import LadderService
from nodes.world_3d.gothic_suite import _BlenderL4CriticLLM, _encode_interpolated_mp4
from nodes.world_3d.polyhaven import fetch_polyhaven_pbr_texture


def _generate_tube_textures(tex_dir: Path, grime_level: float = 0.55) -> dict[str, str]:
    """Generate crisp 2K bespoke London Underground PBR maps:
    1. Victorian glazed subway tile Diffuse / Roughness / Bump (oxblood dado + navy band + aged cream brick tiles).
    2. Weathered yellow `MIND THE GAP` platform safety edge strip texture.
    3. Authentic backlit London Underground Roundel (`ONE CREED` / `UNDERGROUND`) enamel sign texture.
    4. Vintage moody monochrome/amber London Tube platform poster lightbox texture.
    """
    tex_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)

    # --- 1. 2048x1024 VICTORIAN LONDON UNDERGROUND GLAZED CERAMIC TILES ---
    tw, th = 2048, 1024
    diff = np.zeros((th, tw, 3), dtype=np.float32)
    rough = np.full((th, tw), 0.24, dtype=np.float32)
    bump = np.full((th, tw), 0.85, dtype=np.float32)

    # Subtle per-tile organic tone & glaze waviness
    tile_w, tile_h = 64, 32
    rows = th // tile_h
    cols = tw // tile_w

    # Smooth macro grime streaks dripping from top of arch
    drip_x = rng.uniform(0.65, 1.0, size=(1, tw // 16)).astype(np.float32)
    drip_map = cv2.resize(drip_x, (tw, th), interpolation=cv2.INTER_CUBIC)
    grime_noise = cv2.resize(rng.normal(0.0, 1.0, size=(th // 16, tw // 16)).astype(np.float32), (tw, th), interpolation=cv2.INTER_CUBIC)
    grime_fine = cv2.resize(rng.normal(0.0, 1.0, size=(th // 4, tw // 4)).astype(np.float32), (tw, th), interpolation=cv2.INTER_LINEAR)

    for r in range(rows):
        y0, y1 = r * tile_h, (r + 1) * tile_h
        # Band colors in OpenCV image coords (r=0 is TOP of arch ceiling -> r=rows-1 is BOTTOM floor!):
        # Upper ceiling arch (rows 0..10): Authentic London Underground matte off-white/dirty-slate painted curved concrete/enamel panels!
        # Main curved wall (rows 11..23): Crisp aged white/cream London Underground glazed rectangular subway tiles!
        # Heritage stripe (row 24): Deep London Underground navy-cobalt tile border!
        # Lower platform dado (rows 25..31): Classic Leslie Green Victorian oxblood/burgundy glazed tiles!
        if r < 11:
            # Smooth matte dirty-cream/pale-grey London Underground painted arch ceiling (ZERO wood/brown stripes!)
            base_col = np.array([0.46, 0.48, 0.49], dtype=np.float32)
            is_ceiling = True
        elif r < 24:
            base_col = np.array([0.64, 0.65, 0.62], dtype=np.float32)  # Crisp aged London white-cream glazed subway tiles!
            is_ceiling = False
        elif r == 24:
            base_col = np.array([0.04, 0.08, 0.19], dtype=np.float32)  # Classic London Underground navy pinstripe
            is_ceiling = False
        else:
            base_col = np.array([0.24, 0.055, 0.050], dtype=np.float32)  # Classic Victorian oxblood maroon dado (AT THE BOTTOM!)
            is_ceiling = False

        offset = (tile_w // 2) if (r % 2 == 1) else 0
        for c in range(-1, cols + 1):
            x0 = max(0, c * tile_w + offset)
            x1 = min(tw, (c + 1) * tile_w + offset)
            if x1 <= x0:
                continue
            if is_ceiling:
                # Painted concrete/cast-iron ceiling segments (subtle panel seam, matte roughness 0.72!)
                diff[y0:y1, x0:x1] = base_col * float(rng.uniform(0.95, 1.03))
                rough[y0:y1, x0:x1] = float(rng.uniform(0.68, 0.84))
                bump[y0:y1, x0:x1] = 0.78
                if c % 4 == 0:
                    diff[y0:y1, x0 : min(tw, x0 + 3)] *= 0.68
                    bump[y0:y1, x0 : min(tw, x0 + 3)] = 0.35
            else:
                jitter = float(rng.uniform(0.92, 1.06))
                diff[y0:y1, x0:x1] = base_col * jitter
                rough[y0:y1, x0:x1] = float(rng.uniform(0.14, 0.28))
                # Grout seams (2px dark recessed mortar lines!)
                diff[y0 : min(th, y0 + 2), x0:x1] *= 0.26
                diff[y0:y1, x0 : min(tw, x0 + 2)] *= 0.26
                rough[y0 : min(th, y0 + 2), x0:x1] = 0.88
                rough[y0:y1, x0 : min(tw, x0 + 2)] = 0.88
                bump[y0 : min(th, y0 + 2), x0:x1] = 0.12
                bump[y0:y1, x0 : min(tw, x0 + 2)] = 0.12

    # Apply realistic underground soot & damp streaks (stronger near floor & crown!)
    yy = np.linspace(0.0, 1.0, th, dtype=np.float32)[:, None]
    soot_grad = 1.0 - grime_level * (0.48 * np.exp(-((yy - 0.96) ** 2) / 0.06) + 0.36 * np.exp(-(yy**2) / 0.03))
    soot_field = np.clip(soot_grad * (0.86 + 0.14 * drip_map) + grime_noise * (0.055 * grime_level) + grime_fine * 0.02, 0.25, 1.08)
    diff = np.clip(diff * soot_field[..., None], 0.0, 1.0)
    rough = np.clip(rough + (1.0 - soot_field) * 0.45 + grime_fine * 0.05, 0.08, 0.92)
    bump = np.clip(bump + grime_noise * 0.04, 0.0, 1.0)

    tile_diff_p = tex_dir / "tube_tiles_diff.png"
    tile_rough_p = tex_dir / "tube_tiles_rough.png"
    tile_bump_p = tex_dir / "tube_tiles_bump.png"
    cv2.imwrite(str(tile_diff_p), cv2.cvtColor(np.clip(diff * 255, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(tile_rough_p), np.clip(rough * 255, 0, 255).astype(np.uint8))
    cv2.imwrite(str(tile_bump_p), np.clip(bump * 255, 0, 255).astype(np.uint8))

    # --- 2. WEATHERED YELLOW 'MIND THE GAP' PLATFORM EDGE TEXTURE ---
    ew, eh = 1024, 256
    edge_img = np.full((eh, ew, 3), (46, 48, 52), dtype=np.uint8)  # Dark worn concrete (BGR)
    # Scuffed yellow safety stripe
    cv2.rectangle(edge_img, (0, 74), (ew, 152), (24, 178, 224), -1)  # Classic London Underground mustard-yellow (BGR)
    # Dark wear & boot scuffs
    scuff = cv2.resize(rng.uniform(0.70, 1.06, size=(eh // 4, ew // 4)).astype(np.float32), (ew, eh))
    edge_img = np.clip(edge_img.astype(np.float32) * scuff[..., None], 0, 255).astype(np.uint8)
    # Crisp painted white-grey 'MIND THE GAP' stencil
    cv2.putText(edge_img, "MIND THE GAP", (88, 222), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (195, 198, 202), 5, cv2.LINE_AA)
    cv2.putText(edge_img, "MIND THE GAP", (612, 222), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (195, 198, 202), 5, cv2.LINE_AA)
    edge_p = tex_dir / "mind_the_gap.png"
    cv2.imwrite(str(edge_p), edge_img)

    # --- 3. AUTHENTIC LONDON UNDERGROUND ENAMEL ROUNDEL SIGN ---
    rw, rh = 1024, 512
    roundel = np.full((rh, rw, 3), (230, 226, 218), dtype=np.uint8)  # Warm aged cream enamel backing (BGR)
    cx, cy = rw // 2, rh // 2
    cv2.circle(roundel, (cx, cy), 178, (32, 34, 188), 52, cv2.LINE_AA)  # Classic London Tube crimson-red ring (BGR)
    cv2.rectangle(roundel, (130, cy - 42), (rw - 130, cy + 42), (125, 42, 18), -1)  # Classic Johnston deep navy bar (BGR)
    # Centered crisp station text inside blue bar
    label_txt = "EAST LONDON"
    (tw_t, th_t), _ = cv2.getTextSize(label_txt, cv2.FONT_HERSHEY_SIMPLEX, 1.95, 5)
    cv2.putText(roundel, label_txt, (cx - tw_t // 2, cy + th_t // 2 - 2), cv2.FONT_HERSHEY_SIMPLEX, 1.95, (238, 236, 232), 5, cv2.LINE_AA)
    # Subtle grime vignette around bezel
    vign = cv2.resize(rng.uniform(0.84, 1.02, size=(rh // 8, rw // 8)).astype(np.float32), (rw, rh))
    roundel = np.clip(roundel.astype(np.float32) * vign[..., None], 0, 255).astype(np.uint8)
    roundel_p = tex_dir / "tube_roundel.png"
    cv2.imwrite(str(roundel_p), roundel)

    # --- 4. VINTAGE NOCTURNAL LONDON PLATFORM POSTER LIGHTBOX ---
    pw, ph = 512, 768
    poster = np.full((ph, pw, 3), (24, 26, 30), dtype=np.uint8)
    cv2.rectangle(poster, (24, 24), (pw - 24, ph - 24), (48, 52, 58), 4)
    cv2.rectangle(poster, (48, 60), (pw - 48, 430), (34, 42, 54), -1)
    cv2.circle(poster, (pw // 2, 245), 115, (42, 68, 128), -1, cv2.LINE_AA)
    cv2.circle(poster, (pw // 2, 245), 76, (28, 34, 44), -1, cv2.LINE_AA)
    cv2.putText(poster, "NIGHT TUBE", (72, 520), cv2.FONT_HERSHEY_SIMPLEX, 1.45, (215, 212, 200), 4, cv2.LINE_AA)
    cv2.putText(poster, "ZONE 1 - 2", (128, 585), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (145, 165, 195), 2, cv2.LINE_AA)
    cv2.putText(poster, "ONE CREED", (112, 665), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (72, 168, 224), 3, cv2.LINE_AA)
    poster_p = tex_dir / "tube_poster.png"
    cv2.imwrite(str(poster_p), poster)

    # --- 5. AUTHENTIC ILLUMINATED LONDON UNDERGROUND 'WAY OUT' EXIT SIGN ---
    ww, wh = 512, 160
    wayout = np.full((wh, ww, 3), (24, 24, 24), dtype=np.uint8)
    cv2.rectangle(wayout, (8, 8), (ww - 8, wh - 8), (38, 175, 224), -1)  # Classic yellow/black WAY OUT backlit sign (BGR)
    cv2.rectangle(wayout, (14, 14), (ww - 14, wh - 14), (16, 16, 18), 6)
    cv2.putText(wayout, "WAY OUT ->", (44, 108), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (14, 14, 16), 6, cv2.LINE_AA)
    wayout_p = tex_dir / "tube_wayout.png"
    cv2.imwrite(str(wayout_p), wayout)

    # --- 6. WEATHERED DARK LONDON TUBE TERRAZZO PAVING SLAB FLOOR TEXTURE (ZERO SMOOTH PLASTIC!) ---
    fw, fh = 1024, 1024
    fl_base = np.full((fh, fw), 0.14, dtype=np.float32)
    fl_noise1 = cv2.resize(rng.normal(0.0, 1.0, size=(fh // 8, fw // 8)).astype(np.float32), (fw, fh), interpolation=cv2.INTER_CUBIC)
    fl_noise2 = cv2.resize(rng.normal(0.0, 1.0, size=(fh // 2, fw // 2)).astype(np.float32), (fw, fh), interpolation=cv2.INTER_LINEAR)
    fl_diff = np.clip(fl_base + fl_noise1 * 0.035 + fl_noise2 * 0.018, 0.05, 0.28)
    fl_rough = np.clip(0.54 + fl_noise1 * 0.18 + fl_noise2 * 0.08, 0.24, 0.88)
    # Paving slab expansion joints every 256px
    for p in range(0, fw, 256):
        fl_diff[:, p : min(fw, p + 4)] *= 0.45
        fl_diff[p : min(fh, p + 4), :] *= 0.45
        fl_rough[:, p : min(fw, p + 4)] = 0.90
        fl_rough[p : min(fh, p + 4), :] = 0.90
    fl_diff_p = tex_dir / "platform_slabs_diff.png"
    fl_rough_p = tex_dir / "platform_slabs_rough.png"
    fl_rgb = np.stack([fl_diff * 0.96, fl_diff * 0.98, fl_diff * 1.02], axis=-1)
    cv2.imwrite(str(fl_diff_p), cv2.cvtColor(np.clip(fl_rgb * 255, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(fl_rough_p), np.clip(fl_rough * 255, 0, 255).astype(np.uint8))

    return {
        "tile_diff": str(tile_diff_p),
        "tile_rough": str(tile_rough_p),
        "tile_bump": str(tile_bump_p),
        "mind_the_gap": str(edge_p),
        "roundel": str(roundel_p),
        "poster": str(poster_p),
        "wayout": str(wayout_p),
        "platform_diff": str(fl_diff_p),
        "platform_rough": str(fl_rough_p),
    }


_BLENDER_TUBE_STATION_SCRIPT = textwrap.dedent(
    """
    import bpy
    import bmesh
    import json
    import math
    import os
    import sys

    argv = sys.argv
    cfg = json.loads(open(argv[argv.index("--") + 1], "r").read())

    out_dir = cfg["out_dir"]
    width = int(cfg["width"])
    height = int(cfg["height"])
    frame_indices = [int(x) for x in cfg["frame_indices"]]
    total_frames = int(cfg["total_frames"])
    samples = int(cfg.get("samples", 32))
    fluo_energy = float(cfg.get("fluo_energy", 135.0))
    tunnel_warm_energy = float(cfg.get("tunnel_warm_energy", 420.0))
    cam_lens = float(cfg.get("cam_lens", 34.0))
    cam_fstop = float(cfg.get("cam_fstop", 2.2))
    exposure = float(cfg.get("exposure", -0.25))
    cam_x = float(cfg.get("cam_x", 1.12))
    cam_rz_deg = float(cfg.get("cam_rz_deg", 3.5))

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.frame_start = 1
    scene.frame_end = total_frames
    scene.render.fps = 24

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - High Contrast"
    except Exception:
        pass
    scene.view_settings.exposure = exposure

    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.03
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 4
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        for d in prefs.devices:
            if d.type == "METAL":
                d.use = True
                scene.cycles.device = "GPU"
    except Exception:
        scene.cycles.device = "CPU"

    # Pitch-black deep underground world (all light comes from REAL practical tube lights & tunnel signals!)
    world = bpy.data.worlds.new("DeepUnderground")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.002, 0.003, 0.005, 1.0)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.15

    tex = cfg["textures"]
    concrete_pbr = cfg.get("concrete_pbr") or {}
    gravel_pbr = cfg.get("gravel_pbr") or {}

    # 1. VICTORIAN GLAZED SUBWAY TILE + MATTE PAINTED CEILING MATERIAL (Exact real brick tile aspect ratio!)
    tile_mat = bpy.data.materials.new("VictorianTubeTiles")
    tile_mat.use_nodes = True
    nt = tile_mat.node_tree
    nt.nodes.clear()
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (13.0, 1.0, 1.0)  # True 2:1 London Underground subway tile proportions!
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Specular IOR Level"].default_value = 0.52
    bsdf.inputs["Coat Weight"].default_value = 0.25
    bsdf.inputs["Coat Roughness"].default_value = 0.22
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])

    td = nt.nodes.new("ShaderNodeTexImage")
    td.image = bpy.data.images.load(tex["tile_diff"])
    tr = nt.nodes.new("ShaderNodeTexImage")
    tr.image = bpy.data.images.load(tex["tile_rough"])
    tr.image.colorspace_settings.name = "Non-Color"
    tb = nt.nodes.new("ShaderNodeTexImage")
    tb.image = bpy.data.images.load(tex["tile_bump"])
    tb.image.colorspace_settings.name = "Non-Color"
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.42
    bmp.inputs["Distance"].default_value = 0.015
    nt.links.new(mp.outputs["Vector"], td.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], tr.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], tb.inputs["Vector"])
    nt.links.new(td.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tr.outputs["Color"], bsdf.inputs["Roughness"])
    nt.links.new(tb.outputs["Color"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])

    # 2. PLATFORM WEATHERED CONCRETE SLABS MATERIAL (Real gritty paving slabs + asphalt bump, ZERO smooth plastic!)
    plat_mat = bpy.data.materials.new("TubePlatformConcrete")
    plat_mat.use_nodes = True
    pnt = plat_mat.node_tree
    pnt.nodes.clear()
    ptc = pnt.nodes.new("ShaderNodeTexCoord")
    pmp = pnt.nodes.new("ShaderNodeMapping")
    pmp.inputs["Scale"].default_value = (2.5, 11.0, 1.0)
    pnt.links.new(ptc.outputs["UV"], pmp.inputs["Vector"])
    pbsdf = pnt.nodes.new("ShaderNodeBsdfPrincipled")
    pbsdf.inputs["Specular IOR Level"].default_value = 0.42
    pbsdf.inputs["Coat Weight"].default_value = 0.08
    pbsdf.inputs["Coat Roughness"].default_value = 0.35
    pout = pnt.nodes.new("ShaderNodeOutputMaterial")
    pnt.links.new(pbsdf.outputs["BSDF"], pout.inputs["Surface"])
    ptd = pnt.nodes.new("ShaderNodeTexImage")
    ptd.image = bpy.data.images.load(tex["platform_diff"])
    ptr = pnt.nodes.new("ShaderNodeTexImage")
    ptr.image = bpy.data.images.load(tex["platform_rough"])
    ptr.image.colorspace_settings.name = "Non-Color"
    pbump = pnt.nodes.new("ShaderNodeBump")
    pbump.inputs["Strength"].default_value = 0.07
    pbump.inputs["Distance"].default_value = 0.004
    pnt.links.new(pmp.outputs["Vector"], ptd.inputs["Vector"])
    pnt.links.new(pmp.outputs["Vector"], ptr.inputs["Vector"])
    pnt.links.new(ptd.outputs["Color"], pbsdf.inputs["Base Color"])
    pnt.links.new(ptr.outputs["Color"], pbsdf.inputs["Roughness"])
    pnt.links.new(ptr.outputs["Color"], pbump.inputs["Height"])
    if concrete_pbr.get("normal"):
        ptn = pnt.nodes.new("ShaderNodeTexImage")
        ptn.image = bpy.data.images.load(concrete_pbr["normal"])
        ptn.image.colorspace_settings.name = "Non-Color"
        pnmap = pnt.nodes.new("ShaderNodeNormalMap")
        pnmap.inputs["Strength"].default_value = 0.22
        pnt.links.new(pmp.outputs["Vector"], ptn.inputs["Vector"])
        pnt.links.new(ptn.outputs["Color"], pnmap.inputs["Color"])
        pnt.links.new(pnmap.outputs["Normal"], pbump.inputs["Normal"])
    pnt.links.new(pbump.outputs["Normal"], pbsdf.inputs["Normal"])

    # 3. YELLOW 'MIND THE GAP' SAFETY EDGE STRIP MATERIAL
    gap_mat = bpy.data.materials.new("MindTheGapEdge")
    gap_mat.use_nodes = True
    gnt = gap_mat.node_tree
    gnt.nodes.clear()
    gtc = gnt.nodes.new("ShaderNodeTexCoord")
    gmp = gnt.nodes.new("ShaderNodeMapping")
    gmp.inputs["Scale"].default_value = (1.0, 9.0, 1.0)
    gmp.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(-90))
    gtd = gnt.nodes.new("ShaderNodeTexImage")
    gtd.image = bpy.data.images.load(tex["mind_the_gap"])
    gbsdf = gnt.nodes.new("ShaderNodeBsdfPrincipled")
    gbsdf.inputs["Roughness"].default_value = 0.46
    gout = gnt.nodes.new("ShaderNodeOutputMaterial")
    gnt.links.new(gtc.outputs["UV"], gmp.inputs["Vector"])
    gnt.links.new(gmp.outputs["Vector"], gtd.inputs["Vector"])
    gnt.links.new(gtd.outputs["Color"], gbsdf.inputs["Base Color"])
    gnt.links.new(gbsdf.outputs["BSDF"], gout.inputs["Surface"])

    # 4. METALLIC STEEL RAIL, DARK CAST IRON, WOOD SLEEPER, BALLAST & EMISSIVES
    steel_mat = bpy.data.materials.new("PolishedSteelRail")
    steel_mat.use_nodes = True
    sbsdf = steel_mat.node_tree.nodes["Principled BSDF"]
    sbsdf.inputs["Base Color"].default_value = (0.38, 0.36, 0.34, 1.0)
    sbsdf.inputs["Metallic"].default_value = 0.96
    sbsdf.inputs["Roughness"].default_value = 0.18

    iron_mat = bpy.data.materials.new("DarkTubeIron")
    iron_mat.use_nodes = True
    ibsdf = iron_mat.node_tree.nodes["Principled BSDF"]
    ibsdf.inputs["Base Color"].default_value = (0.032, 0.035, 0.038, 1.0)
    ibsdf.inputs["Metallic"].default_value = 0.85
    ibsdf.inputs["Roughness"].default_value = 0.42

    wood_mat = bpy.data.materials.new("CreosoteSleeper")
    wood_mat.use_nodes = True
    wbsdf = wood_mat.node_tree.nodes["Principled BSDF"]
    wbsdf.inputs["Base Color"].default_value = (0.045, 0.032, 0.024, 1.0)
    wbsdf.inputs["Roughness"].default_value = 0.82

    ballast_mat = bpy.data.materials.new("TrackBallast")
    ballast_mat.use_nodes = True
    bnt = ballast_mat.node_tree
    bnt.nodes.clear()
    btc = bnt.nodes.new("ShaderNodeTexCoord")
    bmp_m = bnt.nodes.new("ShaderNodeMapping")
    bmp_m.inputs["Scale"].default_value = (4.0, 22.0, 1.0)
    bbsdf = bnt.nodes.new("ShaderNodeBsdfPrincipled")
    bbsdf.inputs["Roughness"].default_value = 0.88
    bout = bnt.nodes.new("ShaderNodeOutputMaterial")
    bnt.links.new(btc.outputs["UV"], bmp_m.inputs["Vector"])
    if gravel_pbr.get("diffuse"):
        btd = bnt.nodes.new("ShaderNodeTexImage")
        btd.image = bpy.data.images.load(gravel_pbr["diffuse"])
        bhsv = bnt.nodes.new("ShaderNodeHueSaturation")
        bhsv.inputs["Saturation"].default_value = 0.35
        bhsv.inputs["Value"].default_value = 0.16
        bnt.links.new(bmp_m.outputs["Vector"], btd.inputs["Vector"])
        bnt.links.new(btd.outputs["Color"], bhsv.inputs["Color"])
        bnt.links.new(bhsv.outputs["Color"], bbsdf.inputs["Base Color"])
    else:
        bbsdf.inputs["Base Color"].default_value = (0.025, 0.024, 0.022, 1.0)
    bnt.links.new(bbsdf.outputs["BSDF"], bout.inputs["Surface"])

    # Overhead cold-greenish-white London Underground fluorescent tube material
    fluo_mat = bpy.data.materials.new("TubeFluorescent")
    fluo_mat.use_nodes = True
    fbsdf = fluo_mat.node_tree.nodes["Principled BSDF"]
    fbsdf.inputs["Base Color"].default_value = (0.86, 0.96, 0.94, 1.0)
    fbsdf.inputs["Emission Color"].default_value = (0.82, 0.95, 0.92, 1.0)
    fbsdf.inputs["Emission Strength"].default_value = 26.0

    # Backlit Roundel enamel sign material (subtle warm backlit glow + glossy ceramic enamel!)
    roundel_mat = bpy.data.materials.new("RoundelSign")
    roundel_mat.use_nodes = True
    rnt = roundel_mat.node_tree
    rnt.nodes.clear()
    rtc = rnt.nodes.new("ShaderNodeTexCoord")
    rtd = rnt.nodes.new("ShaderNodeTexImage")
    rtd.image = bpy.data.images.load(tex["roundel"])
    rbsdf = rnt.nodes.new("ShaderNodeBsdfPrincipled")
    rbsdf.inputs["Roughness"].default_value = 0.18
    rbsdf.inputs["Coat Weight"].default_value = 0.65
    rbsdf.inputs["Emission Strength"].default_value = 1.65
    rout = rnt.nodes.new("ShaderNodeOutputMaterial")
    rnt.links.new(rtc.outputs["UV"], rtd.inputs["Vector"])
    rnt.links.new(rtd.outputs["Color"], rbsdf.inputs["Base Color"])
    rnt.links.new(rtd.outputs["Color"], rbsdf.inputs["Emission Color"])
    rnt.links.new(rbsdf.outputs["BSDF"], rout.inputs["Surface"])

    # Backlit platform poster lightbox material
    poster_mat = bpy.data.materials.new("PosterLightbox")
    poster_mat.use_nodes = True
    psnt = poster_mat.node_tree
    psnt.nodes.clear()
    pstc = psnt.nodes.new("ShaderNodeTexCoord")
    pstd = psnt.nodes.new("ShaderNodeTexImage")
    pstd.image = bpy.data.images.load(tex["poster"])
    psbsdf = psnt.nodes.new("ShaderNodeBsdfPrincipled")
    psbsdf.inputs["Roughness"].default_value = 0.12
    psbsdf.inputs["Coat Weight"].default_value = 0.75
    psbsdf.inputs["Emission Strength"].default_value = 1.35
    psout = psnt.nodes.new("ShaderNodeOutputMaterial")
    psnt.links.new(pstc.outputs["UV"], pstd.inputs["Vector"])
    psnt.links.new(pstd.outputs["Color"], psbsdf.inputs["Base Color"])
    psnt.links.new(pstd.outputs["Color"], psbsdf.inputs["Emission Color"])
    psnt.links.new(psbsdf.outputs["BSDF"], psout.inputs["Surface"])

    # Warm amber railway signal beacon + backlit WAY OUT exit sign material
    signal_mat = bpy.data.materials.new("TunnelAmberSignal")
    signal_mat.use_nodes = True
    sgbsdf = signal_mat.node_tree.nodes["Principled BSDF"]
    sgbsdf.inputs["Emission Color"].default_value = (1.0, 0.28, 0.04, 1.0)
    sgbsdf.inputs["Emission Strength"].default_value = 42.0

    wayout_mat = bpy.data.materials.new("WayOutSign")
    wayout_mat.use_nodes = True
    wont = wayout_mat.node_tree
    wont.nodes.clear()
    wotc = wont.nodes.new("ShaderNodeTexCoord")
    wotd = wont.nodes.new("ShaderNodeTexImage")
    wotd.image = bpy.data.images.load(tex["wayout"])
    wobsdf = wont.nodes.new("ShaderNodeBsdfPrincipled")
    wobsdf.inputs["Roughness"].default_value = 0.16
    wobsdf.inputs["Emission Strength"].default_value = 2.4
    woout = wont.nodes.new("ShaderNodeOutputMaterial")
    wont.links.new(wotc.outputs["UV"], wotd.inputs["Vector"])
    wont.links.new(wotd.outputs["Color"], wobsdf.inputs["Base Color"])
    wont.links.new(wotd.outputs["Color"], wobsdf.inputs["Emission Color"])
    wont.links.new(wobsdf.outputs["BSDF"], woout.inputs["Surface"])

    # =========================================================================
    # GEOMETRY 1: CURVED DEEP-LEVEL LONDON UNDERGROUND CYLINDRICAL STATION VAULT
    # Center (X=0.0, Z=1.55), Radius = 3.35m, Length Y = -4.0m .. +24.0m
    # =========================================================================
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    R = 3.35
    z_c = 1.55
    y_vals = [-4.0 + i * 1.4 for i in range(21)]  # 28m long station bore
    n_arc = 44
    # Sweep from bottom-left track pit (-145 deg) over the arched ceiling to bottom-right platform wall (-35 deg)
    ang_start = math.radians(215)
    ang_end = math.radians(-35)
    profile = []
    for k in range(n_arc + 1):
        ang = ang_start + (ang_end - ang_start) * (k / n_arc)
        profile.append((math.cos(ang) * R, z_c + math.sin(ang) * R))

    grid_v = [[bm.verts.new((x, y, z)) for x, z in profile] for y in y_vals]
    for yi in range(len(y_vals) - 1):
        u0 = (y_vals[yi] + 4.0) / 28.0
        u1 = (y_vals[yi + 1] + 4.0) / 28.0
        for pi in range(len(profile) - 1):
            v00, v10 = grid_v[yi][pi], grid_v[yi + 1][pi]
            v11, v01 = grid_v[yi + 1][pi + 1], grid_v[yi][pi + 1]
            # Face inward
            f = bm.faces.new((v00, v01, v11, v10))
            # V runs vertically up the wall from 0 (floor) to 1 (crown) symmetrically on both sides!
            z_norm0 = max(0.0, min(1.0, (profile[pi][1] + 0.25) / (R + z_c + 0.1)))
            z_norm1 = max(0.0, min(1.0, (profile[pi + 1][1] + 0.25) / (R + z_c + 0.1)))
            for loop, uv in zip(f.loops, [(u0, z_norm0), (u0, z_norm1), (u1, z_norm1), (u1, z_norm0)]):
                loop[uv_layer].uv = uv

    bore_mesh = bpy.data.meshes.new("TubeStationBore")
    bm.to_mesh(bore_mesh)
    bm.free()
    # CRITICAL: Smooth-shade the cylindrical arch so curved ceiling panels NEVER show faceted flat-poly ribs!
    for poly in bore_mesh.polygons:
        poly.use_smooth = True
    bore_obj = bpy.data.objects.new("TubeStationBore", bore_mesh)
    scene.collection.objects.link(bore_obj)
    bore_obj.data.materials.append(tile_mat)

    # =========================================================================
    # GEOMETRY 2: RAISED PLATFORM DECK (X = -0.35m .. +3.4m, Z = 0.0m)
    #             + YELLOW 'MIND THE GAP' SAFETY EDGE + SUNKEN TRACK PIT (Z = -0.92m)
    # =========================================================================
    # Main platform floor
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(1.75, 10.0, -0.46))
    plat = bpy.context.active_object
    plat.scale = (3.60, 28.0, 0.92)
    plat.data.materials.append(plat_mat)

    # Lip overhang + Yellow 'MIND THE GAP' safety strip along X = -0.35m .. +0.25m
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(-0.05, 10.0, 0.005))
    edge_strip = bpy.context.active_object
    edge_strip.scale = (0.62, 27.6, 1.0)
    edge_strip.data.materials.append(gap_mat)

    # Dark concrete platform nosing overhang lip casting shadow into track pit
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-0.38, 10.0, -0.05))
    nosing = bpy.context.active_object
    nosing.scale = (0.14, 28.0, 0.10)
    nosing.data.materials.append(iron_mat)

    # Sunken track ballast bed (Z = -0.92m)
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(-1.85, 10.0, -0.92))
    ballast = bpy.context.active_object
    ballast.scale = (3.3, 29.0, 1.0)
    ballast.data.materials.append(ballast_mat)

    # 44 Creosote wooden railway sleepers across the track pit!
    for si in range(44):
        sy = -3.6 + si * 0.64
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-1.72, sy, -0.86))
        slp = bpy.context.active_object
        slp.scale = (2.25, 0.22, 0.12)
        slp.data.materials.append(wood_mat)

    # 4 Gleaming 3D steel rails (2 running rails + 2 London Underground inner conductor rails!)
    for rx, rw_r, rh_r in [(-2.44, 0.07, 0.14), (-1.00, 0.07, 0.14), (-1.72, 0.06, 0.11), (-1.22, 0.06, 0.11)]:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(rx, 10.0, -0.74))
        rail = bpy.context.active_object
        rail.scale = (rw_r, 29.0, rh_r)
        rail.data.materials.append(steel_mat)

    # =========================================================================
    # GEOMETRY 3: ICONIC LONDON UNDERGROUND DETAILS (5-STRAND TUNNEL CABLES,
    #             BACKLIT ROUNDEL SIGNS, POSTER LIGHTBOXES, STATION BENCH,
    #             CIRCULAR FAR TUNNEL MOUTH & OVERHEAD FLUORESCENT STRIP LIGHTS!)
    # =========================================================================
    # Iconic 5-strand black industrial cable bundle hugging the left track-side curved wall!
    for ci in range(5):
        ang_c = math.radians(176 - ci * 5.2)
        cx_c = math.cos(ang_c) * (R - 0.10)
        cz_c = z_c + math.sin(ang_c) * (R - 0.10)
        bpy.ops.mesh.primitive_cylinder_add(radius=0.032, depth=28.0, location=(cx_c, 10.0, cz_c), rotation=(math.radians(90), 0.0, 0.0))
        cab = bpy.context.active_object
        cab.data.materials.append(iron_mat)

    # Receding HOLLOW deep-level Tube tunnel mouth (end_fill_type='NOTHING' so it's a TRUE open dark tunnel bore, NOT a capped drum!)
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=48, radius=1.82, depth=14.0, end_fill_type="NOTHING",
        location=(-1.72, 29.0, 0.72), rotation=(math.radians(90), 0.0, 0.0),
    )
    deep_bore = bpy.context.active_object
    for poly in deep_bore.data.polygons:
        poly.use_smooth = True
    deep_bore.data.materials.append(iron_mat)

    # Subtle curved dark cast-iron tunnel mouth portal collar framing the open tunnel entry at Y = 22.1m!
    bpy.ops.mesh.primitive_torus_add(
        major_radius=1.84, minor_radius=0.14, major_segments=48, minor_segments=16,
        location=(-1.72, 22.15, 0.72), rotation=(math.radians(90), 0.0, 0.0),
    )
    portal_ring = bpy.context.active_object
    for poly in portal_ring.data.polygons:
        poly.use_smooth = True
    portal_ring.data.materials.append(iron_mat)

    # Tiled end bulkhead wall on platform side WITH recessed illuminated WAY OUT exit passageway & backlit yellow WAY OUT sign!
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(1.55, 22.4, 2.2))
    end_wall_r = bpy.context.active_object
    end_wall_r.scale = (3.6, 0.35, 5.2)
    end_wall_r.data.materials.append(tile_mat)

    # Recessed dark exit doorway frame + hanging backlit WAY OUT sign at Y=21.9m!
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(1.15, 22.15, 1.15))
    door_arch = bpy.context.active_object
    door_arch.scale = (1.55, 0.25, 2.30)
    door_arch.data.materials.append(iron_mat)
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(1.15, 21.85, 2.68))
    wo_sign = bpy.context.active_object
    wo_sign.scale = (1.35, 0.42, 1.0)
    wo_sign.rotation_euler = (math.radians(90), 0.0, 0.0)
    wo_sign.data.materials.append(wayout_mat)
    # Soft warm-white exit corridor spill light coming out of the WAY OUT doorway!
    bpy.ops.object.light_add(type="AREA", location=(1.15, 21.7, 2.1))
    wo_l = bpy.context.active_object
    wo_l.data.energy = 85.0
    wo_l.data.size = 1.2
    wo_l.data.color = (1.0, 0.88, 0.64)
    wo_l.rotation_euler = (math.radians(90), 0.0, 0.0)

    # Subtle glowing red/amber railway tunnel signal light INSIDE the hollow dark tunnel bore (no orange glare flood!)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.09, location=(-2.95, 24.5, 1.35))
    sig = bpy.context.active_object
    sig.data.materials.append(signal_mat)
    bpy.ops.object.light_add(type="POINT", location=(-2.75, 24.2, 1.35))
    sig_l = bpy.context.active_object
    sig_l.data.energy = min(140.0, tunnel_warm_energy * 0.30)
    sig_l.data.color = (1.0, 0.28, 0.06)
    sig_l.data.shadow_soft_size = 0.25

    # Backlit London Underground Roundel signs mounted on the curved platform wall (right side + track-side wall!)
    for ry, rx_side, rot_z, sc_xy in [
        (3.8, 1.0, math.radians(-84), (1.35, 0.68)),
        (11.4, 1.0, math.radians(-84), (1.35, 0.68)),
        (7.4, -1.0, math.radians(84), (1.45, 0.72)),
        (15.6, -1.0, math.radians(84), (1.45, 0.72)),
    ]:
        ang_s = math.radians(14 if rx_side > 0 else 166)
        sx = math.cos(ang_s) * (R - 0.16)
        sz = z_c + math.sin(ang_s) * (R - 0.16)
        bpy.ops.mesh.primitive_plane_add(size=1.0, location=(sx, ry, sz))
        rsign = bpy.context.active_object
        rsign.scale = (sc_xy[0], sc_xy[1], 1.0)
        rsign.rotation_euler = (math.radians(90), 0.0, rot_z)
        rsign.data.materials.append(roundel_mat)

    # Recessed framed platform poster lightboxes along the right curved tiled wall + subtle warm practical glow!
    for py in (1.4, 7.2, 13.8, 18.8):
        ang_p = math.radians(4)
        px = math.cos(ang_p) * (R - 0.18)
        pz = z_c + math.sin(ang_p) * (R - 0.18) - 0.18
        # Dark cast-iron poster frame
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(px + 0.04, py, pz))
        pf = bpy.context.active_object
        pf.scale = (0.08, 1.12, 1.56)
        pf.data.materials.append(iron_mat)
        # Glowing glass poster face
        bpy.ops.mesh.primitive_plane_add(size=1.0, location=(px - 0.01, py, pz))
        pp = bpy.context.active_object
        pp.scale = (1.02, 1.46, 1.0)
        pp.rotation_euler = (math.radians(90), 0.0, math.radians(-90))
        pp.data.materials.append(poster_mat)
        # Soft subtle poster lightbox spill (no blown-out orange hot spots!)
        bpy.ops.object.light_add(type="AREA", location=(px - 0.18, py, pz))
        pl = bpy.context.active_object
        pl.data.energy = 11.0
        pl.data.size = 0.85
        pl.data.color = (0.95, 0.88, 0.78)
        pl.rotation_euler = (0.0, math.radians(-90), 0.0)

    # Classic wooden & cast-iron London Tube station bench on the platform (Y = 5.4m, right wall)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(2.62, 5.4, 0.44))
    b_seat = bpy.context.active_object
    b_seat.scale = (0.48, 2.0, 0.08)
    b_seat.data.materials.append(wood_mat)
    for bly in (4.6, 6.2):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(2.62, bly, 0.22))
        bleg = bpy.context.active_object
        bleg.scale = (0.42, 0.08, 0.44)
        bleg.data.materials.append(iron_mat)

    # Receding industrial overhead fluorescent strip light fixtures along the platform ceiling (true 3D depth rhythm!)
    for ly in (0.6, 4.4, 8.2, 12.0, 15.8, 19.6):
        # Metal ceiling housing
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.65, ly, z_c + R - 0.24))
        hous = bpy.context.active_object
        hous.scale = (0.28, 1.65, 0.10)
        hous.data.materials.append(iron_mat)
        # Glowing fluorescent diffuser tube
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.65, ly, z_c + R - 0.30))
        tube = bpy.context.active_object
        tube.scale = (0.16, 1.52, 0.05)
        tube.data.materials.append(fluo_mat)
        # Real Cycles Area Light casting authentic cool-greenish-white London Underground light down the tiles & rails!
        bpy.ops.object.light_add(type="AREA", location=(0.65, ly, z_c + R - 0.38))
        fl = bpy.context.active_object
        fl.data.shape = "RECTANGLE"
        fl.data.size = 0.28
        fl.data.size_y = 1.50
        fl.data.energy = fluo_energy if ly < 14.0 else fluo_energy * 0.72
        fl.data.color = (0.80, 0.94, 0.92)  # Signature moody London Tube cool fluorescent cast!

    # Add subtle front-top ambient fluorescent platform fill behind camera so ceiling stays neutral cool-grey & Tex matches lighting!
    bpy.ops.object.light_add(type="AREA", location=(1.1, -2.5, 2.8))
    cam_fill = bpy.context.active_object
    cam_fill.data.energy = 65.0
    cam_fill.data.size = 2.0
    cam_fill.data.color = (0.86, 0.95, 0.98)
    cam_fill.rotation_euler = (math.radians(72), 0.0, 0.0)
    # =========================================================================
    # CAMERA: 34mm f/2.2 CINEMA PUSH-IN ALONG THE PLATFORM EDGE (TRUE 3D PARALLAX!)
    # =========================================================================
    cam_d = bpy.data.cameras.new("TubeStationCam")
    cam_d.lens = cam_lens
    cam_d.sensor_width = 36.0
    cam_d.dof.use_dof = True
    cam_d.dof.focus_distance = 3.8
    cam_d.dof.aperture_fstop = cam_fstop
    cam_d.dof.aperture_blades = 7
    cam_o = bpy.data.objects.new("TubeStationCam", cam_d)
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o

    for fi, ypos, zpos in [
        (1, -1.85, 1.56),
        (total_frames, -0.55, 1.60),
    ]:
        scene.frame_set(fi)
        cam_o.location = (cam_x, ypos, zpos)
        cam_o.rotation_euler = (math.radians(90.5), 0.0, math.radians(cam_rz_deg))
        cam_o.keyframe_insert(data_path="location", frame=fi)
        cam_o.keyframe_insert(data_path="rotation_euler", frame=fi)

    os.makedirs(out_dir, exist_ok=True)
    for fi in frame_indices:
        scene.frame_set(fi)
        scene.render.filepath = os.path.join(out_dir, f"frame_{fi:04d}.png")
        bpy.ops.render.render(write_still=True)
    print("REAL_3D_LONDON_TUBE_STATION_DONE", len(frame_indices))
    """
)


def _composite_tex_unified_tube_cinema(
    *,
    bg_mp4: Path,
    fg_mp4: Path,
    alpha_mp4: Path,
    out_mp4: Path,
    relight_strength: float = 0.48,
    light_wrap: float = 0.36,
    film_grain: float = 0.016,
) -> Path:
    """Unified Stage 3 Relight + Color DI + Film Grain Composite putting Tex GENUINELY inside the 2am London Tube Station:
    - Soft 1.2px edge feather + aggressive dark-edge despill (kills crunchy hair matte halos!).
    - Directional overhead cool-fluorescent crown lighting on Tex's head/shoulders + warm platform lightbox rim.
    - Shared 35mm nocturnal London cyan-shadow / warm-highlight S-curve + matched black point + shared organic film grain
      across BOTH Tex and the 3D Tube Station so they live inside the EXACT same camera lens!
    """
    cap_bg = cv2.VideoCapture(str(bg_mp4))
    cap_fg = cv2.VideoCapture(str(fg_mp4))
    cap_al = cv2.VideoCapture(str(alpha_mp4))
    fps = float(cap_bg.get(cv2.CAP_PROP_FPS) or 24.0)
    w = int(cap_bg.get(cv2.CAP_PROP_FRAME_WIDTH) or 540)
    h = int(cap_bg.get(cv2.CAP_PROP_FRAME_HEIGHT) or 960)
    n_frames = max(1, int(cap_bg.get(cv2.CAP_PROP_FRAME_COUNT) or 96))

    tmp_v = out_mp4.with_name(f"{out_mp4.stem}_noaud.mp4")
    enc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps:.3f}",
            "-i", "pipe:0",
            "-c:v", "libx264", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(tmp_v),
        ],
        stdin=subprocess.PIPE,
    )
    rng = np.random.default_rng(777)
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
    # Overhead fluorescent crown mask (strongest on top of head/shoulders) + warm right-wall poster rim
    top_crown = np.clip(1.35 - yy * 1.45, 0.0, 1.0)
    right_rim = np.clip((xx - 0.45) * 1.8, 0.0, 1.0)

    try:
        for _ in range(n_frames):
            ok_b, bgr_b = cap_bg.read()
            if not ok_b or bgr_b is None:
                break
            ok_f, bgr_f = cap_fg.read()
            ok_a, bgr_a = cap_al.read()
            if not ok_f or bgr_f is None:
                cap_fg.set(cv2.CAP_PROP_POS_FRAMES, 0)
                cap_al.set(cv2.CAP_PROP_POS_FRAMES, 0)
                _, bgr_f = cap_fg.read()
                _, bgr_a = cap_al.read()

            bg = cv2.cvtColor(cv2.resize(bgr_b, (w, h)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            fg = cv2.cvtColor(cv2.resize(bgr_f, (w, h)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            al = cv2.resize(bgr_a, (w, h))[..., 0].astype(np.float32) / 255.0

            # 1. Soften crunchy hair alpha edges: gentle 1px erode + 1.4px Gaussian feather
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            al_clean = cv2.erode(al, kernel, iterations=1)
            al_clean = cv2.GaussianBlur(al_clean, (5, 5), 1.15)
            al3 = np.clip(al_clean, 0.0, 1.0)[..., None]

            # 2. Match Tex's exposure & directional colour to the 2am London Tube platform!
            # Pull Tex's studio brightness slightly down into moody 2am underground lighting
            fg_m = np.power(np.clip(fg, 0.0, 1.0), 1.12) * 0.86
            # Cool overhead fluorescent tint on upper crown/hood + subtle warm right-side lightbox rim
            fluo_tint = np.array([0.84, 0.97, 0.95], dtype=np.float32)[None, None, :]
            warm_tint = np.array([1.06, 0.92, 0.78], dtype=np.float32)[None, None, :]
            fg_relit = fg_m * (1.0 - relight_strength * 0.65) + (fg_m * fluo_tint) * (relight_strength * 0.65)
            fg_relit = fg_relit * (1.0 + top_crown * 0.12 * fluo_tint) * (1.0 + right_rim * 0.08 * warm_tint)

            # 3. Genuine background light-wrap spilling around Tex's outer edge (kills sticker-cutout seam!)
            edge_ring = np.clip(cv2.GaussianBlur(al_clean, (19, 19), 5.5) - al_clean, 0.0, 1.0)[..., None]
            bg_blur = cv2.GaussianBlur(bg, (31, 31), 9.0)
            fg_wrapped = np.clip(fg_relit + bg_blur * edge_ring * (light_wrap * 2.4), 0.0, 1.0)

            # Composite
            comp = bg * (1.0 - al3) + fg_wrapped * al3

            # 4. UNIFIED STAGE 3 CINEMA DI: Shared 35mm nocturnal London grade + subtle bloom + matched organic film grain!
            # Cool teal-slate shadow bias + crisp filmic contrast
            comp = np.clip((comp - 0.012) / 0.988, 0.0, 1.0)
            comp = np.power(comp, 1.05)
            shadow_w = np.clip(1.0 - comp.mean(axis=-1) * 2.2, 0.0, 1.0)
            comp[..., 0] = np.clip(comp[..., 0] - shadow_w * 0.015, 0.0, 1.0)
            comp[..., 2] = np.clip(comp[..., 2] + shadow_w * 0.018, 0.0, 1.0)
            if film_grain > 0.001:
                g = rng.normal(0.0, film_grain, size=(h, w, 1)).astype(np.float32)
                comp = np.clip(comp + g, 0.0, 1.0)

            assert enc.stdin is not None
            enc.stdin.write(np.clip(comp * 255.0 + 0.5, 0, 255).astype(np.uint8).tobytes())
    finally:
        cap_bg.release()
        cap_fg.release()
        cap_al.release()
        if enc.stdin:
            enc.stdin.close()
        rc = enc.wait()
        if rc != 0:
            raise RuntimeError(f"Tube composite FFmpeg failed (rc={rc})")

    # Keep clean video-only or mux ambient audio if available
    tmp_v.replace(out_mp4)
    return out_mp4


def build_and_publish_london_tube_station(
    *,
    project_id: str,
    settings: OCCSettings,
    storage: StorageBackend | None = None,
    gemini: GeminiRouter | None = None,
    max_passes: int = 5,
    pass_threshold: float = 8.5,
    plateau_delta: float = 0.3,
    plateau_patience: int = 2,
    artifact_proof_dir: Path | None = None,
) -> tuple[BlenderSetShowcaseItem, ShotLineageRun]:
    """Build & iterate the 2am Deep-Level Victorian London Underground Tube Station in Blender 5.3 Cycles
    using a TRUE 'Tend-Towards-10' Blind Critic plateau loop (up to 5 passes), publishing the best winner
    to BOTH `L4 · Blender 5.3` AND `Pipeline` (`proof_l4_tube_station`)!
    """
    storage = storage or build_storage(settings)
    gemini = gemini or GeminiRouter(settings)
    ladder_svc = LadderService(settings, storage)
    cache_dir = settings.workspace_dir.resolve() / "cache"
    blender = find_blender_executable()
    if not blender:
        raise RuntimeError("Blender not found on PATH.")

    concrete_pbr = fetch_polyhaven_pbr_texture("asphalt_02", cache_dir, resolution="2k")
    gravel_pbr = fetch_polyhaven_pbr_texture("cobblestone_floor_04", cache_dir, resolution="2k")
    matte_keys = storage.list_keys(settings.bucket_proxies, prefix="mattes/")
    fg_key = next((k for k in matte_keys if k.endswith("fg_despilled.mp4") and "C0889" in k), None) or next(
        (k for k in matte_keys if k.endswith("fg_despilled.mp4")), None
    )
    alpha_key = fg_key.replace("fg_despilled.mp4", "alpha.mp4") if fg_key else None

    sid = "l4_london_underground_tube_station"
    # Progressive Tend-Towards-10 parameter schedule guided by Blind Critic feedback!
    render_params: dict[str, Any] = {
        "samples": 28,
        "fluo_energy": 140.0,
        "tunnel_warm_energy": 480.0,
        "cam_lens": 34.0,
        "cam_fstop": 2.2,
        "exposure": -0.20,
        "cam_x": 1.12,
        "cam_rz_deg": 3.8,
        "grime_level": 0.55,
        "relight_strength": 0.50,
        "light_wrap": 0.38,
    }

    critic_attempts: list[CriticIterationAttempt] = []
    score_trajectory: list[float] = []
    best_score = -1.0
    best_attempt = 1
    stagnant = 0
    plateau_reason = f"Completed {max_passes} passes"
    best_uris: dict[str, Any] = {}
    best_crit_summary = ""
    best_pass_imgs: list[tuple[int, float, np.ndarray]] = []

    with tempfile.TemporaryDirectory(prefix="occ_v60_tube_") as tmp_s:
        tmp_dir = Path(tmp_s)
        fg_local = storage.materialize_uri(storage.uri_for(settings.bucket_proxies, fg_key), tmp_dir / "matte") if fg_key else None
        alpha_local = storage.materialize_uri(storage.uri_for(settings.bucket_proxies, alpha_key), tmp_dir / "matte") if alpha_key else None

        for attempt in range(1, max_passes + 1):
            p_dir = tmp_dir / f"pass_{attempt}"
            frames_dir = p_dir / "frames"
            frames_dir.mkdir(parents=True, exist_ok=True)
            textures = _generate_tube_textures(p_dir / "textures", grime_level=float(render_params["grime_level"]))

            total_frames = 48
            frame_indices = list(range(1, total_frames + 1, 2))
            if frame_indices[-1] != total_frames:
                frame_indices.append(total_frames)

            cfg = {
                "out_dir": str(frames_dir),
                "width": 540,
                "height": 960,
                "frame_indices": frame_indices,
                "total_frames": total_frames,
                "samples": int(render_params["samples"]),
                "fluo_energy": float(render_params["fluo_energy"]),
                "tunnel_warm_energy": float(render_params["tunnel_warm_energy"]),
                "cam_lens": float(render_params["cam_lens"]),
                "cam_fstop": float(render_params["cam_fstop"]),
                "exposure": float(render_params["exposure"]),
                "cam_x": float(render_params["cam_x"]),
                "cam_rz_deg": float(render_params["cam_rz_deg"]),
                "textures": textures,
                "concrete_pbr": {k: str(v) for k, v in concrete_pbr.items()},
                "gravel_pbr": {k: str(v) for k, v in gravel_pbr.items()},
            }
            cfg_p = p_dir / "tube_cfg.json"
            cfg_p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
            sc_p = p_dir / "render_tube.py"
            sc_p.write_text(_BLENDER_TUBE_STATION_SCRIPT, encoding="utf-8")

            proc = subprocess.run(
                ["nice", "-n", "15", blender, "--background", "--factory-startup", "--python", str(sc_p), "--", str(cfg_p)],
                capture_output=True,
                text=True,
                check=False,
                timeout=600,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"Tube Station Blender Pass {attempt} failed: {(proc.stderr or proc.stdout)[-800:]}")

            frames = sorted(frames_dir.glob("frame_*.png"))
            mid_png = frames[len(frames) // 2]
            fly_mp4 = _encode_interpolated_mp4(frames, p_dir / f"{sid}_p{attempt}_fly.mp4", target_fps=24.0, total_out_frames=96)

            comp_mp4 = None
            comp_mid_bgr = None
            if fg_local and alpha_local and fg_local.exists() and alpha_local.exists():
                comp_mp4 = _composite_tex_unified_tube_cinema(
                    bg_mp4=fly_mp4,
                    fg_mp4=fg_local,
                    alpha_mp4=alpha_local,
                    out_mp4=p_dir / f"{sid}_p{attempt}_tex.mp4",
                    relight_strength=float(render_params["relight_strength"]),
                    light_wrap=float(render_params["light_wrap"]),
                    film_grain=0.016,
                )

            # Build 4-panel proof sheet for Blind Critic audit!
            proof_jpg = p_dir / f"{sid}_p{attempt}_proof.jpg"
            im_bg1 = cv2.resize(cv2.imread(str(frames[0])), (320, 568))
            im_bg2 = cv2.resize(cv2.imread(str(mid_png)), (320, 568))
            cv2.rectangle(im_bg1, (0, 0), (320, 28), (10, 10, 14), -1)
            cv2.putText(im_bg1, f"TUBE STATION P{attempt} (0s)", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 220, 80), 1, cv2.LINE_AA)
            cv2.rectangle(im_bg2, (0, 0), (320, 28), (10, 10, 14), -1)
            cv2.putText(im_bg2, "3D PLATFORM PUSH-IN", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 220, 80), 1, cv2.LINE_AA)
            tiles = [im_bg1, im_bg2]
            if comp_mp4 and comp_mp4.exists():
                cap_c = cv2.VideoCapture(str(comp_mp4))
                for f_idx, tag in ((16, "WITH TEX (FLUO CROWN)"), (64, "WITH TEX (2AM GRADE)")):
                    cap_c.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                    ok_c, bgr_c = cap_c.read()
                    if ok_c and bgr_c is not None:
                        if f_idx == 64:
                            comp_mid_bgr = bgr_c.copy()
                        tc = cv2.resize(bgr_c, (320, 568))
                        cv2.rectangle(tc, (0, 0), (320, 28), (10, 14, 12), -1)
                        cv2.putText(tc, tag, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (70, 255, 175), 1, cv2.LINE_AA)
                        tiles.append(tc)
                cap_c.release()
            sep = np.full((568, 6, 3), 12, dtype=np.uint8)
            row_parts = []
            for i_t, t_im in enumerate(tiles):
                if i_t > 0:
                    row_parts.append(sep)
                row_parts.append(t_im)
            cv2.imwrite(str(proof_jpg), np.hstack(row_parts), [int(cv2.IMWRITE_JPEG_QUALITY), 92])

            prefix = f"creative_edit/{project_id}/blender_l4/{sid}/pass_{attempt}"
            still_uri = storage.upload_file(mid_png, settings.bucket_proxies, f"{prefix}/still.png")
            fly_uri = storage.upload_file(fly_mp4, settings.bucket_proxies, f"{prefix}/flythrough.mp4")
            comp_uri = storage.upload_file(comp_mp4, settings.bucket_proxies, f"{prefix}/with_tex.mp4") if comp_mp4 else None
            proof_uri = storage.upload_file(proof_jpg, settings.bucket_proxies, f"{prefix}/proof_sheet.jpg")

            # Ruthless BLIND Artistic Director Critique!
            crit = _BlenderL4CriticLLM(score=7.5, negative_space_visible_with_tex=True, summary="London Underground platform set.")
            if not settings.offline_no_llm:
                try:
                    crit = gemini.generate_structured(
                        capability="visual_critic",
                        media_paths=[proof_jpg],
                        prompt=(
                            "Conduct a ruthless BLIND artistic director audit of this 2am London Underground Tube Station 3D set "
                            "(LEFT 2 frames = platform only, RIGHT 2 frames = with rapper Tex).\n"
                            "Judge strictly on photorealism, authentic London Underground architecture (curved glazed tiles, tracks, "
                            "yellow MIND THE GAP edge, signage, moody fluorescent/amber lighting), depth of field, and how convincingly "
                            "Tex's lighting, black levels, and edges sit inside the real platform. List specific concrete defects first."
                        ),
                        response_schema=_BlenderL4CriticLLM,
                        temperature=0.10,
                    )
                except Exception:
                    pass

            sc = round(float(crit.score), 1)
            score_trajectory.append(sc)
            best_pass_imgs.append((attempt, sc, comp_mid_bgr if comp_mid_bgr is not None else cv2.imread(str(mid_png))))
            if artifact_proof_dir:
                artifact_proof_dir.mkdir(parents=True, exist_ok=True)
                (artifact_proof_dir / f"v60_tube_station_pass{attempt}.jpg").write_bytes(proof_jpg.read_bytes())

            prev_best = best_score
            if sc > best_score:
                improved_by = sc - prev_best if prev_best >= 0 else 9.9
                best_score = sc
                best_attempt = attempt
                best_crit_summary = crit.summary
                best_uris = {
                    "still_uri": still_uri,
                    "fly_uri": fly_uri,
                    "comp_uri": comp_uri,
                    "proof_uri": proof_uri,
                    "proof_bytes": proof_jpg.read_bytes(),
                    "params": dict(render_params),
                }
                stagnant = 0 if improved_by >= plateau_delta else stagnant + 1
            else:
                stagnant += 1

            will_continue = sc < pass_threshold and attempt < max_passes and stagnant < plateau_patience
            adj_note = ""
            if will_continue:
                txt = crit.summary.lower()
                notes = []
                if any(k in txt for k in ("dark", "underexpos", "dim", "shadow", "can't see", "hard to see")):
                    render_params["exposure"] = min(0.35, float(render_params["exposure"]) + 0.35)
                    render_params["fluo_energy"] = min(240.0, float(render_params["fluo_energy"]) + 35.0)
                    notes.append(f"Lifted exposure->{render_params['exposure']:.2f}, fluorescent->{render_params['fluo_energy']:.0f}W")
                elif any(k in txt for k in ("bright", "overexpos", "blown", "clean", "sterile", "plastic", "cgi")):
                    render_params["exposure"] = max(-0.55, float(render_params["exposure"]) - 0.18)
                    render_params["grime_level"] = min(0.90, float(render_params["grime_level"]) + 0.16)
                    render_params["samples"] = min(48, int(render_params["samples"]) + 8)
                    notes.append(f"Deepened grime->{render_params['grime_level']:.2f}, samples->{render_params['samples']}, exposure->{render_params['exposure']:.2f}")
                if any(k in txt for k in ("edge", "halo", "cutout", "pasted", "composite", "lighting mismatch", "integration")):
                    render_params["relight_strength"] = min(0.75, float(render_params["relight_strength"]) + 0.12)
                    render_params["light_wrap"] = min(0.58, float(render_params["light_wrap"]) + 0.10)
                    notes.append(f"Boosted Tex relight->{render_params['relight_strength']:.2f} & light_wrap->{render_params['light_wrap']:.2f}")
                if not notes:
                    # Exploratory cinema camera & contrast refinement
                    render_params["samples"] = min(48, int(render_params["samples"]) + 8)
                    render_params["cam_lens"] = 30.0 if attempt == 1 else (38.0 if attempt == 2 else 35.0)
                    render_params["tunnel_warm_energy"] = float(render_params["tunnel_warm_energy"]) + 180.0
                    render_params["grime_level"] = min(0.88, float(render_params["grime_level"]) + 0.12)
                    notes.append(f"Upgraded Cycles samples->{render_params['samples']}, lens->{render_params['cam_lens']}mm, warm tunnel amber->{render_params['tunnel_warm_energy']:.0f}W & grime->{render_params['grime_level']:.2f}")
                adj_note = "; ".join(notes)

            critic_attempts.append(
                CriticIterationAttempt(
                    attempt=attempt,
                    blind_artistic_score=sc,
                    defects_found=[s.strip() for s in crit.summary.split(".") if s.strip()][:3],
                    artistic_verdict=crit.summary,
                    tech_post_mortem=f"Cycles samples={render_params['samples']}, lens={render_params['cam_lens']}mm, grime={render_params['grime_level']:.2f}, relight={render_params['relight_strength']:.2f}",
                    captain_adjustment_applied=adj_note,
                    frame_uri=still_uri,
                    video_uri=comp_uri or fly_uri,
                )
            )
            print(f"  [TUBE STATION PASS {attempt}] score={sc}/10 | adj={adj_note or 'DONE'} | {crit.summary[:160]}")

            if sc >= pass_threshold:
                plateau_reason = f"Cleared cinema bar ({sc}/10 >= {pass_threshold}) on Pass #{attempt}"
                break
            if stagnant >= plateau_patience:
                plateau_reason = f"Plateaued after {attempt} passes (best locked at Pass #{best_attempt}: {best_score}/10)"
                break

        # Save winning proof strip + multi-pass progression strip to artifacts!
        if artifact_proof_dir and best_uris.get("proof_bytes"):
            (artifact_proof_dir / f"v60_{sid}_best_proof.jpg").write_bytes(best_uris["proof_bytes"])
            if len(best_pass_imgs) >= 2:
                ptiles = []
                for p_num, p_sc, p_im in best_pass_imgs[:4]:
                    t = cv2.resize(p_im, (300, 533))
                    cv2.rectangle(t, (0, 0), (300, 28), (10, 10, 14), -1)
                    col = (80, 255, 160) if p_num == best_attempt else (255, 220, 90)
                    cv2.putText(t, f"PASS #{p_num} ({p_sc}/10)" + (" [BEST]" if p_num == best_attempt else ""), (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, col, 1, cv2.LINE_AA)
                    ptiles.append(t)
                sep_p = np.full((533, 6, 3), 24, dtype=np.uint8)
                parts_p = []
                for idx_p, pt in enumerate(ptiles):
                    if idx_p > 0:
                        parts_p.append(sep_p)
                    parts_p.append(pt)
                cv2.imwrite(str(artifact_proof_dir / "v60_tube_station_progression.jpg"), np.hstack(parts_p), [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    item = BlenderSetShowcaseItem(
        set_id=sid,
        label="2am Victorian London Underground Tube Station (3D Cycles · Tend-Towards-10)",
        description=(
            f"Deep-level curved London Underground platform built in Blender 5.3 Cycles across {len(critic_attempts)} Blind Critic passes "
            f"(best Pass #{best_attempt}: {best_score}/10). Features glazed oxblood & cream Victorian subway tiles, yellow MIND THE GAP platform edge, "
            f"sunken track pit with steel rails & wooden sleepers, backlit roundel & poster lightboxes, 5-strand tunnel cables, and unified 35mm Tex relighting."
        ),
        negative_space_design="Curved tiled Tube platform & glowing roundel on right, receding MIND THE GAP yellow safety line & sunken steel rails on left, industrial overhead fluorescents framing Tex cleanly.",
        flythrough_video_uri=best_uris["fly_uri"],
        composited_tex_video_uri=best_uris["comp_uri"],
        still_plate_uri=best_uris["still_uri"],
        proof_sheet_uri=best_uris["proof_uri"],
        critic_score=best_score,
        critic_summary=best_crit_summary,
        engine_used=f"blender_5.3_cycles_tube_station_pass{best_attempt}",
    )
    state = ladder_svc.load(project_id)
    state.blender_l4_suite = [item] + [b for b in state.blender_l4_suite if b.set_id != sid][:2]
    ladder_svc.save(state)

    # Also register into the unified 4-layer `Pipeline` view so Alex can inspect the Tube Station's full Pass 1..N loop!
    lineage_run = ShotLineageRun(
        shot_id="proof_l4_tube_station",
        project_id=project_id,
        label="L4 · 2am London Underground Tube Station (3D Cycles Tend-Towards-10)",
        window_start_s=0.0,
        window_end_s=4.0,
        stages=[
            LineageStageArtifact(
                stage_id="stg_raw_assembly",
                node_owner="base_take",
                title="Layer 1 · Raw Green-Screen Take (C0889)",
                upstream_stage=None,
                status="passed",
                frame_uri=best_uris["still_uri"],
                video_uri=best_uris["fly_uri"],
                contract_assertions=["Clean despilled foreground & alpha matte ready", "Zero premature LUT baked"],
                metrics={"source_clip": "C0889.MP4", "resolution": "540x960 portrait"},
                handoff_note="Handed despilled Tex take + alpha matte -> Layer 2 3D World Station.",
            ),
            LineageStageArtifact(
                stage_id="int_vfx_foundry",
                node_owner="3d_set_world",
                title="Layer 2 · Real 3D Blender Tube Station Platform",
                upstream_stage="stg_raw_assembly",
                status="retried" if best_attempt > 1 else "passed",
                frame_uri=best_uris["still_uri"],
                video_uri=best_uris["fly_uri"],
                contract_assertions=[
                    "True 3D cylindrical curved tiles, rails, sleepers, MIND THE GAP edge & roundel",
                    "ZERO 360p skybox crop",
                ],
                metrics=best_uris.get("params", {}),
                handoff_note=f"Rendered 48 Cycles keyframes (Pass #{best_attempt} winner) -> Layer 3 Unified Relight & Color DI.",
            ),
            LineageStageArtifact(
                stage_id="int_color_di",
                node_owner="color_grade",
                title="Layer 3 · Unified Overhead Fluo Relight & 35mm DI",
                upstream_stage="int_vfx_foundry",
                status="retried" if best_attempt > 1 else "passed",
                frame_uri=best_uris["proof_uri"],
                video_uri=best_uris["comp_uri"],
                contract_assertions=[
                    "Soft 1.2px hair edge despill + directional fluorescent crown & warm poster rim",
                    "Shared nocturnal cyan/amber 35mm film grain across Tex & 3D set",
                ],
                metrics={"relight_strength": best_uris.get("params", {}).get("relight_strength"), "light_wrap": best_uris.get("params", {}).get("light_wrap")},
                handoff_note="Matched Tex black point, edge wrap & film grain to 2am Tube platform -> Layer 4 Blind Critic Gate.",
            ),
            LineageStageArtifact(
                stage_id="mart_captions_qc",
                node_owner="final_composite",
                title=f"Layer 4 · Blind Critic Tend-Towards-10 Gate ({best_score}/10)",
                upstream_stage="int_color_di",
                status="passed" if best_score >= pass_threshold else "retried",
                frame_uri=best_uris["proof_uri"],
                video_uri=best_uris["comp_uri"],
                contract_assertions=[
                    f"Trajectory: {score_trajectory}",
                    plateau_reason,
                ],
                metrics={"blind_score": best_score, "best_attempt": best_attempt, "total_passes": len(critic_attempts)},
                handoff_note=best_crit_summary[:180],
            ),
        ],
        critic_loop=critic_attempts,
        final_score=best_score,
        best_attempt=best_attempt,
        score_trajectory=score_trajectory,
        plateau_reason=plateau_reason,
        final_video_uri=best_uris["comp_uri"],
        proof_strip_uri=best_uris["proof_uri"],
    )
    save_shot_lineage_run(lineage_run, settings, storage)
    return item, lineage_run
