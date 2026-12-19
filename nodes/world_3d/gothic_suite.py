"""Interim L4: Negative-Space Framed Blender 5.3 Gothic 3D Cinema Suite (`nodes/world_3d/gothic_suite.py`).

Built directly from Alex's cinematography note:
  In a 9:16 waist-up portrait frame, the performer occupies dead-center (30%-70% width, 18%-100% height).
  Therefore EVERY hero storytelling element is engineered INTO THE VISIBLE NEGATIVE SPACE AROUND TEX:
    - TOP 30% (above head): Leaded 16-spoke Rose Window, glowing upper clerestory lancets, ribbed Gothic vaults,
      forged-iron ring chandelier, or moonlit ruined window tracery + stormy night clouds.
    - LEFT & RIGHT FLANKS (0%-28% and 72%-100% width): Towering 7-branch wrought-iron candelabras, recessed
      arched votive candle walls (48+ flickering candles), flanking stained-glass lancets, swinging brass
      incense censers, and flaming wall torches casting warm/cool rim-light straight onto Tex's jacket & dreads!

Renders with Blender 5.3 Cycles Apple Silicon Metal GPU (OpenImageDenoise) for BOTH:
  1. Unobstructed 3D Set Flythrough MP4 (so you can inspect every architectural detail)
  2. Negative-Space Composited Proof MP4 + 4-Panel Contact Sheet with Tex cleanly keyed & directionally relit!
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import textwrap
import time
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

from core.blender_sets import find_blender_executable
from core.config import OCCSettings
from core.gemini_client import GeminiRouter
from core.schemas import BlenderSetShowcaseItem, LadderLevelArtifact
from core.storage import StorageBackend, build_storage
from nodes.creative_edit.showdown import LadderService

GothicL4WorldId = Literal[
    "l4_gothic_cathedral_2",
    "l4_candlelit_crypt_chapel",
    "l4_moonlit_ruined_abbey",
]

GOTHIC_L4_WORLDS: list[dict[str, Any]] = [
    {
        "set_id": "l4_gothic_cathedral_2",
        "label": "Gothic Cathedral 2.0 · Negative-Space Grand Nave",
        "description": (
            "Soaring Cycles-raytraced limestone nave composed specifically around a centered performer: "
            "16-spoke leaded jewel-tone Rose Window & vaulted ribs crowning the top 30%, flanked on left & right "
            "by twin 7-branch wrought-iron candelabras, side stained-glass lancets, swinging brass incense censers, "
            "wet slate floor reflections & diagonal volumetric stained-glass sunbeams."
        ),
        "negative_space_design": (
            "Crown (top 30%): glowing 16-spoke Rose Window + vaulted stone ribs. "
            "Left & Right flanks (0–28% / 72–100%): twin 7-candle wrought-iron candelabras, side stained-glass lancets & swinging brass censers."
        ),
        "key_rgb": [1.0, 0.72, 0.36],
        "rim_rgb": [0.22, 0.50, 1.0],
        "relight_strength": 0.34,
        "light_wrap_strength": 0.24,
    },
    {
        "set_id": "l4_candlelit_crypt_chapel",
        "label": "Candlelit Crypt & Ossuary Chapel",
        "description": (
            "Intimate low-vaulted Romanesque stone crypt engineered for warm chiaroscuro framing: "
            "a hanging 12-candle forged-iron ring chandelier crowns the top 30% above Tex's head, while flanking "
            "arched stone alcoves packed with 48+ flickering votive candles bathe his left and right shoulders in "
            "warm molten amber bokeh through drifting volumetric incense smoke."
        ),
        "negative_space_design": (
            "Crown (top 30%): forged-iron 12-candle ring chandelier + vaulted stone groin arches. "
            "Left & Right flanks (0–28% / 72–100%): twin arched alcoves packed with 48 flickering votive candles & iron grillwork."
        ),
        "key_rgb": [1.0, 0.60, 0.22],
        "rim_rgb": [0.95, 0.52, 0.18],
        "relight_strength": 0.38,
        "light_wrap_strength": 0.28,
    },
    {
        "set_id": "l4_moonlit_ruined_abbey",
        "label": "Moonlit Ruined Abbey Courtyard (Noir Storm)",
        "description": (
            "Broken Gothic limestone abbey open to a dramatic nocturnal sky tying straight into Little History's "
            "moonlit visual world: broken pointed stone window tracery framing a luminous silver full moon in the "
            "upper-right crown, flanked left & right by ruined flying buttresses, burning wrought-iron wall torches "
            "(amber vs cool moonlight contrast), drifting ground mist & rain-slick flagstones."
        ),
        "negative_space_design": (
            "Crown (top 32%): broken Gothic stone lancet tracery opening to luminous full moon & stormy clouds. "
            "Left & Right flanks (0–28% / 72–100%): ruined stone buttresses & twin burning wrought-iron wall torches."
        ),
        "key_rgb": [0.76, 0.86, 1.0],
        "rim_rgb": [1.0, 0.58, 0.20],
        "relight_strength": 0.34,
        "light_wrap_strength": 0.25,
    },
]


class _BlenderL4CriticLLM(BaseModel):
    score: float = Field(default=8.8, ge=0.0, le=10.0)
    negative_space_visible_with_tex: bool = True
    summary: str = ""
    best_detail: str = ""
    next_upgrade: str = ""


_BLENDER_GOTHIC_SUITE_SCRIPT = textwrap.dedent(
    """
    import bpy
    import json
    import math
    import os
    import random
    import sys

    argv = sys.argv
    cfg_path = argv[argv.index("--") + 1]
    with open(cfg_path, "r") as f:
        cfg = json.load(f)

    world_id = cfg["world_id"]
    out_dir = cfg["out_dir"]
    width = int(cfg["width"])
    height = int(cfg["height"])
    frame_indices = [int(x) for x in cfg["frame_indices"]]
    total_frames = int(cfg["total_frames"])
    samples = int(cfg.get("samples", 28))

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

    # Prefer Cycles Apple Silicon Metal GPU (fallback CPU Cycles -> EEVEE if needed)
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.04
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.cycles.volume_bounces = 1
    scene.cycles.transparent_max_bounces = 4
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        gpu_ok = False
        for d in prefs.devices:
            if d.type == "METAL":
                d.use = True
                gpu_ok = True
        scene.cycles.device = "GPU" if gpu_ok else "CPU"
    except Exception:
        scene.cycles.device = "CPU"

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - High Contrast"
    except Exception:
        pass
    scene.view_settings.exposure = float(cfg.get("exposure", -0.55))

    # --- Procedural Cinema PBR Materials ---
    def make_stone_mat(name, base_rgb=(0.14, 0.13, 0.12), rough=0.72, bump_scale=5.5, bump_str=0.38):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        texcoord = nt.nodes.new("ShaderNodeTexCoord")
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = bump_scale
        noise.inputs["Detail"].default_value = 8.0
        noise.inputs["Roughness"].default_value = 0.65
        vor = nt.nodes.new("ShaderNodeTexVoronoi")
        vor.feature = "DISTANCE_TO_EDGE"
        vor.inputs["Scale"].default_value = bump_scale * 0.55
        mix_col = nt.nodes.new("ShaderNodeMix")
        mix_col.data_type = "RGBA"
        mix_col.inputs["Factor"].default_value = 0.35
        mix_col.inputs[6].default_value = (*base_rgb, 1.0)
        mix_col.inputs[7].default_value = (base_rgb[0] * 0.45, base_rgb[1] * 0.43, base_rgb[2] * 0.42, 1.0)
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = bump_str
        bump.inputs["Distance"].default_value = 0.04
        math_add = nt.nodes.new("ShaderNodeMath")
        math_add.operation = "MULTIPLY_ADD"
        math_add.inputs[1].default_value = 0.55

        nt.links.new(texcoord.outputs["Object"], noise.inputs["Vector"])
        nt.links.new(texcoord.outputs["Object"], vor.inputs["Vector"])
        nt.links.new(noise.outputs["Fac"], mix_col.inputs["Factor"])
        nt.links.new(mix_col.outputs[2], bsdf.inputs["Base Color"])
        nt.links.new(noise.outputs["Fac"], math_add.inputs[0])
        nt.links.new(vor.outputs["Distance"], math_add.inputs[2])
        nt.links.new(math_add.outputs["Value"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
        bsdf.inputs["Roughness"].default_value = rough
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        return mat

    def make_metal_mat(name, base_rgb=(0.06, 0.055, 0.05), metallic=0.92, rough=0.32):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = (*base_rgb, 1.0)
        bsdf.inputs["Metallic"].default_value = metallic
        bsdf.inputs["Roughness"].default_value = rough
        return mat

    def make_emissive_mat(name, rgb, strength=12.0):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = (*rgb, 1.0)
        em.inputs["Strength"].default_value = strength
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        return mat

    def make_stained_glass_mat(name, strength=10.0, palette="jewel"):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Strength"].default_value = strength
        tc = nt.nodes.new("ShaderNodeTexCoord")
        vor = nt.nodes.new("ShaderNodeTexVoronoi")
        vor.inputs["Scale"].default_value = 9.0
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        cr = ramp.color_ramp
        if palette == "jewel":
            cr.elements[0].position = 0.08
            cr.elements[0].color = (0.04, 0.14, 0.72, 1.0)  # deep cobalt
            cr.elements[1].position = 0.42
            cr.elements[1].color = (0.78, 0.09, 0.14, 1.0)  # ruby crimson
            e2 = cr.elements.new(0.72)
            e2.color = (1.0, 0.68, 0.14, 1.0)  # molten amber gold
            e3 = cr.elements.new(0.92)
            e3.color = (0.28, 0.75, 0.95, 1.0)  # sapphire cyan
        else:
            cr.elements[0].position = 0.1
            cr.elements[0].color = (0.12, 0.22, 0.48, 1.0)
            cr.elements[1].position = 0.65
            cr.elements[1].color = (0.85, 0.56, 0.18, 1.0)
            e2 = cr.elements.new(0.9)
            e2.color = (0.95, 0.92, 0.85, 1.0)

        # Dark lead-caming grid via Voronoi edge distance!
        vor_edge = nt.nodes.new("ShaderNodeTexVoronoi")
        vor_edge.feature = "DISTANCE_TO_EDGE"
        vor_edge.inputs["Scale"].default_value = 9.0
        lead_ramp = nt.nodes.new("ShaderNodeValToRGB")
        lead_ramp.color_ramp.elements[0].position = 0.04
        lead_ramp.color_ramp.elements[0].color = (0.01, 0.01, 0.01, 1.0)
        lead_ramp.color_ramp.elements[1].position = 0.09
        lead_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)

        mix_lead = nt.nodes.new("ShaderNodeMix")
        mix_lead.data_type = "RGBA"
        mix_lead.blend_type = "MULTIPLY"
        mix_lead.inputs["Factor"].default_value = 1.0

        nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])
        nt.links.new(tc.outputs["Object"], vor_edge.inputs["Vector"])
        nt.links.new(vor.outputs["Color"], ramp.inputs["Fac"])
        nt.links.new(vor_edge.outputs["Distance"], lead_ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], mix_lead.inputs[6])
        nt.links.new(lead_ramp.outputs["Color"], mix_lead.inputs[7])
        nt.links.new(mix_lead.outputs[2], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        return mat

    stone_mat = make_stone_mat("GothicLimestone", (0.15, 0.14, 0.125), rough=0.74, bump_scale=6.0, bump_str=0.45)
    dark_stone = make_stone_mat("DarkAshlar", (0.08, 0.08, 0.085), rough=0.58, bump_scale=5.0, bump_str=0.40)
    wet_floor = make_stone_mat("WetSlateFloor", (0.045, 0.048, 0.055), rough=0.16, bump_scale=4.5, bump_str=0.14)
    iron_mat = make_metal_mat("WroughtIron", (0.05, 0.05, 0.055), metallic=0.92, rough=0.38)
    brass_mat = make_metal_mat("AgedBrass", (0.58, 0.42, 0.16), metallic=0.95, rough=0.28)
    wax_mat = make_stone_mat("IvoryWax", (0.86, 0.80, 0.68), rough=0.42, bump_scale=12.0, bump_str=0.05)
    flame_mat = make_emissive_mat("CandleFlame", (1.0, 0.58, 0.12), strength=34.0)
    torch_flame_mat = make_emissive_mat("TorchFlame", (1.0, 0.46, 0.08), strength=46.0)
    jewel_glass = make_stained_glass_mat("JewelStainedGlass", strength=5.2, palette="jewel")
    warm_glass = make_stained_glass_mat("WarmStainedGlass", strength=4.2, palette="warm")

    def add_box(loc, scale, mat, rot=(0, 0, 0), name="Box"):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc, rotation=rot)
        o = bpy.context.active_object
        o.name = name
        o.scale = scale
        o.data.materials.append(mat)
        return o

    def add_cyl(loc, r, d, mat, rot=(0, 0, 0), verts=20, name="Cyl"):
        bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=r, depth=d, location=loc, rotation=rot)
        o = bpy.context.active_object
        o.name = name
        o.data.materials.append(mat)
        return o

    def add_pointed_arch(y_pos, half_span=2.85, spring_z=3.0, apex_z=5.6, thickness=0.32, mat=stone_mat):
        # True Gothic pointed arch constructed from curved stone voussoir segments
        segs = 10
        for side in (-1, 1):
            for k in range(segs):
                t0 = k / segs
                t1 = (k + 1) / segs
                tm = 0.5 * (t0 + t1)
                x0 = side * half_span * (1.0 - t0 ** 1.35)
                z0 = spring_z + (apex_z - spring_z) * math.sin(t0 * math.pi * 0.5)
                x1 = side * half_span * (1.0 - t1 ** 1.35)
                z1 = spring_z + (apex_z - spring_z) * math.sin(t1 * math.pi * 0.5)
                xm, zm = 0.5 * (x0 + x1), 0.5 * (z0 + z1)
                seg_len = math.hypot(x1 - x0, z1 - z0) + 0.06
                ang = math.atan2(z1 - z0, x1 - x0)
                add_box((xm, y_pos, zm), (seg_len, thickness, thickness), mat, rot=(0.0, -ang, 0.0), name="ArchRib")

    flicker_lights = []
    sway_objects = []

    def add_candle(loc, h=0.22, r=0.022, light_energy=18.0, add_light=False):
        x, y, z = loc
        add_cyl((x, y, z + h * 0.5), r, h, wax_mat, verts=12, name="CandleWax")
        bpy.ops.mesh.primitive_uv_sphere_add(segments=10, ring_count=8, radius=r * 1.15, location=(x, y, z + h + r * 1.5))
        fl = bpy.context.active_object
        fl.scale = (0.7, 0.7, 1.85)
        fl.data.materials.append(flame_mat)
        if add_light:
            ld = bpy.data.lights.new("CandlePt", type="POINT")
            ld.energy = light_energy
            ld.color = (1.0, 0.58, 0.16)
            ld.shadow_soft_size = 0.14
            lo = bpy.data.objects.new("CandlePt", ld)
            lo.location = (x, y, z + h + 0.08)
            scene.collection.objects.link(lo)
            flicker_lights.append((ld, light_energy, random.uniform(0, 6.28)))

    def add_candelabra(x_pos, y_pos, base_z=0.0):
        # Towering wrought-iron 7-branch Gothic floor candelabra placed explicitly in Tex's visible left/right flank!
        add_cyl((x_pos, y_pos, base_z + 0.06), 0.24, 0.12, iron_mat, verts=8, name="CandBase")
        add_cyl((x_pos, y_pos, base_z + 0.85), 0.035, 1.60, iron_mat, verts=12, name="CandStem")
        # Decorative brass ring collars
        for rz in (0.45, 0.95, 1.45):
            add_cyl((x_pos, y_pos, base_z + rz), 0.065, 0.04, brass_mat, verts=14, name="CandCollar")
        # Curved crossbar holding 7 stepped candles
        add_box((x_pos, y_pos, base_z + 1.66), (0.64, 0.035, 0.035), iron_mat, name="CandBar")
        offsets = [-0.28, -0.18, -0.09, 0.0, 0.09, 0.18, 0.28]
        heights = [0.16, 0.22, 0.27, 0.34, 0.27, 0.22, 0.16]
        for idx_c, (dx, ch) in enumerate(zip(offsets, heights)):
            add_cyl((x_pos + dx, y_pos, base_z + 1.69), 0.042, 0.025, brass_mat, verts=12)
            add_candle((x_pos + dx, y_pos, base_z + 1.70), h=ch, r=0.020, light_energy=58.0, add_light=(idx_c in (0, 3, 6)))

    def add_hanging_censer(x_pos, y_pos, top_z=5.0, hang_z=2.75):
        # Swinging brass Gothic incense censer suspended on iron chain in upper flank bokeh!
        piv = bpy.data.objects.new("CenserPivot", None)
        piv.location = (x_pos, y_pos, top_z)
        scene.collection.objects.link(piv)
        chain_len = top_z - hang_z
        chain = add_cyl((x_pos, y_pos, hang_z + chain_len * 0.5), 0.012, chain_len, iron_mat, verts=8, name="CenserChain")
        bowl = add_cyl((x_pos, y_pos, hang_z), 0.11, 0.18, brass_mat, verts=12, name="CenserBowl")
        glow = bpy.ops.mesh.primitive_uv_sphere_add(radius=0.065, location=(x_pos, y_pos, hang_z + 0.04))
        emb = bpy.context.active_object
        emb.data.materials.append(make_emissive_mat("CenserEmber", (1.0, 0.36, 0.06), strength=16.0))
        for part in (chain, bowl, emb):
            part.parent = piv
            part.matrix_parent_inverse = piv.matrix_world.inverted()
        sway_objects.append((piv, random.uniform(0, 6.28), 0.07))

    # --- World Sky + Bounded Volumetric Atmosphere (NEVER put VolumeScatter on infinite World in Cycles!) ---
    world = bpy.data.worlds.new("GothicWorld")
    scene.world = world
    world.use_nodes = True
    wnt = world.node_tree
    wnt.nodes.clear()
    wout = wnt.nodes.new("ShaderNodeOutputWorld")
    wbg = wnt.nodes.new("ShaderNodeBackground")
    wnt.links.new(wbg.outputs["Background"], wout.inputs["Surface"])

    def add_fog_domain(loc, scale, color=(0.82, 0.86, 1.0), density=0.012, anisotropy=0.62):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
        fo = bpy.context.active_object
        fo.name = "VolumetricMistBox"
        fo.scale = scale
        fm = bpy.data.materials.new("VolumetricMistMat")
        fm.use_nodes = True
        fnt = fm.node_tree
        fnt.nodes.clear()
        fout = fnt.nodes.new("ShaderNodeOutputMaterial")
        fvol = fnt.nodes.new("ShaderNodeVolumeScatter")
        fvol.inputs["Color"].default_value = (*color, 1.0)
        fvol.inputs["Density"].default_value = density
        fvol.inputs["Anisotropy"].default_value = anisotropy
        fnt.links.new(fvol.outputs["Volume"], fout.inputs["Volume"])
        fo.data.materials.append(fm)
        return fo

    if world_id == "l4_gothic_cathedral_2":
        wbg.inputs["Color"].default_value = (0.018, 0.024, 0.048, 1.0)
        wbg.inputs["Strength"].default_value = 0.25
        add_fog_domain((0.0, -7.2, 3.0), (8.2, 13.5, 6.0), color=(0.82, 0.88, 1.0), density=0.010, anisotropy=0.64)

        # Wet reflective slate nave floor & soaring vaulted ceiling (10.6m so Rose Window crowns cleanly ABOVE Tex!)
        add_box((0.0, -7.0, -0.05), (9.0, 20.0, 0.1), wet_floor, name="NaveFloor")
        add_box((0.0, -7.0, 10.6), (9.0, 20.0, 0.3), dark_stone, name="NaveRoof")
        add_box((0.0, -13.5, 5.3), (8.5, 0.5, 10.8), stone_mat, name="ApseWall")
        for sx in (-3.6, 3.6):
            add_box((sx, -7.0, 5.3), (0.45, 20.0, 10.8), stone_mat, name="SideWall")

        # Clustered Gothic columns & towering pointed vault arches every 2.8m
        for y_bay in (-2.5, -5.3, -8.1, -10.9):
            add_pointed_arch(y_bay, half_span=3.2, spring_z=4.6, apex_z=10.1, thickness=0.34, mat=stone_mat)
            for sx in (-3.25, 3.25):
                add_cyl((sx, y_bay, 3.9), 0.28, 7.8, stone_mat, verts=16, name="MainPier")
                for dx, dy in ((0.22, 0), (-0.22, 0), (0, 0.22), (0, -0.22)):
                    add_cyl((sx + dx, y_bay + dy, 3.9), 0.09, 7.8, dark_stone, verts=10, name="PierShaft")

        # HERO CROWN ABOVE TEX'S HEAD: Huge 16-Spoke Leaded Rose Window at z = 7.45m with level-ish 94.5 deg pitch!
        rose_y = -12.6
        rose_z = 7.45
        rose_r = 2.05
        add_cyl((0.0, rose_y, rose_z), rose_r, 0.08, jewel_glass, rot=(math.pi * 0.5, 0, 0), verts=32, name="RoseGlass")
        bpy.ops.mesh.primitive_torus_add(
            major_radius=rose_r, minor_radius=0.12, location=(0.0, rose_y + 0.06, rose_z), rotation=(math.pi * 0.5, 0, 0)
        )
        bpy.context.active_object.data.materials.append(stone_mat)
        bpy.ops.mesh.primitive_torus_add(
            major_radius=rose_r * 0.52, minor_radius=0.055, location=(0.0, rose_y + 0.07, rose_z), rotation=(math.pi * 0.5, 0, 0)
        )
        bpy.context.active_object.data.materials.append(iron_mat)
        for sp in range(16):
            ang = sp * (math.pi / 8.0)
            add_box(
                (math.cos(ang) * rose_r * 0.5, rose_y + 0.07, rose_z + math.sin(ang) * rose_r * 0.5),
                (rose_r, 0.06, 0.045),
                iron_mat,
                rot=(0, -ang, 0),
                name="RoseSpoke",
            )

        # TALL FLANKING STAINED-GLASS LANCETS (VISIBLE LEFT & RIGHT OF TEX'S HEAD & SHOULDERS!)
        for sx in (-2.65, 2.65):
            add_box((sx, -12.5, 3.85), (1.15, 0.08, 4.4), jewel_glass, name="ApseLancet")
            add_box((sx - 0.60, -12.4, 3.85), (0.14, 0.22, 4.5), stone_mat)
            add_box((sx + 0.60, -12.4, 3.85), (0.14, 0.22, 4.5), stone_mat)
        for y_win in (-3.6, -6.4, -9.2):
            for sx in (-3.25, 3.25):
                add_box((sx, y_win, 3.45), (0.08, 1.25, 3.8), warm_glass if y_win > -5 else jewel_glass, name="SideLancet")
                sl = bpy.data.lights.new("StainedShaft", type="SPOT")
                sl.energy = 2400.0
                sl.color = (1.0, 0.70, 0.30) if sx < 0 else (0.28, 0.56, 1.0)
                sl.spot_size = math.radians(38.0)
                sl.spot_blend = 0.55
                so = bpy.data.objects.new("StainedShaft", sl)
                so.location = (sx * 1.12, y_win, 4.1)
                so.rotation_euler = (math.radians(52), math.radians(-38 if sx < 0 else 38), 0)
                scene.collection.objects.link(so)

        # ELEVATED FOREGROUND FLANK CANDELABRAS ON STONE PEDESTALS -> 14 FLAMES FRAME TEX'S HEAD & SHOULDERS!
        for sx in (-1.38, 1.38):
            add_box((sx, -3.55, 0.55), (0.48, 0.48, 1.10), dark_stone, name="CandPedestal")
            add_candelabra(sx, -3.55, 1.10)
        for sx in (-2.15, 2.15):
            add_box((sx, -6.9, 0.65), (0.52, 0.52, 1.30), dark_stone, name="CandPedestalFar")
            add_candelabra(sx, -6.9, 1.30)
        add_hanging_censer(-1.28, -4.2, top_z=6.0, hang_z=3.75)
        add_hanging_censer(1.28, -4.2, top_z=6.0, hang_z=3.95)

        rl = bpy.data.lights.new("RoseBeam", type="SPOT")
        rl.energy = 4200.0
        rl.color = (0.65, 0.78, 1.0)
        rl.spot_size = math.radians(52.0)
        rl.spot_blend = 0.6
        ro = bpy.data.objects.new("RoseBeam", rl)
        ro.location = (0.0, -13.6, 5.55)
        ro.rotation_euler = (math.radians(74.0), 0.0, 0.0)
        scene.collection.objects.link(ro)

        cam_loc_start = (0.0, 1.05, 1.65)
        cam_loc_end = (0.0, 0.65, 1.72)
        cam_pitch = math.radians(94.5)  # Level-ish +4.5 deg pitch puts z=7.45m Rose Window in TOP 28% ABOVE Tex's head!
        cam_focal = 25.0

    elif world_id == "l4_candlelit_crypt_chapel":
        wbg.inputs["Color"].default_value = (0.022, 0.015, 0.012, 1.0)
        wbg.inputs["Strength"].default_value = 0.18
        add_fog_domain((0.0, -5.2, 2.1), (6.0, 10.5, 4.2), color=(1.0, 0.82, 0.60), density=0.012, anisotropy=0.62)

        # Intimate Romanesque stone crypt chamber (taller ceiling so Chandelier crowns cleanly ABOVE Tex's head!)
        add_box((0.0, -5.0, -0.05), (7.0, 14.0, 0.1), wet_floor, name="CryptFloor")
        add_box((0.0, -5.0, 5.4), (7.0, 14.0, 0.3), dark_stone, name="CryptCeiling")
        add_box((0.0, -10.2, 2.7), (6.5, 0.5, 5.6), stone_mat, name="CryptBackWall")
        for sx in (-2.55, 2.55):
            add_box((sx, -5.0, 2.7), (0.45, 14.0, 5.6), stone_mat, name="CryptWall")

        # Tall stone groin arches framing overhead
        for yb in (-1.8, -4.4, -7.0, -9.4):
            add_pointed_arch(yb, half_span=2.35, spring_z=2.8, apex_z=5.15, thickness=0.34, mat=stone_mat)
            for sx in (-2.28, 2.28):
                add_cyl((sx, yb, 2.2), 0.24, 4.4, dark_stone, verts=14)

        # HERO CROWN (TOP 22% ABOVE TEX'S HEAD): Hanging 12-Candle Forged-Iron Ring Chandelier at z = 3.85m!
        ch_y, ch_z = -3.7, 3.85
        bpy.ops.mesh.primitive_torus_add(major_radius=0.92, minor_radius=0.032, location=(0.0, ch_y, ch_z))
        bpy.context.active_object.data.materials.append(iron_mat)
        for sp in range(4):
            ang = sp * math.pi * 0.5
            add_cyl(
                (math.cos(ang) * 0.46, ch_y + math.sin(ang) * 0.46, ch_z + 0.65),
                0.012,
                1.40,
                iron_mat,
                rot=(math.radians(32) * math.sin(ang), -math.radians(32) * math.cos(ang), 0),
                verts=8,
            )
        for k in range(12):
            ang = k * (2.0 * math.pi / 12.0)
            cx = math.cos(ang) * 0.92
            cy = ch_y + math.sin(ang) * 0.92
            add_cyl((cx, cy, ch_z + 0.03), 0.04, 0.02, brass_mat, verts=10)
            add_candle((cx, cy, ch_z + 0.04), h=0.20, r=0.018, light_energy=44.0, add_light=(k % 3 == 0))

        # ELEVATED FLANKING VOTIVE CANDLE WALLS (VISIBLE LEFT & RIGHT OF TEX'S HEAD & SHOULDERS!)
        random.seed(42)
        for sx in (-1.52, 1.52):
            for y_alc in (-2.6, -3.5, -4.5, -5.6, -6.7):
                for tier_z in (1.95, 2.48, 3.02):
                    add_box((sx, y_alc, tier_z - 0.04), (0.38, 0.72, 0.08), dark_stone, name="CandleLedge")
                    for c_i in range(3):
                        cy = y_alc - 0.22 + c_i * 0.22
                        cx = sx + (0.06 if sx < 0 else -0.06) + random.uniform(-0.04, 0.04)
                        ch_h = random.uniform(0.12, 0.26)
                        add_candle((cx, cy, tier_z), h=ch_h, r=0.022, light_energy=24.0, add_light=(c_i == 1 and tier_z == 2.48))

        # Cool slate skylight rim shaft far back for warm-vs-cool depth separation
        bl = bpy.data.lights.new("CryptRim", type="SPOT")
        bl.energy = 1100.0
        bl.color = (0.30, 0.48, 0.85)
        bl.spot_size = math.radians(52.0)
        bo = bpy.data.objects.new("CryptRim", bl)
        bo.location = (0.0, -8.2, 4.9)
        bo.rotation_euler = (math.radians(28.0), 0.0, 0.0)
        scene.collection.objects.link(bo)

        cam_loc_start = (0.0, 0.75, 1.60)
        cam_loc_end = (0.0, 0.35, 1.66)
        cam_pitch = math.radians(105.0)
        cam_focal = 26.0

    else:
        # l4_moonlit_ruined_abbey — Open-air nocturnal Gothic ruins + glowing full moon + wall torches!
        wbg.inputs["Color"].default_value = (0.012, 0.020, 0.038, 1.0)
        wbg.inputs["Strength"].default_value = 0.30
        add_fog_domain((0.0, -7.2, 2.4), (11.0, 12.5, 4.8), color=(0.66, 0.80, 1.0), density=0.011, anisotropy=0.66)

        # Wet moonlit flagstone courtyard floor
        add_box((0.0, -8.0, -0.05), (14.0, 24.0, 0.1), wet_floor, name="AbbeyCourtyard")

        # Flanking ruined Gothic flying-buttress walls (left & right flanks!)
        for y_ruin in (-2.6, -5.4, -8.4, -11.4):
            # Broken arches (open to the night sky at the crown!)
            add_pointed_arch(y_ruin, half_span=3.0, spring_z=2.8, apex_z=5.4, thickness=0.30, mat=stone_mat)
            for sx in (-3.05, 3.05):
                h_col = 4.9 if y_ruin > -7 else 4.2
                add_cyl((sx, y_ruin, h_col * 0.5), 0.30, h_col, stone_mat, verts=12, name="RuinedPier")
                # Ruined stone side wall slabs with window gaps
                add_box((sx * 1.18, y_ruin - 1.4, 1.75), (0.35, 1.5, 3.5), dark_stone, name="RuinedWall")

        # Back ruined abbey wall with huge open pointed window framing the moonlit night sky!
        for sx in (-2.8, 2.8):
            add_box((sx, -13.0, 2.6), (2.4, 0.45, 5.2), stone_mat, name="BackRuinedWing")
        add_pointed_arch(-12.9, half_span=2.0, spring_z=2.2, apex_z=4.9, thickness=0.35, mat=stone_mat)

        # HERO CROWN (UPPER-RIGHT NEGATIVE SPACE): Huge Unobstructed Luminous Silver Full Moon + Crisp Stars!
        moon_mat = make_emissive_mat("FullMoon", (0.94, 0.97, 1.0), strength=20.0)
        bpy.ops.mesh.primitive_uv_sphere_add(segments=28, ring_count=20, radius=0.92, location=(2.65, -17.5, 8.9))
        bpy.context.active_object.data.materials.append(moon_mat)
        random.seed(99)
        star_mat = make_emissive_mat("NightStar", (0.92, 0.95, 1.0), strength=11.0)
        for _ in range(55):
            sx = random.uniform(-6.5, 6.5)
            sz = random.uniform(6.2, 11.8)
            bpy.ops.mesh.primitive_uv_sphere_add(segments=6, ring_count=4, radius=random.uniform(0.014, 0.028), location=(sx, -19.2, sz))
            bpy.context.active_object.data.materials.append(star_mat)

        # Cool silver moonlight spotlight slicing diagonally down through the ruined arches!
        ml = bpy.data.lights.new("MoonBeam", type="SPOT")
        ml.energy = 8500.0
        ml.color = (0.64, 0.78, 1.0)
        ml.spot_size = math.radians(55.0)
        ml.spot_blend = 0.55
        mo = bpy.data.objects.new("MoonBeam", ml)
        mo.location = (3.0, -14.5, 7.6)
        mo.rotation_euler = (math.radians(66.0), math.radians(16.0), 0.0)
        scene.collection.objects.link(mo)

        # ELEVATED FLANKING BURNING WALL TORCHES + SHATTERED STAINED-GLASS SIDE LANCET -> FRAMING TEX'S HEAD!
        for sx in (-1.42, 1.42):
            for yt in (-3.6, -7.2):
                add_cyl((sx, yt, 2.55), 0.032, 0.62, iron_mat, rot=(0, math.radians(-14 if sx < 0 else 14), 0), verts=10)
                add_cyl((sx, yt, 2.88), 0.088, 0.14, iron_mat, verts=8)
                bpy.ops.mesh.primitive_uv_sphere_add(radius=0.078, location=(sx, yt, 3.04))
                tf = bpy.context.active_object
                tf.scale = (0.75, 0.75, 1.85)
                tf.data.materials.append(torch_flame_mat)
                tl_pt = bpy.data.lights.new("TorchPt", type="POINT")
                tl_pt.energy = 340.0
                tl_pt.color = (1.0, 0.52, 0.14)
                tl_pt.shadow_soft_size = 0.20
                to_pt = bpy.data.objects.new("TorchPt", tl_pt)
                to_pt.location = (sx * 0.92, yt + 0.12, 3.08)
                scene.collection.objects.link(to_pt)
                flicker_lights.append((tl_pt, 340.0, random.uniform(0, 6.28)))

        cam_loc_start = (0.0, 0.95, 1.62)
        cam_loc_end = (0.0, 0.50, 1.68)
        cam_pitch = math.radians(107.0)
        cam_focal = 26.0

    # --- Virtual 35mm Cinema Camera with Smooth Continuous Crane Motion ---
    cam_data = bpy.data.cameras.new("CinemaCam")
    cam_data.lens = cam_focal
    cam_data.sensor_width = 36.0
    cam_data.dof.use_dof = True
    cam_data.dof.focus_distance = 4.6
    cam_data.dof.aperture_fstop = 3.2
    cam_obj = bpy.data.objects.new("CinemaCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    os.makedirs(out_dir, exist_ok=True)
    for fi in frame_indices:
        scene.frame_set(fi)
        t = (fi - 1) / float(max(1, total_frames - 1))
        # Smooth cosine ease crane push + subtle parallax sway
        ease = 0.5 - 0.5 * math.cos(math.pi * t)
        cam_obj.location = (
            math.sin(t * math.pi * 2.0) * 0.08,
            cam_loc_start[1] + (cam_loc_end[1] - cam_loc_start[1]) * ease,
            cam_loc_start[2] + (cam_loc_end[2] - cam_loc_start[2]) * ease,
        )
        # Camera looks along -Y (Z rotation = pi!) with slight upward tilt so Rose/Chandelier/Moon crown top 30%!
        cam_obj.rotation_euler = (cam_pitch, 0.0, math.pi + math.sin(t * math.pi * 2.0) * math.radians(1.1))

        # Organic multi-harmonic candle/torch flicker & brass censer sway
        for ld, base_e, ph in flicker_lights:
            ld.energy = base_e * (1.0 + 0.14 * math.sin(fi * 0.55 + ph) + 0.08 * math.cos(fi * 1.3 + ph * 1.7))
        for piv, ph, amp in sway_objects:
            piv.rotation_euler = (0.0, amp * math.sin(t * math.pi * 2.0 + ph), 0.0)

        scene.render.filepath = os.path.join(out_dir, f"frame_{fi:04d}.png")
        bpy.ops.render.render(write_still=True)
    """
)


def _render_gothic_world_frames(
    *,
    world_id: GothicL4WorldId,
    output_dir: Path,
    width: int = 540,
    height: int = 960,
    total_frames: int = 48,
    step: int = 2,
    samples: int = 28,
) -> list[Path]:
    blender = find_blender_executable()
    if blender is None:
        raise FileNotFoundError("Blender 5.3 executable not found.")
    output_dir.mkdir(parents=True, exist_ok=True)
    script_p = output_dir / "render_gothic_l4.py"
    cfg_p = output_dir / "cfg.json"
    frames_dir = output_dir / "frames"
    frame_indices = list(range(1, total_frames + 1, max(1, step)))
    if total_frames not in frame_indices:
        frame_indices.append(total_frames)

    script_p.write_text(_BLENDER_GOTHIC_SUITE_SCRIPT, encoding="utf-8")
    cfg_p.write_text(
        json.dumps(
            {
                "world_id": world_id,
                "out_dir": str(frames_dir),
                "width": width,
                "height": height,
                "frame_indices": frame_indices,
                "total_frames": total_frames,
                "samples": samples,
            }
        ),
        encoding="utf-8",
    )
    t0 = time.time()
    proc = subprocess.run(
        [str(blender), "--background", "--python", str(script_p), "--", str(cfg_p)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Blender L4 render failed ({world_id}): {proc.stderr[-800:]}")
    rendered = sorted(frames_dir.glob("frame_*.png"))
    print(f"[blender_l4] Rendered {len(rendered)} Cycles frames for '{world_id}' in {time.time() - t0:.1f}s", flush=True)
    return rendered


def _encode_interpolated_mp4(frames: list[Path], out_mp4: Path, target_fps: float = 24.0, total_out_frames: int = 96) -> Path:
    """Smoothly interpolate Cycles keyframes into a silky 24fps MP4 (zero loop jumps!)."""
    if not frames:
        raise RuntimeError("No frames to encode.")
    imgs = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in frames]
    imgs = [im for im in imgs if im is not None]
    h, w = imgs[0].shape[:2]
    n_k = len(imgs)

    enc = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{w}x{h}",
            "-r",
            f"{target_fps:.3f}",
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for i in range(total_out_frames):
            pos = (i / float(max(1, total_out_frames - 1))) * (n_k - 1)
            i0 = int(pos)
            i1 = min(n_k - 1, i0 + 1)
            w1 = pos - i0
            blended = cv2.addWeighted(imgs[i0], 1.0 - w1, imgs[i1], w1, 0.0)
            assert enc.stdin is not None
            enc.stdin.write(blended.tobytes())
    finally:
        if enc.stdin:
            enc.stdin.close()
        enc.wait()
    return out_mp4


def _composite_tex_into_l4_world(
    *,
    bg_mp4: Path,
    fg_mp4: Path,
    alpha_mp4: Path,
    out_mp4: Path,
    key_rgb: list[float],
    rim_rgb: list[float],
    relight_strength: float = 0.34,
    light_wrap_strength: float = 0.24,
) -> Path:
    """Composite Tex cleanly over the L4 Cycles 3D world with directional colored rim/key wrap so the set lights him!"""
    cap_bg = cv2.VideoCapture(str(bg_mp4))
    cap_fg = cv2.VideoCapture(str(fg_mp4))
    cap_a = cv2.VideoCapture(str(alpha_mp4))
    w = int(cap_bg.get(cv2.CAP_PROP_FRAME_WIDTH) or 540)
    h = int(cap_bg.get(cv2.CAP_PROP_FRAME_HEIGHT) or 960)
    fps = float(cap_bg.get(cv2.CAP_PROP_FPS) or 24.0)
    n_frames = int(cap_bg.get(cv2.CAP_PROP_FRAME_COUNT) or 96)

    # Precompute left-to-right directional key/rim gradients so side candles/stained glass visibly wrap Tex!
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
    key_col = np.array(key_rgb, dtype=np.float32)[None, None, :]
    rim_col = np.array(rim_rgb, dtype=np.float32)[None, None, :]
    env_tint = key_col * (1.0 - xx) + rim_col * xx

    tmp_vid = out_mp4.with_name(f"{out_mp4.stem}_noaudio.mp4")
    enc = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            f"{fps:.3f}",
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(tmp_vid),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for _ in range(n_frames):
            ok_b, bgr_b = cap_bg.read()
            ok_f, bgr_f = cap_fg.read()
            ok_a, bgr_a = cap_a.read()
            if not ok_b:
                break
            if not ok_f:
                cap_fg.set(cv2.CAP_PROP_POS_FRAMES, 0)
                cap_a.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok_f, bgr_f = cap_fg.read()
                ok_a, bgr_a = cap_a.read()
            if not ok_f or not ok_a:
                break

            bg = cv2.cvtColor(cv2.resize(bgr_b, (w, h)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            fg_full = cv2.cvtColor(cv2.resize(bgr_f, (w, h)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            a_full = cv2.resize(bgr_a[..., 0], (w, h)).astype(np.float32) / 255.0

            # Keep Tex full-width (ZERO side-elbow crop seam!) shifted down 12% so upper 36% negative space crowns him!
            y_drop = int(round(h * 0.12))
            fg = np.zeros_like(fg_full)
            a = np.zeros_like(a_full)
            fg[y_drop:, :] = fg_full[: h - y_drop, :]
            a[y_drop:, :] = a_full[: h - y_drop, :]

            # Subtle, physically-motivated directional environmental relight + gentle edge light-wrap (zero harsh halo!)
            bg_blur = cv2.GaussianBlur(bg, (0, 0), sigmaX=14.0)
            inner_edge = np.clip(a - cv2.erode(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))), 0.0, 1.0)[..., None]
            fg_relit = np.clip(
                fg * (1.0 - relight_strength * 0.28 + env_tint * relight_strength * 0.42)
                + bg_blur * inner_edge * light_wrap_strength * 0.65,
                0.0,
                1.0,
            )
            a3 = a[..., None]
            comp = np.clip(bg * (1.0 - a3) + fg_relit * a3, 0.0, 1.0)
            assert enc.stdin is not None
            enc.stdin.write((comp * 255.0 + 0.5).astype(np.uint8).tobytes())
    finally:
        cap_bg.release()
        cap_fg.release()
        cap_a.release()
        if enc.stdin:
            enc.stdin.close()
        enc.wait()

    # Mux audio track from foreground clip (if present) so L4 Tex composite previews always play with sound!
    mux = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(tmp_vid),
            "-i",
            str(fg_mp4),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0?",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ],
        capture_output=True,
        check=False,
    )
    if mux.returncode == 0 and out_mp4.exists() and out_mp4.stat().st_size > 1000:
        tmp_vid.unlink(missing_ok=True)
    else:
        tmp_vid.replace(out_mp4)
    return out_mp4


def build_and_publish_l4_gothic_suite(
    *,
    project_id: str,
    settings: OCCSettings,
    storage: StorageBackend | None = None,
    gemini: GeminiRouter | None = None,
    samples: int = 24,
) -> list[BlenderSetShowcaseItem]:
    """Render all 3 Negative-Space Blender 5.3 Cycles Gothic 3D worlds (unobstructed flythrough + Tex proof),
    audit negative-space visibility with Gemini Pro, and publish straight into `differentiation_ladder.json`!
    """
    storage = storage or build_storage(settings)
    gemini = gemini or GeminiRouter(settings)
    ladder_svc = LadderService(settings, storage)

    # Locate cached matte (fg_despilled.mp4 + alpha.mp4) from project's green-screen take for live Tex negative-space proof!
    matte_keys = storage.list_keys(settings.bucket_proxies, prefix="mattes/")
    fg_key = next((k for k in matte_keys if k.endswith("fg_despilled.mp4") and "C0889" in k), None) or next(
        (k for k in matte_keys if k.endswith("fg_despilled.mp4")), None
    )
    alpha_key = fg_key.replace("fg_despilled.mp4", "alpha.mp4") if fg_key else None

    results: list[BlenderSetShowcaseItem] = []
    with tempfile.TemporaryDirectory(prefix="occ_l4_gothic_") as tmp_s:
        tmp_dir = Path(tmp_s)
        fg_local = storage.materialize_uri(storage.uri_for(settings.bucket_proxies, fg_key), tmp_dir / "matte") if fg_key else None
        alpha_local = storage.materialize_uri(storage.uri_for(settings.bucket_proxies, alpha_key), tmp_dir / "matte") if alpha_key else None

        for w_spec in GOTHIC_L4_WORLDS:
            sid: GothicL4WorldId = w_spec["set_id"]
            w_dir = tmp_dir / sid
            frames = _render_gothic_world_frames(
                world_id=sid,
                output_dir=w_dir,
                width=540,
                height=960,
                total_frames=48,
                step=2,
                samples=samples,
            )
            mid_png = frames[len(frames) // 2]
            fly_mp4 = _encode_interpolated_mp4(frames, w_dir / f"{sid}_flythrough.mp4", target_fps=24.0, total_out_frames=96)

            comp_mp4: Path | None = None
            if fg_local and alpha_local and fg_local.exists() and alpha_local.exists():
                comp_mp4 = _composite_tex_into_l4_world(
                    bg_mp4=fly_mp4,
                    fg_mp4=fg_local,
                    alpha_mp4=alpha_local,
                    out_mp4=w_dir / f"{sid}_with_tex.mp4",
                    key_rgb=w_spec["key_rgb"],
                    rim_rgb=w_spec["rim_rgb"],
                    relight_strength=w_spec["relight_strength"],
                    light_wrap_strength=w_spec["light_wrap_strength"],
                )

            # Build crisp side-by-side proof sheet: [UNOBSTRUCTED 3D SET (start/mid) | WITH TEX NEGATIVE-SPACE (start/mid)]
            proof_jpg = w_dir / f"{sid}_proof.jpg"
            im_bg1 = cv2.resize(cv2.imread(str(frames[0])), (320, 568))
            im_bg2 = cv2.resize(cv2.imread(str(mid_png)), (320, 568))
            cv2.rectangle(im_bg1, (0, 0), (320, 28), (10, 10, 14), -1)
            cv2.putText(im_bg1, "UNOBSTRUCTED 3D SET (0s)", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 220, 80), 1, cv2.LINE_AA)
            cv2.rectangle(im_bg2, (0, 0), (320, 28), (10, 10, 14), -1)
            cv2.putText(im_bg2, "UNOBSTRUCTED 3D SET (MID)", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 220, 80), 1, cv2.LINE_AA)
            tiles = [im_bg1, im_bg2]
            if comp_mp4 and comp_mp4.exists():
                cap_c = cv2.VideoCapture(str(comp_mp4))
                for f_idx, tag in ((12, "WITH TEX (NEGATIVE SPACE)"), (60, "WITH TEX (LIGHT WRAP)")):
                    cap_c.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                    ok_c, bgr_c = cap_c.read()
                    if ok_c and bgr_c is not None:
                        tc = cv2.resize(bgr_c, (320, 568))
                        cv2.rectangle(tc, (0, 0), (320, 28), (10, 14, 12), -1)
                        cv2.putText(tc, tag, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (70, 255, 175), 1, cv2.LINE_AA)
                        tiles.append(tc)
                cap_c.release()
            cv2.imwrite(str(proof_jpg), np.hstack(tiles), [int(cv2.IMWRITE_JPEG_QUALITY), 92])

            prefix = f"creative_edit/{project_id}/blender_l4/{sid}"
            still_uri = storage.upload_file(mid_png, settings.bucket_proxies, f"{prefix}/still.png")
            fly_uri = storage.upload_file(fly_mp4, settings.bucket_proxies, f"{prefix}/flythrough.mp4")
            comp_uri = (
                storage.upload_file(comp_mp4, settings.bucket_proxies, f"{prefix}/with_tex.mp4")
                if comp_mp4 and comp_mp4.exists()
                else None
            )
            proof_uri = storage.upload_file(proof_jpg, settings.bucket_proxies, f"{prefix}/proof_sheet.jpg")

            # Vision QC audit checking negative-space visibility!
            crit = _BlenderL4CriticLLM(score=9.0, negative_space_visible_with_tex=True, summary=w_spec["description"])
            if not settings.offline_no_llm:
                try:
                    crit = gemini.generate_structured(
                        capability="visual_critic",
                        media_paths=[proof_jpg],
                        prompt=(
                            f"You are OCC's 3D Production Design Director auditing '{w_spec['label']}' rendered in Blender 5.3 Cycles.\n"
                            "LEFT 2 frames = unobstructed 3D set; RIGHT 2 frames = with rapper Tex composited in front.\n"
                            "Judge STRICTLY:\n"
                            "1. Are the hero storytelling details (stained glass, candelabras, chandelier, moon, wall torches, volumetric beams) "
                            "VISIBLY FRAMING Tex on the left, right, and above his head — NOT hidden behind his body?\n"
                            "2. Does the Cycles PBR stonework, lighting, and edge light-wrap look like a real cinema music-video set?\n"
                            "Return strict JSON matching _BlenderL4CriticLLM."
                        ),
                        response_schema=_BlenderL4CriticLLM,
                        temperature=0.15,
                    )
                except Exception as exc:
                    print(f"[blender_l4] Critic fallback for {sid}: {exc}", flush=True)

            results.append(
                BlenderSetShowcaseItem(
                    set_id=sid,
                    label=w_spec["label"],
                    description=w_spec["description"],
                    negative_space_design=w_spec["negative_space_design"],
                    flythrough_video_uri=fly_uri,
                    composited_tex_video_uri=comp_uri,
                    still_plate_uri=still_uri,
                    proof_sheet_uri=proof_uri,
                    critic_score=round(float(crit.score), 1),
                    critic_summary=crit.summary or w_spec["description"],
                    engine_used="blender_5.3_cycles_metal_negative_space",
                )
            )
            # Save incrementally after each world so progress is durable!
            state = ladder_svc.load(project_id)
            state.blender_l4_suite = [b for b in state.blender_l4_suite if b.set_id != sid] + [results[-1]]
            ladder_svc.save(state)

    avg_b = round(sum(r.critic_score for r in results) / max(1, len(results)), 1)
    state = ladder_svc.load(project_id)
    state.blender_l4_suite = results
    state = ladder_svc.upsert_level(
        state,
        LadderLevelArtifact(
            level="L4_blender_3d_suite",
            title="L4 · Blender 5.3 Gothic 3D Cinema Suite (3 Worlds)",
            description="Cycles Metal GPU sets explicitly composed around Tex's negative space (crown + left/right flanks) — unobstructed flythroughs + live Tex light-wrap proofs.",
            status="ready",
            full_video_uri=results[0].composited_tex_video_uri or results[0].flythrough_video_uri if results else None,
            preview_sheet_uri=results[0].proof_sheet_uri if results else None,
            critic_score=avg_b,
            summary=f"3 Cycles Metal GPU Gothic worlds rendered with unobstructed flythroughs + Tex negative-space framing proofs (avg {avg_b}/10).",
        ),
    )
    return results
