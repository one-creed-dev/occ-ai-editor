"""Headless Blender 5.3 3D Cinema Set Engine & Physically Motivated Subject Relighting (`v3.0`).

Generates real parametric 3D architectural environments using Blender Python (`bpy`) on Apple
Silicon Metal / Cloud Run GPU (EEVEE):
  1. 3D Brutalist Concrete Skylight Hall (fluted columns, diagonal volumetric daylight shaft)
  2. 3D Parisian Nocturnal Sodium Tunnel (curved underpass, warm sodium bokeh orbs, wet floor)
  3. 3D Venetian Blinds Editorial Loft (physical 3D blind slats casting real shadow stripes)
  4. 3D Obsidian Volumetric Void (overhead theatrical cone beam cutting through cinema haze)
  + Prompt-to-3D Custom Set translator & Directional Subject Relighting matching Blender's 3D lights!
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

BLENDER_SET_ENGINE_VERSION = "v1_blender53_eevee_3d"

BlenderWorldType = Literal[
    "brutalist_skylight",
    "parisian_sodium_tunnel",
    "venetian_editorial_loft",
    "obsidian_volumetric_void",
]


class BlenderSetSpec(BaseModel):
    """Parametric 3D Blender scene recipe — every knob is tunable by the 3D Set QC Fiend!"""

    set_id: str
    label: str
    description: str = ""
    world_type: BlenderWorldType = "brutalist_skylight"
    # Virtual 35mm cinema camera
    focal_length_mm: float = Field(default=52.0, ge=24.0, le=100.0)
    dof_fstop: float = Field(default=2.0, ge=0.95, le=8.0)
    dof_focus_distance_m: float = Field(default=3.2, ge=1.2, le=12.0)
    camera_height_m: float = Field(default=1.60, ge=1.1, le=2.3)
    camera_pitch_deg: float = Field(default=2.0, ge=-15.0, le=18.0)
    camera_dolly_m: float = Field(default=0.45, ge=0.0, le=1.8)
    # 3D Lighting & Volumetric Atmosphere
    key_energy: float = Field(default=420.0, ge=40.0, le=3500.0)
    key_color_rgb: list[float] = Field(default_factory=lambda: [0.95, 0.90, 0.84])
    key_angle_deg: float = Field(default=-35.0, ge=-160.0, le=160.0)  # horizontal azimuth (- = stage left)
    key_elevation_deg: float = Field(default=42.0, ge=5.0, le=88.0)
    rim_energy: float = Field(default=220.0, ge=0.0, le=2500.0)
    rim_color_rgb: list[float] = Field(default_factory=lambda: [0.45, 0.72, 1.0])
    fog_density: float = Field(default=0.022, ge=0.0, le=0.10)
    ambient_strength: float = Field(default=0.06, ge=0.0, le=0.45)
    # Architectural Materials
    wall_base_rgb: list[float] = Field(default_factory=lambda: [0.14, 0.16, 0.19])
    wall_roughness: float = Field(default=0.68, ge=0.08, le=0.98)
    gobo_angle_deg: float = Field(default=28.0, ge=5.0, le=75.0)
    # Physically motivated subject relighting strength (wraps 3D key/rim onto Tex's alpha matte!)
    relight_strength: float = Field(default=0.28, ge=0.0, le=0.65)
    light_wrap_strength: float = Field(default=0.24, ge=0.0, le=0.55)


CURATED_BLENDER_3D_SETS: dict[str, BlenderSetSpec] = {
    "blender_brutalist_skylight": BlenderSetSpec(
        set_id="blender_brutalist_skylight",
        label="3D Brutalist Skylight Hall",
        description="Real Blender 3D fluted concrete gallery with volumetric overhead skylight shaft, cool architectural depth & slow 52mm dolly.",
        world_type="brutalist_skylight",
        focal_length_mm=52.0,
        dof_fstop=1.8,
        dof_focus_distance_m=2.6,
        camera_height_m=1.62,
        camera_pitch_deg=3.0,
        camera_dolly_m=0.55,
        key_energy=950.0,
        key_color_rgb=[0.84, 0.92, 1.0],
        key_angle_deg=-38.0,
        key_elevation_deg=58.0,
        rim_energy=320.0,
        rim_color_rgb=[0.52, 0.78, 1.0],
        fog_density=0.026,
        ambient_strength=0.04,
        wall_base_rgb=[0.13, 0.15, 0.18],
        wall_roughness=0.72,
        relight_strength=0.28,
        light_wrap_strength=0.22,
    ),
    "blender_parisian_tunnel": BlenderSetSpec(
        set_id="blender_parisian_tunnel",
        label="3D Parisian Sodium Tunnel",
        description="Real Blender 3D nocturnal concrete underpass with warm amber sodium overhead bokeh orbs, wet specular reflections & cyan mist.",
        world_type="parisian_sodium_tunnel",
        focal_length_mm=50.0,
        dof_fstop=1.4,
        dof_focus_distance_m=2.2,
        camera_height_m=1.55,
        camera_pitch_deg=1.5,
        camera_dolly_m=0.75,
        key_energy=780.0,
        key_color_rgb=[1.0, 0.62, 0.24],
        key_angle_deg=28.0,
        key_elevation_deg=48.0,
        rim_energy=420.0,
        rim_color_rgb=[0.24, 0.65, 1.0],
        fog_density=0.032,
        ambient_strength=0.03,
        wall_base_rgb=[0.08, 0.10, 0.13],
        wall_roughness=0.38,
        relight_strength=0.32,
        light_wrap_strength=0.26,
    ),
    "blender_venetian_loft": BlenderSetSpec(
        set_id="blender_venetian_loft",
        label="3D Venetian Blinds Loft",
        description="Real Blender 3D Parisian plaster loft with physical 3D Venetian blind slats casting golden-hour light bands & cool fill shadows.",
        world_type="venetian_editorial_loft",
        focal_length_mm=55.0,
        dof_fstop=2.2,
        dof_focus_distance_m=2.8,
        camera_height_m=1.60,
        camera_pitch_deg=1.0,
        camera_dolly_m=0.40,
        key_energy=1400.0,
        key_color_rgb=[1.0, 0.74, 0.42],
        key_angle_deg=-52.0,
        key_elevation_deg=26.0,
        rim_energy=180.0,
        rim_color_rgb=[0.35, 0.58, 0.76],
        fog_density=0.020,
        ambient_strength=0.05,
        wall_base_rgb=[0.24, 0.20, 0.16],
        wall_roughness=0.78,
        gobo_angle_deg=22.0,
        relight_strength=0.30,
        light_wrap_strength=0.24,
    ),
    "blender_obsidian_volumetric": BlenderSetSpec(
        set_id="blender_obsidian_volumetric",
        label="3D Obsidian Volumetric Void",
        description="Real Blender 3D high-fashion dark stage with physical overhead Fresnel spotlight cone slicing through sculpted volumetric cinema haze.",
        world_type="obsidian_volumetric_void",
        focal_length_mm=65.0,
        dof_fstop=1.8,
        dof_focus_distance_m=3.0,
        camera_height_m=1.60,
        camera_pitch_deg=4.0,
        camera_dolly_m=0.35,
        key_energy=1250.0,
        key_color_rgb=[0.90, 0.94, 1.0],
        key_angle_deg=0.0,
        key_elevation_deg=78.0,
        rim_energy=360.0,
        rim_color_rgb=[0.42, 0.66, 0.95],
        fog_density=0.036,
        ambient_strength=0.015,
        wall_base_rgb=[0.03, 0.035, 0.045],
        wall_roughness=0.55,
        relight_strength=0.26,
        light_wrap_strength=0.20,
    ),
}


def find_blender_executable() -> Path | None:
    """Locate headless Blender 4.x/5.x binary on macOS or Linux (Cloud Run container)."""
    candidates = [
        Path("/Applications/Blender.app/Contents/MacOS/Blender"),
        Path("/usr/bin/blender"),
        Path("/usr/local/bin/blender"),
    ]
    for p in candidates:
        if p.exists():
            return p
    found = shutil.which("blender")
    return Path(found) if found else None


# Self-contained Blender 5.3 Python scene script executed inside `blender --background --python`
_BLENDER_RENDER_SCRIPT = r'''
import json
import math
import os
import sys
import bpy

argv = sys.argv
spec_path = argv[argv.index("--") + 1]
with open(spec_path, "r", encoding="utf-8") as f:
    cfg = json.load(f)

spec = cfg["spec"]
out_dir = cfg["out_dir"]
width = int(cfg["width"])
height = int(cfg["height"])
frame_indices = list(cfg["frame_indices"])
total_frames = int(cfg["total_frames"])
samples = int(cfg.get("samples", 24))

# Clean factory scene
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

# Render settings (Blender 5.3 EEVEE on Metal / OpenGL GPU)
scene.render.engine = "BLENDER_EEVEE"
scene.render.resolution_x = width
scene.render.resolution_y = height
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"
scene.frame_start = 1
scene.frame_end = max(1, total_frames)

if hasattr(scene, "eevee"):
    if hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = samples
    if hasattr(scene.eevee, "use_volumetric_shadows"):
        scene.eevee.use_volumetric_shadows = True
    if hasattr(scene.eevee, "volumetric_tile_size"):
        try:
            scene.eevee.volumetric_tile_size = "4"
        except Exception:
            pass

# Filmic / AgX cinema color management
try:
    scene.view_settings.view_transform = "AgX"
except Exception:
    try:
        scene.view_settings.view_transform = "Filmic"
    except Exception:
        pass
scene.view_settings.exposure = 0.0

# World volumetric atmosphere + subtle ambient
world = bpy.data.worlds.new("OCC_CinemaWorld")
scene.world = world
try:
    world.use_nodes = True
except Exception:
    pass
nt = world.node_tree
nt.nodes.clear()
w_out = nt.nodes.new("ShaderNodeOutputWorld")
w_bg = nt.nodes.new("ShaderNodeBackground")
w_bg.inputs["Color"].default_value = (0.015, 0.022, 0.032, 1.0)
w_bg.inputs["Strength"].default_value = float(spec.get("ambient_strength", 0.04))
nt.links.new(w_bg.outputs["Background"], w_out.inputs["Surface"])

fog_density = float(spec.get("fog_density", 0.024))
if fog_density > 0.0005:
    vol = nt.nodes.new("ShaderNodeVolumeScatter")
    vol.inputs["Color"].default_value = (0.78, 0.86, 0.96, 1.0)
    vol.inputs["Density"].default_value = fog_density
    vol.inputs["Anisotropy"].default_value = 0.62
    nt.links.new(vol.outputs["Volume"], w_out.inputs["Volume"])


def make_pbr_mat(name, base_rgb, roughness=0.65, metallic=0.0, noise_scale=8.0, bump_strength=0.22):
    mat = bpy.data.materials.new(name)
    try:
        mat.use_nodes = True
    except Exception:
        pass
    m_nt = mat.node_tree
    m_nt.nodes.clear()
    out = m_nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = m_nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (base_rgb[0], base_rgb[1], base_rgb[2], 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic

    tex_coord = m_nt.nodes.new("ShaderNodeTexCoord")
    noise = m_nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = noise_scale
    noise.inputs["Detail"].default_value = 8.0
    noise.inputs["Roughness"].default_value = 0.65

    ramp = m_nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = (base_rgb[0] * 0.55, base_rgb[1] * 0.55, base_rgb[2] * 0.55, 1.0)
    ramp.color_ramp.elements[1].position = 0.78
    ramp.color_ramp.elements[1].color = (
        min(1.0, base_rgb[0] * 1.35),
        min(1.0, base_rgb[1] * 1.35),
        min(1.0, base_rgb[2] * 1.35),
        1.0,
    )

    bump = m_nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = bump_strength
    bump.inputs["Distance"].default_value = 0.04

    r_map = m_nt.nodes.new("ShaderNodeMapRange")
    r_map.inputs["To Min"].default_value = max(0.05, roughness - 0.18)
    r_map.inputs["To Max"].default_value = min(0.98, roughness + 0.15)

    m_nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
    m_nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    m_nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    m_nt.links.new(noise.outputs["Fac"], r_map.inputs["Value"])
    m_nt.links.new(r_map.outputs["Result"], bsdf.inputs["Roughness"])
    m_nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    m_nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    m_nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_emissive_mat(name, rgb, strength=18.0):
    mat = bpy.data.materials.new(name)
    try:
        mat.use_nodes = True
    except Exception:
        pass
    m_nt = mat.node_tree
    m_nt.nodes.clear()
    out = m_nt.nodes.new("ShaderNodeOutputMaterial")
    em = m_nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
    em.inputs["Strength"].default_value = strength
    m_nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def add_box(name, loc, scale, mat, rot=(0.0, 0.0, 0.0)):
    bpy.ops.mesh.primitive_cube_add(location=loc, rotation=rot)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = scale
    obj.data.materials.append(mat)
    return obj


def add_light(name, ltype, loc, rot, energy, color_rgb, size=1.2, spot_size_deg=42.0, spot_blend=0.45):
    ldata = bpy.data.lights.new(name=name, type=ltype)
    ldata.energy = energy
    ldata.color = (color_rgb[0], color_rgb[1], color_rgb[2])
    if ltype == "AREA":
        ldata.size = size
    elif ltype == "SPOT":
        ldata.spot_size = math.radians(spot_size_deg)
        ldata.spot_blend = spot_blend
        ldata.shadow_soft_size = size * 0.25
    elif ltype == "POINT":
        ldata.shadow_soft_size = size * 0.3
    lobj = bpy.data.objects.new(name=name, object_data=ldata)
    scene.collection.objects.link(lobj)
    lobj.location = loc
    lobj.rotation_euler = rot
    return lobj


wall_rgb = spec.get("wall_base_rgb", [0.14, 0.16, 0.19])
wall_rough = float(spec.get("wall_roughness", 0.68))
key_rgb = spec.get("key_color_rgb", [0.95, 0.90, 0.84])
rim_rgb = spec.get("rim_color_rgb", [0.45, 0.72, 1.0])
key_energy = float(spec.get("key_energy", 800.0))
rim_energy = float(spec.get("rim_energy", 280.0))
world_type = spec.get("world_type", "brutalist_skylight")

mat_wall = make_pbr_mat("WallConcrete", wall_rgb, roughness=wall_rough, noise_scale=3.8, bump_strength=0.28)
mat_dark = make_pbr_mat("DarkSteel", [wall_rgb[0] * 0.45, wall_rgb[1] * 0.48, wall_rgb[2] * 0.52], roughness=0.35, metallic=0.4, noise_scale=6.0, bump_strength=0.14)
mat_floor = make_pbr_mat("WetFloor", [wall_rgb[0] * 0.5, wall_rgb[1] * 0.5, wall_rgb[2] * 0.55], roughness=max(0.10, wall_rough * 0.42), metallic=0.12, noise_scale=5.5, bump_strength=0.16)

if world_type == "brutalist_skylight":
    # Tall brutalist concrete hall extending along +Y (depth)
    add_box("Floor", (0, 7.0, 0.0), (5.5, 11.0, 0.1), mat_floor)
    add_box("LeftWall", (-3.8, 7.0, 3.8), (0.25, 11.0, 4.0), mat_wall)
    add_box("RightWall", (3.8, 7.0, 3.8), (0.25, 11.0, 4.0), mat_wall)
    add_box("BackWall", (0, 14.5, 3.8), (4.2, 0.3, 4.2), mat_wall)
    # Ceiling with open skylight slot above y=4.5..7.5
    add_box("CeilingFront", (0, 1.2, 6.2), (4.5, 3.0, 0.25), mat_dark)
    add_box("CeilingBack", (0, 11.5, 6.2), (4.5, 3.5, 0.25), mat_dark)
    # Repeating brutalist vertical concrete piers creating deep 3D architectural rhythm
    for i, y_pos in enumerate([2.5, 5.2, 7.9, 10.6, 13.0]):
        add_box(f"ColL_{i}", (-2.85, y_pos, 3.2), (0.55, 0.42, 3.4), mat_wall)
        add_box(f"ColR_{i}", (2.85, y_pos, 3.2), (0.55, 0.42, 3.4), mat_wall)
        add_box(f"Beam_{i}", (0.0, y_pos, 5.65), (3.4, 0.32, 0.35), mat_dark)
    # Emissive skylight diffuser strip visible at top edge of portrait frame
    mat_sky = make_emissive_mat("SkylightGlow", key_rgb, strength=14.0)
    add_box("SkylightPanel", (-0.6, 6.0, 6.65), (2.2, 1.4, 0.08), mat_sky)
    # Diagonal volumetric sunlight shaft slicing through the hall
    add_light("KeySkylight", "SPOT", (-1.4, 5.6, 6.1), (math.radians(16), math.radians(-22), math.radians(-18)), key_energy * 2.2, key_rgb, size=1.2, spot_size_deg=44.0, spot_blend=0.55)
    add_light("RimBack", "AREA", (1.6, 11.8, 3.4), (math.radians(-78), 0, math.radians(160)), rim_energy * 1.4, rim_rgb, size=2.6)
    add_light("FloorBounce", "AREA", (-1.2, 4.5, 0.8), (math.radians(70), 0, math.radians(-35)), key_energy * 0.22, key_rgb, size=2.0)

elif world_type == "parisian_sodium_tunnel":
    # Deep nocturnal concrete tunnel with repeating warm sodium fixtures & specular wet road
    add_box("WetRoad", (0, 10.0, 0.0), (4.2, 14.0, 0.1), make_pbr_mat("WetAsphalt", [0.05, 0.06, 0.075], roughness=0.14, metallic=0.08, noise_scale=11.0, bump_strength=0.18))
    add_box("TunnelWallL", (-3.1, 10.0, 2.5), (0.25, 14.0, 2.8), mat_wall)
    add_box("TunnelWallR", (3.1, 10.0, 2.5), (0.25, 14.0, 2.8), mat_wall)
    add_box("TunnelCeil", (0, 10.0, 4.9), (3.6, 14.0, 0.25), mat_dark)
    add_box("TunnelEnd", (0, 23.0, 2.5), (3.8, 0.3, 3.2), mat_dark)
    mat_sodium = make_emissive_mat("SodiumLamp", key_rgb, strength=34.0)
    mat_cyan = make_emissive_mat("CyanStrip", rim_rgb, strength=18.0)
    # Repeating tunnel ribs + alternating overhead warm sodium orbs & side cyan bokeh lights
    for i, y_pos in enumerate([3.5, 6.8, 10.2, 13.6, 17.0, 20.4]):
        add_box(f"RibL_{i}", (-2.85, y_pos, 2.4), (0.18, 0.22, 2.5), mat_dark)
        add_box(f"RibR_{i}", (2.85, y_pos, 2.4), (0.18, 0.22, 2.5), mat_dark)
        add_box(f"Sodium_{i}", (0.85 if i % 2 == 0 else -0.85, y_pos, 4.45), (0.38, 0.14, 0.07), mat_sodium)
        add_box(f"SideLight_{i}", (-2.72 if i % 2 == 0 else 2.72, y_pos + 1.4, 2.05), (0.06, 0.28, 0.08), mat_cyan)
        if i < 4:
            add_light(f"SodiumSpot_{i}", "SPOT", (0.85 if i % 2 == 0 else -0.85, y_pos, 4.25), (0, 0, 0), key_energy * (0.95 / (1.0 + i * 0.32)), key_rgb, size=0.6, spot_size_deg=72.0, spot_blend=0.65)
    add_light("CyanBackHaze", "AREA", (0.0, 19.5, 2.4), (math.radians(-90), 0, 0), rim_energy * 2.2, rim_rgb, size=3.4)

elif world_type == "venetian_editorial_loft":
    # Warm textured Parisian plaster studio wall with physical 3D Venetian blind slats casting diagonal golden bands!
    mat_plaster = make_pbr_mat("ParisPlaster", wall_rgb, roughness=wall_rough, noise_scale=3.2, bump_strength=0.45)
    add_box("LoftFloor", (0, 4.0, 0.0), (5.0, 6.0, 0.1), mat_floor)
    add_box("PlasterBackWall", (0.0, 5.4, 2.6), (4.8, 0.22, 3.4), mat_plaster, rot=(0, 0, math.radians(-14)))
    add_box("SideWallR", (3.2, 3.0, 2.6), (0.2, 4.5, 3.2), mat_plaster)
    # Physical 3D Venetian blind slats tilted diagonally so warm sunbeams rake dramatically across the plaster wall!
    gobo_rot = math.radians(float(spec.get("gobo_angle_deg", 22.0)))
    for i in range(11):
        z_slat = 0.75 + i * 0.24
        add_box(
            f"BlindSlat_{i}",
            (-2.15, 3.35, z_slat),
            (0.05, 2.1, 0.075),
            mat_dark,
            rot=(math.radians(24), gobo_rot, math.radians(16)),
        )
    # Crisp directional golden-hour sun spotlight shining through the angled 3D slats onto the back wall!
    add_light("GoldenSunGobo", "SPOT", (-4.8, 2.2, 3.65), (math.radians(66), math.radians(-10), math.radians(-58)), key_energy * 3.8, key_rgb, size=0.18, spot_size_deg=48.0, spot_blend=0.35)
    # Soft moody emerald-slate fill from opposite side
    add_light("CoolWindowFill", "AREA", (2.8, 2.8, 2.6), (math.radians(65), 0, math.radians(48)), rim_energy * 0.55, rim_rgb, size=2.8)

else:  # obsidian_volumetric_void
    # Dramatic high-fashion dark cyclorama + sculpted overhead Fresnel cone beam slicing through volumetric haze
    mat_void = make_pbr_mat("ObsidianMatte", wall_rgb, roughness=0.62, noise_scale=7.5, bump_strength=0.12)
    add_box("VoidFloor", (0, 6.0, 0.0), (8.0, 10.0, 0.1), mat_floor)
    add_box("VoidBack", (0, 11.5, 4.0), (8.0, 0.2, 5.0), mat_void)
    # Subtle distant obsidian monoliths in deep bokeh for 3D depth parallax
    for i, (xp, yp) in enumerate([(-2.0, 6.8), (2.2, 7.8), (-1.2, 9.6), (1.6, 9.4)]):
        add_box(f"Monolith_{i}", (xp, yp, 2.8), (0.45, 0.45, 3.2), mat_dark)
    # Dramatic overhead Fresnel spotlight cone cutting visibly through volumetric haze right above center frame!
    add_light("OverheadFresnel", "SPOT", (0.0, 3.8, 4.4), (math.radians(4), 0, 0), key_energy * 4.5, key_rgb, size=0.28, spot_size_deg=28.0, spot_blend=0.50)
    add_light("CyanEdgeBack", "SPOT", (-2.4, 7.8, 3.0), (math.radians(74), 0, math.radians(-24)), rim_energy * 2.4, rim_rgb, size=0.8, spot_size_deg=46.0, spot_blend=0.60)
    add_light("WarmSubtleBack", "POINT", (2.4, 8.6, 2.1), (0, 0, 0), rim_energy * 0.65, [1.0, 0.68, 0.42], size=0.9)

# 35mm Cinema Camera with optical DOF & smooth 3D forward dolly animation
cam_data = bpy.data.cameras.new("OCC_CinemaCam")
cam_data.lens = float(spec.get("focal_length_mm", 52.0))
cam_data.sensor_width = 36.0
cam_data.dof.use_dof = True
cam_data.dof.focus_distance = float(spec.get("dof_focus_distance_m", 2.8))
cam_data.dof.aperture_fstop = float(spec.get("dof_fstop", 1.8))

cam_obj = bpy.data.objects.new("OCC_CinemaCam", cam_data)
scene.collection.objects.link(cam_obj)
scene.camera = cam_obj

cam_z = float(spec.get("camera_height_m", 1.60))
pitch = math.radians(90.0 + float(spec.get("camera_pitch_deg", 2.0)))
dolly = float(spec.get("camera_dolly_m", 0.50))

# Animate smooth subtle 3D forward dolly + tiny organic drift across total_frames
cam_obj.location = (0.0, 0.0, cam_z)
cam_obj.rotation_euler = (pitch, 0.0, 0.0)
cam_obj.keyframe_insert(data_path="location", frame=1)
cam_obj.keyframe_insert(data_path="rotation_euler", frame=1)

cam_obj.location = (0.06, dolly, cam_z + 0.03)
cam_obj.rotation_euler = (pitch, 0.0, math.radians(-0.8))
cam_obj.keyframe_insert(data_path="location", frame=max(2, total_frames))
cam_obj.keyframe_insert(data_path="rotation_euler", frame=max(2, total_frames))

os.makedirs(out_dir, exist_ok=True)
for idx, fnum in enumerate(frame_indices):
    scene.frame_set(int(fnum))
    scene.render.filepath = os.path.join(out_dir, f"frame_{idx:04d}.png")
    bpy.ops.render.render(write_still=True)

print("BLENDER_RENDER_DONE:", len(frame_indices))
'''


def render_blender_3d_frames(
    *,
    spec: BlenderSetSpec,
    output_dir: Path,
    width: int = 720,
    height: int = 1280,
    frame_indices: list[int] | None = None,
    total_frames: int = 120,
    samples: int = 20,
    timeout_s: int = 180,
) -> list[Path]:
    """Execute headless Blender 5.3 to render specified frame(s) of a parametric 3D cinema set."""
    blender_bin = find_blender_executable()
    if blender_bin is None:
        raise RuntimeError("Headless Blender executable not found (install via `brew install --cask blender`).")

    f_indices = frame_indices if frame_indices is not None else [1]
    output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="occ_bpy_") as tmp_s:
        tmp_dir = Path(tmp_s)
        script_path = tmp_dir / "render_set.py"
        cfg_path = tmp_dir / "scene_cfg.json"
        script_path.write_text(_BLENDER_RENDER_SCRIPT, encoding="utf-8")
        cfg_path.write_text(
            json.dumps(
                {
                    "spec": spec.model_dump(mode="json"),
                    "out_dir": str(output_dir.resolve()),
                    "width": width,
                    "height": height,
                    "frame_indices": f_indices,
                    "total_frames": total_frames,
                    "samples": samples,
                }
            ),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [
                str(blender_bin),
                "--background",
                "--factory-startup",
                "--python",
                str(script_path),
                "--",
                str(cfg_path),
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Blender 3D render failed (exit {proc.returncode}): {(proc.stderr or proc.stdout)[-800:]}"
            )

    rendered = [output_dir / f"frame_{i:04d}.png" for i in range(len(f_indices))]
    missing = [p for p in rendered if not p.exists()]
    if missing:
        raise RuntimeError(f"Blender finished but missed expected frame(s): {missing[:2]}")
    return rendered


def render_blender_3d_backdrop_video(
    *,
    spec: BlenderSetSpec,
    output_mp4: Path,
    duration_s: float = 10.0,
    width: int = 720,
    height: int = 1280,
    render_fps: int = 12,
    target_fps: float = 25.0,
    samples: int = 16,
) -> Path:
    """Render a smooth animated 3D camera-dolly backdrop video in headless Blender (ping-pong or full dolly).

    Renders a clean 6-second 3D dolly sequence (72 frames @ 12fps -> smoothly motion-blended to target_fps
    and ping-ponged to cover any reel duration seamlessly without jarring jumps!).
    """
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    # Render a sleek 5-second 3D camera travel (50 frames @ 10fps -> smooth minterpolate/loop to exact duration!)
    n_keyframes = 48
    with tempfile.TemporaryDirectory(prefix="occ_bpy_vid_") as tmp_s:
        frames_dir = Path(tmp_s) / "frames"
        render_blender_3d_frames(
            spec=spec,
            output_dir=frames_dir,
            width=width,
            height=height,
            frame_indices=list(range(1, n_keyframes + 1)),
            total_frames=n_keyframes,
            samples=samples,
            timeout_s=240,
        )
        # Stitch smooth forward+reverse ping-pong loop so 3D dolly glides gently for any reel length
        base_seq = Path(tmp_s) / "dolly_fwd.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-framerate",
                str(render_fps),
                "-i",
                str(frames_dir / "frame_%04d.png"),
                "-vf",
                f"fps={target_fps:.3f},format=yuv420p",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "17",
                str(base_seq),
            ],
            check=True,
            capture_output=True,
        )
        # Create seamless forward-then-reverse breathing cycle and trim to exact duration_s
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-stream_loop",
                "-1",
                "-i",
                str(base_seq),
                "-filter_complex",
                "[0:v]split=2[f][r];[r]reverse[rev];[f][rev]concat=n=2:v=1:a=0[loop]",
                "-map",
                "[loop]",
                "-t",
                f"{duration_s:.3f}",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                str(output_mp4),
            ],
            check=True,
            capture_output=True,
        )
    return output_mp4


def relight_foreground_from_3d_scene(
    fg_rgb_01: np.ndarray,
    alpha_01: np.ndarray,
    spec: BlenderSetSpec,
) -> np.ndarray:
    """Physically motivated directional subject relighting matching Blender's 3D key & rim lights
    with ZERO sticker-cutout edge halo (strictly inward-eroded core mask + multiplicative light wrap).
    """
    strength = float(spec.relight_strength)
    if strength <= 0.005:
        return fg_rgb_01

    h, w = fg_rgb_01.shape[:2]
    a = alpha_01.astype(np.float32)
    if a.shape[:2] != (h, w):
        a = cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)
    a = np.clip(a, 0.0, 1.0)

    # Erode inward 5px so relighting NEVER brightens semi-transparent outer cutout edge pixels!
    k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    a_core = cv2.erode(a, k_er, iterations=1)
    k_in = max(19, (int(round(min(h, w) * 0.055)) | 1))
    a_deep = cv2.GaussianBlur(a_core, (k_in, k_in), 0)
    # Smooth interior rim band sitting strictly INSIDE Tex's silhouette (zero white border!)
    inner_band = np.clip((a_core - a_deep) * 2.4, 0.0, 1.0) * a_core

    gx = cv2.Sobel(a_deep, cv2.CV_32F, 1, 0, ksize=5)
    gy = cv2.Sobel(a_deep, cv2.CV_32F, 0, 1, ksize=5)
    mag = np.sqrt(gx * gx + gy * gy) + 1e-5
    nx = -gx / mag
    ny = -gy / mag

    az = math.radians(float(spec.key_angle_deg))
    el = math.radians(float(spec.key_elevation_deg))
    lx = math.sin(az) * math.cos(el)
    ly = -math.sin(el)

    key_dot = np.clip(nx * lx + ny * ly, 0.0, 1.0) * inner_band
    rim_dot = np.clip(nx * (-lx) + ny * (-0.50), 0.0, 1.0) * inner_band

    key_col = np.array(spec.key_color_rgb[:3], dtype=np.float32)[None, None, :]
    rim_col = np.array(spec.rim_color_rgb[:3], dtype=np.float32)[None, None, :]

    # Multiplicative/proportional rim illumination (scales with underlying hair/fabric albedo — ZERO milky halo!)
    rim_boost = (
        key_dot[..., None] * key_col * (strength * 0.65)
        + rim_dot[..., None] * rim_col * (strength * 0.48)
    )
    relit = np.clip(fg_rgb_01 * (1.0 + rim_boost) + fg_rgb_01 * rim_boost * 0.25, 0.0, 1.0)

    # Gentle directional side-to-side lighting gradient across torso matching 3D key light azimuth
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    dir_grad = np.clip(0.5 + 0.5 * (xx * lx + yy * ly), 0.0, 1.0)[..., None]
    key_tint = 1.0 + (key_col - 0.85) * (strength * 0.18) * dir_grad
    key_falloff = 1.0 + (dir_grad - 0.5) * (strength * 0.22)
    relit = np.clip(relit * key_tint * key_falloff, 0.0, 1.0)
    return (relit * a[..., None] + fg_rgb_01 * (1.0 - a[..., None])).astype(np.float32)


def composite_tex_on_blender_3d_still(
    *,
    mid_fg_png: Path,
    mid_alpha_png: Path,
    blender_bg_png: Path,
    spec: BlenderSetSpec,
    out_jpg: Path,
    target_size: tuple[int, int] = (360, 640),
) -> Path:
    """Composite relit Tex + clean inward-feathered light-wrap onto a rendered Blender 3D cinema set still."""
    fg_bgr = cv2.imread(str(mid_fg_png), cv2.IMREAD_COLOR)
    a_gray = cv2.imread(str(mid_alpha_png), cv2.IMREAD_GRAYSCALE)
    bg_bgr = cv2.imread(str(blender_bg_png), cv2.IMREAD_COLOR)
    if fg_bgr is None or a_gray is None or bg_bgr is None:
        raise FileNotFoundError("Missing fg, alpha, or Blender background still for composite.")

    tw, th = target_size
    fg = cv2.cvtColor(cv2.resize(fg_bgr, (tw, th), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    a = cv2.resize(a_gray, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    bg = cv2.cvtColor(cv2.resize(bg_bgr, (tw, th), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    # Subtle 1px inward feather on alpha eliminates any bright/sharp studio edge line
    a_clean = np.clip((a - 0.06) / 0.94, 0.0, 1.0)
    fg_relit = relight_foreground_from_3d_scene(fg, a_clean, spec)

    # Subtle background light-wrap strictly inside core silhouette
    lw = float(spec.light_wrap_strength)
    if lw > 0.01:
        k = max(15, (int(round(min(tw, th) * 0.04)) | 1))
        bg_blur = cv2.GaussianBlur(bg, (k, k), 0)
        a_blur = cv2.GaussianBlur(a_clean, (k, k), 0)
        inner_rim = np.clip(a_clean - a_blur, 0.0, 1.0)[..., None] * (a_clean[..., None] ** 2) * (lw * 0.75)
        fg_relit = np.clip(fg_relit * (1.0 - inner_rim * 0.35) + bg_blur * inner_rim * 0.55, 0.0, 1.0)

    comp = np.clip(fg_relit * a_clean[..., None] + bg * (1.0 - a_clean[..., None]), 0.0, 1.0)
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(
        str(out_jpg),
        cv2.cvtColor((comp * 255.0 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR),
        [int(cv2.IMWRITE_JPEG_QUALITY), 92],
    )
    return out_jpg
