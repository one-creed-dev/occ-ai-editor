"""Headless Blender 5.3 3D Cinema Set Engine & Physically Motivated Subject Relighting (`v3.1`).

Generates real plausible parametric 3D architectural environments using Blender Python (`bpy`)
supporting BOTH Apple Silicon Metal EEVEE and Cycles GPU Ray-Tracing (with OpenImageDenoise):
  1. 3D Gothic Cathedral (Stained Glass) — true pointed lancet arches, ribbed vaults, clustered
     limestone piers, triple lancet + 12-spoke Rose stained-glass windows, oak pews, flickering
     altar candles, drifting volumetric stained-glass sunbeams & floating dust motes.
  2. 3D Brutalist Concrete Skylight Hall
  3. 3D Parisian Nocturnal Sodium Tunnel
  4. 3D Venetian Blinds Editorial Loft
  5. 3D Obsidian Volumetric Void

Full-duration continuous living-light rendering (`render_blender_3d_backdrop_video`):
  - NEVER loops a short 5-second linear dolly! Renders continuous living motion spanning 100% of
    the reel duration (`duration_s`) with smooth frame interpolation and zero loop seams.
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

BLENDER_SET_ENGINE_VERSION = "v2_blender53_3d_cathedral_continuous"

BlenderWorldType = Literal[
    "gothic_cathedral",
    "brutalist_skylight",
    "parisian_sodium_tunnel",
    "venetian_editorial_loft",
    "obsidian_volumetric_void",
]

BlenderRenderEngine = Literal["BLENDER_EEVEE", "CYCLES"]


class BlenderSetSpec(BaseModel):
    """Parametric 3D Blender scene recipe — every knob is tunable by the Unchained 3D World Critic!"""

    set_id: str
    label: str
    description: str = ""
    world_type: BlenderWorldType = "gothic_cathedral"
    render_engine: BlenderRenderEngine = "BLENDER_EEVEE"
    # Virtual 35mm cinema camera
    focal_length_mm: float = Field(default=38.0, ge=24.0, le=100.0)
    dof_fstop: float = Field(default=3.6, ge=1.2, le=11.0)
    dof_focus_distance_m: float = Field(default=9.5, ge=1.2, le=22.0)
    camera_height_m: float = Field(default=1.55, ge=1.1, le=2.4)
    camera_pitch_deg: float = Field(default=7.5, ge=-15.0, le=22.0)
    architectural_lens_shift: bool = True
    camera_dolly_m: float = Field(default=0.12, ge=0.0, le=1.8)
    # 3D Lighting & Volumetric Atmosphere
    key_energy: float = Field(default=1800.0, ge=40.0, le=8000.0)
    key_color_rgb: list[float] = Field(default_factory=lambda: [0.95, 0.78, 0.52])
    key_angle_deg: float = Field(default=-28.0, ge=-160.0, le=160.0)
    key_elevation_deg: float = Field(default=36.0, ge=5.0, le=88.0)
    rim_energy: float = Field(default=900.0, ge=0.0, le=5000.0)
    rim_color_rgb: list[float] = Field(default_factory=lambda: [0.28, 0.56, 1.0])
    stained_glass_emission: float = Field(default=7.5, ge=1.0, le=25.0)
    candle_energy: float = Field(default=160.0, ge=0.0, le=1200.0)
    fog_density: float = Field(default=0.011, ge=0.0, le=0.08)
    ambient_strength: float = Field(default=0.04, ge=0.0, le=0.45)
    # Architectural Materials
    wall_base_rgb: list[float] = Field(default_factory=lambda: [0.16, 0.15, 0.13])
    wall_roughness: float = Field(default=0.72, ge=0.08, le=0.98)
    gobo_angle_deg: float = Field(default=24.0, ge=5.0, le=75.0)
    # Continuous living-light motion (animates across 100% of reel duration, zero loop jumps!)
    sunbeam_drift_deg: float = Field(default=6.0, ge=0.0, le=20.0)
    dust_motes_enabled: bool = True
    # Physically motivated subject relighting strength (wraps 3D key/rim onto Tex's alpha matte!)
    relight_strength: float = Field(default=0.28, ge=0.0, le=0.65)
    light_wrap_strength: float = Field(default=0.22, ge=0.0, le=0.55)


CURATED_BLENDER_3D_SETS: dict[str, BlenderSetSpec] = {
    "blender_gothic_cathedral": BlenderSetSpec(
        set_id="blender_gothic_cathedral",
        label="3D Gothic Cathedral (Stained Glass)",
        description=(
            "Real Blender 3D Gothic stone cathedral nave: pointed ribbed vaults, clustered limestone piers, "
            "triple lancet & 12-spoke stained-glass Rose window casting living jewel-tone sunbeams, "
            "carved oak pews, flickering altar candles & drifting dust motes (zero loop resets)."
        ),
        world_type="gothic_cathedral",
        render_engine="BLENDER_EEVEE",
        focal_length_mm=36.0,
        dof_fstop=3.6,
        dof_focus_distance_m=10.5,
        camera_height_m=1.58,
        camera_pitch_deg=8.0,
        camera_dolly_m=0.06,
        key_energy=2600.0,
        key_color_rgb=[1.0, 0.72, 0.32],
        key_angle_deg=-24.0,
        key_elevation_deg=34.0,
        rim_energy=1450.0,
        rim_color_rgb=[0.16, 0.42, 0.98],
        stained_glass_emission=3.8,
        candle_energy=240.0,
        fog_density=0.0052,
        ambient_strength=0.018,
        wall_base_rgb=[0.105, 0.100, 0.092],
        wall_roughness=0.76,
        sunbeam_drift_deg=5.5,
        dust_motes_enabled=True,
        relight_strength=0.30,
        light_wrap_strength=0.22,
    ),
    "blender_brutalist_skylight": BlenderSetSpec(
        set_id="blender_brutalist_skylight",
        label="3D Brutalist Skylight Hall",
        description="Real Blender 3D fluted concrete gallery with continuous drifting skylight shaft & cool architectural depth.",
        world_type="brutalist_skylight",
        render_engine="BLENDER_EEVEE",
        focal_length_mm=46.0,
        dof_fstop=2.8,
        dof_focus_distance_m=3.8,
        camera_height_m=1.62,
        camera_pitch_deg=3.0,
        camera_dolly_m=0.14,
        key_energy=950.0,
        key_color_rgb=[0.84, 0.92, 1.0],
        key_angle_deg=-38.0,
        key_elevation_deg=58.0,
        rim_energy=320.0,
        rim_color_rgb=[0.52, 0.78, 1.0],
        fog_density=0.018,
        ambient_strength=0.04,
        wall_base_rgb=[0.13, 0.15, 0.18],
        wall_roughness=0.72,
        relight_strength=0.28,
        light_wrap_strength=0.22,
    ),
    "blender_parisian_tunnel": BlenderSetSpec(
        set_id="blender_parisian_tunnel",
        label="3D Parisian Sodium Tunnel",
        description="Real Blender 3D nocturnal concrete underpass with warm amber sodium lights & wet specular reflections.",
        world_type="parisian_sodium_tunnel",
        render_engine="BLENDER_EEVEE",
        focal_length_mm=46.0,
        dof_fstop=2.4,
        dof_focus_distance_m=3.5,
        camera_height_m=1.55,
        camera_pitch_deg=1.5,
        camera_dolly_m=0.18,
        key_energy=780.0,
        key_color_rgb=[1.0, 0.62, 0.24],
        key_angle_deg=28.0,
        key_elevation_deg=48.0,
        rim_energy=420.0,
        rim_color_rgb=[0.24, 0.65, 1.0],
        fog_density=0.022,
        ambient_strength=0.03,
        wall_base_rgb=[0.08, 0.10, 0.13],
        wall_roughness=0.38,
        relight_strength=0.32,
        light_wrap_strength=0.26,
    ),
    "blender_venetian_loft": BlenderSetSpec(
        set_id="blender_venetian_loft",
        label="3D Venetian Blinds Loft",
        description="Real Blender 3D Parisian plaster loft with physical 3D Venetian blind slats casting drifting golden-hour bands.",
        world_type="venetian_editorial_loft",
        render_engine="BLENDER_EEVEE",
        focal_length_mm=50.0,
        dof_fstop=3.0,
        dof_focus_distance_m=3.4,
        camera_height_m=1.60,
        camera_pitch_deg=1.0,
        camera_dolly_m=0.10,
        key_energy=1400.0,
        key_color_rgb=[1.0, 0.74, 0.42],
        key_angle_deg=-52.0,
        key_elevation_deg=26.0,
        rim_energy=180.0,
        rim_color_rgb=[0.35, 0.58, 0.76],
        fog_density=0.014,
        ambient_strength=0.05,
        wall_base_rgb=[0.24, 0.20, 0.16],
        wall_roughness=0.78,
        gobo_angle_deg=24.0,
        relight_strength=0.30,
        light_wrap_strength=0.24,
    ),
    "blender_obsidian_volumetric": BlenderSetSpec(
        set_id="blender_obsidian_volumetric",
        label="3D Obsidian Volumetric Void",
        description="Real Blender 3D high-fashion dark stage with physical overhead Fresnel spotlight cone & subtle haze.",
        world_type="obsidian_volumetric_void",
        render_engine="BLENDER_EEVEE",
        focal_length_mm=58.0,
        dof_fstop=2.4,
        dof_focus_distance_m=3.2,
        camera_height_m=1.60,
        camera_pitch_deg=4.0,
        camera_dolly_m=0.10,
        key_energy=1250.0,
        key_color_rgb=[0.90, 0.94, 1.0],
        key_angle_deg=0.0,
        key_elevation_deg=78.0,
        rim_energy=360.0,
        rim_color_rgb=[0.42, 0.66, 0.95],
        fog_density=0.028,
        ambient_strength=0.015,
        wall_base_rgb=[0.03, 0.035, 0.045],
        wall_roughness=0.55,
        relight_strength=0.26,
        light_wrap_strength=0.20,
    ),
}


def compute_architectural_lens_shift_y(
    pitch_deg: float,
    focal_length_mm: float = 36.0,
    sensor_width_mm: float = 36.0,
) -> float:
    """Convert vertical framing pitch into Blender's Y-axis tilt-shift lens shift (0 deg pitch = straight verticals!)."""
    import math

    rad = math.radians(float(pitch_deg))
    raw_shift = math.tan(rad) * (float(focal_length_mm) / max(float(sensor_width_mm), 1.0))
    return round(max(-0.32, min(0.32, raw_shift)), 4)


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
import random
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
total_frames = max(2, int(cfg["total_frames"]))
samples = int(cfg.get("samples", 24))
req_engine = str(spec.get("render_engine") or "BLENDER_EEVEE")

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.resolution_x = width
scene.render.resolution_y = height
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"
scene.frame_start = 1
scene.frame_end = total_frames

# Configure EEVEE or Cycles (Apple Silicon METAL / CUDA GPU with OpenImageDenoise!)
if req_engine == "CYCLES":
    scene.render.engine = "CYCLES"
    scene.cycles.samples = max(16, samples)
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.03
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    scene.cycles.max_bounces = 5
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 3
    scene.cycles.volume_bounces = 0
    if hasattr(scene.cycles, "volume_step_rate"):
        scene.cycles.volume_step_rate = 5.0
    if hasattr(scene.cycles, "volume_max_steps"):
        scene.cycles.volume_max_steps = 64
    scene.cycles.sample_clamp_direct = 8.0
    scene.cycles.sample_clamp_indirect = 4.0
    # Enable Apple Metal or CUDA GPU automatically if available
    gpu_ready = False
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for dev_type in ("METAL", "CUDA", "OPTIX", "HIP"):
            try:
                prefs.compute_device_type = dev_type
                prefs.get_devices()
                enabled = False
                for d in prefs.devices:
                    if d.type != "CPU":
                        d.use = True
                        enabled = True
                    else:
                        d.use = False
                if enabled:
                    scene.cycles.device = "GPU"
                    gpu_ready = True
                    break
            except Exception:
                continue
    except Exception:
        pass
    if not gpu_ready:
        scene.cycles.device = "CPU"
else:
    scene.render.engine = "BLENDER_EEVEE"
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
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
except Exception:
    try:
        scene.view_settings.view_transform = "Filmic"
    except Exception:
        pass
scene.view_settings.exposure = 0.0

# World atmosphere (for gothic_cathedral, keep volumetric fog bounded inside the nave box so Cycles stays fast & crisp!)
world_type = str(spec.get("world_type", "gothic_cathedral"))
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
w_bg.inputs["Color"].default_value = (0.012, 0.016, 0.026, 1.0)
w_bg.inputs["Strength"].default_value = float(spec.get("ambient_strength", 0.035))
nt.links.new(w_bg.outputs["Background"], w_out.inputs["Surface"])

fog_density = float(spec.get("fog_density", 0.012))
if fog_density > 0.0005 and world_type != "gothic_cathedral":
    vol = nt.nodes.new("ShaderNodeVolumeScatter")
    vol.inputs["Color"].default_value = (0.78, 0.86, 0.96, 1.0)
    vol.inputs["Density"].default_value = fog_density
    vol.inputs["Anisotropy"].default_value = 0.62
    nt.links.new(vol.outputs["Volume"], w_out.inputs["Volume"])


def make_pbr_mat(name, base_rgb, roughness=0.68, metallic=0.0, noise_scale=8.0, bump_strength=0.22):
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


def make_ashlar_stone_mat(name, base_rgb, roughness=0.72, brick_scale=3.8, bump_strength=0.32):
    """Procedural Gothic cathedral limestone blocks with recessed mortar joints & organic soot weathering."""
    mat = bpy.data.materials.new(name)
    try:
        mat.use_nodes = True
    except Exception:
        pass
    m_nt = mat.node_tree
    m_nt.nodes.clear()
    out = m_nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = m_nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = roughness

    tc = m_nt.nodes.new("ShaderNodeTexCoord")
    brick = m_nt.nodes.new("ShaderNodeTexBrick")
    brick.inputs["Scale"].default_value = brick_scale
    brick.inputs["Mortar Size"].default_value = 0.018
    brick.inputs["Mortar Smooth"].default_value = 0.25
    brick.inputs["Color1"].default_value = (base_rgb[0] * 0.78, base_rgb[1] * 0.76, base_rgb[2] * 0.72, 1.0)
    brick.inputs["Color2"].default_value = (min(1.0, base_rgb[0] * 1.25), min(1.0, base_rgb[1] * 1.22), min(1.0, base_rgb[2] * 1.15), 1.0)
    brick.inputs["Mortar"].default_value = (base_rgb[0] * 0.22, base_rgb[1] * 0.21, base_rgb[2] * 0.20, 1.0)

    noise = m_nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 6.5
    noise.inputs["Detail"].default_value = 9.0
    noise.inputs["Roughness"].default_value = 0.68

    mix_col = m_nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    mix_col.blend_type = "MULTIPLY"
    mix_col.inputs["Factor"].default_value = 0.42
    m_nt.links.new(tc.outputs["Object"], brick.inputs["Vector"])
    m_nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    m_nt.links.new(brick.outputs["Color"], mix_col.inputs["A"])
    m_nt.links.new(noise.outputs["Color"], mix_col.inputs["B"])
    m_nt.links.new(mix_col.outputs["Result"], bsdf.inputs["Base Color"])

    # Combine brick mortar depth + fine stone grain into bump
    math_b = m_nt.nodes.new("ShaderNodeMath")
    math_b.operation = "MULTIPLY_ADD"
    math_b.inputs[1].default_value = 0.65
    m_nt.links.new(brick.outputs["Fac"], math_b.inputs[0])
    m_nt.links.new(noise.outputs["Fac"], math_b.inputs[2])

    bump = m_nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = bump_strength
    bump.inputs["Distance"].default_value = 0.045
    m_nt.links.new(math_b.outputs["Value"], bump.inputs["Height"])
    m_nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    r_map = m_nt.nodes.new("ShaderNodeMapRange")
    r_map.inputs["To Min"].default_value = max(0.18, roughness - 0.22)
    r_map.inputs["To Max"].default_value = min(0.96, roughness + 0.14)
    m_nt.links.new(noise.outputs["Fac"], r_map.inputs["Value"])
    m_nt.links.new(r_map.outputs["Result"], bsdf.inputs["Roughness"])

    m_nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_stained_glass_mat(name, emission_strength=8.5, scale=7.5, palette="chartres"):
    """Authentic Gothic leaded stained glass with Voronoi jewel cells & dark opaque lead cames!"""
    mat = bpy.data.materials.new(name)
    try:
        mat.use_nodes = True
    except Exception:
        pass
    m_nt = mat.node_tree
    m_nt.nodes.clear()
    out = m_nt.nodes.new("ShaderNodeOutputMaterial")

    tc = m_nt.nodes.new("ShaderNodeTexCoord")
    # F1 Voronoi gives stained-glass mosaic pane IDs; DISTANCE_TO_EDGE gives crisp dark lead cames!
    vor_cell = m_nt.nodes.new("ShaderNodeTexVoronoi")
    vor_cell.feature = "F1"
    vor_cell.inputs["Scale"].default_value = scale
    vor_cell.inputs["Randomness"].default_value = 0.72

    vor_edge = m_nt.nodes.new("ShaderNodeTexVoronoi")
    vor_edge.feature = "DISTANCE_TO_EDGE"
    vor_edge.inputs["Scale"].default_value = scale
    vor_edge.inputs["Randomness"].default_value = 0.72

    m_nt.links.new(tc.outputs["Object"], vor_cell.inputs["Vector"])
    m_nt.links.new(tc.outputs["Object"], vor_edge.inputs["Vector"])

    # Deep rich medieval Chartres / Sainte-Chapelle jewel tones (calibrated for AgX so they stay saturated, never pastel!)
    ramp = m_nt.nodes.new("ShaderNodeValToRGB")
    cr = ramp.color_ramp
    cr.interpolation = "CONSTANT"
    if palette == "rose":
        stops = [
            (0.00, (0.010, 0.045, 0.58, 1.0)),  # Deep Chartres sapphire
            (0.28, (0.580, 0.018, 0.025, 1.0)),  # Deep blood ruby
            (0.52, (0.820, 0.360, 0.018, 1.0)),  # Antique cathedral gold
            (0.74, (0.022, 0.110, 0.68, 1.0)),  # Royal cobalt
            (0.88, (0.012, 0.280, 0.15, 1.0)),  # Deep medieval emerald
        ]
    else:
        stops = [
            (0.00, (0.010, 0.042, 0.54, 1.0)),  # Deep sapphire
            (0.32, (0.760, 0.320, 0.015, 1.0)),  # Rich amber gold
            (0.56, (0.520, 0.015, 0.028, 1.0)),  # Deep crimson ruby
            (0.76, (0.010, 0.240, 0.18, 1.0)),  # Deep teal emerald
            (0.90, (0.180, 0.035, 0.42, 1.0)),  # Cathedral amethyst violet
        ]
    cr.elements[0].position, cr.elements[0].color = stops[0]
    cr.elements[1].position, cr.elements[1].color = stops[1]
    for pos, col in stops[2:]:
        el = cr.elements.new(pos)
        el.color = col

    bw = m_nt.nodes.new("ShaderNodeRGBToBW")
    m_nt.links.new(vor_cell.outputs["Color"], bw.inputs["Color"])
    m_nt.links.new(bw.outputs["Val"], ramp.inputs["Fac"])

    # Crisp dark lead cames along every pane edge
    lead_ramp = m_nt.nodes.new("ShaderNodeValToRGB")
    lead_ramp.color_ramp.elements[0].position = 0.055
    lead_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    lead_ramp.color_ramp.elements[1].position = 0.11
    lead_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    m_nt.links.new(vor_edge.outputs["Distance"], lead_ramp.inputs["Fac"])

    # Subtle medieval hand-blown glass brightness mottling inside each pane
    g_noise = m_nt.nodes.new("ShaderNodeTexNoise")
    g_noise.inputs["Scale"].default_value = 24.0
    g_noise.inputs["Detail"].default_value = 5.0
    m_nt.links.new(tc.outputs["Object"], g_noise.inputs["Vector"])

    g_mod = m_nt.nodes.new("ShaderNodeMix")
    g_mod.data_type = "RGBA"
    g_mod.blend_type = "MULTIPLY"
    g_mod.inputs["Factor"].default_value = 0.42
    m_nt.links.new(ramp.outputs["Color"], g_mod.inputs["A"])
    m_nt.links.new(g_noise.outputs["Color"], g_mod.inputs["B"])

    em = m_nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = emission_strength
    m_nt.links.new(g_mod.outputs["Result"], em.inputs["Color"])

    lead_bsdf = m_nt.nodes.new("ShaderNodeBsdfPrincipled")
    lead_bsdf.inputs["Base Color"].default_value = (0.015, 0.015, 0.018, 1.0)
    lead_bsdf.inputs["Roughness"].default_value = 0.55
    lead_bsdf.inputs["Metallic"].default_value = 0.75

    mix_sh = m_nt.nodes.new("ShaderNodeMixShader")
    m_nt.links.new(lead_ramp.outputs["Color"], mix_sh.inputs["Fac"])
    m_nt.links.new(lead_bsdf.outputs["BSDF"], mix_sh.inputs[1])
    m_nt.links.new(em.outputs["Emission"], mix_sh.inputs[2])
    m_nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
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
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc, rotation=rot)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = scale
    obj.data.materials.append(mat)
    return obj


def add_cyl(name, loc, radius, depth, mat, verts=28, rot=(0.0, 0.0, 0.0)):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=radius, depth=depth, location=loc, rotation=rot)
    obj = bpy.context.active_object
    obj.name = name
    obj.data.materials.append(mat)
    return obj


def add_pointed_arch_rib(name, pts_3d, mat, bevel_depth=0.16):
    """Build a smooth 3D architectural Gothic pointed arch / vault rib from 3D polyline points."""
    curve_data = bpy.data.curves.new(name=name + "_Curve", type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.bevel_depth = bevel_depth
    curve_data.bevel_resolution = 4
    poly = curve_data.splines.new("POLY")
    poly.points.add(len(pts_3d) - 1)
    for i, (x, y, z) in enumerate(pts_3d):
        poly.points[i].co = (x, y, z, 1.0)
    obj = bpy.data.objects.new(name, curve_data)
    scene.collection.objects.link(obj)
    obj.data.materials.append(mat)
    return obj


def gothic_arch_points(span_half_x, y_pos, spring_z, apex_z, n_side=12):
    """True two-center Gothic pointed lancet arch curve from (-span_half_x, spring_z) -> (0, apex_z) -> (+span_half_x, spring_z)."""
    pts = []
    # Left rising arc
    for i in range(n_side + 1):
        u = i / n_side
        ang = u * (math.pi * 0.5)
        x = -span_half_x * math.cos(ang) ** 1.15
        z = spring_z + (apex_z - spring_z) * math.sin(ang) ** 0.82
        pts.append((x, y_pos, z))
    # Right descending arc
    for i in range(1, n_side + 1):
        u = i / n_side
        ang = (1.0 - u) * (math.pi * 0.5)
        x = span_half_x * math.cos(ang) ** 1.15
        z = spring_z + (apex_z - spring_z) * math.sin(ang) ** 0.82
        pts.append((x, y_pos, z))
    return pts


def add_light(name, ltype, loc, rot_deg, energy, rgb, size=1.5, spot_deg=48.0, spot_blend=0.45):
    ld = bpy.data.lights.new(name=name, type=ltype)
    ld.energy = energy
    ld.color = (rgb[0], rgb[1], rgb[2])
    if ltype == "AREA":
        ld.size = size
    elif ltype == "SPOT":
        ld.spot_size = math.radians(spot_deg)
        ld.spot_blend = spot_blend
        ld.shadow_soft_size = 0.35
    elif ltype == "POINT":
        ld.shadow_soft_size = 0.14
    lo = bpy.data.objects.new(name, ld)
    scene.collection.objects.link(lo)
    lo.location = loc
    lo.rotation_euler = tuple(math.radians(a) for a in rot_deg)
    return lo


wall_rgb = spec.get("wall_base_rgb", [0.16, 0.15, 0.13])
wall_rough = float(spec.get("wall_roughness", 0.72))
key_rgb = spec.get("key_color_rgb", [1.0, 0.78, 0.44])
rim_rgb = spec.get("rim_color_rgb", [0.24, 0.54, 1.0])
key_energy = float(spec.get("key_energy", 2200.0))
rim_energy = float(spec.get("rim_energy", 1200.0))
sun_drift_deg = float(spec.get("sunbeam_drift_deg", 5.5))

def add_pointed_lancet_pane(name, lx, y_pos, half_w, z_bot, spring_z, z_top, mat):
    """Build an exact pointed-arch stained glass mesh (zero rectangular corners poking outside the arch!)."""
    arch_pts = gothic_arch_points(half_w * 0.98, y_pos, spring_z, z_top - 0.04, n_side=12)
    verts = [(lx - half_w * 0.98, y_pos, z_bot)] + [(lx + x, y_pos, z) for (x, _, z) in arch_pts] + [(lx + half_w * 0.98, y_pos, z_bot)]
    faces = [list(range(len(verts)))]
    mesh = bpy.data.meshes.new(name + "_Mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    obj.data.materials.append(mat)
    return obj


if world_type == "gothic_cathedral":
    # =========================================================================
    # REAL ARCHITECTURAL 3D GOTHIC CATHEDRAL WITH STAINED GLASS
    # =========================================================================
    stone_wall_mat = make_ashlar_stone_mat("GothicLimestone", wall_rgb, roughness=wall_rough, brick_scale=4.2, bump_strength=0.34)
    # Smooth weathered limestone PBR (no warped brick rings!) for curved pointed arches & vault ribs
    stone_rib_mat = make_pbr_mat(
        "GothicCarvedRib",
        [wall_rgb[0] * 0.84, wall_rgb[1] * 0.81, wall_rgb[2] * 0.76],
        roughness=min(0.94, wall_rough + 0.06),
        noise_scale=11.0,
        bump_strength=0.26,
    )
    floor_mat = make_ashlar_stone_mat(
        "CathedralFlagstone",
        [wall_rgb[0] * 0.44, wall_rgb[1] * 0.43, wall_rgb[2] * 0.46],
        roughness=0.30,  # Worn limestone flagstones catching colored stained-glass reflections!
        brick_scale=8.5,
        bump_strength=0.18,
    )
    wood_pew_mat = make_pbr_mat("CarvedDarkOak", [0.065, 0.038, 0.022], roughness=0.40, noise_scale=20.0, bump_strength=0.20)
    iron_mat = make_pbr_mat("WroughtIron", [0.025, 0.025, 0.028], roughness=0.38, metallic=0.88, noise_scale=22.0, bump_strength=0.12)
    wax_mat = make_pbr_mat("BeeswaxCandle", [0.85, 0.76, 0.58], roughness=0.55, noise_scale=12.0, bump_strength=0.05)
    flame_mat = make_emissive_mat("CandleFlame", [1.0, 0.62, 0.16], strength=36.0)
    sg_em = float(spec.get("stained_glass_emission", 3.2))
    stained_lancet_mat = make_stained_glass_mat("StainedGlassLancet", emission_strength=sg_em, scale=11.5, palette="chartres")
    stained_rose_mat = make_stained_glass_mat("StainedGlassRose", emission_strength=sg_em * 1.15, scale=12.5, palette="rose")

    # 1. Nave Floor, Vaulted Ceiling Shell & Outer Side Walls
    add_box("NaveFloor", (0.0, 10.5, -0.15), (12.0, 26.0, 0.30), floor_mat)
    add_box("SideWallL", (-5.4, 10.5, 6.2), (0.6, 26.0, 14.0), stone_wall_mat)
    add_box("SideWallR", (5.4, 10.5, 6.2), (0.6, 26.0, 14.0), stone_wall_mat)
    add_box("RoofSlab", (0.0, 10.5, 13.4), (12.5, 26.0, 0.5), stone_rib_mat)

    # Rear Apse Stone Wall surrounding the Triple Lancet + Rose Stained Glass Windows (at y = 18.8m)
    # Build wall panels around the 3 lancet openings and upper rose opening so the stained glass sits IN recessed stone masonry!
    apse_y = 18.8
    add_box("ApseLowerDado", (0.0, apse_y, 0.80), (11.2, 0.75, 1.60), stone_wall_mat)
    add_box("ApseWingL", (-4.25, apse_y, 6.8), (3.1, 0.75, 13.6), stone_wall_mat)
    add_box("ApseWingR", (4.25, apse_y, 6.8), (3.1, 0.75, 13.6), stone_wall_mat)
    # Stone piers separating center lancet from left/right lancets
    add_box("ApseMullionL", (-1.08, apse_y, 4.4), (0.38, 0.80, 6.2), stone_rib_mat)
    add_box("ApseMullionR", (1.08, apse_y, 4.4), (0.38, 0.80, 6.2), stone_rib_mat)
    # Stone spandrel band between lancet tops and Rose window
    add_box("ApseSpandrelMid", (0.0, apse_y, 6.95), (6.0, 0.72, 0.55), stone_rib_mat)
    add_box("ApseTopGable", (0.0, apse_y, 12.1), (11.2, 0.75, 2.8), stone_wall_mat)
    # Dark stone backing box behind apse so no outside void leaks
    add_box("ApseBacking", (0.0, apse_y + 1.1, 6.5), (12.0, 0.3, 14.0), iron_mat)

    # 2. Hero Triple Gothic Lancet Stained Glass Windows (Center Tall + Left & Right Flanking)
    lancet_specs = [
        ("LancetCenter", 0.0, 0.88, 1.60, 6.75),
        ("LancetLeft", -1.92, 0.66, 1.60, 5.95),
        ("LancetRight", 1.92, 0.66, 1.60, 5.95),
    ]
    for lname, lx, half_w, z_bot, z_top in lancet_specs:
        mid_z = 0.5 * (z_bot + z_top)
        h_win = z_top - z_bot
        spring_z = z_bot + h_win * 0.62
        # True pointed-arch stained-glass polygon (zero rectangular corners poking outside the stone arch!)
        add_pointed_lancet_pane(lname + "_Glass", lx, apse_y + 0.16, half_w, z_bot, spring_z, z_top, stained_lancet_mat)
        # Carved Gothic pointed stone arch frame around the window
        arch_pts = [(x + lx, apse_y - 0.18, z) for (x, _, z) in gothic_arch_points(half_w, apse_y, spring_z, z_top, n_side=16)]
        add_pointed_arch_rib(lname + "_Arch", arch_pts, stone_rib_mat, bevel_depth=0.14)
        # Side stone jambs + vertical gothic mullion bar + horizontal iron saddle bars
        add_box(lname + "_JambL", (lx - half_w, apse_y - 0.14, 0.5 * (z_bot + spring_z)), (0.16, 0.36, spring_z - z_bot), stone_rib_mat)
        add_box(lname + "_JambR", (lx + half_w, apse_y - 0.14, 0.5 * (z_bot + spring_z)), (0.16, 0.36, spring_z - z_bot), stone_rib_mat)
        add_box(lname + "_CenterMullion", (lx, apse_y - 0.04, mid_z - 0.25), (0.07, 0.18, h_win * 0.84), stone_rib_mat)
        for hz in (z_bot + h_win * 0.28, z_bot + h_win * 0.55, z_bot + h_win * 0.78):
            add_box(lname + f"_Bar_{hz:.1f}", (lx, apse_y - 0.02, hz), (half_w * 1.85, 0.08, 0.05), iron_mat)

    # 3. Towering 12-Spoke Gothic Rose Window above the Lancets!
    rose_z = 9.05
    rose_r = 1.88
    add_cyl("RoseGlassDisc", (0.0, apse_y + 0.16, rose_z), rose_r * 0.98, 0.06, stained_rose_mat, verts=48, rot=(math.radians(90), 0.0, 0.0))
    # Outer carved stone ring + inner wheel hub + 12 radial Gothic tracery spokes!
    bpy.ops.mesh.primitive_torus_add(
        major_radius=rose_r,
        minor_radius=0.18,
        major_segments=48,
        minor_segments=14,
        location=(0.0, apse_y - 0.12, rose_z),
        rotation=(math.radians(90), 0.0, 0.0),
    )
    outer_ring = bpy.context.active_object
    outer_ring.name = "RoseOuterFrame"
    outer_ring.data.materials.append(stone_rib_mat)

    bpy.ops.mesh.primitive_torus_add(
        major_radius=rose_r * 0.44,
        minor_radius=0.075,
        major_segments=36,
        minor_segments=10,
        location=(0.0, apse_y - 0.06, rose_z),
        rotation=(math.radians(90), 0.0, 0.0),
    )
    inner_ring = bpy.context.active_object
    inner_ring.name = "RoseInnerRing"
    inner_ring.data.materials.append(stone_rib_mat)

    for sp_i in range(12):
        ang = sp_i * (2.0 * math.pi / 12.0)
        sx = math.cos(ang) * (rose_r * 0.50)
        sz = rose_z + math.sin(ang) * (rose_r * 0.50)
        add_box(
            f"RoseSpoke_{sp_i}",
            (sx, apse_y - 0.04, sz),
            (rose_r * 0.96, 0.12, 0.075),
            stone_rib_mat,
            rot=(0.0, -ang, 0.0),
        )

    # 4. Five Receding Gothic Nave Bays: Clustered Stone Piers + Pointed Transverse Arches + Diagonal Vault Ribs!
    bay_ys = [2.8, 6.2, 9.6, 13.0, 16.4]
    pier_x = 3.25
    spring_h = 5.8
    vault_apex = 11.4
    for b_idx, by in enumerate(bay_ys):
        for side_s, sx in (("L", -pier_x), ("R", pier_x)):
            # Octagonal carved stone plinth base + main cylindrical stone pier + 4 clustered colonnettes + capital
            add_cyl(f"Plinth_{b_idx}_{side_s}", (sx, by, 0.42), 0.62, 0.84, stone_rib_mat, verts=8)
            add_cyl(f"MainPier_{b_idx}_{side_s}", (sx, by, 3.2), 0.36, 5.6, stone_wall_mat, verts=20)
            for dx, dy in ((0.30, 0.0), (-0.30, 0.0), (0.0, 0.30), (0.0, -0.30)):
                add_cyl(f"Shaft_{b_idx}_{side_s}_{dx:.1f}_{dy:.1f}", (sx + dx, by + dy, 3.3), 0.12, 5.8, stone_rib_mat, verts=12)
            add_cyl(f"Capital_{b_idx}_{side_s}", (sx, by, 6.0), 0.52, 0.36, stone_rib_mat, verts=12)
            # Upper wall pier rising to vault springing
            add_box(f"ClerestoryPier_{b_idx}_{side_s}", (sx * 1.15, by, 8.2), (0.55, 0.55, 5.2), stone_wall_mat)

        # Soaring Gothic pointed transverse arch spanning across the nave overhead!
        t_pts = gothic_arch_points(pier_x, by, spring_h, vault_apex, n_side=14)
        add_pointed_arch_rib(f"TransverseArch_{b_idx}", t_pts, stone_rib_mat, bevel_depth=0.19)

        # Diagonal groin vault ribs & longitudinal side aisle arches connecting this bay to the next bay!
        if b_idx < len(bay_ys) - 1:
            ny = bay_ys[b_idx + 1]
            mid_y = 0.5 * (by + ny)
            # Cross-diagonal ribs meeting at the high vault boss (0, mid_y, vault_apex + 0.25)
            d1_pts = []
            d2_pts = []
            for k in range(15):
                u = k / 14.0
                ang = u * math.pi
                z_v = spring_h + (vault_apex + 0.25 - spring_h) * (math.sin(ang) ** 0.78)
                x1 = -pier_x + (2.0 * pier_x) * u
                y1 = by + (ny - by) * u
                d1_pts.append((x1, y1, z_v))
                x2 = pier_x - (2.0 * pier_x) * u
                d2_pts.append((x2, y1, z_v))
            add_pointed_arch_rib(f"DiagRibA_{b_idx}", d1_pts, stone_rib_mat, bevel_depth=0.11)
            add_pointed_arch_rib(f"DiagRibB_{b_idx}", d2_pts, stone_rib_mat, bevel_depth=0.11)
            # Side aisle pointed arcade arches along left & right walls
            for side_s, sx in (("L", -pier_x), ("R", pier_x)):
                a_pts = []
                for k in range(13):
                    u = k / 12.0
                    ang = u * math.pi
                    yy = by + (ny - by) * u
                    zz = 3.8 + 2.4 * (math.sin(ang) ** 0.78)
                    a_pts.append((sx, yy, zz))
                add_pointed_arch_rib(f"SideArcade_{b_idx}_{side_s}", a_pts, stone_rib_mat, bevel_depth=0.13)

    # 5. Dark Carved Oak Pews Flanking the Stone Center Aisle
    for p_idx in range(7):
        py = 4.0 + p_idx * 1.45
        for side_s, px in (("L", -2.05), ("R", 2.05)):
            # Seat bench + slanted backrest + carved vertical pew end posts
            add_box(f"PewSeat_{p_idx}_{side_s}", (px, py, 0.48), (1.75, 0.44, 0.08), wood_pew_mat)
            add_box(f"PewBack_{p_idx}_{side_s}", (px, py - 0.20, 0.86), (1.75, 0.08, 0.68), wood_pew_mat, rot=(math.radians(-8), 0.0, 0.0))
            add_box(f"PewEndIn_{p_idx}_{side_s}", (px + (0.86 if side_s == "L" else -0.86), py - 0.05, 0.56), (0.09, 0.56, 1.12), wood_pew_mat)

    # Altar steps in front of the stained glass
    add_box("AltarStep1", (0.0, 15.8, 0.12), (5.8, 4.6, 0.24), stone_rib_mat)
    add_box("AltarStep2", (0.0, 16.4, 0.34), (4.6, 3.4, 0.22), stone_rib_mat)
    add_box("StoneAltar", (0.0, 16.2, 0.96), (2.2, 0.88, 1.05), stone_wall_mat)

    # 6. Wrought-Iron Candelabras + Continuously Flickering Warm Altar Candles!
    candle_energy = float(spec.get("candle_energy", 185.0))
    candle_lights = []
    candelabra_coords = [
        (-1.45, 14.8, 1.35),
        (1.45, 14.8, 1.35),
        (-2.55, 7.6, 1.25),
        (2.55, 7.6, 1.25),
    ]
    for ci, (cx, cy, cz) in enumerate(candelabra_coords):
        add_cyl(f"CandStand_{ci}", (cx, cy, cz * 0.5), 0.04, cz, iron_mat, verts=12)
        add_cyl(f"CandBase_{ci}", (cx, cy, 0.06), 0.22, 0.12, iron_mat, verts=12)
        add_cyl(f"CandTray_{ci}", (cx, cy, cz), 0.24, 0.04, iron_mat, verts=16)
        for ox, oy, ch in ((0.0, 0.0, 0.28), (-0.11, 0.06, 0.20), (0.11, -0.05, 0.22)):
            add_cyl(f"Wax_{ci}_{ox:.2f}", (cx + ox, cy + oy, cz + ch * 0.5), 0.032, ch, wax_mat, verts=10)
            bpy.ops.mesh.primitive_uv_sphere_add(segments=10, ring_count=8, radius=0.036, location=(cx + ox, cy + oy, cz + ch + 0.04))
            fl = bpy.context.active_object
            fl.name = f"Flame_{ci}_{ox:.2f}"
            fl.scale = (0.65, 0.65, 1.65)
            fl.data.materials.append(flame_mat)
        cl = add_light(
            f"CandleGlow_{ci}",
            "POINT",
            (cx, cy, cz + 0.36),
            (0, 0, 0),
            candle_energy * (1.0 if cy > 10.0 else 0.72),
            [1.0, 0.58, 0.18],
        )
        candle_lights.append((ci, cl, cl.data.energy))

    # 7. Bounded Volumetric Cathedral Air Box (so stained-glass god rays cut cleanly through dust without milky washout!)
    if fog_density > 0.0005:
        vol_mat = bpy.data.materials.new("CathedralAirVolume")
        try:
            vol_mat.use_nodes = True
        except Exception:
            pass
        vnt = vol_mat.node_tree
        vnt.nodes.clear()
        v_out = vnt.nodes.new("ShaderNodeOutputMaterial")
        v_sc = vnt.nodes.new("ShaderNodeVolumeScatter")
        v_sc.inputs["Color"].default_value = (0.85, 0.88, 0.98, 1.0)
        v_sc.inputs["Density"].default_value = fog_density
        v_sc.inputs["Anisotropy"].default_value = 0.68
        vnt.links.new(v_sc.outputs["Volume"], v_out.inputs["Volume"])
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 10.5, 6.2))
        vbox = bpy.context.active_object
        vbox.name = "CathedralVolumetricAir"
        vbox.scale = (10.4, 21.5, 12.6)
        vbox.data.materials.append(vol_mat)

    # 8. Colored Volumetric Stained-Glass Sunbeams (continuously drifting slowly across total_frames!)
    # Primary golden-amber beam slicing diagonally from Rose/Center Lancet across the nave
    sun_gold = add_light(
        "StainedGlassGoldBeam",
        "SPOT",
        (-0.8, 17.8, 8.8),
        (56.0, 0.0, 170.0),
        key_energy * 2.2,
        key_rgb,
        spot_deg=34.0,
        spot_blend=0.45,
    )
    # Secondary sapphire-blue beam from the upper left lancet/rose casting rich cool cathedral contrast
    sun_blue = add_light(
        "StainedGlassBlueBeam",
        "SPOT",
        (1.6, 17.6, 7.6),
        (60.0, 0.0, 192.0),
        rim_energy * 2.0,
        rim_rgb,
        spot_deg=42.0,
        spot_blend=0.55,
    )
    # Restrained chiaroscuro cathedral bounce fill (never milky haze — keeps deep dramatic Gothic stone shadows!)
    add_light("VaultSculptLight", "AREA", (0.0, 9.5, 5.2), (175.0, 0.0, 0.0), 175.0, [0.42, 0.56, 0.88], size=5.0)
    add_light("StainedGlassNaveBounce", "AREA", (0.0, 17.4, 4.4), (84.0, 0.0, 180.0), 115.0, [0.68, 0.42, 0.82], size=4.2)
    add_light("PewWarmBounceL", "AREA", (-2.2, 9.5, 2.0), (65.0, 0.0, -45.0), 85.0, [1.0, 0.62, 0.24], size=2.8)
    add_light("PewWarmBounceR", "AREA", (2.2, 9.5, 2.0), (65.0, 0.0, 45.0), 85.0, [0.28, 0.50, 0.96], size=2.8)

    # Animate slow continuous stained-glass sunbeam drift + gentle organic candle flicker across ALL frames (ZERO loop jumps!)
    sun_gold.rotation_euler = (math.radians(56.0), 0.0, math.radians(170.0 - sun_drift_deg * 0.5))
    sun_gold.keyframe_insert(data_path="rotation_euler", frame=1)
    sun_gold.rotation_euler = (math.radians(59.0), 0.0, math.radians(170.0 + sun_drift_deg * 0.5))
    sun_gold.keyframe_insert(data_path="rotation_euler", frame=total_frames)

    sun_blue.rotation_euler = (math.radians(60.0), 0.0, math.radians(192.0 + sun_drift_deg * 0.4))
    sun_blue.keyframe_insert(data_path="rotation_euler", frame=1)
    sun_blue.rotation_euler = (math.radians(57.5), 0.0, math.radians(192.0 - sun_drift_deg * 0.4))
    sun_blue.keyframe_insert(data_path="rotation_euler", frame=total_frames)

    # Smooth multi-harmonic candle flicker keyframes spanning total_frames
    step_c = max(2, total_frames // 24)
    for f in range(1, total_frames + 1, step_c):
        u = f / float(total_frames)
        for ci, cl, base_e in candle_lights:
            flicker = 1.0 + 0.14 * math.sin(u * 2.0 * math.pi * (5.0 + ci) + ci * 1.3) + 0.07 * math.sin(u * 2.0 * math.pi * 11.0 + ci)
            cl.data.energy = base_e * flicker
            cl.data.keyframe_insert(data_path="energy", frame=f)

    # 9. Delicate Microscopic Cathedral Dust Motes (warm amber, tiny radius — never snow polka-dots!)
    if bool(spec.get("dust_motes_enabled", True)):
        rng = random.Random(42)
        mote_mat = make_emissive_mat("DustMoteGold", [1.0, 0.82, 0.52], strength=2.6)
        for mi in range(28):
            mx0 = rng.uniform(-1.8, 1.8)
            my0 = rng.uniform(7.5, 16.5)
            mz0 = rng.uniform(2.0, 6.2)
            rad = rng.uniform(0.0032, 0.0068)
            bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=rad, location=(mx0, my0, mz0))
            mote = bpy.context.active_object
            mote.name = f"DustMote_{mi}"
            mote.data.materials.append(mote_mat)
            mote.keyframe_insert(data_path="location", frame=1)
            mote.location = (
                mx0 + rng.uniform(-0.28, 0.28),
                my0 + rng.uniform(-0.20, 0.20),
                mz0 + rng.uniform(0.28, 0.72),
            )
            mote.keyframe_insert(data_path="location", frame=total_frames)

else:
    # Legacy curated 3D worlds (Brutalist, Parisian Tunnel, Venetian Loft, Obsidian Void)
    wall_mat = make_pbr_mat("WallMat", wall_rgb, roughness=wall_rough, noise_scale=7.5, bump_strength=0.28)
    floor_mat = make_pbr_mat(
        "FloorMat",
        [wall_rgb[0] * 0.55, wall_rgb[1] * 0.55, wall_rgb[2] * 0.60],
        roughness=max(0.14, wall_rough - 0.35),
        noise_scale=11.0,
        bump_strength=0.14,
    )
    if world_type == "brutalist_skylight":
        add_box("Floor", (0.0, 6.0, -0.1), (14.0, 18.0, 0.2), floor_mat)
        add_box("BackWall", (0.0, 12.0, 4.5), (14.0, 0.4, 10.0), wall_mat)
        add_box("LeftWall", (-4.8, 6.0, 4.5), (0.4, 18.0, 10.0), wall_mat)
        add_box("RightWall", (4.8, 6.0, 4.5), (0.4, 18.0, 10.0), wall_mat)
        add_box("CeilingL", (-2.6, 6.0, 8.2), (4.8, 18.0, 0.4), wall_mat)
        add_box("CeilingR", (3.2, 6.0, 8.2), (4.2, 18.0, 0.4), wall_mat)
        for i in range(6):
            y = 2.8 + i * 1.75
            add_cyl(f"ColL_{i}", (-3.5, y, 4.0), 0.36, 8.4, wall_mat, verts=20)
            add_cyl(f"ColR_{i}", (3.5, y, 4.0), 0.36, 8.4, wall_mat, verts=20)
        add_box("BackRib1", (-1.6, 11.4, 4.2), (0.55, 0.85, 8.8), wall_mat)
        add_box("BackRib2", (1.6, 11.4, 4.2), (0.55, 0.85, 8.8), wall_mat)
        add_light("SkylightSpot", "SPOT", (-1.2, 7.2, 9.5), (18.0, -14.0, 0.0), key_energy * 2.4, key_rgb, spot_deg=44.0, spot_blend=0.55)
        add_light("CoolRim", "AREA", (2.8, 9.2, 3.6), (78.0, 0.0, 138.0), rim_energy * 1.4, rim_rgb, size=2.4)
    elif world_type == "parisian_sodium_tunnel":
        add_box("WetFloor", (0.0, 8.0, -0.1), (10.0, 22.0, 0.2), floor_mat)
        add_box("WallL", (-3.4, 8.0, 3.5), (0.4, 22.0, 7.5), wall_mat)
        add_box("WallR", (3.4, 8.0, 3.5), (0.4, 22.0, 7.5), wall_mat)
        add_box("Roof", (0.0, 8.0, 6.6), (7.6, 22.0, 0.4), wall_mat)
        add_box("TunnelEnd", (0.0, 18.5, 3.3), (8.0, 0.4, 7.0), wall_mat)
        sodium_mat = make_emissive_mat("SodiumLamp", key_rgb, strength=28.0)
        cyan_mat = make_emissive_mat("CyanAccent", rim_rgb, strength=18.0)
        for i in range(6):
            y = 3.2 + i * 2.6
            add_box(f"ArchL_{i}", (-3.05, y, 3.3), (0.35, 0.45, 6.6), wall_mat)
            add_box(f"ArchR_{i}", (3.05, y, 3.3), (0.35, 0.45, 6.6), wall_mat)
            add_box(f"Beam_{i}", (0.0, y, 6.25), (6.5, 0.45, 0.42), wall_mat)
            add_box(f"Lamp_{i}", (-0.8 if i % 2 == 0 else 0.9, y + 0.6, 5.95), (0.95, 0.22, 0.08), sodium_mat)
            if i >= 1:
                add_light(f"SodiumPt_{i}", "POINT", (-0.8 if i % 2 == 0 else 0.9, y + 0.6, 5.45), (0, 0, 0), key_energy * 0.45, key_rgb)
        for i in range(4):
            y = 4.6 + i * 3.4
            bpy.ops.mesh.primitive_uv_sphere_add(radius=0.14, location=(-2.75 if i % 2 == 0 else 2.75, y, 2.25))
            orb = bpy.context.active_object
            orb.data.materials.append(cyan_mat)
        add_light("TunnelRimCyan", "SPOT", (0.0, 16.5, 3.4), (88.0, 0.0, 180.0), rim_energy * 3.2, rim_rgb, spot_deg=65.0, spot_blend=0.7)
    elif world_type == "venetian_editorial_loft":
        add_box("Floor", (0.0, 5.5, -0.1), (12.0, 14.0, 0.2), floor_mat)
        add_box("PlasterBackWall", (0.0, 7.6, 3.8), (12.0, 0.4, 8.0), wall_mat)
        add_box("PlasterRight", (4.4, 5.0, 3.8), (0.4, 14.0, 8.0), wall_mat)
        add_box("Ceiling", (0.0, 5.5, 7.4), (12.0, 14.0, 0.3), wall_mat)
        slat_mat = make_pbr_mat("BlindSlat", [0.02, 0.02, 0.02], roughness=0.5, noise_scale=4.0, bump_strength=0.05)
        diag_rad = math.radians(float(spec.get("gobo_angle_deg", 24.0)))
        for idx in range(18):
            z = 0.2 + idx * 0.36
            add_box(f"Slat_{idx}", (-2.8, 4.4, z), (0.14, 7.2, 0.14), slat_mat, rot=(diag_rad, 0.0, 0.0))
        add_light("GoldenSunGobo", "SPOT", (-6.2, 3.2, 5.2), (68.0, 0.0, -76.0), key_energy * 3.2, key_rgb, spot_deg=54.0, spot_blend=0.22)
        add_light("CoolAmbientFill", "AREA", (3.2, 3.5, 2.8), (82.0, 0.0, 115.0), rim_energy * 1.1, rim_rgb, size=3.5)
    else:
        add_box("ObsidianFloor", (0.0, 5.5, -0.1), (14.0, 16.0, 0.2), floor_mat)
        add_box("ObsidianBack", (0.0, 10.5, 4.5), (14.0, 0.4, 10.0), wall_mat)
        add_light("OverheadFresnel", "SPOT", (0.0, 5.4, 8.6), (10.0, 0.0, 0.0), key_energy * 2.8, key_rgb, spot_deg=26.0, spot_blend=0.55)
        add_light("BackEdgeBlue", "SPOT", (0.0, 9.2, 4.6), (72.0, 0.0, 180.0), rim_energy * 1.8, rim_rgb, spot_deg=48.0, spot_blend=0.65)

# Virtual 35mm Cinema Camera with single continuous full-duration subtle breathing drift (ZERO loop resets!)
cam_data = bpy.data.cameras.new("OCC_CinemaCam")
cam_data.lens = float(spec.get("focal_length_mm", 38.0))
cam_data.sensor_width = 36.0
cam_data.dof.use_dof = True
cam_data.dof.focus_distance = float(spec.get("dof_focus_distance_m", 10.0))
cam_data.dof.aperture_fstop = float(spec.get("dof_fstop", 3.6))

cam_obj = bpy.data.objects.new("OCC_CinemaCam", cam_data)
scene.collection.objects.link(cam_obj)
scene.camera = cam_obj

cam_z = float(spec.get("camera_height_m", 1.58))
requested_pitch_deg = float(spec.get("camera_pitch_deg", 7.5))
use_arch_shift = bool(spec.get("architectural_lens_shift", True))
if use_arch_shift:
    # Architectural tilt-shift constraint: lock pitch to exact 0 deg (90 deg Euler) and frame upward via shift_y!
    pitch = math.radians(90.0)
    cam_data.shift_y = max(
        -0.32,
        min(0.32, math.tan(math.radians(requested_pitch_deg)) * (cam_data.lens / max(cam_data.sensor_width, 1.0))),
    )
else:
    pitch = math.radians(90.0 + requested_pitch_deg)
dolly = float(spec.get("camera_dolly_m", 0.08))

# Single monotonic full-reel breathing push (linear interpolation across 100% of frames, zero sudden jumps)
cam_obj.location = (0.0, 0.0, cam_z)
cam_obj.rotation_euler = (pitch, 0.0, 0.0)
cam_obj.keyframe_insert(data_path="location", frame=1)
cam_obj.keyframe_insert(data_path="rotation_euler", frame=1)

cam_obj.location = (0.0, dolly, cam_z + 0.015)
cam_obj.rotation_euler = (pitch, 0.0, 0.0)
cam_obj.keyframe_insert(data_path="location", frame=total_frames)
cam_obj.keyframe_insert(data_path="rotation_euler", frame=total_frames)

os.makedirs(out_dir, exist_ok=True)
for idx, fnum in enumerate(frame_indices):
    scene.frame_set(int(fnum))
    scene.render.filepath = os.path.join(out_dir, f"frame_{idx:04d}.png")
    bpy.ops.render.render(write_still=True)

print("BLENDER_RENDER_DONE:", len(frame_indices), "engine=", scene.render.engine)
'''


def render_blender_3d_frames(
    *,
    spec: BlenderSetSpec,
    output_dir: Path,
    width: int = 720,
    height: int = 1280,
    frame_indices: list[int] | None = None,
    total_frames: int = 120,
    samples: int = 24,
    timeout_s: int = 360,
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
    duration_s: float = 30.0,
    width: int = 720,
    height: int = 1280,
    render_fps: float | None = None,
    target_fps: float = 25.0,
    samples: int = 24,
) -> Path:
    """Render a continuous FULL-DURATION 3D living-light backdrop video (ZERO loop resets!).

    Spans 100% of `duration_s` in a single monotonic pass (no `-stream_loop`, no short 5s
    restarts!) and smoothly frame-blends to exact `target_fps` so stained-glass light shafts,
    flickering altar candles, and dust motes glide seamlessly across the entire reel.
    """
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    dur = max(3.0, float(duration_s))
    # Choose dense continuous keyframes covering 100% of dur (Cycles ~2.0 fps keyframes -> butter-smooth slow light blend; EEVEE ~3.0 fps)
    kf_fps = render_fps if render_fps is not None else (2.0 if spec.render_engine == "CYCLES" else 3.0)
    n_keyframes = max(24, min(120, int(round(dur * kf_fps))))
    actual_in_fps = n_keyframes / dur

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
            timeout_s=900,
        )
        # Smooth continuous frame-blend interpolation across the FULL reel duration — ZERO loop restarts!
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-framerate",
                f"{actual_in_fps:.4f}",
                "-i",
                str(frames_dir / "frame_%04d.png"),
                "-vf",
                f"minterpolate=fps={target_fps:.3f}:mi_mode=blend,format=yuv420p",
                "-t",
                f"{dur:.3f}",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "17",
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
    """Physically motivated directional subject relighting matching Blender's 3D key & rim lights.

    Uses inward-eroded multiplicative luminance wrapping (strictly inside solid foreground pixels,
    NEVER additive screen on semi-transparent fringe) so zero white cutout halo can appear!
    """
    strength = float(spec.relight_strength)
    if strength <= 0.005:
        return fg_rgb_01

    h, w = alpha_01.shape
    a_u8 = np.clip(alpha_01 * 255.0, 0, 255).astype(np.uint8)
    k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    solid_inner = cv2.erode((a_u8 > 235).astype(np.uint8) * 255, k_in)
    solid_soft = cv2.GaussianBlur(solid_inner.astype(np.float32) / 255.0, (11, 11), 0)

    gx = cv2.Sobel(solid_soft, cv2.CV_32F, 1, 0, ksize=5)
    gy = cv2.Sobel(solid_soft, cv2.CV_32F, 0, 1, ksize=5)
    mag = np.sqrt(gx * gx + gy * gy) + 1e-6
    nx = -gx / mag
    ny = -gy / mag
    rim_band = np.clip(mag * 1.4, 0.0, 1.0) * solid_soft

    key_az = math.radians(float(spec.key_angle_deg))
    lx = math.sin(key_az)
    ly = -math.sin(math.radians(float(spec.key_elevation_deg)))
    key_dot = np.clip(nx * lx + ny * ly, 0.0, 1.0)
    rim_dot = np.clip(nx * (-lx) + ny * (-ly * 0.6), 0.0, 1.0)

    key_col = np.array(spec.key_color_rgb, dtype=np.float32).reshape(1, 1, 3)
    rim_col = np.array(spec.rim_color_rgb, dtype=np.float32).reshape(1, 1, 3)

    # Multiplicative directional wrap keeps black jacket folds grounded & eliminates white border halos
    key_gain = (key_dot * rim_band * strength * 0.68)[..., None] * key_col
    rim_gain = (rim_dot * rim_band * strength * 0.45)[..., None] * rim_col

    # Subtle ambient color cast on solid interior so Tex sits naturally inside the 3D cathedral atmosphere
    ambient_tint = (0.58 * key_col + 0.42 * rim_col)
    ambient_mix = (solid_soft * strength * 0.14)[..., None]

    out = fg_rgb_01 * (1.0 + key_gain + rim_gain)
    out = out * (1.0 - ambient_mix) + (fg_rgb_01 * ambient_tint) * ambient_mix
    return np.clip(out, 0.0, 1.0)


def composite_tex_on_blender_3d_still(
    *,
    mid_fg_png: Path,
    mid_alpha_png: Path,
    blender_bg_png: Path | None = None,
    blender_bg_path: Path | None = None,
    spec: BlenderSetSpec,
    out_jpg: Path,
    target_size: tuple[int, int] = (405, 720),
) -> Path:
    """Composite despilled Tex onto a Blender 3D set with directional 3D relighting & edge light-wrap."""
    bg_file = blender_bg_png or blender_bg_path
    if bg_file is None:
        raise FileNotFoundError("Either blender_bg_png or blender_bg_path must be supplied.")
    fg_bgr = cv2.imread(str(mid_fg_png), cv2.IMREAD_COLOR)
    a_gray = cv2.imread(str(mid_alpha_png), cv2.IMREAD_GRAYSCALE)
    bg_bgr = cv2.imread(str(bg_file), cv2.IMREAD_COLOR)
    if fg_bgr is None or a_gray is None or bg_bgr is None:
        raise FileNotFoundError("Missing foreground, alpha, or Blender 3D still image for compositing.")

    tw, th = target_size
    fg_rgb = cv2.cvtColor(cv2.resize(fg_bgr, (tw, th), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    bg_rgb = cv2.cvtColor(cv2.resize(bg_bgr, (tw, th), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    alpha = cv2.resize(a_gray, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

    # Apply physically motivated directional relighting matching Blender's 3D lights
    fg_relit = relight_foreground_from_3d_scene(fg_rgb, alpha, spec)

    # Subtle inward-only ambient light-wrap from the actual 3D background pixels
    lw = float(spec.light_wrap_strength)
    if lw > 0.01:
        bg_blur = cv2.GaussianBlur(bg_rgb, (31, 31), 0)
        a_u8 = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
        eroded = cv2.erode(a_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))).astype(np.float32) / 255.0
        inner_rim = np.clip(alpha - eroded, 0.0, 1.0) * (alpha > 0.72).astype(np.float32)
        fg_relit = np.clip(fg_relit * (1.0 + inner_rim[..., None] * bg_blur * lw * 0.85), 0.0, 1.0)

    a3 = alpha[..., None]
    comp = fg_relit * a3 + bg_rgb * (1.0 - a3)
    out_u8 = np.clip(comp * 255.0 + 0.5, 0, 255).astype(np.uint8)
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_jpg), cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return out_jpg
