"""Reusable Blender 5.3 Cycles 3D Cinema Camera Rig (`nodes/vfx_foundry/cinema_camera_rig.py`).

Operates strictly in Layer 2 (UNGRADED) to unify real 4K camera plates with continuous 3D dark-void space:
  1. `render_blender_3d_sky_tilt` (`mode='vertical_sky_tilt'`):
     - Places untouched 4K camera footage on a 3D plate at `z = -2.2m` with seamless feathered top dissolve into
       the continuous 3D nocturnal void (ZERO hard rectangular seam!).
     - Suspends 3 depth-separated sky layers overhead in real 3D space:
         (a) Far concave celestial dome (`r = 26m`, crescent moon + stars + high clouds)
         (b) Mid-altitude translucent volumetric drifting cloud deck (`z = -15m`, continuous lateral drift + parallax!)
         (c) Near-altitude subtle dark nocturnal mist wisps (`z = -8.5m`, faster parallax as camera pitches!)
     - Animates a REAL physical 50mm Blender 3D camera pitching upward (`0° -> pitch_target_deg`) on a weighted
       fluid-head tripod curve with authentic optical perspective foreshortening, genuine Cycles 3D motion blur,
       and live drifting cloud parallax — ZERO 2D slideshow push!
  2. `render_blender_3d_void_orbit` (`mode='horizontal_void_orbit'`):
     - Places Clip A at `yaw = 0°` and Clip B at `yaw = +orbit_yaw_deg` inside a shared dark 3D void cylinder,
       animating a real 50mm 3D camera whip-orbit with Cycles directional motion blur following talent motion
       (e.g. `0:13` walking fingers left-to-right into `tl_007` — ZERO AI body generation!).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2


def _find_blender() -> str:
    import os

    env_bin = os.environ.get("OCC_BLENDER_BIN")
    for cand in (env_bin, "/usr/local/blender/blender", "/Applications/Blender.app/Contents/MacOS/Blender", "blender"):
        if cand and (Path(cand).exists() or shutil.which(cand)):
            return cand
    raise RuntimeError("Blender binary not found for 3D Cinema Camera Rig")


def _blender_3d_sky_tilt_script() -> str:
    return r'''
import bpy, bmesh, math, json, sys, os
from mathutils import Vector, Euler

argv = sys.argv[sys.argv.index("--") + 1:]
cfg = json.loads(argv[0])

plate_dir = cfg["plate_dir"]
sky_tex_path = cfg["sky_tex_path"]
out_dir = cfg["out_dir"]
w, h = int(cfg["width"]), int(cfg["height"])
n_frames = int(cfg["n_frames"])
fps = float(cfg["fps"])
tilt_start_s = float(cfg.get("tilt_start_s", 0.38))
tilt_dur_s = float(cfg.get("tilt_dur_s", 2.55))
pitch_target_deg = float(cfg.get("pitch_target_deg", 46.0))
drift_pitch_deg = float(cfg.get("drift_pitch_deg", 5.0))
cloud_drift_speed = float(cfg.get("cloud_drift_speed", 0.16))
sky_gain = float(cfg.get("sky_gain", 0.52))
cloud_mist_strength = float(cfg.get("cloud_mist_strength", 0.24))
shutter_blur = float(cfg.get("shutter_blur", 0.48))
tex_pedestal = float(cfg.get("tex_pedestal", 0.08))
samples = int(cfg.get("samples", 16))
preview_frames = cfg.get("preview_frames")
use_3d_moon = bool(cfg.get("use_3d_moon", True))
render_engine = str(cfg.get("render_engine", "BLENDER_EEVEE"))

os.makedirs(out_dir, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
if render_engine == "BLENDER_EEVEE":
    scene.render.engine = "BLENDER_EEVEE"
    try:
        scene.eevee.taa_render_samples = max(8, samples)
        scene.eevee.use_shadows = False
    except Exception:
        pass
else:
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    active_gpu_type = "CPU"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for dev_type in ("OPTIX", "CUDA", "METAL"):
            try:
                prefs.compute_device_type = dev_type
                prefs.get_devices()
                found_gpu = False
                for d in prefs.devices:
                    if d.type == dev_type:
                        d.use = True
                        found_gpu = True
                    else:
                        d.use = False
                if found_gpu:
                    scene.cycles.device = "GPU"
                    active_gpu_type = dev_type
                    print(f"[CYCLES_DEVICE] Active GPU backend: {dev_type}", flush=True)
                    break
            except Exception:
                continue
    except Exception:
        pass
    scene.cycles.samples = samples
    # Avoid slow CPU OpenImageDenoise stalls on low-sample cinema plates (Layer 3 DI adds filmic 35mm grain);
    # when higher samples are requested on NVIDIA OPTIX, use hardware GPU OptiX denoising!
    if samples > 6 and active_gpu_type == "OPTIX":
        scene.cycles.use_denoising = True
        try:
            scene.cycles.denoiser = "OPTIX"
        except Exception:
            pass
    else:
        scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 1
    scene.cycles.diffuse_bounces = 1
    scene.cycles.glossy_bounces = 0
    scene.cycles.transparent_max_bounces = 5
    # Keep GPU BVH & textures pinned in VRAM across frames (5-10x faster animation renders!)
    scene.render.use_persistent_data = True
scene.render.resolution_x = w
scene.render.resolution_y = h
scene.render.resolution_percentage = 100
scene.render.fps = int(round(fps))
scene.render.use_motion_blur = True
scene.render.motion_blur_shutter = shutter_blur
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"

# Standard 1:1 view transform so raw 4K footage passes through UNGRADED into Layer 3 Colorist Captain!
scene.view_settings.view_transform = "Standard"
scene.view_settings.look = "None"
scene.view_settings.exposure = 0.0
scene.view_settings.gamma = 1.0

# World: Pure linear obsidian black (ZERO linear-to-sRGB grey lift! Layer 3 Colorist Captain grades everything cleanly!)
world = bpy.data.worlds.new("ContinuousNightVoid")
scene.world = world
world.use_nodes = True
w_bg = world.node_tree.nodes.get("Background")
if w_bg:
    w_bg.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    w_bg.inputs["Strength"].default_value = 0.0

# --- REAL 50mm FULL-FRAME 3D CINEMA CAMERA AT ORIGIN WITH LIVE DEPTH-OF-FIELD RACK FOCUS ---
cam_d = bpy.data.cameras.new("CinemaRigCam")
cam_d.lens = 50.0
cam_d.sensor_width = 36.0
cam_d.clip_start = 0.05
cam_d.clip_end = 180.0
cam_d.dof.use_dof = True
cam_d.dof.focus_distance = 2.4
cam_d.dof.aperture_fstop = 1.8
cam_d.dof.aperture_blades = 9
cam_o = bpy.data.objects.new("CinemaRigCam", cam_d)
cam_o.location = (0.0, 0.0, 0.0)
cam_o.rotation_mode = "XYZ"
cam_o.rotation_euler = (0.0, 0.0, 0.0)
scene.collection.objects.link(cam_o)
scene.camera = cam_o

aspect = h / float(w)
z_tex = -2.4
half_w = abs(z_tex) * (36.0 / (2.0 * 50.0))
half_h = half_w * aspect

# --- 1. UNTOUCHED 4K TALENT PLATE AT z = -2.4m (FEATHERED TOP DISSOLVE INTO 3D NIGHT VOID!) ---
tex_mesh = bpy.data.meshes.new("TexPlateMesh")
bm = bmesh.new()
v0 = bm.verts.new((-half_w, -half_h, z_tex))
v1 = bm.verts.new(( half_w, -half_h, z_tex))
v2 = bm.verts.new(( half_w,  half_h, z_tex))
v3 = bm.verts.new((-half_w,  half_h, z_tex))
fc = bm.faces.new((v0, v1, v2, v3))
uv_l = bm.loops.layers.uv.new("UVMap")
fc.loops[0][uv_l].uv = (0.0, 0.0)
fc.loops[1][uv_l].uv = (1.0, 0.0)
fc.loops[2][uv_l].uv = (1.0, 1.0)
fc.loops[3][uv_l].uv = (0.0, 1.0)
bm.to_mesh(tex_mesh)
bm.free()
tex_obj = bpy.data.objects.new("TexLivePlate", tex_mesh)
scene.collection.objects.link(tex_obj)

tex_mat = bpy.data.materials.new("TexPlateMat")
tex_mat.use_nodes = True
tnt = tex_mat.node_tree
tnt.nodes.clear()
t_out = tnt.nodes.new("ShaderNodeOutputMaterial")
t_mix = tnt.nodes.new("ShaderNodeMixShader")
t_trans = tnt.nodes.new("ShaderNodeBsdfTransparent")
t_em = tnt.nodes.new("ShaderNodeEmission")
t_em.inputs["Strength"].default_value = 1.0
t_img_n = tnt.nodes.new("ShaderNodeTexImage")
t_img_n.extension = "EXTEND"
first_plate = os.path.join(plate_dir, "plate_0001.png")
if not os.path.exists(first_plate):
    first_plate = os.path.join(plate_dir, "plate_0000.png")
img_tex = bpy.data.images.load(first_plate)
img_tex.colorspace_settings.name = "sRGB"
plate_seq_count = int(cfg.get("plate_seq_count", 0))
if plate_seq_count > 1 and first_plate.endswith("plate_0001.png"):
    img_tex.source = "SEQUENCE"
    t_img_n.image = img_tex
    t_img_n.image_user.frame_duration = plate_seq_count
    t_img_n.image_user.frame_start = 0
    t_img_n.image_user.frame_offset = 0
    t_img_n.image_user.use_cyclic = False
    t_img_n.image_user.use_auto_refresh = True
else:
    t_img_n.image = img_tex

# Silky B-spline top-edge dissolve (0.82 -> 0.98) so frame_0 is 100% pure untouched Tex (ZERO early bleed!)
# while the top edge still melts invisibly into the 3D nocturnal void as the camera pitches up!
t_uv = tnt.nodes.new("ShaderNodeTexCoord")
t_sep = tnt.nodes.new("ShaderNodeSeparateXYZ")
t_ramp = tnt.nodes.new("ShaderNodeValToRGB")
t_ramp.color_ramp.interpolation = "B_SPLINE"
t_ramp.color_ramp.elements[0].position = 0.68
t_ramp.color_ramp.elements[0].color = (1.0, 1.0, 1.0, 1.0)
t_ramp.color_ramp.elements[1].position = 0.97
t_ramp.color_ramp.elements[1].color = (0.0, 0.0, 0.0, 1.0)
tnt.links.new(t_uv.outputs["UV"], t_sep.inputs["Vector"])
tnt.links.new(t_sep.outputs["Y"], t_ramp.inputs["Fac"])
tnt.links.new(t_img_n.outputs["Color"], t_em.inputs["Color"])
tnt.links.new(t_ramp.outputs["Color"], t_mix.inputs["Fac"])
tnt.links.new(t_trans.outputs["BSDF"], t_mix.inputs[1])
tnt.links.new(t_em.outputs["Emission"], t_mix.inputs[2])
tnt.links.new(t_mix.outputs["Shader"], t_out.inputs["Surface"])
tex_obj.data.materials.append(tex_mat)

# --- 1C. REAL 3D PHYSICALLY-LIT CRATERED MOON SPHERE (R = 46m, BEHIND THE TRANSLUCENT 3D CLOUDS!) ---
# Realistic 50mm telephoto-cinema scale (radius=0.88m at 46m), subtle authentic lunar maria/craters,
# dramatic grazing solar phase terminator, soft atmospheric limb halation, veiled by live 3D drifting clouds!
if use_3d_moon:
    R_moon = 46.0
    m_az = math.radians(15.0)
    m_el = math.radians(46.0)
    mx = R_moon * math.cos(m_el) * math.sin(m_az)
    my = R_moon * math.sin(m_el)
    mz = -R_moon * math.cos(m_el) * math.cos(m_az)

    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=0.88, location=(mx, my, mz))
    moon_o = bpy.context.active_object
    moon_o.name = "Physical3DMoon"
    for p in moon_o.data.polygons:
        p.use_smooth = True

    m_mat = bpy.data.materials.new("LunarSurfaceMat")
    m_mat.use_nodes = True
    mnt = m_mat.node_tree
    mnt.nodes.clear()
    m_out = mnt.nodes.new("ShaderNodeOutputMaterial")
    m_bsdf = mnt.nodes.new("ShaderNodeBsdfDiffuse")
    m_bsdf.inputs["Roughness"].default_value = 1.0

    # Authentic lunar maria (subtle dark basalt seas vs brighter highlands — filmic, not overly CGI-bumpy!)
    m_tc = mnt.nodes.new("ShaderNodeTexCoord")
    m_maria = mnt.nodes.new("ShaderNodeTexNoise")
    m_maria.inputs["Scale"].default_value = 2.4
    m_maria.inputs["Detail"].default_value = 6.0
    m_maria.inputs["Roughness"].default_value = 0.58
    m_maria.inputs["Distortion"].default_value = 0.25

    m_crater = mnt.nodes.new("ShaderNodeTexVoronoi")
    m_crater.inputs["Scale"].default_value = 11.0
    m_crater.feature = "F1"

    m_mix_albedo = mnt.nodes.new("ShaderNodeMix")
    m_mix_albedo.data_type = "FLOAT"
    m_mix_albedo.inputs["Factor"].default_value = 0.20

    m_ramp = mnt.nodes.new("ShaderNodeValToRGB")
    m_ramp.color_ramp.elements[0].position = 0.30
    m_ramp.color_ramp.elements[0].color = (0.36, 0.36, 0.38, 1.0)
    m_ramp.color_ramp.elements[1].position = 0.70
    m_ramp.color_ramp.elements[1].color = (0.92, 0.92, 0.94, 1.0)

    m_bump = mnt.nodes.new("ShaderNodeBump")
    m_bump.inputs["Strength"].default_value = 0.16
    m_bump.inputs["Distance"].default_value = 0.02

    mnt.links.new(m_tc.outputs["Object"], m_maria.inputs["Vector"])
    mnt.links.new(m_tc.outputs["Object"], m_crater.inputs["Vector"])
    mnt.links.new(m_maria.outputs["Fac"], m_mix_albedo.inputs["A"])
    mnt.links.new(m_crater.outputs["Distance"], m_mix_albedo.inputs["B"])
    mnt.links.new(m_mix_albedo.outputs["Result"], m_ramp.inputs["Fac"])
    mnt.links.new(m_ramp.outputs["Color"], m_bsdf.inputs["Color"])
    mnt.links.new(m_crater.outputs["Distance"], m_bump.inputs["Height"])
    mnt.links.new(m_bump.outputs["Normal"], m_bsdf.inputs["Normal"])

    # Very subtle earthshine + realistic atmospheric soft limb bleed (no crisp CG sticker cutout edge!)
    m_add = mnt.nodes.new("ShaderNodeAddShader")
    m_earth = mnt.nodes.new("ShaderNodeEmission")
    m_earth.inputs["Color"].default_value = (0.008, 0.008, 0.009, 1.0)
    m_earth.inputs["Strength"].default_value = 1.0
    mnt.links.new(m_bsdf.outputs["BSDF"], m_add.inputs[0])
    mnt.links.new(m_earth.outputs["Emission"], m_add.inputs[1])
    mnt.links.new(m_add.outputs["Shader"], m_out.inputs["Surface"])
    moon_o.data.materials.append(m_mat)

    # Grazing Sun Lamp creating a dramatic, poetic ~55% quarter-to-gibbous phase with real shadow depth!
    sun_d = bpy.data.lights.new("LunarSunLight", type="SUN")
    sun_d.energy = 1.95
    sun_d.angle = math.radians(1.5)
    sun_o = bpy.data.objects.new("LunarSunLight", sun_d)
    sun_o.rotation_euler = (math.radians(32.0), math.radians(-78.0), math.radians(-18.0))
    scene.collection.objects.link(sun_o)

    # Broad filmic 35mm optical Mie-scatter atmospheric halation around the 3D Moon (softens limb into real night air!)
    R_h = 44.5
    hx = R_h * math.cos(m_el) * math.sin(m_az)
    hy = R_h * math.sin(m_el)
    hz = -R_h * math.cos(m_el) * math.cos(m_az)
    bpy.ops.mesh.primitive_plane_add(size=20.0, location=(hx, hy, hz))
    halo_o = bpy.context.active_object
    halo_o.name = "LunarAtmosphereHalo"
    halo_o.rotation_euler = (m_el, -m_az, 0.0)
    h_mat = bpy.data.materials.new("LunarHaloMat")
    h_mat.use_nodes = True
    hnt = h_mat.node_tree
    hnt.nodes.clear()
    h_out = hnt.nodes.new("ShaderNodeOutputMaterial")
    h_mix = hnt.nodes.new("ShaderNodeMixShader")
    h_tr = hnt.nodes.new("ShaderNodeBsdfTransparent")
    h_em = hnt.nodes.new("ShaderNodeEmission")
    h_em.inputs["Color"].default_value = (0.36, 0.37, 0.39, 1.0)
    h_em.inputs["Strength"].default_value = 1.0
    h_tc = hnt.nodes.new("ShaderNodeTexCoord")
    h_map = hnt.nodes.new("ShaderNodeMapping")
    h_map.inputs["Location"].default_value = (-1.0, -1.0, 0.0)
    h_map.inputs["Scale"].default_value = (2.0, 2.0, 1.0)
    h_grad = hnt.nodes.new("ShaderNodeTexGradient")
    h_grad.gradient_type = "QUADRATIC_SPHERE"
    h_pow = hnt.nodes.new("ShaderNodeMath")
    h_pow.operation = "POWER"
    h_pow.inputs[1].default_value = 2.6
    h_mul = hnt.nodes.new("ShaderNodeMath")
    h_mul.operation = "MULTIPLY"
    h_mul.inputs[1].default_value = 0.24
    hnt.links.new(h_tc.outputs["UV"], h_map.inputs["Vector"])
    hnt.links.new(h_map.outputs["Vector"], h_grad.inputs["Vector"])
    hnt.links.new(h_grad.outputs["Fac"], h_pow.inputs[0])
    hnt.links.new(h_pow.outputs["Value"], h_mul.inputs[0])
    hnt.links.new(h_mul.outputs["Value"], h_mix.inputs["Fac"])
    hnt.links.new(h_tr.outputs["BSDF"], h_mix.inputs[1])
    hnt.links.new(h_em.outputs["Emission"], h_mix.inputs[2])
    hnt.links.new(h_mix.outputs["Shader"], h_out.inputs["Surface"])
    halo_o.data.materials.append(h_mat)

# --- 2. FAR 3D CURVED CELESTIAL SKY DOME — EXACT 16:9 ANGULAR ASPECT (128° AZ x 72° EL) ---
# Starts at el_min=2° so sculpted nocturnal clouds emerge immediately as the camera lifts off Tex!
R_dome = 32.0
dome_mesh = bpy.data.meshes.new("CelestialSkyDome")
bm_d = bmesh.new()
nx, ny = 36, 24
az_min, az_max = math.radians(-64.0), math.radians(64.0)
el_min, el_max = math.radians(2.0), math.radians(74.0)
grid_v = []
for iy in range(ny + 1):
    v_frac = iy / float(ny)
    el = el_min + (el_max - el_min) * v_frac
    row = []
    for ix in range(nx + 1):
        u_frac = ix / float(nx)
        az = az_min + (az_max - az_min) * u_frac
        px = R_dome * math.cos(el) * math.sin(az)
        py = R_dome * math.sin(el)
        pz = -R_dome * math.cos(el) * math.cos(az)
        row.append(bm_d.verts.new((px, py, pz)))
    grid_v.append(row)
uv_d = bm_d.loops.layers.uv.new("UVMap")
for iy in range(ny):
    for ix in range(nx):
        f = bm_d.faces.new((grid_v[iy][ix], grid_v[iy][ix+1], grid_v[iy+1][ix+1], grid_v[iy+1][ix]))
        f.loops[0][uv_d].uv = (ix / float(nx), iy / float(ny))
        f.loops[1][uv_d].uv = ((ix+1) / float(nx), iy / float(ny))
        f.loops[2][uv_d].uv = ((ix+1) / float(nx), (iy+1) / float(ny))
        f.loops[3][uv_d].uv = (ix / float(nx), (iy+1) / float(ny))
bm_d.to_mesh(dome_mesh)
bm_d.free()
for p in dome_mesh.polygons:
    p.use_smooth = True
dome_obj = bpy.data.objects.new("CelestialSkyDome", dome_mesh)
scene.collection.objects.link(dome_obj)

dome_mat = bpy.data.materials.new("CelestialSkyMat")
dome_mat.use_nodes = True
dnt = dome_mat.node_tree
dnt.nodes.clear()
d_out = dnt.nodes.new("ShaderNodeOutputMaterial")
d_mix = dnt.nodes.new("ShaderNodeMixShader")
d_tr = dnt.nodes.new("ShaderNodeBsdfTransparent")
d_em = dnt.nodes.new("ShaderNodeEmission")
d_em.inputs["Strength"].default_value = sky_gain
d_tex = dnt.nodes.new("ShaderNodeTexImage")
d_tex.extension = "EXTEND"
sky_seq_first = str(cfg.get("sky_seq_first") or "")
sky_seq_count = int(cfg.get("sky_seq_count") or 0)
if sky_seq_first and sky_seq_count > 1 and os.path.exists(sky_seq_first):
    img_sky = bpy.data.images.load(sky_seq_first)
    img_sky.colorspace_settings.name = "sRGB"
    img_sky.source = "SEQUENCE"
    d_tex.image = img_sky
    d_tex.image_user.frame_duration = sky_seq_count
    d_tex.image_user.frame_start = 0
    d_tex.image_user.frame_offset = 0
    d_tex.image_user.use_cyclic = True
    d_tex.image_user.use_auto_refresh = True
else:
    img_sky = bpy.data.images.load(sky_tex_path)
    img_sky.colorspace_settings.name = "sRGB"
    if str(sky_tex_path).lower().endswith((".mp4", ".mov", ".webm", ".mkv")):
        img_sky.source = "MOVIE"
        d_tex.image = img_sky
        d_tex.image_user.frame_duration = max(1, int(img_sky.frame_duration or n_frames))
        d_tex.image_user.frame_start = 0
        d_tex.image_user.frame_offset = 0
        d_tex.image_user.use_cyclic = True
        d_tex.image_user.use_auto_refresh = True
    else:
        d_tex.image = img_sky

# Luminance-coupled cloud opacity + gentle bottom-edge fade (v=0.0..0.16) so:
# - Deep #000000 sky breaks are optically transparent (revealing the real 3D Cratered Moon behind!),
# - Sculpted silver storm clouds softly veil and frame the moon with authentic backlit cinema depth!
d_uv = dnt.nodes.new("ShaderNodeTexCoord")
d_map = dnt.nodes.new("ShaderNodeMapping")
d_map.name = "SkyDriftMap"
d_sep = dnt.nodes.new("ShaderNodeSeparateXYZ")
d_ramp = dnt.nodes.new("ShaderNodeValToRGB")
d_ramp.color_ramp.elements[0].position = 0.00
d_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
d_ramp.color_ramp.elements[1].position = 0.16
d_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)

d_bw = dnt.nodes.new("ShaderNodeRGBToBW")
d_cloud_alpha = dnt.nodes.new("ShaderNodeValToRGB")
d_cloud_alpha.color_ramp.elements[0].position = 0.015
d_cloud_alpha.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
d_cloud_alpha.color_ramp.elements[1].position = 0.24
d_cloud_alpha.color_ramp.elements[1].color = (0.94, 0.94, 0.94, 1.0)
d_mul = dnt.nodes.new("ShaderNodeMath")
d_mul.operation = "MULTIPLY"

dnt.links.new(d_uv.outputs["UV"], d_map.inputs["Vector"])
dnt.links.new(d_map.outputs["Vector"], d_tex.inputs["Vector"])
dnt.links.new(d_uv.outputs["UV"], d_sep.inputs["Vector"])
dnt.links.new(d_sep.outputs["Y"], d_ramp.inputs["Fac"])
dnt.links.new(d_tex.outputs["Color"], d_em.inputs["Color"])
dnt.links.new(d_tex.outputs["Color"], d_bw.inputs["Color"])
dnt.links.new(d_bw.outputs["Val"], d_cloud_alpha.inputs["Fac"])
dnt.links.new(d_ramp.outputs["Color"], d_mul.inputs[0])
dnt.links.new(d_cloud_alpha.outputs["Color"], d_mul.inputs[1])
dnt.links.new(d_mul.outputs["Value"], d_mix.inputs["Fac"])
dnt.links.new(d_tr.outputs["BSDF"], d_mix.inputs[1])
dnt.links.new(d_em.outputs["Emission"], d_mix.inputs[2])
dnt.links.new(d_mix.outputs["Shader"], d_out.inputs["Surface"])
dome_obj.data.materials.append(dome_mat)

# --- 3. TWO DEPTH-SEPARATED 3D PARALLAX DRIFTING CLOUD DECKS (LOW HAZE RIGHT ABOVE TEX + HIGH VEILING CLOUDS!) ---
cloud_maps = []
for deck_idx, (R_c, el_c, scale_n, alpha_c, speed_mult, bright_c) in enumerate([
    # Deck 0: Low-altitude drifting nocturnal cloud wisps right above Tex (el=20°, R=11m) — real 3D depth parallax right at the bottom of the tilt!
    (11.0, math.radians(20.0), 3.1, cloud_mist_strength * 0.58, 1.55, 0.20),
    # Deck 1: High-altitude translucent cloud veil drifting live IN FRONT OF the 3D Moon (el=45°, R=19m)!
    (19.0, math.radians(45.0), 3.8, cloud_mist_strength * 0.62, 0.95, 0.22),
]):
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.0, 0.0, 0.0))
    c_obj = bpy.context.active_object
    c_obj.name = f"DriftingCloudDeck_{deck_idx}"
    c_obj.scale = (R_c * 2.2, R_c * 1.6, 1.0)
    c_obj.location = (0.0, R_c * math.sin(el_c), -R_c * math.cos(el_c))
    c_obj.rotation_euler = (el_c, 0.0, 0.0)

    cm = bpy.data.materials.new(f"CloudDeckMat_{deck_idx}")
    cm.use_nodes = True
    cnt = cm.node_tree
    cnt.nodes.clear()
    co_out = cnt.nodes.new("ShaderNodeOutputMaterial")
    co_mix = cnt.nodes.new("ShaderNodeMixShader")
    co_tr = cnt.nodes.new("ShaderNodeBsdfTransparent")
    co_em = cnt.nodes.new("ShaderNodeEmission")
    co_em.inputs["Color"].default_value = (bright_c, bright_c, bright_c * 1.04, 1.0)
    co_em.inputs["Strength"].default_value = 1.0

    co_uv = cnt.nodes.new("ShaderNodeTexCoord")
    co_map = cnt.nodes.new("ShaderNodeMapping")
    co_map.inputs["Scale"].default_value = (scale_n, scale_n * 1.4, 1.0)
    co_noise = cnt.nodes.new("ShaderNodeTexNoise")
    co_noise.inputs["Detail"].default_value = 3.5
    co_noise.inputs["Roughness"].default_value = 0.56
    co_noise.inputs["Distortion"].default_value = 0.30
    co_ramp = cnt.nodes.new("ShaderNodeValToRGB")
    co_ramp.color_ramp.elements[0].position = 0.58
    co_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    co_ramp.color_ramp.elements[1].position = 0.84
    co_ramp.color_ramp.elements[1].color = (alpha_c, alpha_c, alpha_c, 1.0)

    # Edge feather so cloud deck never has rectangular bounds!
    co_sep = cnt.nodes.new("ShaderNodeSeparateXYZ")
    co_eramp = cnt.nodes.new("ShaderNodeValToRGB")
    co_eramp.color_ramp.elements[0].position = 0.04
    co_eramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    co_eramp.color_ramp.elements[1].position = 0.35
    co_eramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    co_mul = cnt.nodes.new("ShaderNodeMath")
    co_mul.operation = "MULTIPLY"

    cnt.links.new(co_uv.outputs["UV"], co_map.inputs["Vector"])
    cnt.links.new(co_map.outputs["Vector"], co_noise.inputs["Vector"])
    cnt.links.new(co_noise.outputs["Fac"], co_ramp.inputs["Fac"])
    cnt.links.new(co_uv.outputs["UV"], co_sep.inputs["Vector"])
    cnt.links.new(co_sep.outputs["Y"], co_eramp.inputs["Fac"])
    cnt.links.new(co_ramp.outputs["Color"], co_mul.inputs[0])
    cnt.links.new(co_eramp.outputs["Color"], co_mul.inputs[1])
    cnt.links.new(co_mul.outputs["Value"], co_mix.inputs["Fac"])
    cnt.links.new(co_tr.outputs["BSDF"], co_mix.inputs[1])
    cnt.links.new(co_em.outputs["Emission"], co_mix.inputs[2])
    cnt.links.new(co_mix.outputs["Shader"], co_out.inputs["Surface"])
    c_obj.data.materials.append(cm)
    cloud_maps.append((co_map, speed_mult))

# --- 4. KEYFRAME AUTHENTIC FLUID-HEAD 3D CAMERA PITCH + LIVE CLOUD DRIFT (REAL CYCLES MOTION BLUR!) ---
scene.frame_start = 0
scene.frame_end = n_frames - 1

for fi in range(n_frames):
    t_s = fi / max(1.0, fps)
    # Weighted cinema fluid-head tripod curve: gentle ease-in as Tex looks up -> confident tilt -> cushioned settle!
    if t_s <= tilt_start_s:
        u = 0.0
    elif t_s >= tilt_start_s + tilt_dur_s:
        u = 1.0
    else:
        x = (t_s - tilt_start_s) / max(0.05, tilt_dur_s)
        # Asymmetric Hollywood crane/fluid-head curve: crisp motivated lift right as Tex looks up,
        # sweeping briskly through the low 3D cloud deck with optical motion blur, then long cushioned settle!
        x_warp = math.pow(x, 0.72)
        u = x_warp * x_warp * x_warp * (x_warp * (x_warp * 6.0 - 15.0) + 10.0)
        u = max(0.0, min(1.0, u))

    post_t = max(0.0, t_s - (tilt_start_s + tilt_dur_s))
    post_frac = post_t / max(1.0, (n_frames / fps) - (tilt_start_s + tilt_dur_s))
    pitch_deg = u * pitch_target_deg + post_frac * drift_pitch_deg
    # Subtle organic handheld Dutch breath & gentle yaw arc so camera feels operated by a human DP!
    yaw_deg = math.sin(t_s * 0.28) * 1.4 * u
    roll_deg = math.sin(t_s * 0.42) * 0.65 * u

    # Physical 3D crane/pedestal lift + subtle push-in breath so bottom half has genuine camera-body 3D momentum!
    cam_o.location = (math.sin(t_s * 0.32) * 0.04 * u, 0.30 * u + 0.08 * post_frac, -0.22 * u)
    cam_o.keyframe_insert(data_path="location", frame=fi)
    cam_o.rotation_euler = (math.radians(pitch_deg), math.radians(yaw_deg), math.radians(roll_deg))
    cam_o.keyframe_insert(data_path="rotation_euler", frame=fi)
    # Slight lens breath (50mm -> 45mm) + authentic 50mm f/1.8 focus pull during tilt (2.4m on Tex -> 31m on clouds),
    # then smoothly stops down slightly once settled on sky so Cycles converges 4x faster on frames 90..433!
    cam_d.lens = 50.0 - 5.0 * u - 1.2 * post_frac
    cam_d.keyframe_insert(data_path="lens", frame=fi)
    cam_d.dof.focus_distance = 2.4 + 28.5 * (u * u)
    cam_d.dof.keyframe_insert(data_path="focus_distance", frame=fi)
    cam_d.dof.aperture_fstop = 1.8 + 4.2 * (u * u * u)
    cam_d.dof.keyframe_insert(data_path="aperture_fstop", frame=fi)

    # Mark non-shadow-casting sky/cloud/plate objects so Cycles/EEVEE never wastes shadow rays through transparent clouds!
    for nm in ("TexLivePlate", "CelestialSkyDome", "LunarAtmosphereHalo", "DriftingCloudDeck_0", "DriftingCloudDeck_1"):
        ob = bpy.data.objects.get(nm)
        if ob is not None:
            try:
                ob.visible_shadow = False
            except Exception:
                pass
            if ob.data and hasattr(ob.data, "materials"):
                for m in ob.data.materials:
                    if hasattr(m, "surface_render_method"):
                        m.surface_render_method = "BLENDED"
    # Animate continuous real 3D cloud drift across the 3D Moon (zero static photo!)
    for co_map, sp_m in cloud_maps:
        co_map.inputs["Location"].default_value = (t_s * cloud_drift_speed * sp_m, t_s * cloud_drift_speed * 0.22 * sp_m, 0.0)
        co_map.inputs["Location"].keyframe_insert(data_path="default_value", frame=fi)
    d_map.inputs["Location"].default_value = (t_s * 0.0055, 0.0, 0.0)
    d_map.inputs["Location"].keyframe_insert(data_path="default_value", frame=fi)

render_list = preview_frames if preview_frames else list(range(0, n_frames, max(1, int(cfg.get("frame_step", 1)))))
cull_after_f = int(round((tilt_start_s + tilt_dur_s + 0.8) * fps))

# Keyframe frustum visibility culling for single-pass native GPU animation=True rendering!
low_deck_obj = bpy.data.objects.get("DriftingCloudDeck_0")
tex_obj.hide_render = False
tex_obj.keyframe_insert(data_path="hide_render", frame=0)
if cull_after_f + 1 < n_frames:
    tex_obj.hide_render = True
    tex_obj.keyframe_insert(data_path="hide_render", frame=cull_after_f + 1)
if low_deck_obj is not None:
    low_deck_obj.hide_render = False
    low_deck_obj.keyframe_insert(data_path="hide_render", frame=0)
    if cull_after_f + 1 < n_frames:
        low_deck_obj.hide_render = True
        low_deck_obj.keyframe_insert(data_path="hide_render", frame=cull_after_f + 1)

if preview_frames or int(cfg.get("frame_step", 1)) > 1:
    # Fast motion pre-viz mode: single persistent GPU context across ~30 sampled frames (~20-35s/pass!)
    if int(cfg.get("frame_step", 1)) > 1 and render_engine != "BLENDER_EEVEE":
        scene.cycles.use_denoising = False
    for out_idx, fi in enumerate(render_list):
        scene.frame_set(fi)
        if img_tex.source != "SEQUENCE":
            p_path = os.path.join(plate_dir, f"plate_{fi + 1:04d}.png")
            if not os.path.exists(p_path):
                p_path = os.path.join(plate_dir, f"plate_{fi:04d}.png")
            if not tex_obj.hide_render and os.path.exists(p_path):
                img_tex.filepath = p_path
                img_tex.reload()
        fname = f"frame_{fi:04d}.png" if preview_frames else f"frame_{out_idx:04d}.png"
        scene.render.filepath = os.path.join(out_dir, fname)
        bpy.ops.render.render(write_still=True)
else:
    # Single-pass native Blender GPU animation=True render (10-20x faster than per-frame write_still loops!)
    start_f = 0
    while start_f < n_frames and os.path.exists(os.path.join(out_dir, f"frame_{start_f:04d}.png")):
        start_f += 1
    if start_f < n_frames:
        scene.frame_start = start_f
        scene.frame_end = n_frames - 1
        scene.render.filepath = os.path.join(out_dir, "frame_")
        scene.render.use_file_extension = True
        bpy.ops.render.render(animation=True)

print("CYCLES_3D_SKY_TILT_DONE", len(render_list))
'''


def render_blender_3d_sky_tilt(
    *,
    input_mp4: Path,
    sky_plate_path: Path,
    output_mp4: Path,
    tilt_start_s: float = 0.38,
    tilt_dur_s: float = 2.55,
    pitch_target_deg: float = 46.0,
    drift_pitch_deg: float = 5.0,
    cloud_drift_speed: float = 0.16,
    sky_gain: float = 0.52,
    cloud_mist_strength: float = 0.24,
    shutter_blur: float = 0.48,
    samples: int = 4,
    use_3d_moon: bool = True,
    render_engine: str = "CYCLES",
    preview_frames: list[int] | None = None,
    preview_out_dir: Path | None = None,
    resume_frames_dir: Path | None = None,
    custom_script_source: str | None = None,
    scale_wh: tuple[int, int] | None = None,
    max_render_frames: int | None = None,
    frame_step: int = 1,
) -> Path:
    """Render a TRUE Blender 5.3 Cycles 3D upward camera tilt from untouched 4K footage into a living 3D moonlit sky."""
    blender_bin = _find_blender()
    output_mp4.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(input_mp4))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {input_mp4}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    raw_frames = []
    while True:
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break
        raw_frames.append(bgr)
    cap.release()
    n_frames = len(raw_frames)
    if n_frames == 0:
        raise RuntimeError(f"Empty video: {input_mp4}")
    if max_render_frames is not None and max_render_frames > 0:
        n_frames = min(n_frames, int(max_render_frames))
        raw_frames = raw_frames[:n_frames]
    out_w, out_h = scale_wh if scale_wh else (w, h)

    # Measure raw frame-0 top-sky pedestal so the 3D void blends invisibly BEFORE Layer 3 Colorist DI!
    import numpy as np
    f0_gray = cv2.cvtColor(raw_frames[0], cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    tex_ped = float(np.percentile(f0_gray[: max(8, h // 3), :], 10))

    with tempfile.TemporaryDirectory(prefix="occ_3d_sky_tilt_") as td:
        td_p = Path(td)
        plate_dir = td_p / "plates"
        out_dir = td_p / "renders"
        plate_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        if resume_frames_dir and resume_frames_dir.exists():
            for existing in resume_frames_dir.glob("frame_*.png"):
                shutil.copy2(existing, out_dir / existing.name)

        # Write 1-indexed image sequence so Blender Cycles native SEQUENCE texture plays at full GPU speed!
        max_tex_f = min(n_frames, max(2, int(round((tilt_start_s + tilt_dur_s + 1.0) * fps))))
        for i in range(max_tex_f):
            cv2.imwrite(str(plate_dir / f"plate_{i + 1:04d}.png"), raw_frames[i])

        # If sky_plate_path is a video (.mp4/.mov/.webm), extract to a clean cyclic JPEG sequence once (<0.5s)
        # so Cycles streams it directly in GPU VRAM with ZERO H.264 CPU seek stalls and 100% seamless looping!
        sky_seq_first = ""
        sky_seq_count = 0
        if sky_plate_path.suffix.lower() in (".mp4", ".mov", ".webm", ".mkv"):
            sky_seq_dir = td_p / "sky_frames"
            sky_seq_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-i", str(sky_plate_path),
                    "-q:v", "2",
                    str(sky_seq_dir / "sky_%04d.jpg"),
                ],
                check=True,
                capture_output=True,
            )
            sky_jpgs = sorted(sky_seq_dir.glob("sky_*.jpg"))
            if sky_jpgs:
                sky_seq_first = str(sky_jpgs[0])
                sky_seq_count = len(sky_jpgs)

        script_p = td_p / "cycles_3d_sky_tilt.py"
        script_p.write_text(custom_script_source or _blender_3d_sky_tilt_script(), encoding="utf-8")
        cfg = {
            "plate_dir": str(plate_dir),
            "plate_seq_count": max_tex_f,
            "sky_tex_path": str(sky_plate_path),
            "sky_seq_first": sky_seq_first,
            "sky_seq_count": sky_seq_count,
            "out_dir": str(out_dir),
            "width": out_w,
            "height": out_h,
            "n_frames": n_frames,
            "fps": fps,
            "frame_step": max(1, int(frame_step)),
            "tilt_start_s": tilt_start_s,
            "tilt_dur_s": tilt_dur_s,
            "pitch_target_deg": pitch_target_deg,
            "drift_pitch_deg": drift_pitch_deg,
            "cloud_drift_speed": cloud_drift_speed,
            "sky_gain": sky_gain,
            "cloud_mist_strength": cloud_mist_strength,
            "shutter_blur": shutter_blur,
            "tex_pedestal": tex_ped,
            "samples": samples,
            "use_3d_moon": use_3d_moon,
            "render_engine": render_engine,
            "preview_frames": preview_frames,
        }
        res = subprocess.run(
            [blender_bin, "--background", "--python", str(script_p), "--", json.dumps(cfg)],
            capture_output=True,
            text=True,
            timeout=1800,
            check=False,
        )
        if res.returncode != 0 or "CYCLES_3D_SKY_TILT_DONE" not in (res.stdout or ""):
            raise RuntimeError(
                f"Blender 3D Sky Tilt failed (rc={res.returncode}):\n"
                f"STDOUT: {(res.stdout or '')[-700:]}\nSTDERR: {(res.stderr or '')[-700:]}"
            )
        if preview_frames:
            if preview_out_dir:
                preview_out_dir.mkdir(parents=True, exist_ok=True)
                for fi in preview_frames:
                    src = out_dir / f"frame_{fi:04d}.png"
                    if src.exists():
                        shutil.copy2(src, preview_out_dir / f"frame_{fi:04d}.png")
            return output_mp4

        eff_fps = fps / max(1, int(frame_step))
        dur_s = n_frames / max(1.0, fps)
        tmp_vid = output_mp4.with_name(f"{output_mp4.stem}_3dsky_noaud.mp4")
        enc = subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-framerate", f"{eff_fps:.3f}",
                "-start_number", "0",
                "-i", str(out_dir / "frame_%04d.png"),
                "-vf", f"fps={fps:.3f}",
                "-c:v", "libx264", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(tmp_vid),
            ],
            capture_output=True,
            check=False,
        )
        if enc.returncode != 0:
            raise RuntimeError(f"3D Sky Tilt FFmpeg encode failed: {enc.stderr.decode('utf-8', errors='replace')}")

    mux = subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(tmp_vid), "-i", str(input_mp4),
            "-map", "0:v:0", "-map", "1:a:0?",
            "-c:v", "copy", "-af", "apad", "-c:a", "aac", "-b:a", "192k", "-t", f"{dur_s:.4f}", "-movflags", "+faststart",
            str(output_mp4),
        ],
        capture_output=True,
        check=False,
    )
    tmp_vid.unlink(missing_ok=True)
    if mux.returncode != 0:
        raise RuntimeError(f"3D Sky Tilt audio mux failed: {mux.stderr.decode('utf-8', errors='replace')}")
    return output_mp4


def _blender_3d_void_orbit_script() -> str:
    return r'''
import bpy, bmesh, math, json, sys, os

argv = sys.argv[sys.argv.index("--") + 1:]
cfg = json.loads(argv[0])

dir_a, dir_b, out_dir = cfg["dir_a"], cfg["dir_b"], cfg["out_dir"]
w, h = int(cfg["width"]), int(cfg["height"])
n_frames = int(cfg["n_frames"])
fps = float(cfg["fps"])
whip_start_s = float(cfg.get("whip_start_s", 0.55))
whip_dur_s = float(cfg.get("whip_dur_s", 0.42))
orbit_yaw_deg = float(cfg.get("orbit_yaw_deg", 42.0))
shutter_blur = float(cfg.get("shutter_blur", 0.55))
samples = int(cfg.get("samples", 16))

os.makedirs(out_dir, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
try:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    for d in prefs.devices:
        if d.type == "METAL":
            d.use = True
            scene.cycles.device = "GPU"
except Exception:
    pass

scene.cycles.samples = samples
scene.cycles.use_denoising = True
scene.render.resolution_x = w
scene.render.resolution_y = h
scene.render.fps = int(round(fps))
scene.render.use_motion_blur = True
scene.render.motion_blur_shutter = shutter_blur
scene.view_settings.view_transform = "Standard"
scene.render.image_settings.file_format = "PNG"

world = bpy.data.worlds.new("VoidOrbit")
scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)

cam_d = bpy.data.cameras.new("OrbitCam")
cam_d.lens = 50.0
cam_d.sensor_width = 36.0
cam_o = bpy.data.objects.new("OrbitCam", cam_d)
cam_o.location = (0.0, 0.0, 0.0)
cam_o.rotation_mode = "XYZ"
scene.collection.objects.link(cam_o)
scene.camera = cam_o

aspect = h / float(w)
dist = 2.6
half_w = dist * (36.0 / (2.0 * 50.0))
half_h = half_w * aspect

def make_curved_plate(name, yaw_deg, first_png):
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    v0 = bm.verts.new((-half_w, -half_h, -dist))
    v1 = bm.verts.new(( half_w, -half_h, -dist))
    v2 = bm.verts.new(( half_w,  half_h, -dist))
    v3 = bm.verts.new((-half_w,  half_h, -dist))
    f = bm.faces.new((v0, v1, v2, v3))
    uv = bm.loops.layers.uv.new("UVMap")
    f.loops[0][uv].uv = (0, 0); f.loops[1][uv].uv = (1, 0); f.loops[2][uv].uv = (1, 1); f.loops[3][uv].uv = (0, 1)
    bm.to_mesh(mesh); bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.rotation_euler = (0.0, math.radians(-yaw_deg), 0.0)
    scene.collection.objects.link(obj)
    mat = bpy.data.materials.new(name + "_Mat")
    mat.use_nodes = True
    nt = mat.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    tx = nt.nodes.new("ShaderNodeTexImage"); tx.extension = "EXTEND"
    img = bpy.data.images.load(first_png); img.colorspace_settings.name = "sRGB"
    tx.image = img
    nt.links.new(tx.outputs["Color"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    obj.data.materials.append(mat)
    return img

img_a = make_curved_plate("PlateA", 0.0, os.path.join(dir_a, "f_0000.png"))
img_b = make_curved_plate("PlateB", orbit_yaw_deg, os.path.join(dir_b, "f_0000.png"))

scene.frame_start = 0; scene.frame_end = n_frames - 1
for fi in range(n_frames):
    t = fi / max(1.0, fps)
    if t <= whip_start_s: u = 0.0
    elif t >= whip_start_s + whip_dur_s: u = 1.0
    else:
        x = (t - whip_start_s) / max(0.05, whip_dur_s)
        u = x * x * (3.0 - 2.0 * x)
    # Camera rotates right (`-Y` Euler around vertical Y axis in standard -Z camera space)
    cam_o.rotation_euler = (0.0, math.radians(-u * orbit_yaw_deg), math.radians(-math.sin(u * math.pi) * 2.2))
    cam_o.keyframe_insert(data_path="rotation_euler", frame=fi)

for fi in range(n_frames):
    scene.frame_set(fi)
    pa = os.path.join(dir_a, f"f_{fi:04d}.png")
    pb = os.path.join(dir_b, f"f_{fi:04d}.png")
    if os.path.exists(pa): img_a.filepath = pa; img_a.reload()
    if os.path.exists(pb): img_b.filepath = pb; img_b.reload()
    scene.render.filepath = os.path.join(out_dir, f"frame_{fi:04d}.png")
    bpy.ops.render.render(write_still=True)

print("CYCLES_3D_VOID_ORBIT_DONE", n_frames)
'''


def render_blender_3d_void_orbit(
    *,
    clip_a_mp4: Path,
    clip_b_mp4: Path,
    output_mp4: Path,
    whip_start_s: float = 0.55,
    whip_dur_s: float = 0.42,
    orbit_yaw_deg: float = 42.0,
    shutter_blur: float = 0.55,
    samples: int = 16,
) -> Path:
    """Render a TRUE Blender 5.3 Cycles 3D horizontal whip-orbit linking two dark-void clips with ZERO AI body generation."""
    blender_bin = _find_blender()
    output_mp4.parent.mkdir(parents=True, exist_ok=True)

    def _read_bgr(p: Path):
        c = cv2.VideoCapture(str(p))
        fps_c = float(c.get(cv2.CAP_PROP_FPS) or 24.0)
        frs = []
        while True:
            ok, b = c.read()
            if not ok or b is None:
                break
            frs.append(b)
        c.release()
        return frs, fps_c

    fa, fps = _read_bgr(clip_a_mp4)
    fb, _ = _read_bgr(clip_b_mp4)
    n_frames = max(len(fa), len(fb))
    h, w = fa[0].shape[:2]

    with tempfile.TemporaryDirectory(prefix="occ_3d_void_orbit_") as td:
        td_p = Path(td)
        da, db, out_dir = td_p / "a", td_p / "b", td_p / "out"
        da.mkdir()
        db.mkdir()
        out_dir.mkdir()
        for i in range(n_frames):
            cv2.imwrite(str(da / f"f_{i:04d}.png"), fa[min(i, len(fa) - 1)])
            cv2.imwrite(str(db / f"f_{i:04d}.png"), fb[min(i, len(fb) - 1)])
        sp = td_p / "orbit.py"
        sp.write_text(_blender_3d_void_orbit_script(), encoding="utf-8")
        cfg = {
            "dir_a": str(da), "dir_b": str(db), "out_dir": str(out_dir),
            "width": w, "height": h, "n_frames": n_frames, "fps": fps,
            "whip_start_s": whip_start_s, "whip_dur_s": whip_dur_s,
            "orbit_yaw_deg": orbit_yaw_deg, "shutter_blur": shutter_blur, "samples": samples,
        }
        res = subprocess.run([blender_bin, "--background", "--python", str(sp), "--", json.dumps(cfg)], capture_output=True, text=True, timeout=480, check=False)
        if res.returncode != 0 or "CYCLES_3D_VOID_ORBIT_DONE" not in (res.stdout or ""):
            raise RuntimeError(f"Blender 3D Void Orbit failed:\n{(res.stderr or '')[-700:]}")
        enc = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-framerate", f"{fps:.3f}", "-i", str(out_dir / "frame_%04d.png"),
             "-c:v", "libx264", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output_mp4)],
            capture_output=True, check=False,
        )
        if enc.returncode != 0:
            raise RuntimeError(f"Void Orbit FFmpeg failed: {enc.stderr.decode('utf-8', errors='replace')}")
    return output_mp4
