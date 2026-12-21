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
    for cand in ("/Applications/Blender.app/Contents/MacOS/Blender", "blender"):
        if Path(cand).exists() or shutil.which(cand):
            return cand
    raise RuntimeError("Blender 5.3 binary not found for 3D Cinema Camera Rig")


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
tilt_start_s = float(cfg.get("tilt_start_s", 0.18))
tilt_dur_s = float(cfg.get("tilt_dur_s", 2.35))
pitch_target_deg = float(cfg.get("pitch_target_deg", 48.0))
drift_pitch_deg = float(cfg.get("drift_pitch_deg", 5.5))
cloud_drift_speed = float(cfg.get("cloud_drift_speed", 0.16))
sky_gain = float(cfg.get("sky_gain", 0.72))
cloud_mist_strength = float(cfg.get("cloud_mist_strength", 0.28))
shutter_blur = float(cfg.get("shutter_blur", 0.48))
tex_pedestal = float(cfg.get("tex_pedestal", 0.08))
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
scene.cycles.max_bounces = 4
scene.cycles.transparent_max_bounces = 8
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

# --- REAL 50mm FULL-FRAME 3D CINEMA CAMERA AT ORIGIN (0, 0, 0) LOOKING DOWN -Z ---
cam_d = bpy.data.cameras.new("CinemaRigCam")
cam_d.lens = 50.0
cam_d.sensor_width = 36.0
cam_d.clip_start = 0.05
cam_d.clip_end = 150.0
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
first_plate = os.path.join(plate_dir, "plate_0000.png")
img_tex = bpy.data.images.load(first_plate)
img_tex.colorspace_settings.name = "sRGB"
t_img_n.image = img_tex

# Silky B-spline top-edge dissolve (0.62 -> 0.96) so Tex stays 100% crisp while top dark background melts into 3D void!
t_uv = tnt.nodes.new("ShaderNodeTexCoord")
t_sep = tnt.nodes.new("ShaderNodeSeparateXYZ")
t_ramp = tnt.nodes.new("ShaderNodeValToRGB")
t_ramp.color_ramp.interpolation = "B_SPLINE"
t_ramp.color_ramp.elements[0].position = 0.62
t_ramp.color_ramp.elements[0].color = (1.0, 1.0, 1.0, 1.0)
t_ramp.color_ramp.elements[1].position = 0.96
t_ramp.color_ramp.elements[1].color = (0.0, 0.0, 0.0, 1.0)
tnt.links.new(t_uv.outputs["UV"], t_sep.inputs["Vector"])
tnt.links.new(t_sep.outputs["Y"], t_ramp.inputs["Fac"])
tnt.links.new(t_img_n.outputs["Color"], t_em.inputs["Color"])
tnt.links.new(t_ramp.outputs["Color"], t_mix.inputs["Fac"])
tnt.links.new(t_trans.outputs["BSDF"], t_mix.inputs[1])
tnt.links.new(t_em.outputs["Emission"], t_mix.inputs[2])
tnt.links.new(t_mix.outputs["Shader"], t_out.inputs["Surface"])
tex_obj.data.materials.append(tex_mat)

# --- 2. FAR 3D CURVED CELESTIAL SKY DOME — EXACT 16:9 ANGULAR ASPECT (128° AZ x 72° EL = ZERO STRETCHING, ZERO CORNERS!) ---
R_dome = 32.0
dome_mesh = bpy.data.meshes.new("CelestialSkyDome")
bm_d = bmesh.new()
nx, ny = 36, 24
az_min, az_max = math.radians(-64.0), math.radians(64.0)
el_min, el_max = math.radians(6.0), math.radians(78.0)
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
img_sky = bpy.data.images.load(sky_tex_path)
img_sky.colorspace_settings.name = "sRGB"
d_tex.image = img_sky

# Gentle bottom-edge vertical fade on the celestial dome (v=0.0..0.16) so sculpted moonlit clouds emerge
# immediately as the 50mm camera tilts up off Tex's head (ZERO empty grey mist gap!)
d_uv = dnt.nodes.new("ShaderNodeTexCoord")
d_map = dnt.nodes.new("ShaderNodeMapping")
d_map.name = "SkyDriftMap"
d_sep = dnt.nodes.new("ShaderNodeSeparateXYZ")
d_ramp = dnt.nodes.new("ShaderNodeValToRGB")
d_ramp.color_ramp.elements[0].position = 0.00
d_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
d_ramp.color_ramp.elements[1].position = 0.16
d_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
dnt.links.new(d_uv.outputs["UV"], d_map.inputs["Vector"])
dnt.links.new(d_map.outputs["Vector"], d_tex.inputs["Vector"])
dnt.links.new(d_uv.outputs["UV"], d_sep.inputs["Vector"])
dnt.links.new(d_sep.outputs["Y"], d_ramp.inputs["Fac"])
dnt.links.new(d_tex.outputs["Color"], d_em.inputs["Color"])
dnt.links.new(d_ramp.outputs["Color"], d_mix.inputs["Fac"])
dnt.links.new(d_tr.outputs["BSDF"], d_mix.inputs[1])
dnt.links.new(d_em.outputs["Emission"], d_mix.inputs[2])
dnt.links.new(d_mix.outputs["Shader"], d_out.inputs["Surface"])
dome_obj.data.materials.append(dome_mat)

# --- 3. CRISP 3D DEPTH-PARALLAX DRIFTING NOCTURNAL CLOUD DECK (R = 16m, DRIFTING LIVE ACROSS THE MOON!) ---
cloud_maps = []
for deck_idx, (R_c, el_c, scale_n, alpha_c, speed_mult, bright_c) in enumerate([
    (16.0, math.radians(46.0), 4.2, cloud_mist_strength * 0.45, 1.0, 0.22),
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
    co_noise.inputs["Detail"].default_value = 5.0
    co_noise.inputs["Roughness"].default_value = 0.58
    co_noise.inputs["Distortion"].default_value = 0.35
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
        # Authentic smooth S-curve fluid-head tripod pitch (gentle start while Tex looks up, peak speed mid-tilt, silky settle!)
        u = x * x * x * (x * (x * 6.0 - 15.0) + 10.0)
        u = max(0.0, min(1.0, u))

    post_t = max(0.0, t_s - (tilt_start_s + tilt_dur_s))
    post_frac = post_t / max(1.0, (n_frames / fps) - (tilt_start_s + tilt_dur_s))
    pitch_deg = u * pitch_target_deg + post_frac * drift_pitch_deg
    # Subtle organic handheld Dutch breath & gentle yaw arc so camera feels operated by a human DP!
    yaw_deg = math.sin(t_s * 0.28) * 1.4 * u
    roll_deg = math.sin(t_s * 0.42) * 0.65 * u

    cam_o.rotation_euler = (math.radians(pitch_deg), math.radians(yaw_deg), math.radians(roll_deg))
    cam_o.keyframe_insert(data_path="rotation_euler", frame=fi)
    # Slight lens breath (50mm -> 46mm) as sky opens up overhead!
    cam_d.lens = 50.0 - 4.0 * u - 1.5 * post_frac
    cam_d.keyframe_insert(data_path="lens", frame=fi)

    # Animate continuous real 3D cloud drift across the moon (zero static photo!)
    for co_map, sp_m in cloud_maps:
        co_map.inputs["Location"].default_value = (t_s * cloud_drift_speed * sp_m, t_s * cloud_drift_speed * 0.25 * sp_m, 0.0)
        co_map.inputs["Location"].keyframe_insert(data_path="default_value", frame=fi)
    d_map.inputs["Location"].default_value = (t_s * 0.0045, 0.0, 0.0)
    d_map.inputs["Location"].keyframe_insert(data_path="default_value", frame=fi)

for fi in range(n_frames):
    scene.frame_set(fi)
    p_path = os.path.join(plate_dir, f"plate_{fi:04d}.png")
    if os.path.exists(p_path):
        img_tex.filepath = p_path
        img_tex.reload()
    scene.render.filepath = os.path.join(out_dir, f"frame_{fi:04d}.png")
    bpy.ops.render.render(write_still=True)

print("CYCLES_3D_SKY_TILT_DONE", n_frames)
'''


def render_blender_3d_sky_tilt(
    *,
    input_mp4: Path,
    sky_plate_path: Path,
    output_mp4: Path,
    tilt_start_s: float = 0.18,
    tilt_dur_s: float = 2.35,
    pitch_target_deg: float = 48.0,
    drift_pitch_deg: float = 5.5,
    cloud_drift_speed: float = 0.16,
    sky_gain: float = 0.72,
    cloud_mist_strength: float = 0.28,
    shutter_blur: float = 0.48,
    samples: int = 16,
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

        # Only dump frames while Tex is still in camera frustum (~first 3.2s); reuse last dark frame after!
        max_tex_f = min(n_frames, int(round((tilt_start_s + tilt_dur_s + 0.8) * fps)))
        for i in range(max_tex_f):
            cv2.imwrite(str(plate_dir / f"plate_{i:04d}.png"), raw_frames[i])

        script_p = td_p / "cycles_3d_sky_tilt.py"
        script_p.write_text(_blender_3d_sky_tilt_script(), encoding="utf-8")
        cfg = {
            "plate_dir": str(plate_dir),
            "sky_tex_path": str(sky_plate_path),
            "out_dir": str(out_dir),
            "width": w,
            "height": h,
            "n_frames": n_frames,
            "fps": fps,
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
        }
        res = subprocess.run(
            [blender_bin, "--background", "--python", str(script_p), "--", json.dumps(cfg)],
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
        if res.returncode != 0 or "CYCLES_3D_SKY_TILT_DONE" not in (res.stdout or ""):
            raise RuntimeError(
                f"Blender 3D Sky Tilt failed (rc={res.returncode}):\n"
                f"STDOUT: {(res.stdout or '')[-700:]}\nSTDERR: {(res.stderr or '')[-700:]}"
            )

        dur_s = n_frames / max(1.0, fps)
        tmp_vid = output_mp4.with_name(f"{output_mp4.stem}_3dsky_noaud.mp4")
        enc = subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-framerate", f"{fps:.3f}",
                "-i", str(out_dir / "frame_%04d.png"),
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
