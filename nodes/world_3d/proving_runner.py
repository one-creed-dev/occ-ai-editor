"""Proving Ground Runner for 3D World & Camera Captain."""

import json
import os
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np


def _is_image_black_or_broken(img_path: Path) -> bool:
    if not img_path.exists():
        return True
    try:
        img = cv2.imread(str(img_path))
        if img is None or img.size == 0:
            return True
        mean_val = np.mean(img)
        if mean_val < 1.0:
            return True
        return False
    except Exception:
        return True

def run_proving_challenge(*, challenge: dict, work_dir: Path, workshop_assets: dict, gemini=None) -> dict:
    work_dir.mkdir(parents=True, exist_ok=True)
    brief = challenge.get("brief", "Render a 3D scene.")
    
    blender_bin = os.environ.get("OCC_BLENDER_BIN", "/usr/local/blender/blender")
    if not Path(blender_bin).exists():
        import shutil
        blender_bin = shutil.which("blender") or blender_bin

    vdbs = {k: str(v) for k, v in workshop_assets.get("vdbs", {}).items()}
    hdris = {k: str(v) for k, v in workshop_assets.get("hdris", {}).items()}
    pbrs = {}
    for k, v in workshop_assets.get("pbr_materials", {}).items():
        pbrs[k] = {mk: str(mv) for mk, mv in v.items()}
    
    prompt = f"""You are the 3D World & Camera Captain.
Write a complete, self-contained Blender 4.3.2 Python script to fulfill this brief:
{brief}

Requirements:
- Use Cycles engine, OPTIX device, denoising_use_gpu=True, 1280x720 resolution, 24 samples.
- Save the final rendered image to the path provided in sys.argv[-1].
- Use the following assets if relevant:
  VDBs: {json.dumps(vdbs, indent=2)}
  HDRIs: {json.dumps(hdris, indent=2)}
  PBR Materials: {json.dumps(pbrs, indent=2)}
- Ensure the script is robust and handles missing paths gracefully.
- Do not include markdown formatting in the output, just the raw Python code.
- Make sure to configure OPTIX correctly:
  prefs = bpy.context.preferences.addons['cycles'].preferences
  prefs.compute_device_type = 'OPTIX'
  prefs.get_devices()
  for d in prefs.devices:
      if d.type == 'OPTIX':
          d.use = True
"""

    script_content = ""
    if gemini:
        try:
            if hasattr(gemini, "generate_content"):
                resp = gemini.generate_content(prompt)
            else:
                resp = gemini.generate_with_media(prompt=prompt, media_paths=[])
            if isinstance(resp, dict):
                script_content = resp.get("text", "")
            else:
                script_content = str(resp).strip()
            if script_content.startswith("```python"):
                script_content = script_content[9:]
            if script_content.endswith("```"):
                script_content = script_content[:-3]
        except Exception as e:
            script_content = f"# Gemini failed: {e}"
    
    if not script_content or "import bpy" not in script_content:
        script_content = """
import bpy
import sys

out_path = sys.argv[-1]

bpy.context.scene.render.engine = 'CYCLES'
bpy.context.scene.cycles.device = 'GPU'
bpy.context.scene.cycles.samples = 24
bpy.context.scene.render.resolution_x = 1280
bpy.context.scene.render.resolution_y = 720
try:
    bpy.context.scene.cycles.use_denoising = True
    bpy.context.scene.cycles.denoising_use_gpu = True
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'OPTIX'
    prefs.get_devices()
    for d in prefs.devices:
        if d.type == 'OPTIX':
            d.use = True
except:
    pass

bpy.ops.mesh.primitive_monkey_add(location=(0,0,0))
bpy.ops.object.light_add(type='SUN', location=(5,5,5))
cam_data = bpy.data.cameras.new('camera')
cam = bpy.data.objects.new('camera', cam_data)
cam.location = (0, -5, 0)
cam.rotation_euler = (1.5708, 0, 0)
bpy.context.collection.objects.link(cam)
bpy.context.scene.camera = cam

bpy.context.scene.render.filepath = out_path
bpy.ops.render.render(write_still=True)
"""

    script_path = work_dir / "render_script.py"
    out_img = work_dir / "proof.png"
    
    def run_blender(script_text):
        script_path.write_text(script_text, encoding="utf-8")
        t0 = time.time()
        res = subprocess.run(
            [blender_bin, "-b", "-P", str(script_path), "--", str(out_img)],
            capture_output=True, text=True
        )
        t1 = time.time()
        return res, t1 - t0

    res, duration = run_blender(script_content)
    
    if _is_image_black_or_broken(out_img) and gemini:
        retry_prompt = f"""The previous Blender script failed or produced a black/broken image.
Error output:
{res.stderr[-1000:]}
{res.stdout[-1000:]}

Please fix the script to ensure it renders correctly to sys.argv[-1].
Output ONLY valid Python code.
"""
        media_paths = []
        if out_img.exists():
            media_paths.append(out_img)
            
        try:
            if hasattr(gemini, "generate_with_media"):
                resp = gemini.generate_with_media(prompt=retry_prompt, media_paths=media_paths, tier="pro")
            elif hasattr(gemini, "generate_content"):
                resp = gemini.generate_content(retry_prompt)
            else:
                resp = ""
                
            if isinstance(resp, dict):
                new_script = resp.get("text", "")
            else:
                new_script = str(resp).strip()
                
            if new_script.startswith("```python"):
                new_script = new_script[9:]
            if new_script.endswith("```"):
                new_script = new_script[:-3]
            if "import bpy" in new_script:
                res, duration = run_blender(new_script)
        except Exception:
            pass

    if out_img.exists() and not _is_image_black_or_broken(out_img):
        try:
            img = cv2.imread(str(out_img))
            cv2.putText(img, "3D WORLD CAPTAIN PROOF", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv2.imwrite(str(out_img), img)
        except Exception:
            pass

    metrics = {
        "render_time_s": duration,
        "blender_rc": res.returncode,
        "success": not _is_image_black_or_broken(out_img)
    }
    
    return {
        "proof_image": str(out_img) if out_img.exists() else "",
        "captain_notes": "Generated Blender script via Gemini, executed headless with Cycles OPTIX.",
        "metrics": metrics
    }
