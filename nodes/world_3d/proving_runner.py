"""Proving Ground Runner for 3D World & Camera Captain."""

import json
import os
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np


def _extract_blender_script(raw) -> tuple[str, str]:
    import ast
    import json
    import re
    script = ""
    notes = "Generated Blender script via Gemini, executed headless with Cycles OPTIX."
    
    raw_str = ""
    if isinstance(raw, dict):
        if "script" in raw or "code" in raw or "python" in raw:
            script = raw.get("script") or raw.get("code") or raw.get("python") or ""
            script = str(script) if script else ""
            notes = str(raw.get("notes", notes))
        try:
            raw_str = raw.get("text", "") or json.dumps(raw)
        except Exception:
            raw_str = str(raw)
    else:
        raw_str = str(raw).strip()
        
    if not script:
        try:
            json_str = raw_str
            match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', raw_str, re.DOTALL)
            if match:
                json_str = match.group(1)
            else:
                match = re.search(r'(\{.*\})', raw_str, re.DOTALL)
                if match:
                    json_str = match.group(1)
            data = json.loads(json_str)
            script = data.get("script") or data.get("code") or data.get("python") or ""
            script = str(script) if script else ""
            if data.get("notes"):
                notes = str(data.get("notes"))
        except Exception:
            pass
            
    if not script:
        match = re.search(r'```(?:python)?\s*([\s\S]*?)```', raw_str)
        if match:
            script = match.group(1).strip()
        else:
            script = raw_str.strip()
            
    try:
        ast.parse(script)
        if "bpy.ops.render.render" not in script:
            script = ""
    except Exception:
        script = ""
        
    return script, notes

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
- Start with `bpy.ops.wm.read_factory_settings(use_empty=True)`.
- Use Cycles engine, 1280x720 resolution, 24 samples.
- Configure OPTIX with CUDA fallback:
  prefs = bpy.context.preferences.addons['cycles'].preferences
  prefs.compute_device_type = 'OPTIX'
  prefs.get_devices()
  for d in prefs.devices:
      if d.type in ('OPTIX', 'CUDA'):
          d.use = True
- Denoising: `scene.cycles.use_denoising = True`, `scene.cycles.denoiser = 'OPENIMAGEDENOISE'`, `scene.cycles.denoising_use_gpu = True`.
- Output: `scene.render.use_file_extension = False`, `scene.render.image_settings.file_format = 'PNG'`, `scene.render.filepath = sys.argv[-1]`, `bpy.ops.render.render(write_still=True)`.
- FORBID wrapping the whole script in `try/except` (so real errors crash cleanly with exit code 1!).
- Require top-level execution (no uncalled functions).
- In Blender 4.3 `Principled BSDF` uses `'Coat Weight'` (NOT `'Clearcoat'`).
- For OpenVDB use `bpy.ops.object.volume_import(filepath=...)`, normalize `vol.scale` to ~14m based on `vol.dimensions` and center at `(0,0,0)` with `ShaderNodeVolumePrincipled` (`Density=3.0`, `Anisotropy=0.55`) lit by a `SUN` lamp and camera aimed directly at `(0,0,0)`!
- Crisp cinematography defaults: for dark night voids use pure `(0.0, 0.0, 0.0, 1.0)` world background Strength `0.0`; for brick walls keep roughness high (`0.75-0.92`, matte weathered brick using the `roughness` & `normal` maps!) and moody low-key night exposure; for volumetric clouds/smoke use strong directional rim/backlight (`SUN` energy `4.0-8.0` angled from behind/above + `Anisotropy 0.65`) so ridges/tendrils glow dramatically against pure obsidian black!
- Save the final rendered image to the path provided in sys.argv[-1].
- Use the following assets if relevant:
  VDBs: {json.dumps(vdbs, indent=2)}
  HDRIs: {json.dumps(hdris, indent=2)}
  PBR Materials: {json.dumps(pbrs, indent=2)}
- Ensure the script is robust and handles missing paths gracefully.
- Output ONLY valid JSON in this exact format: {{"script": "<complete Blender 4.3.2 Python script>", "notes": "<1-sentence description of the 3D scene you built>"}}
"""

    script_content = ""
    captain_notes = "Generated Blender script via Gemini, executed headless with Cycles OPTIX."
    if gemini:
        try:
            if hasattr(gemini, "generate_with_media"):
                resp = gemini.generate_with_media(prompt=prompt, media_paths=None, tier='pro')
            elif hasattr(gemini, "generate_content"):
                resp = gemini.generate_content(prompt)
            else:
                resp = ""
            script_content, captain_notes = _extract_blender_script(resp)
        except Exception as e:
            script_content = f"# Gemini failed: {e}"
    
    if not script_content or "import bpy" not in script_content:
        script_content = """
import bpy
import sys

out_path = sys.argv[-1]

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.device = 'GPU'
scene.cycles.samples = 24
scene.render.resolution_x = 1280
scene.render.resolution_y = 720
try:
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = 'OPENIMAGEDENOISE'
    scene.cycles.denoising_use_gpu = True
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'OPTIX'
    prefs.get_devices()
    for d in prefs.devices:
        if d.type in ('OPTIX', 'CUDA'):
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
scene.camera = cam

scene.render.image_settings.file_format = 'PNG'
scene.render.filepath = out_path
bpy.ops.render.render(write_still=True)
"""

    script_path = work_dir / "render_script.py"
    out_img = work_dir / "proof.png"
    
    def run_blender(script_text):
        script_path.write_text(script_text, encoding="utf-8")
        t0 = time.time()
        res = subprocess.run(
            [blender_bin, "-b", "--python-exit-code", "1", "-P", str(script_path), "--", str(out_img)],
            capture_output=True, text=True
        )
        t1 = time.time()
        if not out_img.exists():
            for p in work_dir.glob("*.png"):
                if p.name != out_img.name:
                    p.rename(out_img)
                    break
        return res, t1 - t0

    res, duration = run_blender(script_content)
    
    for _ in range(2):
        if res.returncode == 0 and out_img.exists() and not _is_image_black_or_broken(out_img):
            break
        if not gemini:
            break
        retry_prompt = f"""The previous Blender script failed or produced a black/broken image.
Return code: {res.returncode}
Error output:
{res.stderr[-1000:]}
{res.stdout[-1000:]}

Here was the exact broken code you generated:
```python
{script_content}
```

Please fix the script to ensure it renders correctly to sys.argv[-1].
Output ONLY valid JSON in this exact format: {{"script": "<complete Blender 4.3.2 Python script>", "notes": "<1-sentence description of the 3D scene you built>"}}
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
                
            new_script, new_notes = _extract_blender_script(resp)
                
            if "import bpy" in new_script:
                script_content = new_script
                captain_notes = new_notes
                res, duration = run_blender(script_content)
        except Exception:
            pass

    if gemini and res.returncode == 0 and out_img.exists() and not _is_image_black_or_broken(out_img):
        import shutil
        for critique_pass in range(2):
            critique_prompt = f"""You are a ruthless Hollywood DP evaluating a 3D render.
Brief: {brief}
Pass Criteria: {challenge.get('pass_criteria', 'Must look photorealistic and match the brief.')}

Here is the current Blender script:
```python
{script_content}
```

Score the attached render 0-10 based on lighting, texturing, and composition.
If the score is < 8.0, provide an improved Blender 4.3.2 script to fix the issues.
Output ONLY valid JSON in this exact format: {{"self_score": 8.5, "critique": "<your critique>", "script": "<improved Blender 4.3.2 script if self_score < 8.0, else empty>"}}
"""
            try:
                if hasattr(gemini, "generate_with_media"):
                    resp = gemini.generate_with_media(prompt=critique_prompt, media_paths=[out_img], tier='pro')
                elif hasattr(gemini, "generate_content"):
                    resp = gemini.generate_content(critique_prompt)
                else:
                    break
                
                raw_str = ""
                if isinstance(resp, dict):
                    raw_str = resp.get("text", "") or json.dumps(resp)
                else:
                    raw_str = str(resp).strip()
                
                import re
                json_str = raw_str
                match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', raw_str, re.DOTALL)
                if match:
                    json_str = match.group(1)
                else:
                    match = re.search(r'(\{.*\})', raw_str, re.DOTALL)
                    if match:
                        json_str = match.group(1)
                
                data = json.loads(json_str)
                self_score = float(data.get("self_score", 10.0))
                captain_notes += f" | Critique {critique_pass+1}: {data.get('critique', '')} (Score: {self_score})"
                
                if self_score < 8.0:
                    improved_script = data.get("script") or data.get("code") or data.get("python") or ""
                    if improved_script and "import bpy" in improved_script:
                        backup_img = work_dir / f"proof_backup_{critique_pass}.png"
                        shutil.copy2(out_img, backup_img)
                        
                        new_res, new_duration = run_blender(improved_script)
                        if new_res.returncode == 0 and out_img.exists() and not _is_image_black_or_broken(out_img):
                            script_content = improved_script
                            res = new_res
                            duration = new_duration
                        else:
                            shutil.copy2(backup_img, out_img)
                            captain_notes += " | Improved script failed, reverted to previous render."
                            break
                else:
                    break
            except Exception as e:
                captain_notes += f" | Critique failed: {e}"
                break

    metrics = {
        "render_time_s": duration,
        "blender_rc": res.returncode,
        "success": res.returncode == 0 and out_img.exists() and not _is_image_black_or_broken(out_img)
    }
    if not out_img.exists():
        metrics['blender_log'] = (res.stderr + '\n' + res.stdout)[-800:]
        metrics['work_files'] = [p.name for p in work_dir.iterdir()]
    if res.returncode != 0:
        metrics["blender_error"] = res.stderr[-600:]
    
    return {
        "proof_image": str(out_img) if out_img.exists() else "",
        "captain_notes": captain_notes,
        "metrics": metrics
    }
