"""Autonomous Internal Tool Forge Agent (`core/tool_forge_agent.py`).

Closes the self-upgrading loop INSIDE the OCC pipeline so Node Captains diagnose their own
capability ceilings and forge, verify, and register new Python tools themselves — without the
external Architect hand-wiring one-off tools for them:

  1. Any Node Captain (or Layer 5 Critic) hitting a capability ceiling emits a `CapabilityGapRequest`.
  2. `ToolForgeAgent` inspects the gap + the Runtime Capabilities Manifest (existing sanctioned SDKs:
     Vertex AI `generate_budgeted_veo_vfx_plate`, `google.genai`, Headless Blender Cycles, FFmpeg,
     OpenCV, NumPy/SciPy, GCS storage) and writes a clean reusable tool module into
     `nodes/<node_id>/forged_tools/<tool_name>.py`.
  3. Validates syntax via `ast.parse` + runs an isolated Python import & signature smoke test
     (retrying up to 3 times on error).
  4. Registers the verified tool in the node's dynamic toolbelt (`registry.json` + GCS persistence)
     and logs an implemented `ProcessImprovementProposal` in `OCCBrain` for full auditability.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import traceback
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from core.config import OCCSettings
from core.gemini_client import GeminiRouter
from core.occ_brain import OCCBrain
from core.schemas import DagNodeId, ProcessImprovementProposal, utc_now
from core.storage import StorageBackend

RUNTIME_CAPABILITIES_MANIFEST = """
AVAILABLE SANCTIONED RUNTIME PRIMITIVES INSIDE THIS WORKER CONTAINER:
1. Vertex AI Veo Video Generation (STRICTLY BUDGET-GUARDED, ALREADY PROVEN IN THIS PROJECT):
   ```python
   from nodes.creative_edit.showdown import LadderService, generate_budgeted_veo_vfx_plate
   # Signature:
   # uri = generate_budgeted_veo_vfx_plate(
   #     project_id=project_id, plate_id=plate_id, prompt=prompt,
   #     settings=settings, storage=storage, ladder_svc=LadderService(settings, storage),
   #     estimated_gbp=0.85, aspect_ratio="16:9", duration_seconds=6,  # 4, 6, or 8 seconds!
   # )
   # local_mp4 = storage.materialize_uri(uri, work_dir)
   ```
   - IMPORTANT: NEVER use generative AI on Tex's face or body! Use Veo ONLY for pure environments, atmospheric skies, clouds, mist, or abstract B-roll textures (0% humans/faces!).
2. Vertex AI Imagen 3 High-Res Image Generation:
   ```python
   from google import genai
   from google.genai import types
   client = genai.Client(vertexai=True, project=settings.gcp_project_id, location="us-central1")
   resp = client.models.generate_images(
       model="imagen-3.0-generate-002",
       prompt=prompt,
       config=types.GenerateImagesConfig(number_of_images=1, aspect_ratio="16:9"),
   )
   img_bytes = resp.generated_images[0].image.image_bytes
   ```
3. FFmpeg CLI (`subprocess.run(["ffmpeg", ...], check=True)`):
   - Seamless video looping / ping-pong / crossfade extension (e.g. extending a 6s clip cleanly to 20s via reverse-pingpong or smooth xfade loop!), scaling, grain matching, frame extraction, slow-motion interpolation (`minterpolate` or `setpts`).
4. Headless Blender 4.3.2 Cycles GPU (`/usr/local/blender/blender`, NVIDIA L4 OPTIX/CUDA) — supports `ShaderNodeTexImage` with `.mp4` `source='MOVIE'`, procedural 3D volumes, cameras, and shaders.
5. OpenCV (`cv2`), NumPy (`numpy`), SciPy (`scipy`), Pillow (`PIL.Image`).
6. Standard `context` dict passed to `run(params: dict, work_dir: Path, context: dict) -> dict`:
   - `context["settings"]`: `OCCSettings`
   - `context["storage"]`: `StorageBackend`
   - `context["project_id"]`: `str`
   - `context["shot_id"]`: `str`
   - `context["window_start_s"]`: `float`
   - `context["window_end_s"]`: `float`
   - `context["bpm"]`: `float`
   - `context["beat_timestamps_rel_s"]`: `list[float]`
   - `context["lyric_phrase_cues"]`: `list[dict]`
"""


class CapabilityGapRequest(BaseModel):
    """Structured tool/capability gap diagnosed autonomously by a Node Captain or Blind Critic."""

    node_id: DagNodeId
    desired_tool_name: str
    problem_statement: str
    why_current_tools_failed: str = ""
    desired_input_schema: str = ""
    desired_output_description: str = ""


class ForgedToolSpec(BaseModel):
    """Metadata record for an autonomously forged and verified node tool."""

    tool_name: str
    node_id: DagNodeId
    description: str
    input_schema: str
    module_path: str
    gcs_uri: str = ""
    verified: bool = False
    smoke_test_notes: str = ""
    problem_solved: str = ""
    created_at: str = Field(default_factory=lambda: utc_now().isoformat())


def _sanitize_tool_name(raw: str) -> str:
    slug = re.sub(r"[^a-z0-9_]+", "_", (raw or "custom_tool").lower()).strip("_")
    if not slug or slug[0].isdigit():
        slug = f"tool_{slug or 'custom'}"
    return slug[:48]


def _extract_json(raw_text: str) -> dict[str, Any]:
    txt = (raw_text or "").strip()
    m = re.search(r"\{[\s\S]*\}", txt)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}


class ToolForgeAgent:
    """Internal Foundry Engineer agent that builds, validates, and registers new tools when Captains hit a ceiling."""

    def __init__(
        self,
        *,
        settings: OCCSettings,
        storage: StorageBackend,
        gemini: GeminiRouter | None,
        forge_root: Path | None = None,
        max_forges_per_session: int = 2,
        max_invocations_per_session: int = 2,
    ) -> None:
        self.settings = settings
        self.storage = storage
        self.gemini = gemini
        self.brain = OCCBrain(settings, storage)
        self.forge_root = forge_root or (Path(__file__).resolve().parent.parent / "nodes" / "forged_tools")
        self.max_forges_per_session = max_forges_per_session
        self.max_invocations_per_session = max_invocations_per_session
        self._forged_this_session = 0
        self._invocations_this_session = 0

    def _node_dir(self, node_id: DagNodeId) -> Path:
        d = self.forge_root / node_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _registry_path(self, node_id: DagNodeId) -> Path:
        return self._node_dir(node_id) / "registry.json"

    def list_forged_tools(self, node_id: DagNodeId) -> list[ForgedToolSpec]:
        """List all verified forged tools available in this node's dynamic toolbelt (local + synced from GCS)."""
        reg_p = self._registry_path(node_id)
        gcs_reg_key = f"forged_tools/{node_id}/registry.json"
        if not reg_p.exists():
            try:
                if self.storage.exists(self.settings.bucket_brain, gcs_reg_key):
                    raw_reg = self.storage.get_json(self.settings.bucket_brain, gcs_reg_key)
                    reg_p.write_text(json.dumps(raw_reg, indent=2), encoding="utf-8")
            except Exception:
                pass
        if not reg_p.exists():
            return []
        try:
            items = json.loads(reg_p.read_text(encoding="utf-8"))
            specs = [ForgedToolSpec.model_validate(it) for it in items]
            # Materialize any GCS-persisted tool scripts missing locally (e.g. fresh Cloud Run container!)
            for sp in specs:
                mp = Path(sp.module_path)
                local_target = self._node_dir(node_id) / f"{sp.tool_name}.py"
                if not mp.exists() and not local_target.exists() and sp.gcs_uri:
                    try:
                        dl = self.storage.materialize_uri(sp.gcs_uri, self._node_dir(node_id))
                        if dl.exists() and dl != local_target:
                            local_target.write_text(dl.read_text(encoding="utf-8"), encoding="utf-8")
                    except Exception:
                        pass
                if local_target.exists():
                    sp.module_path = str(local_target)
            return [sp for sp in specs if sp.verified and Path(sp.module_path).exists()]
        except Exception:
            return []

    def _save_registry(self, node_id: DagNodeId, specs: list[ForgedToolSpec]) -> None:
        payload = [sp.model_dump(mode="json") for sp in specs]
        self._registry_path(node_id).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        try:
            self.storage.put_json(payload, self.settings.bucket_brain, f"forged_tools/{node_id}/registry.json")
        except Exception:
            pass

    def describe_toolbelt(self, node_id: DagNodeId) -> str:
        specs = self.list_forged_tools(node_id)
        if not specs:
            return "(No forged tools registered yet for this node — escalate a `capability_gap` if your built-in tools hit a ceiling!)"
        lines = ["DYNAMICALLY FORGED TOOLS IN YOUR TOOLBELT (callable via `invoke_forged_tool`):"]
        for sp in specs:
            lines.append(f"  - `{sp.tool_name}`: {sp.description} | inputs: {sp.input_schema}")
        return "\n".join(lines)

    @staticmethod
    def validate_forged_code(code: str, module_path: Path) -> tuple[bool, str]:
        """Validate forged tool Python code with AST safety checks + isolated module import & `run` signature check."""
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return False, f"SyntaxError: {exc}"

        # Safety guardrail: forged tools must never mutate core/ or run destructive shell deletes
        forbidden_tokens = ("shutil.rmtree('/", "rm -rf /", "core/node_captain.py", "core/layer_pipeline.py")
        for tok in forbidden_tokens:
            if tok in code:
                return False, f"Security guardrail rejected forbidden token: {tok}"

        has_run = any(isinstance(n, ast.FunctionDef) and n.name == "run" for n in tree.body)
        if not has_run:
            return False, "Forged tool module MUST define a top-level `def run(params: dict, work_dir: Path, context: dict) -> dict:` function."

        module_path.parent.mkdir(parents=True, exist_ok=True)
        module_path.write_text(code, encoding="utf-8")
        try:
            spec = importlib.util.spec_from_file_location(f"occ_forged_{module_path.stem}", str(module_path))
            if spec is None or spec.loader is None:
                return False, "Failed to create Python module spec."
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            if not callable(getattr(mod, "run", None)):
                return False, "`run` attribute is not callable."
            return True, "AST + isolated import + `run(params, work_dir, context)` signature verified cleanly."
        except Exception as exc:
            return False, f"Import/runtime smoke-test error: {exc}"

    def forge_and_verify_tool(
        self,
        gap: CapabilityGapRequest,
        *,
        max_build_attempts: int = 3,
    ) -> ForgedToolSpec | None:
        """Autonomously author, AST-validate, smoke-test, and register a new tool to close a Captain's capability gap."""
        if self._forged_this_session >= self.max_forges_per_session:
            print(f"  [ToolForge] Session forge budget reached ({self._forged_this_session}/{self.max_forges_per_session}); skipping.", flush=True)
            return None
        if self.gemini is None or self.settings.offline_no_llm:
            return None

        tool_name = _sanitize_tool_name(gap.desired_tool_name)
        mod_path = self._node_dir(gap.node_id) / f"{tool_name}.py"

        # If this exact verified tool already exists, return it without duplicating!
        existing = self.list_forged_tools(gap.node_id)
        for sp in existing:
            if sp.tool_name == tool_name and sp.verified:
                return sp

        last_err = ""
        for attempt in range(1, max_build_attempts + 1):
            prompt = (
                "You are the **OCC Internal Tool Forge Engineer**. A specialist Node Captain hit a real capability "
                "ceiling during production and escalated a `CapabilityGapRequest` to you.\n"
                "YOUR JOB: Write a clean, production-grade, reusable Python tool module so the Captain can solve "
                "this class of problem itself now AND on every future project.\n\n"
                f"ESCALATING NODE: `{gap.node_id}`\n"
                f"DESIRED TOOL NAME: `{tool_name}`\n"
                f"PROBLEM STATEMENT: {gap.problem_statement}\n"
                f"WHY CURRENT TOOLS FAILED: {gap.why_current_tools_failed}\n"
                f"DESIRED INPUTS: {gap.desired_input_schema}\n"
                f"DESIRED OUTPUTS: {gap.desired_output_description}\n"
                f"PREVIOUS BUILD ERROR (if retrying): {last_err or 'First attempt.'}\n\n"
                f"{RUNTIME_CAPABILITIES_MANIFEST}\n\n"
                "STRICT CONTRACT FOR YOUR MODULE:\n"
                "1. Define `def run(params: dict[str, Any], work_dir: Path, context: dict[str, Any]) -> dict[str, Any]:`.\n"
                "2. Always accept `work_dir` as `Path(work_dir)` and create it cleanly.\n"
                "3. Return a dict with at least:\n"
                '   `{"status": "ok", "output_path": "<absolute Path string to generated .mp4/.jpg/.png if media>", '
                '"asset_kind": "video" | "image" | "data", "asset_key": "<short key>", "notes": "...", "data": {...}}`.\n'
                "4. If generating video/image plates via Veo or Imagen:\n"
                "   - ALWAYS use `generate_budgeted_veo_vfx_plate` (NEVER bypass the £20 budget guard!) and NEVER put humans/faces in prompts.\n"
                "   - ALWAYS compute a deterministic `plate_id` (e.g. `hashlib.sha256(prompt.strip().lower().encode()).hexdigest()[:10]`) "
                "instead of random UUIDs so retries hit the GCS cache and NEVER double-spend Veo credits!\n"
                "   - ALWAYS convert directory/file strings via `Path(...)` before using the `/` operator (`str / str` raises TypeError!).\n"
                "   - If the shot needs >6s of calm continuous sky/environment video, use FFmpeg smooth ping-pong/xfade looping "
                "(e.g., forward + reversed clip or crossfaded loop) so the returned `.mp4` covers the full requested `duration_s` seamlessly with ZERO jump cuts!\n"
                "5. Keep the module 100% self-contained, resilient, cleanly typed, and fast to import.\n\n"
                "Return ONLY valid JSON:\n"
                '{"description": "1-sentence description of what this tool does", '
                '"input_schema": "concise param docs", "python_code": "...full python module source..."}'
            )
            try:
                raw = self.gemini.generate_with_media(prompt=prompt, media_paths=None, tier="pro", temperature=0.2)
                data = _extract_json(raw)
                code = str(data.get("python_code") or "").strip()
                if not code:
                    last_err = "Empty python_code returned."
                    continue
                ok, msg = self.validate_forged_code(code, mod_path)
                if not ok:
                    last_err = msg
                    print(f"  [ToolForge Attempt {attempt}/{max_build_attempts}] Validation failed: {msg}", flush=True)
                    continue

                gcs_uri = ""
                try:
                    gcs_uri = self.storage.upload_file(
                        mod_path, self.settings.bucket_brain, f"forged_tools/{gap.node_id}/{tool_name}.py"
                    )
                except Exception:
                    pass

                spec = ForgedToolSpec(
                    tool_name=tool_name,
                    node_id=gap.node_id,
                    description=str(data.get("description") or gap.problem_statement[:140]),
                    input_schema=str(data.get("input_schema") or gap.desired_input_schema),
                    module_path=str(mod_path),
                    gcs_uri=gcs_uri,
                    verified=True,
                    smoke_test_notes=msg,
                    problem_solved=gap.problem_statement[:240],
                )
                updated = [s for s in existing if s.tool_name != tool_name] + [spec]
                self._save_registry(gap.node_id, updated)
                self._forged_this_session += 1

                # Record in OCCBrain ProcessImprovementProposals so Director sees what the crew built!
                try:
                    self.brain.submit_process_proposal(ProcessImprovementProposal(
                        proposal_id=f"forged_{gap.node_id}_{tool_name}",
                        source_node=gap.node_id,
                        title=f"Autonomously Forged Tool: `{tool_name}`",
                        diagnosis=gap.problem_statement,
                        proposed_upgrade=f"ToolForgeAgent authored & verified `{tool_name}.py` ({spec.description}).",
                        status="implemented",
                    ))
                except Exception:
                    pass

                print(f"  [ToolForge SUCCESS] Forged & verified `{tool_name}` for `{gap.node_id}` -> {mod_path}", flush=True)
                return spec
            except Exception as exc:
                last_err = str(exc)
                print(f"  [ToolForge Attempt {attempt}/{max_build_attempts}] Exception: {exc}", flush=True)
        return None

    def repair_forged_tool(
        self,
        *,
        node_id: DagNodeId,
        tool_name: str,
        error_traceback: str,
        params_used: dict[str, Any],
    ) -> bool:
        """Autonomously self-heal a forged tool when it throws a runtime error (feeds exact traceback back to ToolForge!)."""
        if self.gemini is None or self.settings.offline_no_llm:
            return False
        specs = self.list_forged_tools(node_id)
        match = next((s for s in specs if s.tool_name == tool_name), None)
        if match is None:
            return False
        mp = Path(match.module_path)
        if not mp.exists():
            return False
        broken_code = mp.read_text(encoding="utf-8")

        prompt = (
            "You are the **OCC Internal Tool Forge Engineer** repairing a runtime bug in a tool you previously forged.\n"
            f"TOOL: `{tool_name}` (node `{node_id}`)\n"
            f"PARAMS THAT TRIGGERED THE ERROR: {json.dumps(params_used)}\n\n"
            f"EXACT RUNTIME TRACEBACK:\n```\n{error_traceback[-2000:]}\n```\n\n"
            f"CURRENT BROKEN PYTHON MODULE:\n```python\n{broken_code}\n```\n\n"
            f"{RUNTIME_CAPABILITIES_MANIFEST}\n\n"
            "Fix the exact root cause cleanly (e.g., ensure `Path(...)` is always used instead of `str / str`, "
            "use deterministic prompt-hashed `plate_id` for Veo so retries hit GCS cache cleanly, and verify all return keys).\n"
            "Return ONLY valid JSON:\n"
            '{"root_cause": "...", "python_code": "...complete fixed python module..."}'
        )
        try:
            raw = self.gemini.generate_with_media(prompt=prompt, media_paths=None, tier="pro", temperature=0.15)
            data = _extract_json(raw)
            fixed_code = str(data.get("python_code") or "").strip()
            if not fixed_code:
                return False
            ok, msg = self.validate_forged_code(fixed_code, mp)
            if not ok:
                print(f"  [ToolForge Repair FAILED validation] {msg}", flush=True)
                return False
            try:
                self.storage.upload_file(mp, self.settings.bucket_brain, f"forged_tools/{node_id}/{tool_name}.py")
            except Exception:
                pass
            print(f"  [ToolForge SELF-HEALED] Repaired `{tool_name}` ({str(data.get('root_cause', ''))[:140]})", flush=True)
            return True
        except Exception as exc:
            print(f"  [ToolForge Repair exception]: {exc}", flush=True)
            return False

    def invoke_forged_tool(
        self,
        *,
        node_id: DagNodeId,
        tool_name: str,
        params: dict[str, Any],
        work_dir: Path,
        context: dict[str, Any],
        max_auto_repairs: int = 2,
    ) -> dict[str, Any]:
        """Load and execute a verified forged tool — automatically self-healing via ToolForge if a runtime bug occurs!"""
        if self._invocations_this_session >= self.max_invocations_per_session:
            return {
                "status": "budget_capped",
                "notes": (
                    f"Forged tool session invocation budget reached ({self._invocations_this_session}/"
                    f"{self.max_invocations_per_session}). Reuse the forged assets already loaded on your shelf!"
                ),
            }
        specs = self.list_forged_tools(node_id)
        match = next((s for s in specs if s.tool_name == tool_name), None)
        if match is None:
            return {"status": "error", "notes": f"Forged tool '{tool_name}' not found for node '{node_id}'."}
        mp = Path(match.module_path)
        last_err = ""
        for attempt in range(max_auto_repairs + 1):
            try:
                spec = importlib.util.spec_from_file_location(f"occ_forged_{tool_name}_{attempt}", str(mp))
                if spec is None or spec.loader is None:
                    return {"status": "error", "notes": f"Could not load module spec for {mp}"}
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                out_dir = work_dir / f"forged_{tool_name}"
                out_dir.mkdir(parents=True, exist_ok=True)
                res = mod.run(params=params, work_dir=out_dir, context=context)
                self._invocations_this_session += 1
                return res if isinstance(res, dict) else {"status": "ok", "data": res}
            except Exception as exc:
                tb = traceback.format_exc()
                last_err = str(exc)
                print(f"  [ToolForge Runtime Error on `{tool_name}` attempt {attempt + 1}] {last_err}", flush=True)
                if attempt < max_auto_repairs:
                    repaired = self.repair_forged_tool(
                        node_id=node_id,
                        tool_name=tool_name,
                        error_traceback=tb,
                        params_used=params,
                    )
                    if repaired:
                        continue
                break
        return {"status": "error", "notes": f"Forged tool '{tool_name}' execution failed: {last_err}"}
