"""Autonomous Studio-Wide Department Audit & Weekly Tech Check (`core/department_audit.py`).

Lets EVERY Captain (and the In-Context Blind Critic) inspect its own real department files,
prune legacy rule clutter, run its 7-day tech & technique landscape check, and author its own
clean `DepartmentProfile` (`gs://occ-brain-preferences/departments/<node_id>/profile.json`).

The Architect NEVER writes a Captain's capabilities manifest for them — each Captain inspects
its own department code and authors its own tools, capabilities, principles, run debrief,
and honest feedback for the Director.
"""

from __future__ import annotations

import ast
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.config import OCCSettings
from core.constitution import (
    STUDIO_CAPTAIN_ROSTER,
    CaptainRunDebrief,
    DepartmentProfile,
    DepartmentProfileStore,
    DepartmentToolItem,
    format_constitution_for_prompt,
    needs_weekly_tech_check,
)
from core.gemini_client import GeminiRouter
from core.storage import StorageBackend

REPO_ROOT = Path(__file__).resolve().parent.parent

# Exact rule-hygiene cleanup approved by the Director (keeps clean core rules, strips legacy/shot-specific clutter)
RULES_KEEP_IDS_BY_NODE: dict[str, set[str] | None] = {
    "creative_edit": {
        "seed_edit_genai_brief_only",
        "seed_edit_respect_punchline_holds",
        "rule_creative_edit_420fcfd5",
        "rule_creative_edit_47df58fc",
        "rule_creative_edit_cd0a0091",
        "seed_creative_exact_reference_windows",
    },
    "vfx_foundry": None,  # Keep all 3 core rules
    "captions": {
        "seed_captions_zero_overlap",
        "rule_captions_exclude_adlibs",
    },
    "catalog_manager": None,  # Keep all 2 core rules
    "base_take": None,  # Keep all 3 for now (Captain will internalize)
    "final_composite": None,  # Keep all 2 core rules
    "color_grade": set(),  # Prune all 8 overly-specific legacy rules; Captain owns general craft
    "3d_set_world": set(),  # Prune legacy Gothic/forehead/5s patches; Captain owns general craft
    "sync_audio": set(),  # Prune hardcoded faster-whisper / monotonic jargon
    "set_matte": set(),  # Prune hardcoded 720x1280 9:16 leftover
}


def scan_department_code_inventory(dept_paths: list[str]) -> str:
    """Read-only AST summary of the Python modules currently sitting in a Captain's department."""
    lines: list[str] = []
    files: list[Path] = []
    for rel in dept_paths:
        p = REPO_ROOT / rel
        if p.is_file() and p.suffix == ".py":
            files.append(p)
        elif p.is_dir():
            files.extend(sorted(p.rglob("*.py")))

    seen: set[Path] = set()
    for fp in files:
        if fp in seen or fp.name == "__init__.py" or "__pycache__" in fp.parts:
            continue
        seen.add(fp)
        rel_p = str(fp.relative_to(REPO_ROOT))
        try:
            src = fp.read_text(encoding="utf-8", errors="ignore")
            tree = ast.parse(src)
            doc = (ast.get_docstring(tree) or "").strip().splitlines()
            doc_first = doc[0][:140] if doc else "(no docstring)"
            funcs = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and not n.name.startswith("_")][:10]
            lines.append(f"- `{rel_p}` ({len(src.splitlines())} lines): {doc_first} | exports: {', '.join(funcs)}")
        except Exception as exc:
            lines.append(f"- `{rel_p}`: (parse error: {exc})")
    return "\n".join(lines) if lines else "(No Python files found in department folder yet.)"


def cleanup_legacy_rules_and_veo_tools(settings: OCCSettings, storage: StorageBackend) -> dict[str, Any]:
    """Prune Director-approved legacy rules from OCCBrain and archive the old Veo night-sky forged script."""
    report: dict[str, Any] = {"rules_pruned": {}, "forged_tools_archived": []}

    # 1. Clean legacy OCCBrain rules per department
    for node_id, keep_ids in RULES_KEEP_IDS_BY_NODE.items():
        if keep_ids is None:
            continue
        key = f"nodes/{node_id}/rules.json"
        if not storage.exists(settings.bucket_brain, key):
            continue
        raw = storage.get_json(settings.bucket_brain, key)
        if isinstance(raw, list):
            kept = [r for r in raw if isinstance(r, dict) and r.get("rule_id") in keep_ids]
            pruned_n = len(raw) - len(kept)
            storage.put_json(kept, settings.bucket_brain, key)
            report["rules_pruned"][node_id] = {"kept": len(kept), "pruned": pruned_n}
        elif isinstance(raw, dict) and isinstance(raw.get("rules"), list):
            old_rules = raw["rules"]
            kept = [r for r in old_rules if isinstance(r, dict) and r.get("rule_id") in keep_ids]
            pruned_n = len(old_rules) - len(kept)
            raw["rules"] = kept
            storage.put_json(raw, settings.bucket_brain, key)
            report["rules_pruned"][node_id] = {"kept": len(kept), "pruned": pruned_n}

    # 2. Archive/remove old Veo night-sky script from 3d_set_world forged tool registry
    reg_key = "forged_tools/3d_set_world/registry.json"
    if storage.exists(settings.bucket_brain, reg_key):
        reg = storage.get_json(settings.bucket_brain, reg_key)
        if isinstance(reg, list):
            kept_tools = [t for t in reg if t.get("tool_name") != "generate_living_night_sky_video"]
            if len(kept_tools) != len(reg):
                storage.put_json(kept_tools, settings.bucket_brain, reg_key)
                report["forged_tools_archived"].append("3d_set_world/generate_living_night_sky_video.py")
    local_reg = REPO_ROOT / "nodes" / "forged_tools" / "3d_set_world" / "registry.json"
    if local_reg.exists():
        try:
            reg_l = json.loads(local_reg.read_text(encoding="utf-8"))
            if isinstance(reg_l, list):
                local_reg.write_text(
                    json.dumps([t for t in reg_l if t.get("tool_name") != "generate_living_night_sky_video"], indent=2),
                    encoding="utf-8",
                )
        except Exception:
            pass
    return report


def _extract_json(raw: str) -> dict[str, Any]:
    txt = (raw or "").strip()
    m = re.search(r"\{[\s\S]*\}", txt)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}


def audit_single_department(
    *,
    roster_entry: dict[str, Any],
    settings: OCCSettings,
    storage: StorageBackend,
    gemini: GeminiRouter,
    latest_project_summary: str = "",
) -> DepartmentProfile:
    """Have one Captain autonomously inspect its own department, run its weekly tech check, and author its profile."""
    node_id = roster_entry["node_id"]
    captain_title = roster_entry["captain_title"]
    today_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    code_inv = scan_department_code_inventory(roster_entry.get("dept_dirs") or [])

    # Load cleaned OCCBrain rules & ops_memory for this department
    rules_txt = "(None — clean slate; author your own domain craft principles!)"
    r_key = f"nodes/{node_id}/rules.json"
    if storage.exists(settings.bucket_brain, r_key):
        raw_r = storage.get_json(settings.bucket_brain, r_key)
        r_list = raw_r if isinstance(raw_r, list) else raw_r.get("rules", [])
        if r_list:
            rules_txt = "\n".join(f"  - {r.get('directive', '')}" for r in r_list if isinstance(r, dict))

    ops_txt = "(No ops memory logged yet.)"
    o_key = f"nodes/{node_id}/ops_memory.json"
    if storage.exists(settings.bucket_brain, o_key):
        try:
            ops_txt = json.dumps(storage.get_json(settings.bucket_brain, o_key))[:1400]
        except Exception:
            pass

    prompt = (
        f"You are the **{captain_title}** (`{node_id}`) at One Creed Collective Studio.\n"
        f"TODAY'S DATE: {today_iso}\n"
        f"YOUR MISSION: {roster_entry['mission']}\n\n"
        f"{format_constitution_for_prompt()}\n\n"
        "You are taking full ownership of your department right now. The Architect is stepping out of production — "
        "YOU are the domain expert in charge of your tools, your techniques, your craft standards, and your honest "
        "communication with the Director (Alex).\n\n"
        f"EXISTING CODE / SCRIPTS CURRENTLY IN YOUR DEPARTMENT FOLDER:\n{code_inv}\n\n"
        f"REMAINING DEPARTMENT RULES KEPT AFTER CLEANUP:\n{rules_txt}\n\n"
        f"RECENT OPS MEMORY IN YOUR DEPARTMENT:\n{ops_txt}\n\n"
        f"LATEST STUDIO PROJECT CONTEXT:\n{latest_project_summary or 'Active project: little_history_reel_3 (3:01 monochrome music video).'}\n\n"
        "STRICT GROUND-TRUTH HONESTY RULE: ONLY report tools, formats, or capabilities as `active` if they literally "
        "exist in your code inventory above. NEVER claim you already built 3D volumetric clouds, 32-bit EXRs, or any "
        "upgrade if it is NOT in the code inventory above — instead, mark the current tool `needs_upgrade` and state "
        "honestly what is missing today!\n\n"
        "CONDUCT YOUR DEPARTMENT AUDIT & INITIAL WEEKLY TECH CHECK NOW:\n"
        "1. **Tools & Capabilities (`tools_and_capabilities`)**: Inspect the actual files in your department AND the "
        "best Hollywood 2024+ real-craft engines/libraries you can run. Mark anything dated or limited as `needs_upgrade` "
        "(for example, if a rig only supports 2D plates instead of real 3D volumetrics, call it out honestly!) or `deprecated`.\n"
        "2. **Techniques (`techniques`)**: List 4-7 crisp, current techniques your department knows (Hollywood 2024 craft first; "
        "note generative AI only as last-resort escalation if relevant to your role).\n"
        "3. **Weekly Tech Check (`tech_check_summary`)**: 1-2 plain-English sentences noting what is state-of-the-art in your "
        f"discipline as of {today_iso} and whether any new tool/model/technique should be on your radar.\n"
        "4. **Department Principles & Learnings (`principles_and_learnings`)**: 3-6 concise, clean, generalizable craft principles "
        "(NO rigid copy-paste shot hacks or legacy 9:16 leftovers!).\n"
        "5. **Last Run Debrief (`last_run_debrief`)**: Plain-English summary of where your department stands right now and "
        "how we got to our current best work (focus ONLY on the current winning state & key lessons, not dead throwaway attempts!).\n"
        "6. **Feedback for the Director (`feedback_for_director`)**: 2-4 direct, candid, human bullet points to Alex — "
        "what's messy in your department, what you want to upgrade first, or what you need from briefs/upstream Captains.\n\n"
        "Write in clear, confident, human studio language (NO robotic jargon, NO dbt terms, NO flattery).\n"
        "Return ONLY valid JSON:\n"
        "{\n"
        '  "tech_check_summary": "...",\n'
        '  "tools_and_capabilities": [{"name": "...", "kind": "engine|script|library|model", "status": "active|needs_upgrade|deprecated", "summary": "...", "file_path": "..."}],\n'
        '  "techniques": ["..."],\n'
        '  "principles_and_learnings": ["..."],\n'
        '  "last_run_debrief": {"run_status": "clean|friction|audited", "how_we_got_here": "...", "winning_take_summary": "...", "genai_justification": ""},\n'
        '  "feedback_for_director": ["..."],\n'
        '  "audit_summary": "1-sentence overall readiness summary"\n'
        "}"
    )

    raw = gemini.generate_with_media(prompt=prompt, media_paths=None, tier="pro", temperature=0.25)
    data = _extract_json(raw)

    tools: list[DepartmentToolItem] = []
    for item in (data.get("tools_and_capabilities") or [])[:10]:
        if isinstance(item, dict) and item.get("name"):
            st_val = str(item.get("status") or "active")
            if st_val not in ("active", "needs_upgrade", "deprecated"):
                st_val = "active"
            tools.append(
                DepartmentToolItem(
                    name=str(item["name"]),
                    kind=str(item.get("kind") or "tool"),
                    status=st_val,  # type: ignore[arg-type]
                    summary=str(item.get("summary") or ""),
                    file_path=str(item.get("file_path") or ""),
                )
            )

    deb_raw = data.get("last_run_debrief") if isinstance(data.get("last_run_debrief"), dict) else {}
    r_stat = str(deb_raw.get("run_status") or "audited")
    if r_stat not in ("clean", "friction", "audited", "idle"):
        r_stat = "audited"

    prof = DepartmentProfile(
        node_id=node_id,
        captain_title=captain_title,
        layer_id=roster_entry["layer_id"],
        layer_title=roster_entry["layer_title"],
        is_critic=bool(roster_entry.get("is_critic", False)),
        mission=roster_entry["mission"],
        last_tech_check_date=today_iso,
        tech_check_summary=str(data.get("tech_check_summary") or ""),
        tools_and_capabilities=tools,
        techniques=[str(x) for x in (data.get("techniques") or [])[:8]],
        principles_and_learnings=[str(x) for x in (data.get("principles_and_learnings") or [])[:8]],
        last_run_debrief=CaptainRunDebrief(
            run_status=r_stat,  # type: ignore[arg-type]
            how_we_got_here=str(deb_raw.get("how_we_got_here") or ""),
            winning_take_summary=str(deb_raw.get("winning_take_summary") or ""),
            genai_justification=str(deb_raw.get("genai_justification") or ""),
        ),
        feedback_for_director=[str(x) for x in (data.get("feedback_for_director") or [])[:5]],
        audit_summary=str(data.get("audit_summary") or ""),
    )

    DepartmentProfileStore(settings, storage).save(prof)
    return prof


def run_weekly_tech_check_if_due(
    *,
    node_id: str,
    settings: OCCSettings,
    storage: StorageBackend,
    gemini: GeminiRouter | None,
    max_age_days: int = 7,
) -> DepartmentProfile | None:
    """Automatically refresh a Captain's landscape/tech check if >= 7 days have passed since its last check."""
    store = DepartmentProfileStore(settings, storage)
    prof = store.load(node_id)
    if gemini is None or settings.offline_no_llm:
        return prof
    if not needs_weekly_tech_check(prof, max_age_days=max_age_days):
        return prof
    entry = next((r for r in STUDIO_CAPTAIN_ROSTER if r["node_id"] == node_id), None)
    if entry is None:
        return prof
    return audit_single_department(roster_entry=entry, settings=settings, storage=storage, gemini=gemini)


def run_full_studio_audit(
    *,
    settings: OCCSettings,
    storage: StorageBackend,
    gemini: GeminiRouter,
    clean_legacy_first: bool = True,
) -> dict[str, Any]:
    """Clean legacy clutter and run a real autonomous Department Audit across all 10 studio departments."""
    cleanup_report = cleanup_legacy_rules_and_veo_tools(settings, storage) if clean_legacy_first else {}
    latest_summary = (
        "Active project `little_history_reel_3` (3:01 monochrome UK rap music video for Tex). "
        "Recent focus: `2:42` Outro upward sky pan — the last run mistakenly wrapped a Veo AI video clip onto a 2D dome "
        "(which blew out to bright white after Layer 3 DI and regressed a forehead top-edge fade). "
        "The Director just mandated Hollywood 2024 craft first: real 3D volumetric clouds in Blender Cycles have NOT been "
        "built yet — `cinema_camera_rig.py` currently only uses a 2D image/video sky dome and flat 2D emission planes."
    )

    profiles: dict[str, DepartmentProfile] = {}
    errors: dict[str, str] = {}

    with ThreadPoolExecutor(max_workers=5) as pool:
        futs = {
            pool.submit(
                audit_single_department,
                roster_entry=entry,
                settings=settings,
                storage=storage,
                gemini=gemini,
                latest_project_summary=latest_summary,
            ): entry["node_id"]
            for entry in STUDIO_CAPTAIN_ROSTER
        }
        for fut in as_completed(futs):
            nid = futs[fut]
            try:
                p = fut.result()
                profiles[nid] = p
                print(
                    f"  [AUDIT DONE] {p.captain_title} ({nid}): {len(p.tools_and_capabilities)} tools, "
                    f"{len(p.principles_and_learnings)} principles, {len(p.feedback_for_director)} Director notes | {p.audit_summary[:100]}",
                    flush=True,
                )
            except Exception as exc:
                errors[nid] = str(exc)
                print(f"  [AUDIT ERROR] {nid}: {exc}", flush=True)

    ordered = [profiles[r["node_id"]].model_dump(mode="json") for r in STUDIO_CAPTAIN_ROSTER if r["node_id"] in profiles]
    return {
        "cleanup_report": cleanup_report,
        "audited_count": len(ordered),
        "errors": errors,
        "profiles": ordered,
    }
