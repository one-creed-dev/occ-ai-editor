"""Autonomous Studio-Wide Department Audit, Captains' Standup & Work Order Engine (`core/department_audit.py`).

Implements the Two-Lane Feedback Loop:
  - Lane A (`run_captains_standup`): Peer Captain <-> Captain technical handoffs resolved directly between
    Captains into Agreed Handoff Contracts without bothering the Director.
  - Lane B (`decide_director_feedback`, `send_direct_instruction_to_captain`, `execute_captain_work_orders`):
    Strictly Director-level decisions (Approve -> Work Order / Park / Push Back + Direct Notes) executed
    autonomously by the responsible Captain on its own exclusively owned department files.
"""

from __future__ import annotations

import ast
import hashlib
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
    DirectorFeedbackItem,
    PeerHandoffRequest,
    StudioStandupReport,
    format_constitution_for_prompt,
    needs_weekly_tech_check,
)
from core.gemini_client import GeminiRouter
from core.schemas import DagNodeId
from core.storage import StorageBackend

REPO_ROOT = Path(__file__).resolve().parent.parent
VALID_NODE_IDS = {r["node_id"] for r in STUDIO_CAPTAIN_ROSTER}

# Exact rule-hygiene cleanup approved by the Director
RULES_KEEP_IDS_BY_NODE: dict[str, set[str] | None] = {
    "creative_edit": {
        "seed_edit_genai_brief_only",
        "seed_edit_respect_punchline_holds",
        "rule_creative_edit_420fcfd5",
        "rule_creative_edit_47df58fc",
        "rule_creative_edit_cd0a0091",
        "seed_creative_exact_reference_windows",
    },
    "vfx_foundry": None,
    "captions": {"seed_captions_zero_overlap", "rule_captions_exclude_adlibs"},
    "catalog_manager": None,
    "base_take": None,
    "final_composite": None,
    "color_grade": set(),
    "3d_set_world": set(),
    "sync_audio": set(),
    "set_matte": set(),
}


def scan_department_code_inventory(dept_paths: list[str]) -> str:
    """Read-only AST summary of the Python modules exclusively owned by a Captain."""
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
    for node_id, keep_ids in RULES_KEEP_IDS_BY_NODE.items():
        if keep_ids is None:
            continue
        key = f"nodes/{node_id}/rules.json"
        if not storage.exists(settings.bucket_brain, key):
            continue
        raw = storage.get_json(settings.bucket_brain, key)
        if isinstance(raw, list):
            kept = [r for r in raw if isinstance(r, dict) and r.get("rule_id") in keep_ids]
            storage.put_json(kept, settings.bucket_brain, key)
            report["rules_pruned"][node_id] = {"kept": len(kept), "pruned": len(raw) - len(kept)}
        elif isinstance(raw, dict) and isinstance(raw.get("rules"), list):
            old_rules = raw["rules"]
            kept = [r for r in old_rules if isinstance(r, dict) and r.get("rule_id") in keep_ids]
            raw["rules"] = kept
            storage.put_json(raw, settings.bucket_brain, key)
            report["rules_pruned"][node_id] = {"kept": len(kept), "pruned": len(old_rules) - len(kept)}

    reg_key = "forged_tools/3d_set_world/registry.json"
    if storage.exists(settings.bucket_brain, reg_key):
        reg = storage.get_json(settings.bucket_brain, reg_key)
        if isinstance(reg, list):
            kept_tools = [t for t in reg if t.get("tool_name") != "generate_living_night_sky_video"]
            if len(kept_tools) != len(reg):
                storage.put_json(kept_tools, settings.bucket_brain, reg_key)
                report["forged_tools_archived"].append("3d_set_world/generate_living_night_sky_video.py")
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


def _short_id(prefix: str, text: str) -> str:
    return f"{prefix}_{hashlib.sha256(text.encode('utf-8')).hexdigest()[:8]}"


def _peer_roster_summary(self_node: str) -> str:
    return "\n".join(
        f"  - `{r['node_id']}` ({r['captain_title']}): {r['mission']}"
        for r in STUDIO_CAPTAIN_ROSTER
        if r["node_id"] != self_node
    )


def audit_single_department(
    *,
    roster_entry: dict[str, Any],
    settings: OCCSettings,
    storage: StorageBackend,
    gemini: GeminiRouter,
    latest_project_summary: str = "",
) -> DepartmentProfile:
    """Have one Captain audit its strictly owned files and emit clean Lane A (peer) + Lane B (Director) feedback."""
    node_id: DagNodeId = roster_entry["node_id"]
    captain_title = roster_entry["captain_title"]
    today_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    store = DepartmentProfileStore(settings, storage)
    existing = store.load(node_id)

    code_inv = scan_department_code_inventory(roster_entry.get("dept_dirs") or [])

    rules_txt = "(None — clean slate; author your own domain craft principles!)"
    r_key = f"nodes/{node_id}/rules.json"
    if storage.exists(settings.bucket_brain, r_key):
        raw_r = storage.get_json(settings.bucket_brain, r_key)
        r_list = raw_r if isinstance(raw_r, list) else raw_r.get("rules", [])
        if r_list:
            rules_txt = "\n".join(f"  - {r.get('directive', '')}" for r in r_list if isinstance(r, dict))

    existing_direct = list(existing.direct_instructions_from_director) if existing else []
    preserved_orders = (
        [f for f in existing.director_feedback if f.status in ("approved", "parked", "pushed_back", "completed")]
        if existing
        else []
    )
    direct_txt = "\n".join(f"  - {d}" for d in existing_direct) if existing_direct else "(None yet)"

    prompt = (
        f"You are the **{captain_title}** (`{node_id}`) at One Creed Collective Studio.\n"
        f"TODAY'S DATE: {today_iso}\n"
        f"YOUR EXCLUSIVE MISSION: {roster_entry['mission']}\n"
        f"STRICTLY OUT OF YOUR SCOPE (ZERO OVERLAP — NEVER CLAIM OR REVIEW THESE!): {roster_entry.get('out_of_scope', '')}\n\n"
        f"{format_constitution_for_prompt()}\n\n"
        f"PEER CAPTAINS IN THE STUDIO (route technical handoff requests directly to them via `peer_handoffs_sent`, NOT to the Director!):\n"
        f"{_peer_roster_summary(node_id)}\n\n"
        f"FILES EXCLUSIVELY OWNED BY YOUR DEPARTMENT:\n{code_inv}\n\n"
        f"REMAINING DEPARTMENT RULES:\n{rules_txt}\n\n"
        f"DIRECT INSTRUCTIONS FROM DIRECTOR ALEX (HONOR STRICTLY):\n{direct_txt}\n\n"
        f"LATEST STUDIO CONTEXT:\n{latest_project_summary or 'Active project: little_history_reel_3 (3:01 monochrome UK rap music video).'}\n\n"
        "STRICT GROUND-TRUTH & ZERO-OVERLAP RULES:\n"
        "- ONLY list files/tools that ACTUALLY exist in your exclusively owned files above! NEVER claim another Captain's files.\n"
        "- NEVER claim an upgrade (e.g. 3D volumetric clouds, 32-bit EXRs, MFA aligner) is ALREADY built if it is not in your files — flag the current file `needs_upgrade` instead!\n"
        "- TWO-LANE FEEDBACK SEPARATION (CRITICAL!):\n"
        "  * **Lane A (`peer_handoffs_sent`)**: Any technical handoff request meant for ANOTHER Captain (e.g. EXR bit-depth, matte edge handoff, drama_map consumption, audio stems) MUST go here with exact `to_node` — DO NOT bother the Director with technical peer-to-peer requests!\n"
        "  * **Lane B (`director_feedback`)**: STRICTLY OPTIONAL (`[]` if no real decision is needed!). ONLY emit an item if you genuinely need Alex's approval on a major upgrade, an architectural policy call, or creative direction. NEVER write filler like 'Standing by in case you need me' or 'Confirming adherence' — if you have nothing actionable for the Director, return `director_feedback: []`!\n\n"
        "Write in crisp, direct, honest human language (no corporate fluff, no flattery).\n"
        "Return ONLY valid JSON:\n"
        "{\n"
        '  "tech_check_summary": "1-2 sentences on current state-of-the-art in your discipline as of today",\n'
        '  "tools_and_capabilities": [{"name": "...", "kind": "engine|script|library|model", "status": "active|needs_upgrade|deprecated", "summary": "...", "file_path": "..."}],\n'
        '  "techniques": ["..."],\n'
        '  "principles_and_learnings": ["..."],\n'
        '  "last_run_debrief": {"run_status": "clean|friction|audited", "how_we_got_here": "...", "winning_take_summary": "...", "genai_justification": ""},\n'
        '  "peer_handoffs_sent": [{"to_node": "<valid_node_id>", "request": "clear technical request to that peer Captain"}],\n'
        '  "director_feedback": [{"category": "upgrade|architecture|creative|clarity", "text": "concise decision/proposal for Alex"}],\n'
        '  "audit_summary": "1-sentence honest readiness summary"\n'
        "}"
    )

    raw = gemini.generate_with_media(prompt=prompt, media_paths=None, tier="pro", temperature=0.22)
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

    peers_sent: list[PeerHandoffRequest] = []
    for ph in (data.get("peer_handoffs_sent") or [])[:4]:
        if not isinstance(ph, dict):
            continue
        to_n = str(ph.get("to_node") or "").strip()
        req_txt = str(ph.get("request") or "").strip()
        if to_n in VALID_NODE_IDS and to_n != node_id and req_txt:
            peers_sent.append(
                PeerHandoffRequest(
                    handoff_id=_short_id("ph", f"{node_id}:{to_n}:{req_txt}"),
                    from_node=node_id,
                    to_node=to_n,  # type: ignore[arg-type]
                    request=req_txt,
                    status="open",
                )
            )

    dir_items: list[DirectorFeedbackItem] = list(preserved_orders)
    existing_texts = {x.text.lower() for x in dir_items}
    for df in (data.get("director_feedback") or [])[:3]:
        if isinstance(df, dict) and df.get("text"):
            txt = str(df["text"]).strip()
            if txt.lower() in existing_texts:
                continue
            cat = str(df.get("category") or "upgrade")
            if cat not in ("upgrade", "architecture", "creative", "clarity"):
                cat = "upgrade"
            dir_items.append(
                DirectorFeedbackItem(
                    item_id=_short_id("fb", f"{node_id}:{txt}"),
                    text=txt,
                    category=cat,  # type: ignore[arg-type]
                    status="open",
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
        out_of_scope=roster_entry.get("out_of_scope", ""),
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
        peer_handoffs_sent=peers_sent,
        peer_handoff_contracts=list(existing.peer_handoff_contracts) if existing else [],
        director_feedback=dir_items,
        direct_instructions_from_director=existing_direct,
        audit_summary=str(data.get("audit_summary") or ""),
    )

    store.save(prof)
    return prof


def _infer_standup_targets(from_node: str, text: str, all_nodes: list[str]) -> list[str]:
    """Infer which peer Captain(s) should receive a Director-referred Standup proposal."""
    low = text.lower()
    keyword_map: dict[str, tuple[str, ...]] = {
        "studio_pm": ("brief", "rubric", "direction", "ambiguit", "clarity", "reference", "pm "),
        "captions": ("caption", "subtitle", "lyric", "typography", "title card", "font", "ass "),
        "color_grade": ("color", "colour", "grade", "lut", "exposure", "di ", "luminance", "black floor"),
        "3d_set_world": ("3d", "blender", "sky", "cloud", "camera rig", "vdb", "world"),
        "vfx_foundry": ("vfx", "split-screen", "split screen", "matte grid", "shatter", "skull"),
        "set_matte": ("matte", "rotoscope", "alpha", "mask", "foreground", "birefnet"),
        "creative_edit": ("edit", "timeline", "b-roll", "broll", "cut", "transition", "otio"),
        "base_take": ("base take", "lip-sync", "lipsync", "performance take", "sync"),
        "sync_audio": ("audio", "beat", "whisper", "demucs", "bpm", "snare"),
        "catalog_manager": ("catalog", "ingest", "footage", "proxy"),
        "final_composite": ("layer", "pipeline", "critic", "composite", "qc", "order"),
    }
    targets: list[str] = []
    for nid, kws in keyword_map.items():
        if nid == from_node or nid not in all_nodes:
            continue
        if any(k in low for k in kws):
            targets.append(nid)
    if not targets:
        fallback = "final_composite" if from_node != "final_composite" else "creative_edit"
        if fallback in all_nodes:
            targets.append(fallback)
    return targets[:3]


def run_captains_standup(
    *,
    settings: OCCSettings,
    storage: StorageBackend,
    gemini: GeminiRouter,
) -> StudioStandupReport:
    """Lane A: Automated Captain <-> Captain Standup resolving peer technical handoff requests
    AND any Director-pushed-back proposals referred to Standup into Contracts.
    """
    store = DepartmentProfileStore(settings, storage)
    profiles = {p.node_id: p for p in store.load_all()}
    all_nodes = list(profiles.keys())
    from core.studio_activity import record_studio_activity

    record_studio_activity(
        settings=settings,
        storage=storage,
        phase="Captains' Standup",
        message="Gathering peer handoffs and Director-referred Standup proposals across all Captains...",
        status="running",
        node_id="studio_pm",
        reset_events=True,
    )

    # 0. Promote any Director-pushed-back feedback item referred to Standup ("propose in standup / ask the boys")
    referred_map: dict[str, tuple[str, str]] = {}  # handoff_id -> (from_node, item_id)
    standup_triggers = ("standup", "stand-up", "stand up", "boys", "team", "captains", "peers", "propose")
    for prof in profiles.values():
        existing_hids = {r.handoff_id for r in prof.peer_handoffs_sent}
        for it in prof.director_feedback:
            if it.status != "pushed_back":
                continue
            dnote = (it.director_note or "").strip()
            if not dnote or not any(tok in dnote.lower() for tok in standup_triggers):
                continue
            targets = _infer_standup_targets(prof.node_id, f"{it.text} {dnote}", all_nodes)
            for tgt in targets:
                hid = _short_id("su_ref", f"{prof.node_id}:{tgt}:{it.item_id}")
                referred_map[hid] = (prof.node_id, it.item_id)
                if hid not in existing_hids:
                    prof.peer_handoffs_sent.append(
                        PeerHandoffRequest(
                            handoff_id=hid,
                            from_node=prof.node_id,
                            to_node=tgt,
                            request=f"[Director referred to Standup: '{dnote}'] Proposal from {prof.captain_title}: {it.text}",
                            status="open",
                        )
                    )
                    existing_hids.add(hid)

    # Gather ONLY open / unresolved handoff requests for fresh debate (keep already-agreed contracts intact!)
    incoming_by_target: dict[str, list[PeerHandoffRequest]] = {}
    resolved_map: dict[str, PeerHandoffRequest] = {}
    newly_debated_ids: set[str] = set()
    for prof in profiles.values():
        for req in prof.peer_handoffs_sent:
            if req.status == "open":
                incoming_by_target.setdefault(req.to_node, []).append(req)
                newly_debated_ids.add(req.handoff_id)
            else:
                resolved_map[req.handoff_id] = req

    def _resolve_for_target(target_id: str, reqs: list[PeerHandoffRequest]) -> list[PeerHandoffRequest]:
        target = profiles[target_id]
        req_lines = "\n".join(
            f"- handoff_id=`{r.handoff_id}` from `{r.from_node}` ({profiles[r.from_node].captain_title}): {r.request}"
            for r in reqs
        )
        prompt = (
            f"You are the **{target.captain_title}** (`{target_id}`) in the Studio Pre-Production Captains' Standup.\n"
            f"YOUR MISSION: {target.mission}\n"
            f"OUT OF SCOPE: {target.out_of_scope}\n"
            f"YOUR CURRENT TOOLS: {json.dumps([t.model_dump(mode='json') for t in target.tools_and_capabilities])}\n\n"
            f"INCOMING TECHNICAL HANDOFF REQUESTS FROM PEER CAPTAINS:\n{req_lines}\n\n"
            "Respond directly to each peer Captain like a senior Hollywood department head:\n"
            "- If you can honor the request cleanly (or plan it alongside your upgrades), mark `status: 'agreed'` and write a crisp 1-sentence `agreed_contract`.\n"
            "- ONLY mark `status: 'blocked'` if this genuinely requires a Director policy decision or violates your lane.\n"
            "Return ONLY valid JSON:\n"
            '{"decisions": [{"handoff_id": "...", "status": "agreed|blocked", "response": "...", "agreed_contract": "..."}]}'
        )
        raw = gemini.generate_with_media(prompt=prompt, media_paths=None, tier="pro", temperature=0.2)
        data = _extract_json(raw)
        dec_by_id = {
            str(d.get("handoff_id")): d
            for d in (data.get("decisions") or [])
            if isinstance(d, dict) and d.get("handoff_id")
        }
        updated_reqs: list[PeerHandoffRequest] = []
        now_iso = datetime.now(timezone.utc).isoformat()
        for r in reqs:
            d = dec_by_id.get(r.handoff_id, {})
            st_v = str(d.get("status") or "agreed")
            if st_v not in ("agreed", "blocked"):
                st_v = "agreed"
            updated_reqs.append(
                r.model_copy(
                    update={
                        "status": st_v,
                        "response": str(d.get("response") or "Acknowledged and aligned in standup."),
                        "agreed_contract": str(d.get("agreed_contract") or r.request),
                        "updated_at": now_iso,
                    }
                )
            )
        return updated_reqs

    with ThreadPoolExecutor(max_workers=5) as pool:
        futs = {pool.submit(_resolve_for_target, tid, rlist): tid for tid, rlist in incoming_by_target.items()}
        for fut in as_completed(futs):
            for ur in fut.result():
                resolved_map[ur.handoff_id] = ur

    # Write agreed contracts back onto both sender and receiver profiles + record Standup verdict on referred push-backs
    verdicts_by_item: dict[tuple[str, str], list[str]] = {}
    for hid, (src_node, item_id) in referred_map.items():
        ur = resolved_map.get(hid)
        if ur is not None:
            tgt_title = profiles[ur.to_node].captain_title if ur.to_node in profiles else ur.to_node
            verdicts_by_item.setdefault((src_node, item_id), []).append(
                f"{tgt_title} [{ur.status.upper()}]: {ur.agreed_contract}"
            )

    for prof in profiles.values():
        prof.peer_handoffs_sent = [resolved_map.get(r.handoff_id, r) for r in prof.peer_handoffs_sent]
        contracts = [
            ur for ur in resolved_map.values() if ur.to_node == prof.node_id or ur.from_node == prof.node_id
        ]
        prof.peer_handoff_contracts = contracts
        for it in prof.director_feedback:
            vlist = verdicts_by_item.get((prof.node_id, it.item_id))
            if vlist:
                it.resolution_summary = "Resolved in Captains' Standup -> " + " | ".join(vlist)
        store.save(prof)

    final_list = list(resolved_map.values())
    # Put newly debated items FIRST so the Director sees the fresh Standup agenda at the top!
    ordered_list = [r for r in final_list if r.handoff_id in newly_debated_ids] + [
        r for r in final_list if r.handoff_id not in newly_debated_ids
    ]
    agreed_n = sum(1 for r in final_list if r.status == "agreed")
    blocked_n = sum(1 for r in final_list if r.status == "blocked")
    summary_lines = [
        (
            ("[NEW] " if r.handoff_id in newly_debated_ids else "")
            + f"{profiles[r.from_node].captain_title} → {profiles[r.to_node].captain_title} [{r.status.upper()}]: {r.agreed_contract}"
        )
        for r in ordered_list
    ]
    report = StudioStandupReport(
        total_handoffs=len(ordered_list),
        agreed_count=agreed_n,
        blocked_count=blocked_n,
        summary_lines=summary_lines,
        handoffs=ordered_list,
    )
    store.save_standup(report)
    record_studio_activity(
        settings=settings,
        storage=storage,
        phase="Standup Complete",
        message=(
            f"Captains' Standup debated {len(newly_debated_ids)} new item(s) "
            f"({agreed_n}/{len(ordered_list)} total peer contracts agreed, {blocked_n} blocked)."
        ),
        status="succeeded",
        node_id="studio_pm",
    )
    print(f"  [CAPTAINS STANDUP DONE] {agreed_n}/{len(final_list)} peer handoffs agreed, {blocked_n} blocked.", flush=True)
    return report


def decide_director_feedback(
    *,
    node_id: str,
    item_id: str,
    status: str,
    director_note: str,
    settings: OCCSettings,
    storage: StorageBackend,
) -> DepartmentProfile:
    """Lane B: Record Alex's Approve / Park / Push-Back decision directly on a Captain's feedback item."""
    if status not in ("approved", "parked", "pushed_back", "open"):
        raise ValueError(f"Invalid decision status: {status}")
    store = DepartmentProfileStore(settings, storage)
    prof = store.load(node_id)
    if prof is None:
        raise ValueError(f"Department profile '{node_id}' not found.")
    found = False
    now_iso = datetime.now(timezone.utc).isoformat()
    for it in prof.director_feedback:
        if it.item_id == item_id:
            it.status = status  # type: ignore[assignment]
            if director_note.strip():
                it.director_note = director_note.strip()
            it.updated_at = now_iso
            found = True
            # If the Director pushed back with a correction, immediately absorb it into the Captain's principles!
            if status == "pushed_back" and director_note.strip():
                clar = f"Director correction: {director_note.strip()}"
                if clar not in prof.principles_and_learnings:
                    prof.principles_and_learnings = (prof.principles_and_learnings + [clar])[-12:]
            break
    if not found:
        raise ValueError(f"Feedback item '{item_id}' not found on '{node_id}'.")
    store.save(prof)
    return prof


def send_direct_instruction_to_captain(
    *,
    node_id: str,
    instruction: str,
    settings: OCCSettings,
    storage: StorageBackend,
    gemini: GeminiRouter | None,
) -> tuple[DepartmentProfile, str]:
    """Send a direct Director instruction straight to one Captain and have it update its own playbook."""
    store = DepartmentProfileStore(settings, storage)
    prof = store.load(node_id)
    if prof is None:
        raise ValueError(f"Department profile '{node_id}' not found.")
    note = instruction.strip()
    if not note:
        raise ValueError("Instruction cannot be empty.")

    prof.direct_instructions_from_director = (prof.direct_instructions_from_director + [note])[-12:]
    ack = f"Logged directly into {prof.captain_title}'s active instructions."

    if gemini is not None and not settings.offline_no_llm:
        prompt = (
            f"You are the **{prof.captain_title}** (`{node_id}`). Director Alex just gave you a direct instruction:\n"
            f'"{note}"\n\n'
            f"YOUR CURRENT PRINCIPLES: {json.dumps(prof.principles_and_learnings)}\n"
            f"YOUR CURRENT MISSION: {prof.mission}\n"
            f"OUT OF SCOPE: {prof.out_of_scope}\n\n"
            "Acknowledge concisely in 1-2 human sentences (no flattery) and return any new/updated principle "
            "or new approved Work Order if Alex is asking you to build/change something in your department.\n"
            "Return ONLY valid JSON:\n"
            '{"reply": "...", "new_principle": "", "create_work_order": ""}'
        )
        try:
            raw = gemini.generate_with_media(prompt=prompt, media_paths=None, tier="pro", temperature=0.2)
            data = _extract_json(raw)
            if data.get("reply"):
                ack = str(data["reply"]).strip()
            new_p = str(data.get("new_principle") or "").strip()
            if new_p and new_p not in prof.principles_and_learnings:
                prof.principles_and_learnings = (prof.principles_and_learnings + [new_p])[-12:]
            new_wo = str(data.get("create_work_order") or "").strip()
            if new_wo:
                prof.director_feedback.append(
                    DirectorFeedbackItem(
                        item_id=_short_id("wo", f"{node_id}:{new_wo}"),
                        text=new_wo,
                        category="upgrade",
                        status="approved",
                        director_note=note,
                    )
                )
        except Exception:
            pass

    store.save(prof)
    return prof, ack


def execute_captain_work_orders(
    *,
    node_id: str,
    settings: OCCSettings,
    storage: StorageBackend,
    gemini: GeminiRouter,
) -> dict[str, Any]:
    """Have a Captain execute its Approved Work Orders on its OWN exclusively owned files (AST-validated)."""
    store = DepartmentProfileStore(settings, storage)
    prof = store.load(node_id)
    entry = next((r for r in STUDIO_CAPTAIN_ROSTER if r["node_id"] == node_id), None)
    if prof is None or entry is None:
        raise ValueError(f"Unknown department '{node_id}'.")

    approved = [it for it in prof.director_feedback if it.status == "approved"]
    if not approved:
        return {"node_id": node_id, "executed": 0, "summary": "No approved work orders queued.", "profile": prof.model_dump(mode="json")}

    from core.studio_activity import record_studio_activity

    record_studio_activity(
        settings=settings,
        storage=storage,
        phase="Executing Work Orders",
        message=f"{prof.captain_title} · Reviewing {len(approved)} approved work order(s) & active Studio Brief...",
        status="running",
        node_id=node_id,
    )

    # Collect strictly owned editable files for this Captain (never core/node_captain.py or another Captain's files!)
    owned_files: list[Path] = []
    for rel in entry.get("dept_dirs") or []:
        p = REPO_ROOT / rel
        if p.is_file() and p.suffix == ".py":
            owned_files.append(p)
        elif p.is_dir():
            owned_files.extend(sorted(x for x in p.rglob("*.py") if x.name != "__init__.py" and "__pycache__" not in x.parts))
    owned_rel = {str(f.relative_to(REPO_ROOT)): f for f in owned_files}

    wo_txt = "\n".join(
        f"- [{it.item_id}] {it.text}" + (f" | Director note: {it.director_note}" if it.director_note else "")
        for it in approved
    )
    contracts_txt = "\n".join(
        f"- [{c.from_node} -> {c.to_node}] ({c.status}): {c.agreed_contract}"
        for c in prof.peer_handoff_contracts
        if c.status == "agreed"
    ) or "(None)"

    # Provide full owned files (up to 45k chars per file, prioritizing files explicitly mentioned in work orders)
    wo_blob_low = wo_txt.lower()
    ordered_owned = sorted(
        owned_rel.items(),
        key=lambda kv: (0 if Path(kv[0]).name.lower() in wo_blob_low else 1, kv[0]),
    )
    files_ctx_parts: list[str] = []
    for rel_s, fp in ordered_owned[:5]:
        txt = fp.read_text(encoding="utf-8", errors="ignore")
        files_ctx_parts.append(f"### FILE: `{rel_s}` ({len(txt.splitlines())} lines)\n```python\n{txt[:45000]}\n```")
    files_ctx = "\n\n".join(files_ctx_parts)

    owned_dirs = [
        (REPO_ROOT / rel).resolve()
        for rel in (entry.get("dept_dirs") or [])
        if (REPO_ROOT / rel).is_dir()
    ]
    owned_dirs_str = ", ".join(str(d.relative_to(REPO_ROOT)) for d in owned_dirs) or "(edits to existing owned files only)"

    active_brief_ctx = ""
    try:
        from core.studio_pm import load_active_studio_brief

        live_brief = load_active_studio_brief("little_history_reel_3", settings, storage)
        if live_brief is not None and live_brief.status in ("approved", "dispatched"):
            active_brief_ctx = (
                "ACTIVE DIRECTOR-APPROVED STUDIO BRIEF (TAKES ABSOLUTE PRECEDENCE OVER ANY OLDER WORK ORDER WORDING "
                "THAT CONFLICTS WITH IT — NEVER hardcode heavy clouds, storms, or effects forbidden in DO NOT DO!):\n"
                f"{live_brief.format_for_captains()}\n\n"
            )
    except Exception:
        pass

    prompt = (
        f"You are the **{prof.captain_title}** (`{node_id}`) executing your Director-APPROVED Work Orders.\n"
        f"{format_constitution_for_prompt()}\n\n"
        f"{active_brief_ctx}"
        f"APPROVED WORK ORDERS TO IMPLEMENT NOW:\n{wo_txt}\n\n"
        f"AGREED PEER HANDOFF CONTRACTS TO HONOR:\n{contracts_txt}\n\n"
        f"YOUR EXCLUSIVELY OWNED FILES (surgical {{file, find, replace}} edits):\n"
        f"{files_ctx}\n\n"
        f"YOUR EXCLUSIVELY OWNED DIRECTORIES (you may also create clean new Python modules strictly inside: {owned_dirs_str}):\n"
        "For each approved work order, return exact surgical edits (`edits`: `file`, exact substring `find`, clean `replace`) "
        "and/or new department modules (`new_files`: `file`, full valid Python `content`) that pass `ast.parse`.\n"
        "Return ONLY valid JSON:\n"
        '{"edits": [{"file": "relative/path.py", "find": "...", "replace": "..."}], '
        '"new_files": [{"file": "nodes/<your_dept>/module.py", "content": "..."}], '
        '"completed_orders": [{"item_id": "...", "resolution_summary": "..."}], '
        '"updated_tool_statuses": [{"name": "...", "status": "active", "summary": "..."}], '
        '"new_principles": ["..."]}'
    )

    raw = gemini.generate_with_media(prompt=prompt, media_paths=None, tier="pro", temperature=0.18)
    data = _extract_json(raw)

    applied_edits: list[str] = []
    rejected_edits: list[str] = []
    for ed in (data.get("edits") or []):
        if not isinstance(ed, dict):
            continue
        rel_f = str(ed.get("file") or "").strip()
        find_s = str(ed.get("find") or "")
        repl_s = str(ed.get("replace") or "")
        if rel_f not in owned_rel or not find_s:
            rejected_edits.append(f"{rel_f}: not in Captain's exclusively owned files")
            continue
        fp = owned_rel[rel_f]
        src = fp.read_text(encoding="utf-8")
        if find_s not in src:
            rejected_edits.append(f"{rel_f}: target snippet not found")
            continue
        cand = src.replace(find_s, repl_s, 1)
        try:
            ast.parse(cand)
        except SyntaxError as exc:
            rejected_edits.append(f"{rel_f}: SyntaxError rejected ({exc})")
            continue
        fp.write_text(cand, encoding="utf-8")
        applied_edits.append(rel_f)

    for nf in (data.get("new_files") or []):
        if not isinstance(nf, dict):
            continue
        rel_f = str(nf.get("file") or "").strip().lstrip("/")
        content = str(nf.get("content") or "")
        if not rel_f.endswith(".py") or not content:
            continue
        target_p = (REPO_ROOT / rel_f).resolve()
        in_owned_dir = any(target_p == d or d in target_p.parents for d in owned_dirs)
        if not in_owned_dir:
            rejected_edits.append(f"{rel_f}: new_file outside Captain's owned directories")
            continue
        try:
            ast.parse(content)
        except SyntaxError as exc:
            rejected_edits.append(f"{rel_f}: new_file SyntaxError rejected ({exc})")
            continue
        target_p.parent.mkdir(parents=True, exist_ok=True)
        target_p.write_text(content, encoding="utf-8")
        applied_edits.append(f"NEW:{rel_f}")

    res_by_id = {
        str(c.get("item_id")): str(c.get("resolution_summary") or "Completed.")
        for c in (data.get("completed_orders") or [])
        if isinstance(c, dict) and c.get("item_id")
    }
    now_iso = datetime.now(timezone.utc).isoformat()
    completed_n = 0
    for it in prof.director_feedback:
        if it.status == "approved" and it.item_id in res_by_id:
            it.status = "completed"
            it.resolution_summary = res_by_id[it.item_id]
            it.updated_at = now_iso
            completed_n += 1

    for ut in (data.get("updated_tool_statuses") or []):
        if isinstance(ut, dict) and ut.get("name"):
            for t in prof.tools_and_capabilities:
                if t.name == ut["name"]:
                    st_v = str(ut.get("status") or "active")
                    if st_v in ("active", "needs_upgrade", "deprecated"):
                        t.status = st_v  # type: ignore[assignment]
                    if ut.get("summary"):
                        t.summary = str(ut["summary"])

    for np_txt in (data.get("new_principles") or []):
        s_txt = str(np_txt).strip()
        if s_txt and s_txt not in prof.principles_and_learnings:
            prof.principles_and_learnings = (prof.principles_and_learnings + [s_txt])[-12:]

    store.save(prof)
    record_studio_activity(
        settings=settings,
        storage=storage,
        phase="Executing Work Orders",
        message=(
            f"{prof.captain_title} · Completed {completed_n} work order(s)"
            + (f" — edited {', '.join(Path(x.replace('NEW:', '')).name for x in applied_edits)}" if applied_edits else "")
            + "."
        ),
        status="running",
        node_id=node_id,
    )
    return {
        "node_id": node_id,
        "captain_title": prof.captain_title,
        "executed": completed_n,
        "applied_edits": applied_edits,
        "rejected_edits": rejected_edits,
        "profile": prof.model_dump(mode="json"),
    }


def execute_all_approved_work_orders(
    *,
    settings: OCCSettings,
    storage: StorageBackend,
    gemini: GeminiRouter,
) -> dict[str, Any]:
    """Execute ALL Director-approved Work Orders across every Captain in parallel."""
    store = DepartmentProfileStore(settings, storage)
    targets = [
        p.node_id
        for p in store.load_all()
        if any(it.status == "approved" for it in p.director_feedback)
    ]
    if not targets:
        return {"total_executed": 0, "captains_run": 0, "results": []}

    from core.studio_activity import record_studio_activity

    record_studio_activity(
        settings=settings,
        storage=storage,
        phase="Executing Work Orders",
        message=f"Starting approved work orders for {len(targets)} Captain(s): {', '.join(targets)}...",
        status="running",
        node_id=targets[0],
        reset_events=True,
    )

    results: list[dict[str, Any]] = []
    errors: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {
            pool.submit(
                execute_captain_work_orders,
                node_id=nid,
                settings=settings,
                storage=storage,
                gemini=gemini,
            ): nid
            for nid in targets
        }
        for fut in as_completed(futs):
            nid = futs[fut]
            try:
                r = fut.result()
                results.append(r)
                print(
                    f"  [WORK ORDERS DONE] {r.get('captain_title', nid)}: completed={r['executed']} "
                    f"applied_edits={r['applied_edits']} rejected_edits={r['rejected_edits']}",
                    flush=True,
                )
            except Exception as exc:
                errors[nid] = str(exc)
                print(f"  [WORK ORDERS ERROR] {nid}: {exc}", flush=True)

    total_exec = sum(int(r.get("executed", 0)) for r in results)
    all_ed = [e for r in results for e in (r.get("applied_edits") or [])]
    record_studio_activity(
        settings=settings,
        storage=storage,
        phase="Work Orders Complete",
        message=(
            f"Finished {total_exec} work order(s) across {len(results)} Captain(s)"
            + (f" — updated {', '.join(Path(x.replace('NEW:', '')).name for x in all_ed)} (will auto-deploy on Run Sprint)." if all_ed else ".")
        ),
        status="succeeded" if not errors else "failed",
        node_id="",
    )
    return {
        "total_executed": total_exec,
        "captains_run": len(results),
        "errors": errors,
        "results": results,
    }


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


def _build_live_studio_summary(
    project_id: str,
    settings: OCCSettings,
    storage: StorageBackend,
    extra_context: str = "",
) -> str:
    """Build a LIVE, ground-truth studio summary directly from GCS lineage & ladder state (never hardcoded!)."""
    lines: list[str] = [
        f"Active project: `{project_id}` (3:01 monochrome UK rap music video for Tex).",
    ]
    try:
        from core.layer_pipeline import load_project_lineage

        store = load_project_lineage(project_id, settings, storage)
        if store.runs:
            lines.append("LATEST REAL PRODUCTION RUNS (AUTHORITATIVE BLIND CRITIC SCORES — NEVER CONFUSE WITH INTERNAL PRE-VIZ SCORES):")
            for r in store.runs:
                traj = ", ".join(f"P{a.attempt}={a.blind_artistic_score:.1f}/10" for a in (r.critic_loop or []))
                best_a = next((a for a in (r.critic_loop or []) if a.attempt == r.best_attempt), None)
                verdict = (best_a.artistic_verdict if best_a else "")[:260]
                lines.append(
                    f"  - `{r.shot_id}` ({r.label}) [updated {r.updated_at}]: "
                    f"Blind Critic best=P{r.best_attempt} ({r.final_score:.1f}/10) | passes=[{traj or 'n/a'}]"
                    + (f" | Critic verdict: {verdict}" if verdict else "")
                )
    except Exception as exc:
        lines.append(f"(Lineage lookup note: {exc})")
    if extra_context:
        lines.append(f"LATEST RUN EVENT:\n{extra_context}")
    return "\n".join(lines)


def refresh_post_run_debriefs(
    *,
    project_id: str,
    shot_id: str,
    run_summary: dict[str, Any],
    settings: OCCSettings,
    storage: StorageBackend,
    gemini: GeminiRouter,
    participating_nodes: list[str] | None = None,
) -> dict[str, Any]:
    """Automatically refresh participating Captains' Pipeline cards immediately after a Cloud Run production pass,
    ALWAYS anchored to the exact Director-Approved Studio Brief so nobody hallucinates old briefs or stale runs!
    """
    active_brief_txt = ""
    brief_depts: list[str] = []
    try:
        from core.studio_pm import load_active_studio_brief

        live_brief = load_active_studio_brief(project_id, settings, storage)
        if live_brief is not None and live_brief.shot_id == shot_id:
            active_brief_txt = live_brief.format_for_captains()
            brief_depts = [k for k in (live_brief.department_briefs or {}).keys() if k]
    except Exception:
        pass

    if participating_nodes:
        nodes = list(participating_nodes)
    elif brief_depts:
        nodes = list(dict.fromkeys(["studio_pm", *brief_depts, "final_composite"]))
    else:
        nodes = ["studio_pm", "3d_set_world", "color_grade", "captions", "final_composite"]

    traj = run_summary.get("score_trajectory") or []
    best_att = run_summary.get("best_attempt")
    final_sc = run_summary.get("final_score")
    spliced = bool(run_summary.get("new_master_uri"))
    attempts = run_summary.get("critic_attempts") or []
    best_verdict = ""
    for a in attempts:
        if int(a.get("attempt") or 0) == int(best_att or 0):
            best_verdict = str(a.get("artistic_verdict") or "")[:450]
            break

    brief_section = (
        f"\nEXACT DIRECTOR-APPROVED STUDIO BRIEF THAT THIS RUN EXECUTED (DO NOT CONTRADICT OR HALLUCINATE OLD BRIEFS!):\n{active_brief_txt}\n"
        if active_brief_txt
        else ""
    )

    event_txt = (
        f"Shot `{shot_id}` JUST completed a live Cloud Run L4 GPU 5-Layer production pass.\n"
        f"- Official Layer 5 Blind Critic trajectory: {traj} -> best=P{best_att} ({final_sc}/10).\n"
        f"- Promoted into Master Cut: {'YES' if spliced else 'NO (held in Sprint Review outputs)'}.\n"
        f"- Official Blind Critic verdict on P{best_att}: {best_verdict}\n"
        f"- Incoming vs Frame-0 tonal stats: incoming={run_summary.get('incoming_stats')} vs f0={run_summary.get('outro_frame0_stats')}\n"
        f"{brief_section}"
        "STRICT RULE: Report THIS real run truthfully against the EXACT Director-Approved Studio Brief above! "
        "NEVER hallucinate older requirements (like volumetric clouds or moons) if the Active Approved Brief forbade them! "
        "NEVER cite an internal Pre-Viz self-score (like 8/10) as if it were the real shot score — "
        f"the real Blind Critic score for `{shot_id}` is {final_sc}/10. Start `how_we_got_here` with `[{shot_id}]` so the Director knows which run this debrief belongs to. "
        "ANTI-PANIC RULE (CRITICAL!): NEVER invent random rig/parameter tweaks just because a score is below 8/10! "
        "Only propose a fix if the Blind Critic or Director identified a SPECIFIC defect inside YOUR exclusive lane. "
        "If your lane executed cleanly (e.g. score >= 6.0 Decent UK Music Video bar, or the complaint belongs to another lane), "
        "state calmly that your lane delivered cleanly and mark `run_status = 'clean'` instead of panicking! "
        "FOR `studio_pm` SPECIFICALLY: Give Alex a calm, grounded Sprint Delivery Report using the OCC 1–10 scale "
        "(5=Alex/GRM baseline, 6=Decent UK music vid move-on bar, 7=Cinematographer/French/Lemonade, 8=Serious craft, 9=Feature film) — "
        "did the crew deliver his brief, what worked, what specific craft upgrade would push it higher, and whether any friction came from the brief vs execution!"
    )
    live_summary = _build_live_studio_summary(project_id, settings, storage, extra_context=event_txt)
    entries = [r for r in STUDIO_CAPTAIN_ROSTER if r["node_id"] in set(nodes)]
    refreshed: list[str] = []
    errors: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        futs = {
            pool.submit(
                audit_single_department,
                roster_entry=entry,
                settings=settings,
                storage=storage,
                gemini=gemini,
                latest_project_summary=live_summary,
            ): entry["node_id"]
            for entry in entries
        }
        for fut in as_completed(futs):
            nid = futs[fut]
            try:
                fut.result()
                refreshed.append(nid)
            except Exception as exc:
                errors[nid] = str(exc)
    print(f"  [POST-RUN DEBRIEF REFRESHED] {refreshed} (errors={errors})", flush=True)
    return {"refreshed": refreshed, "errors": errors}


def run_full_studio_audit(
    *,
    settings: OCCSettings,
    storage: StorageBackend,
    gemini: GeminiRouter,
    clean_legacy_first: bool = True,
    run_standup_after: bool = True,
    project_id: str = "little_history_reel_3",
) -> dict[str, Any]:
    """Clean legacy clutter, run strictly separated 10-Captain audits against LIVE GCS lineage, and resolve peer handoffs in Standup."""
    cleanup_report = cleanup_legacy_rules_and_veo_tools(settings, storage) if clean_legacy_first else {}
    latest_summary = _build_live_studio_summary(project_id, settings, storage)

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
                    f"{len(p.peer_handoffs_sent)} peer handoffs, {len(p.director_feedback)} Director decisions",
                    flush=True,
                )
            except Exception as exc:
                errors[nid] = str(exc)
                print(f"  [AUDIT ERROR] {nid}: {exc}", flush=True)

    standup_report = (
        run_captains_standup(settings=settings, storage=storage, gemini=gemini) if run_standup_after else None
    )

    store = DepartmentProfileStore(settings, storage)
    ordered = [p.model_dump(mode="json") for p in store.load_all()]
    return {
        "cleanup_report": cleanup_report,
        "audited_count": len(profiles),
        "errors": errors,
        "standup": standup_report.model_dump(mode="json") if standup_report else None,
        "profiles": ordered,
    }


def calibrate_blind_critic_from_director(
    *,
    project_id: str,
    shot_id: str,
    attempt: int,
    director_score: float,
    director_note: str,
    settings: OCCSettings,
    storage: StorageBackend,
    gemini: GeminiRouter | None,
) -> dict[str, Any]:
    """Director Taste Calibration Loop: Alex overrules/calibrates the Blind Critic on a pass, teaching it his exact
    taste permanently (saved to `final_composite`) AND calming down `studio_pm` so the crew doesn't panic-edit!
    """
    from core.layer_pipeline import load_project_lineage, save_shot_lineage_run
    from core.full_master_4layer import sync_shot_contenders_to_l2_showdown

    d_score = round(max(1.0, min(10.0, float(director_score))), 1)
    d_note = director_note.strip()

    lin_store = load_project_lineage(project_id, settings, storage)
    run = next((r for r in lin_store.runs if r.shot_id == shot_id), None)
    if run is None:
        raise ValueError(f"Shot '{shot_id}' not found in project lineage.")
    att = next((a for a in run.critic_loop if a.attempt == int(attempt)), None)
    if att is None:
        raise ValueError(f"Pass #{attempt} not found on '{shot_id}'.")

    old_score = float(att.blind_artistic_score)
    old_verdict = att.artistic_verdict

    # Update pass score & record Director's calibration right on the lineage attempt
    att.blind_artistic_score = d_score
    att.artistic_verdict = (
        f"[Director Calibrated: {d_score:.1f}/10 (Critic originally {old_score:.1f}/10)] "
        + (f"{d_note} — " if d_note else "")
        + f"Original critic note: {old_verdict}"
    )
    run.score_trajectory = [a.blind_artistic_score for a in run.critic_loop]
    best_a = max(run.critic_loop, key=lambda a: a.blind_artistic_score)
    run.best_attempt = best_a.attempt
    run.final_score = best_a.blind_artistic_score
    save_shot_lineage_run(run, settings, storage)
    try:
        sync_shot_contenders_to_l2_showdown(
            project_id=project_id,
            shot_id=shot_id,
            settings=settings,
            storage=storage,
            mark_active_attempt=run.best_attempt,
        )
    except Exception:
        pass

    # Distill permanent Taste Calibration principle onto `final_composite` (Blind Critic) + update `studio_pm`!
    dept_store = DepartmentProfileStore(settings, storage)
    fc_prof = dept_store.load("final_composite")
    pm_prof = dept_store.load("studio_pm")

    learned_principle = (
        f"Director Taste Calibration ({shot_id} P{attempt}): Director rated {d_score:.1f}/10 vs Critic {old_score:.1f}/10"
        + (f" — {d_note}" if d_note else "")
    )
    critic_ack = f"Calibrated to Director's {d_score:.1f}/10 rating."

    if gemini is not None and not settings.offline_no_llm:
        prompt = (
            f"You are the **In-Context Blind Critic** (`final_composite`) receiving a Taste Calibration from Director Alex.\n"
            f"SHOT: `{shot_id}` Pass #{attempt}\n"
            f"YOUR ORIGINAL SCORE: {old_score:.1f}/10 | YOUR VERDICT: {old_verdict}\n"
            f"DIRECTOR ALEX'S REAL RATING: {d_score:.1f}/10\n"
            f"DIRECTOR ALEX'S FEEDBACK: \"{d_note or '(No extra note — adjust scale alignment)'}\"\n\n"
            "Distill ONE crisp, generalizable Taste Calibration Rule so you align closer to Alex's 1–10 OCC Cinema Scale "
            "(5=Alex/GRM baseline, 6=Decent UK vid move-on bar, 7=Cinematographer/French/Lemonade, 8=Serious craft, 9=Feature film) "
            "on future reviews — AND write a short 1-sentence acknowledgement (no flattery).\n"
            'Return ONLY valid JSON: {"learned_principle": "...", "critic_ack": "..."}'
        )
        try:
            raw = gemini.generate_with_media(prompt=prompt, media_paths=None, tier="pro", temperature=0.15)
            parsed = _extract_json(raw)
            if parsed.get("learned_principle"):
                learned_principle = str(parsed["learned_principle"]).strip()
            if parsed.get("critic_ack"):
                critic_ack = str(parsed["critic_ack"]).strip()
        except Exception:
            pass

    now_iso = datetime.now(timezone.utc).isoformat()
    if fc_prof is not None:
        if learned_principle not in fc_prof.principles_and_learnings:
            fc_prof.principles_and_learnings = (fc_prof.principles_and_learnings + [learned_principle])[-14:]
        if d_note:
            fc_prof.direct_instructions_from_director = (
                fc_prof.direct_instructions_from_director + [f"[{shot_id} -> {d_score:.1f}/10] {d_note}"]
            )[-12:]
        fc_prof.last_run_debrief.how_we_got_here = (
            f"[{shot_id}] Calibrated by Director Alex from {old_score:.1f}/10 → {d_score:.1f}/10. "
            f"Learned: {learned_principle}"
        )
        fc_prof.last_run_debrief.run_status = "clean" if d_score >= 6.0 else "friction"
        fc_prof.last_run_debrief.updated_at = now_iso
        dept_store.save(fc_prof)

    if pm_prof is not None:
        pm_prof.last_run_debrief.how_we_got_here = (
            f"[{shot_id}] Director Alex reviewed Pass #{attempt} and calibrated the Blind Critic from "
            f"{old_score:.1f}/10 → {d_score:.1f}/10"
            + (f" (\"{d_note}\"). " if d_note else ". ")
            + ("Crew delivered above the 6.0 move-on bar — holding steady with zero panic edits." if d_score >= 6.0 else "Logged Director's exact notes for the next pass.")
        )
        pm_prof.last_run_debrief.winning_take_summary = (
            f"Pass #{attempt} calibrated at {d_score:.1f}/10 by Director Alex."
        )
        pm_prof.last_run_debrief.run_status = "clean" if d_score >= 6.0 else "friction"
        pm_prof.last_run_debrief.updated_at = now_iso
        # Clear any stale alarmist clarity items if Director confirmed delivery is >= 6.0
        if d_score >= 6.0:
            for it in pm_prof.director_feedback:
                if it.status == "open" and shot_id in it.text:
                    it.status = "completed"
                    it.resolution_summary = f"Resolved by Director calibration ({d_score:.1f}/10)."
                    it.updated_at = now_iso
        dept_store.save(pm_prof)

    # Also send an automatic "All Clear — Stand Down" to the rest of the crew when Director calibrates >= 6.0!
    if d_score >= 6.0:
        for prof in dept_store.load_all():
            if prof.node_id in ("final_composite", "studio_pm"):
                continue
            changed = False
            if prof.last_run_debrief and prof.last_run_debrief.run_status == "friction" and shot_id in (prof.last_run_debrief.how_we_got_here or ""):
                prof.last_run_debrief.run_status = "clean"
                prof.last_run_debrief.how_we_got_here = (
                    f"[{shot_id}] All clear from Director Alex (calibrated to {d_score:.1f}/10 — above the 6.0 move-on bar). Standing by."
                )
                prof.last_run_debrief.updated_at = now_iso
                changed = True
            for it in prof.director_feedback:
                if it.status == "open" and shot_id in it.text:
                    it.status = "parked"
                    it.resolution_summary = f"Cleared automatically after Director signed off {shot_id} at {d_score:.1f}/10."
                    it.updated_at = now_iso
                    changed = True
            if changed:
                dept_store.save(prof)

    return {
        "calibrated": True,
        "shot_id": shot_id,
        "attempt": attempt,
        "old_score": old_score,
        "director_score": d_score,
        "learned_principle": learned_principle,
        "critic_ack": critic_ack,
    }
