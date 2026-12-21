"""Unit tests for v7.0 All-Department Screening Room & Shot-Locked Colorist DI."""

from __future__ import annotations

import numpy as np

from core.layer_pipeline import colorist_auto_exposure_bw_di


def test_colorist_lock_per_shot_eliminates_mid_clip_exposure_jumps() -> None:
    """When `lock_per_shot=True`, a mid-shot brightness shift must NOT cause a discontinuous exposure jump."""
    # Build a 12-frame clip that shifts smoothly from dark S-Log3-like grey (0.14) to slightly brighter (0.28)
    frames: list[np.ndarray] = []
    for i in range(12):
        base_val = int(round((0.14 + 0.012 * i) * 255))
        img = np.full((64, 96, 3), base_val, dtype=np.uint8)
        # Add highlight square so p92 > p50
        img[10:25, 10:35, :] = min(255, base_val + 90)
        frames.append(img)

    out, metrics = colorist_auto_exposure_bw_di(frames, lock_per_shot=True, film_grain=0.0)
    assert len(out) == len(frames)
    assert metrics["lock_per_shot"] is True

    # Verify adjacent frame luma jumps remain strictly smooth (< 0.05/frame, zero binary regime flip!)
    means = [float(f.mean()) / 255.0 for f in out]
    max_step = max(abs(means[i] - means[i - 1]) for i in range(1, len(means)))
    assert max_step < 0.05, f"Unexpected mid-shot exposure jump: max_step={max_step:.4f}, means={means}"


def test_clean_native_occ_timeline_purges_legacy_overlays() -> None:
    """Native OCC timeline must strip all legacy Runway_Kling / Gemini overlay clips."""
    from nodes.creative_edit.showdown import build_clean_native_occ_timeline
    from nodes.creative_edit.timeline import OCCTimeline, TimelineClip

    tl = OCCTimeline(
        timeline_id="tl_test",
        project_id="test_proj",
        duration_ms=10000,
        clips=[
            TimelineClip(clip_uid="tl_020", name="Tex", filename="C0438.MP4", lane=3, timeline_start_ms=0, timeline_end_ms=5000),
            TimelineClip(clip_uid="tl_061", name="OldGlass", filename="Runway_Kling 3_0 Pro.mp4", lane=6, timeline_start_ms=1000, timeline_end_ms=2000),
            TimelineClip(clip_uid="tl_062", name="OldSkull", filename="Runway_Gemini.png", lane=6, timeline_start_ms=2000, timeline_end_ms=3000),
            TimelineClip(clip_uid="tl_071", name="OldSky", filename="Runway_Gemini.png", lane=7, timeline_start_ms=5000, timeline_end_ms=10000),
        ],
    )
    clean = build_clean_native_occ_timeline(tl)
    uids = {c.clip_uid for c in clean.clips}
    assert uids == {"tl_020"}


def test_matte_grid_46_54_proportions() -> None:
    """0:21 matte grid top/bottom split defaults to 46%/54% to trim dead black top space."""
    from nodes.vfx_foundry.matte_grid import _compute_panel_rect

    _, y0_top, _, y1_top = _compute_panel_rect("left_top", 1280, 720, gutter_px=6, right_split_ratio=0.37, top_split_ratio=0.46)
    _, y0_bot, _, y1_bot = _compute_panel_rect("left_bottom", 1280, 720, gutter_px=6, right_split_ratio=0.37, top_split_ratio=0.46)
    assert y0_top == 0
    assert abs((y1_top - y0_top) / 720.0 - 0.456) < 0.02
    assert y0_bot - y1_top == 6
    assert y1_bot == 720


def test_parametric_colorist_captain_l3_deepens_grey_sky_to_obsidian() -> None:
    """Layer 3 Thinking Colorist parametric DI engine must pull lifted grey night clouds to obsidian #000 while keeping bright moon/rims."""
    from core.colorist_captain_l3 import apply_parametric_bw_di

    # Simulate a lifted grey night sky (0.28 background) with a bright moon (0.95)
    img = np.full((64, 96, 3), int(0.28 * 255), dtype=np.uint8)
    img[10:18, 60:68, :] = 242
    out, metrics = apply_parametric_bw_di(
        [img, img],
        black_floor=0.22,
        shadow_toe=1.9,
        midtone_gamma=1.45,
        highlight_ceiling=0.90,
        film_grain=0.0,
    )
    assert len(out) == 2
    assert metrics["lock_per_shot"] is True
    # Background shadows pulled deep into obsidian (< 0.08) while moon stays luminous (> 0.55)
    bg_luma = float(out[0][45, 20, 0]) / 255.0
    moon_luma = float(out[0][14, 64, 0]) / 255.0
    assert bg_luma < 0.08, f"Expected obsidian shadow floor, got {bg_luma:.3f}"
    assert moon_luma > 0.55, f"Expected luminous moon highlight, got {moon_luma:.3f}"


def test_node_captain_zero_amnesia_passes_prior_history_and_5layer_schema(tmp_path):
    """Universal NodeCaptainRuntime must pass prior_passes + output_stats on Pass 2+ (zero amnesia) & 5-layer schema."""
    import json

    import numpy as np

    from core.config import OCCSettings
    from core.layer_pipeline import LineageStageArtifact
    from core.node_captain import FilmContextPack, NodeCaptainRuntime
    from core.storage import LocalStorageBackend

    # 1. Verify Layer 4 (captions) and Layer 5 (blind critic) are cleanly separated stage IDs
    l4 = LineageStageArtifact(stage_id="mart_captions_qc", node_owner="captions", title="Layer 4 Captions")
    l5 = LineageStageArtifact(stage_id="mart_blind_critic", node_owner="final_composite", title="Layer 5 Blind Critic")
    assert l4.stage_id == "mart_captions_qc"
    assert l5.stage_id == "mart_blind_critic"

    # 2. Verify NodeCaptainRuntime passes prior_passes into self_audit_in_context (zero amnesia!)
    seen_prompts: list[str] = []

    class _MockGemini:
        def generate_with_images(self, *, prompt: str, image_paths, tier="pro", temperature=0.2):
            seen_prompts.append(prompt)
            if len(seen_prompts) == 1:
                return json.dumps({"rationale": "init", "params": {"black_floor": 0.22}})
            if len(seen_prompts) == 2:
                return json.dumps({
                    "approved": False, "self_score": 4.5, "defects_spotted": ["Too crushed"],
                    "verdict": "Too dark", "next_params": {"black_floor": 0.12},
                })
            return json.dumps({
                "approved": True, "self_score": 8.4, "defects_spotted": [],
                "verdict": "Balanced obsidian sky", "next_params": {"black_floor": 0.12},
                "generalizable_lesson": "Bisect shadow floor cleanly",
            })

    s = OCCSettings(workspace_dir=tmp_path / "ws", offline_no_llm=False)
    st = LocalStorageBackend(tmp_path / "store")
    cap = NodeCaptainRuntime(
        node_id="color_grade",
        captain_role="Senior DI Colorist Captain",
        domain_expertise="DI color",
        param_schema_doc="black_floor: float",
        settings=s,
        storage=st,
        gemini=_MockGemini(),  # type: ignore[arg-type]
    )
    frame = np.full((64, 96, 3), 40, dtype=np.uint8)
    ctx = FilmContextPack(
        project_id="test_proj", shot_id="s1", shot_label="Test", window_start_s=0.0, window_end_s=2.0,
        incoming_frame_rgb=frame, outgoing_frame_rgb=frame, incoming_stats={"p50": 0.01},
    )
    in_strip = tmp_path / "in.jpg"
    in_strip.write_bytes(b"\xff\xd8\xff\xd9")

    frames_out, metrics, history = cap.run_autonomous_loop(
        context=ctx,
        input_context_strip=in_strip,
        default_params={"black_floor": 0.10},
        execute_fn=lambda p, i: ([frame], {"p": p}),
        work_dir=tmp_path / "cap_work",
        max_internal_passes=3,
        target_bar=8.0,
    )
    assert len(frames_out) == 1
    assert len(history) == 2
    assert metrics["captain_self_score"] == 8.4
    # Pass 2's self-audit prompt MUST contain Pass 1's params & verdict (zero amnesia!)
    assert "Pass #1" in seen_prompts[2]
    assert '"black_floor": 0.22' in seen_prompts[2]
    assert "Too dark" in seen_prompts[2]
    # Entry Frame-0 continuity scopes MUST be reported alongside incoming scopes
    assert "YOUR ENTRY FRAME-0 SCOPES" in seen_prompts[1]


def test_colorist_gain_wheel_preserves_slog3_face_continuity_while_anchoring_obsidian_void():
    """DaVinci Gain wheel must lift raw S-Log3 face (0.34 -> ~0.40) while dropping raw S-Log3 void (0.094 -> #000)."""
    import numpy as np

    from core.colorist_captain_l3 import apply_parametric_bw_di

    # Simulate raw S-Log3 C0666 frame: void=0.094 (24/255), Tex lit cheek=0.34 (87/255)
    fr = np.full((64, 96, 3), 24, dtype=np.uint8)
    fr[16:48, 36:60, :] = 87
    out, metrics = apply_parametric_bw_di(
        [fr],
        black_floor=0.105,
        gain=1.55,
        shadow_toe=1.20,
        midtone_gamma=1.05,
        highlight_ceiling=0.90,
        contrast_s_curve=0.30,
        micro_contrast=0.10,
        vignette=0.0,
        film_grain=0.0,
    )
    void_luma = float(out[0][5, 5, 0]) / 255.0
    face_luma = float(out[0][32, 48, 0]) / 255.0
    assert void_luma < 0.02, f"Expected pure obsidian void, got {void_luma:.3f}"
    assert face_luma >= 0.36, f"Expected preserved/lifted Tex cheek (>=0.36), got {face_luma:.3f}"
    assert metrics["applied_knobs"]["gain"] == 1.55


def test_world_captain_sandboxed_script_edits_and_review_mp4(tmp_path):
    """3D World Captain must safely apply valid AST script patches, reject syntax errors, and build review .mp4 clips."""
    import numpy as np

    from core.node_captain import build_in_context_review_mp4
    from nodes.vfx_foundry.world_captain_3d import apply_sandboxed_script_edits

    base = "x = 0.68\ny = x + 1\n"
    patched, notes = apply_sandboxed_script_edits(base, [
        {"find": "x = 0.68", "replace": "x = 0.96"},
        {"find": "y = x + 1", "replace": "y = (broken syntax"},
    ])
    assert "x = 0.96" in patched
    assert "y = x + 1" in patched  # invalid syntax edit rejected cleanly!
    assert any("applied cleanly" in n for n in notes)
    assert any("syntax error rejected" in n for n in notes)

    # Verify build_in_context_review_mp4 creates a real playable .mp4
    frames = [np.full((120, 160, 3), 60 + i * 2, dtype=np.uint8) for i in range(12)]
    out_mp4 = build_in_context_review_mp4(
        master_reference_mp4=None,
        window_start_s=10.0,
        rendered_frames_rgb=frames,
        output_mp4=tmp_path / "review.mp4",
        fps=24.0,
    )
    assert out_mp4 is not None and out_mp4.exists() and out_mp4.stat().st_size > 1024


def test_tool_forge_agent_autonomously_forges_verifies_and_invokes_tool(tmp_path):
    """ToolForgeAgent must validate AST/safety, smoke-test, register, and invoke a newly forged node tool."""
    import json
    from pathlib import Path

    from core.config import OCCSettings
    from core.storage import LocalStorageBackend
    from core.tool_forge_agent import CapabilityGapRequest, ToolForgeAgent

    class _MockForgeGemini:
        def generate_with_media(self, *, prompt: str, media_paths=None, tier="pro", temperature=0.2):
            code = (
                "from pathlib import Path\n"
                "def run(params, work_dir, context):\n"
                "    out = Path(work_dir) / 'hello.txt'\n"
                "    out.write_text(str(params.get('msg', 'ok')), encoding='utf-8')\n"
                "    return {'status': 'ok', 'output_path': str(out), 'asset_kind': 'data', 'asset_key': 'test_asset', 'notes': 'forged!'}\n"
            )
            return json.dumps({
                "description": "Writes a test asset cleanly.",
                "input_schema": "msg: str",
                "python_code": code,
            })

    s = OCCSettings(workspace_dir=tmp_path / "ws", offline_no_llm=False)
    st = LocalStorageBackend(tmp_path / "store")
    forge = ToolForgeAgent(
        settings=s, storage=st, gemini=_MockForgeGemini(), forge_root=tmp_path / "forged",  # type: ignore[arg-type]
    )
    # 1. Verify security guardrail rejects dangerous code
    ok_bad, msg_bad = forge.validate_forged_code("import os\n# rm -rf /", tmp_path / "bad.py")
    assert not ok_bad and "guardrail" in msg_bad.lower()

    # 2. Verify full autonomous forge -> register -> invoke loop
    gap = CapabilityGapRequest(
        node_id="3d_set_world",
        desired_tool_name="Calm Sky Generator",
        problem_statement="Need calm animated sky tool.",
    )
    spec = forge.forge_and_verify_tool(gap)
    assert spec is not None and spec.verified and spec.tool_name == "calm_sky_generator"
    assert "calm_sky_generator" in forge.describe_toolbelt("3d_set_world")

    res = forge.invoke_forged_tool(
        node_id="3d_set_world",
        tool_name="calm_sky_generator",
        params={"msg": "midnight_calm"},
        work_dir=tmp_path / "run_out",
        context={},
    )
    assert res["status"] == "ok"
    assert (tmp_path / "run_out" / "forged_calm_sky_generator" / "hello.txt").read_text() == "midnight_calm"

    # 3. Verify ToolForgeAgent automatically self-heals a runtime bug (e.g. str / str) via repair_forged_tool!
    class _RepairMockGemini:
        def generate_with_media(self, *, prompt: str, media_paths=None, tier="pro", temperature=0.2):
            if "EXACT RUNTIME TRACEBACK" in prompt:
                return json.dumps({
                    "root_cause": "Used str / str instead of Path(work_dir) / name",
                    "python_code": (
                        "from pathlib import Path\n"
                        "def run(params, work_dir, context):\n"
                        "    out = Path(work_dir) / 'fixed.txt'\n"
                        "    out.write_text('healed', encoding='utf-8')\n"
                        "    return {'status': 'ok', 'output_path': str(out), 'asset_kind': 'data'}\n"
                    ),
                })
            return json.dumps({
                "description": "Buggy tool that divides str by str.",
                "input_schema": "x: str",
                "python_code": "def run(params, work_dir, context):\n    bad = 'a' / 'b'\n    return {'status': 'ok', 'data': bad}\n",
            })

    forge2 = ToolForgeAgent(
        settings=s, storage=st, gemini=_RepairMockGemini(), forge_root=tmp_path / "forged2",  # type: ignore[arg-type]
    )
    sp2 = forge2.forge_and_verify_tool(CapabilityGapRequest(node_id="3d_set_world", desired_tool_name="buggy_tool", problem_statement="test"))
    assert sp2 is not None
    healed = forge2.invoke_forged_tool(node_id="3d_set_world", tool_name="buggy_tool", params={}, work_dir=tmp_path / "r2", context={})
    assert healed["status"] == "ok"
    assert Path(healed["output_path"]).read_text() == "healed"

    # 4. Verify Hollywood 2024 Craft-First Law blocks Veo/Imagen by default (allow_generative_ai=False)
    ok_veo, msg_veo = forge.validate_forged_code(
        "from nodes.creative_edit.showdown import generate_budgeted_veo_vfx_plate\n"
        "def run(params, work_dir, context):\n    return {'status': 'ok'}\n",
        tmp_path / "veo_blocked.py",
        allow_generative_ai=False,
    )
    assert not ok_veo and "hollywood 2024" in msg_veo.lower()

    # 5. Verify Studio Constitution & 7-day weekly tech-check logic
    from core.constitution import STUDIO_CONSTITUTION, DepartmentProfile, needs_weekly_tech_check

    assert len(STUDIO_CONSTITUTION) == 5
    p_old = DepartmentProfile(
        node_id="3d_set_world",
        captain_title="3D World & Camera Captain",
        layer_id="int_vfx_foundry",
        layer_title="Layer 2 · VFX & 3D World",
        last_tech_check_date="2026-01-01",
    )
    assert needs_weekly_tech_check(p_old) is True
    p_fresh = p_old.model_copy(update={"last_tech_check_date": "2026-12-21"})
    assert needs_weekly_tech_check(p_fresh) is False








