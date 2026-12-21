"""Unit & integration tests for v2.2 6-Node Domain DAG, Bounded Tool Escalation,
Separated Captions QC, Taste Critique, Cross-Node Critic, and 1-Step Broad Feedback Distiller.
"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from core.config import OCCSettings
from core.occ_brain import ALL_DAG_NODES, OCCBrain
from core.schemas import (
    AudioMetadata,
    ColorGradeSpec,
    NodeQCReceipt,
    SongManifest,
    StageSnapshot,
    WordTimestamp,
)
from nodes.base import NodeQCEval, NodeToolRegistry, RegisteredTool, run_operational_node_with_qc
from nodes.captions.runner import run_captions_node
from nodes.color_grade.color_di_qc import critique_color_candidates
from nodes.final_composite.blind_critic_qc import evaluate_cross_node_coherence
from orchestrator.feedback_distiller import FeedbackDistiller
from pipeline.api import create_app


def _make_settings(tmp_path: Path) -> OCCSettings:
    return OCCSettings(
        storage_mode="local",
        catalog_mode="local",
        workspace_dir=tmp_path / "ws",
        offline_no_llm=True,
    )


def test_bounded_retry_tool_escalation_and_operational_memory(tmp_path: Path) -> None:
    """Operational node retries max 2 param tweaks, escalates to Tier 2, and remembers winner in Ops Memory."""
    settings = _make_settings(tmp_path)
    brain = OCCBrain(settings)

    call_log: list[tuple[str, dict]] = []

    def _exec_tier1(params: dict) -> dict:
        call_log.append(("tier1_fast", dict(params)))
        return {"tool": "tier1_fast", "quality": 0.45}

    def _exec_tier2(params: dict) -> dict:
        call_log.append(("tier2_studio", dict(params)))
        return {"tool": "tier2_studio", "quality": 0.96}

    registry = NodeToolRegistry[dict](
        "set_matte",
        [
            RegisteredTool(
                name="tier1_fast",
                tier=1,
                description="Fast draft keyer",
                default_params={"edge_strength": 1.0},
                executor=_exec_tier1,
            ),
            RegisteredTool(
                name="tier2_studio",
                tier=2,
                description="High-precision studio keyer",
                default_params={"edge_strength": 1.5},
                executor=_exec_tier2,
            ),
        ],
    )

    def _eval(out: dict, params: dict, tool_name: str) -> NodeQCEval:
        if out["quality"] >= 0.9:
            return NodeQCEval(
                passed=True,
                score=9.5,
                plain_english_summary=f"Clean matte on {tool_name}.",
                metrics={"quality": out["quality"]},
            )
        return NodeQCEval(
            passed=False,
            score=4.5,
            plain_english_summary="Flicker above threshold.",
            metrics={"quality": out["quality"]},
            failure_reason="flicker=1.2%>0.45%",
            retry_param_patch={"edge_strength": round(float(params.get("edge_strength", 1.0)) + 0.2, 2)},
            retry_adjustment_note="Increased edge_strength +0.2",
            trigger_metric="flicker=1.2%",
        )

    ctx = {"camera": "test_cam", "lighting": "hard_backlit"}
    _, rcpt1 = run_operational_node_with_qc(
        project_id="proj_esc",
        node_id="set_matte",
        node_version=1,
        registry=registry,
        evaluator=_eval,
        base_params={},
        context=ctx,
        brain=brain,
        max_param_retries=2,
        max_escalations=1,
    )
    # 1 initial + 2 param retries on tier1_fast, then 1 escalation pass on tier2_studio = 4 attempts
    assert rcpt1.status == "escalated_passed"
    assert rcpt1.active_tool == "tier2_studio"
    assert rcpt1.escalated is True
    assert len(rcpt1.tool_switches) == 1
    assert rcpt1.tool_switches[0].from_tool == "tier1_fast"
    assert rcpt1.tool_switches[0].to_tool == "tier2_studio"
    assert len(rcpt1.attempts) == 4

    # Second run on the same footage context MUST start directly on tier2_studio via Operational Memory!
    _, rcpt2 = run_operational_node_with_qc(
        project_id="proj_esc_2",
        node_id="set_matte",
        node_version=1,
        registry=registry,
        evaluator=_eval,
        base_params={},
        context=ctx,
        brain=brain,
    )
    assert rcpt2.status == "passed"
    assert rcpt2.active_tool == "tier2_studio"
    assert rcpt2.retry_count == 0
    assert any("ops_memory:" in inf for inf in rcpt2.brain_influences)


def test_separated_captions_node_auto_repairs_safe_zone_overflow(tmp_path: Path) -> None:
    """Dedicated Captions QC Agent detects 9:16 safe-zone overflow and auto-repairs font/chunking."""
    settings = _make_settings(tmp_path)
    brain = OCCBrain(settings)

    words = [
        WordTimestamp(text="EXTRAORDINARY", start_ms=1000, end_ms=1300),
        WordTimestamp(text="CONVERSATIONS", start_ms=1300, end_ms=1600),
        WordTimestamp(text="RECONSTRUCTING", start_ms=1600, end_ms=1900),
        WordTimestamp(text="NEIGHBOURHOODS", start_ms=1900, end_ms=2250),
        WordTimestamp(text="UNQUESTIONABLY", start_ms=2250, end_ms=2600),
        WordTimestamp(text="AUTHENTICALLY", start_ms=2600, end_ms=3000),
    ]
    manifest = SongManifest(
        song_id="song_cap_test",
        title="Cap Test",
        master_uri="local://occ-raw-footage/songs/test.wav",
        sha256="abc123",
        audio=AudioMetadata(duration_ms=10000, sample_rate=48000, channels=2),
        transcription_engine="faster_whisper_small",
        words=words,
    )

    out, rcpt = run_captions_node(
        project_id="proj_cap",
        manifest=manifest,
        window_start_ms=0,
        window_end_ms=5000,
        caption_style_name="occ_bold_clean",
        burn_captions=True,
        brain=brain,
        style_overrides={"font_size": 108, "max_words_per_chunk": 6},
    )
    assert rcpt.node_id == "captions"
    assert rcpt.status in ("auto_fixed", "escalated_passed")
    assert rcpt.metrics["overlap_count"] == 0
    assert rcpt.metrics["safe_zone_overflow_chunks"] == 0
    assert out["style"].font_size < 108


def test_color_grade_taste_critique_and_cross_node_critic(tmp_path: Path) -> None:
    """Taste node critiques monochrome/shadow rules; Cross-Node Critic emits Matte×Grade constraint."""
    # 1. Color Grade Taste Critique
    candidates = [
        ("bad_harsh_crush", ColorGradeSpec(preset_name="bad", contrast=1.35, shadow_lift=-0.10, saturation=0.7)),
        ("clean_bw", ColorGradeSpec(preset_name="bw_reble", contrast=1.12, shadow_lift=-0.01, saturation=0.0)),
    ]
    win_lbl, win_spec, _, lessons, issues, score = critique_color_candidates(
        candidates=candidates,
        mood_note="black and white monochrome high fashion editorial",
        references=[],
    )
    assert win_lbl == "clean_bw"
    assert win_spec.saturation == 0.0
    assert not issues
    assert score >= 8.5
    assert any("monochrome" in ln.lower() or "selected 'clean_bw'" in ln.lower() for ln in lessons)

    # 2. Cross-Node Critic detects Matte×Grade amplified spill clash
    snap = StageSnapshot(
        project_id="proj_x",
        stage="stage6_captions",
        version=1,
        timeline_uri="local://occ-final-renders/tl.json",
        params={"measured_lufs": -12.0, "fade_out_ms": 1200},
    )
    upstream = {
        "set_matte": NodeQCReceipt(
            receipt_id="r1",
            project_id="proj_x",
            node_id="set_matte",
            metrics={"foreground_black_crush_pct": 0.0, "max_edge_green_spill": 0.04},
        ),
        "color_grade": NodeQCReceipt(
            receipt_id="r2",
            project_id="proj_x",
            node_id="color_grade",
            params_used={"contrast": 1.30, "shadow_lift": -0.05},
        ),
    }
    rcpt, constraints = evaluate_cross_node_coherence(
        project_id="proj_x",
        final_snapshot=snap,
        final_video_path=None,
        upstream_receipts=upstream,
    )
    assert rcpt.status == "failed"
    assert any(c.to_node == "set_matte" and c.clash_type == "grade_amplified_edge_fringe" for c in constraints)


def test_seeded_brain_rules_broad_feedback_distiller_and_api_crud(tmp_path: Path) -> None:
    """All 6 nodes boot with seeded rules; broad feedback distills to multiple nodes & API CRUD works."""
    settings = _make_settings(tmp_path)
    brain = OCCBrain(settings)

    # Verify all 6 domain nodes have seeded rules right out of the box
    for nid in ALL_DAG_NODES:
        rules = brain.list_node_rules(node_id=nid)
        assert len(rules) >= 1, f"Missing seeded rule for node {nid}"

    # Verify 1-step broad feedback distillation splits one note across multiple nodes
    distiller = FeedbackDistiller(settings=settings, brain=brain)
    event, created_rules, _ = distiller.apply_broad_feedback(
        project_id="proj_fb",
        human_feedback="Always make the grade colder and keep captions tighter and more compact",
        orchestrator=None,
        auto_rerun=False,
    )
    routed_nodes = {d.node_id for d in event.directives}
    assert "color_grade" in routed_nodes
    assert "captions" in routed_nodes
    assert all(r.scope == "hard_rule" for r in created_rules)

    # Verify REST API rule promotion/demotion + deletion + ops-memory endpoint
    app = create_app(settings)
    client = TestClient(app)

    resp_list = client.get("/api/brain/rules")
    assert resp_list.status_code == 200
    assert len(resp_list.json()["rules"]) >= len(ALL_DAG_NODES) + 2

    target_rule_id = created_rules[0].rule_id
    resp_patch = client.patch(
        f"/api/brain/rules/{target_rule_id}",
        json={"scope": "one_off", "project_id": "proj_fb"},
    )
    assert resp_patch.status_code == 200
    assert resp_patch.json()["rule"]["scope"] == "one_off"

    resp_ops = client.get("/api/brain/ops-memory")
    assert resp_ops.status_code == 200
    assert "set_matte" in resp_ops.json()["nodes"]
    assert len(resp_ops.json()["distillations"]) == 1

    resp_del = client.delete(f"/api/brain/rules/{target_rule_id}")
    assert resp_del.status_code == 200
    assert resp_del.json()["deleted"] is True


def test_repair_word_timestamps_fixes_stacked_and_out_of_order_words() -> None:
    """Unmatched words collapsed onto identical timestamps after the next anchor must interpolate monotonically."""
    from core.qc_reviewer import audit_word_timestamps, repair_word_timestamps

    # Exact pattern observed on Little history reel_3 after "Denzel, no training"
    words = [
        WordTimestamp(text="training", start_ms=24600, end_ms=24980),
        WordTimestamp(text="Fam,", start_ms=26500, end_ms=26670),
        WordTimestamp(text="they're", start_ms=26500, end_ms=26670),
        WordTimestamp(text="worse", start_ms=26500, end_ms=26670),
        WordTimestamp(text="than", start_ms=26500, end_ms=26670),
        WordTimestamp(text="your", start_ms=26320, end_ms=26480),
        WordTimestamp(text="pagans", start_ms=26480, end_ms=27000),
    ]
    ooo_before, col_before = audit_word_timestamps(words)
    assert ooo_before == 1 and col_before == 3

    fixed, count = repair_word_timestamps(words)
    assert count == 4
    ooo_after, col_after = audit_word_timestamps(fixed)
    assert ooo_after == 0 and col_after == 0
    # Verify "Fam, they're worse than" now flows strictly between 24.98s and 26.32s before "your"
    assert fixed[1].start_ms >= 24980
    assert fixed[4].end_ms <= fixed[5].start_ms
    assert fixed[5].text == "your" and fixed[5].start_ms == 26320


def test_strip_adlib_words_excludes_parentheticals_and_trailing_adlibs() -> None:
    """Captions exclude parenthetical and trailing echo ad-libs by default."""
    from pipeline.stage6_captions_audio import strip_adlib_words

    words = [
        WordTimestamp(text="How", start_ms=1000, end_ms=1200),
        WordTimestamp(text="can", start_ms=1200, end_ms=1400),
        WordTimestamp(text="(yeah)", start_ms=1450, end_ms=1650),
        WordTimestamp(text="I", start_ms=1700, end_ms=1850),
        WordTimestamp(text="reason", start_ms=1850, end_ms=2200),
        WordTimestamp(text="with", start_ms=2200, end_ms=2400),
        WordTimestamp(text="racists?", start_ms=2400, end_ms=2900),
        WordTimestamp(text="You", start_ms=2950, end_ms=3150),
        WordTimestamp(text="can't", start_ms=3150, end_ms=3450),
    ]
    cleaned = strip_adlib_words(words)
    texts = [w.text for w in cleaned]
    assert "(yeah)" not in texts
    assert "You" not in texts and "can't" not in texts
    assert texts[-1] == "racists?"
