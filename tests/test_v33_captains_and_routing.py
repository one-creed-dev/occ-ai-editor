"""Tests for v3.3 Capability-Based Model Routing, 8-Node Captain Roster & Review Session API."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from core.config import OCCSettings
from core.gemini_client import GeminiRouter
from nodes.captains_council import CAPTAIN_ROSTER
from pipeline.api import create_app


def test_capability_model_routing_defaults_and_overrides() -> None:
    cfg = OCCSettings(storage_mode="local", offline_no_llm=True)
    router = GeminiRouter(cfg)
    table = router.describe_routing_table()

    # Bulk vision stays on Flash; high-judgment critic/orchestrator/reflection route to Pro!
    assert table["bulk_vision"]["tier"] == "flash"
    assert router.model_for_capability("bulk_vision") == cfg.gemini_model_flash
    assert router.model_for_capability("visual_critic") == cfg.gemini_model_pro
    assert router.model_for_capability("orchestrator") == cfg.gemini_model_pro
    assert router.model_for_capability("reflection") == cfg.gemini_model_pro
    assert router.model_for_capability("code_architect") == cfg.gemini_model_pro

    # Per-capability env override works cleanly without touching node code
    custom = OCCSettings(
        storage_mode="local",
        offline_no_llm=True,
        OCC_MODEL_CODE_ARCHITECT="custom-shader-specialist-v1",
    )
    assert GeminiRouter(custom).model_for_capability("code_architect") == "custom-shader-specialist-v1"


def test_captains_roster_and_review_session_api(tmp_path: Path) -> None:
    assert len(CAPTAIN_ROSTER) == 9
    node_ids = [c.node_id for c in CAPTAIN_ROSTER]
    assert node_ids == [
        "catalog_manager",
        "sync_audio",
        "base_take",
        "3d_set_world",
        "set_matte",
        "creative_edit",
        "color_grade",
        "captions",
        "final_composite",
    ]

    cfg = OCCSettings(
        storage_mode="local",
        workspace_dir=tmp_path / "ws",
        offline_no_llm=True,
    )
    client = TestClient(create_app(cfg))

    roster_resp = client.get("/api/captains/roster")
    assert roster_resp.status_code == 200
    rdata = roster_resp.json()
    assert rdata["total_captains"] == 9
    assert "visual_critic" in rdata["routing_table"]
    assert rdata["routing_table"]["visual_critic"]["tier"] == "pro"
    assert rdata["routing_table"]["bulk_vision"]["tier"] == "flash"

    session_resp = client.post("/api/captains/review-session", json={"project_id": "test_proj"})
    assert session_resp.status_code == 200
    sdata = session_resp.json()
    assert sdata["total_captains"] == 9
    assert len(sdata["reviews"]) == 9
    assert [r["node_id"] for r in sdata["reviews"]] == node_ids
