"""Unit tests for v5.2 Real 4-Stage dbt Video Layer Pipeline (`core/layer_pipeline.py`)."""

from __future__ import annotations

import numpy as np

from core.config import get_settings
from core.layer_pipeline import (
    LineageStageArtifact,
    ProjectLineageStore,
    ShotLineageRun,
    colorist_auto_exposure_bw_di,
    load_project_lineage,
    save_shot_lineage_run,
)
from core.storage import LocalStorageBackend


def test_colorist_per_frame_auto_exposure_recovers_bright_hand_in_mixed_window() -> None:
    """When a window cuts from dark frames (p50=0.10) to an overexposed hand-tattoo cutaway (p92=0.90),
    per-frame Colorist DI MUST catch the bright frames and pull highlights cleanly below 0.80 — never blowing out white!
    """
    dark = np.full((120, 160, 3), 24, dtype=np.uint8)
    # Bright skin frame with dark ink strokes ("Ambition") inside
    bright = np.full((120, 160, 3), 225, dtype=np.uint8)
    bright[50:70, 50:110] = [140, 155, 175]  # subtle blue-grey ink on bright skin

    out, tele = colorist_auto_exposure_bw_di(
        [dark, dark, bright, bright],
        target_p50=0.22,
        target_p92=0.64,
        ink_micro_contrast=0.55,
        vignette_strength=0.35,
        film_grain=0.0,
    )
    assert tele["overexposed_detected"] is True
    assert tele["overexposed_frames"] == 2
    bright_out = out[2][..., 0].astype(np.float32) / 255.0
    skin_val = float(np.percentile(bright_out, 92))
    ink_val = float(bright_out[58:62, 70:90].mean())
    assert skin_val <= 0.78, f"Bright skin highlight should be recovered <= 0.78, got {skin_val}"
    assert skin_val - ink_val >= 0.08, f"Ink contrast should be preserved clearly, got delta={skin_val - ink_val}"


def test_colorist_locks_elevated_grey_sky_black_floor_to_true_black() -> None:
    """Elevated grey sky top edge (luma ~0.09) must anchor strictly to obsidian black (< 0.025) so ZERO seam exists."""
    frame = np.full((120, 160, 3), 26, dtype=np.uint8)  # elevated grey haze ~0.10
    frame[20:26, 80:86] = 220  # bright star/moon highlight preserved
    out, tele = colorist_auto_exposure_bw_di(
        [frame, frame],
        target_p50=0.18,
        black_floor_target=0.002,
        film_grain=0.0,
    )
    top_p10 = float(np.percentile(out[0][:16, :, 0], 10)) / 255.0
    assert top_p10 <= 0.03, f"Expected sky black floor locked <= 0.03, got {top_p10}"
    assert tele["top15_black_after"] <= 0.03


def test_lineage_store_roundtrip_local_storage(tmp_path) -> None:
    settings = get_settings()
    storage = LocalStorageBackend(tmp_path)
    run = ShotLineageRun(
        shot_id="test_shot_01",
        project_id="test_proj",
        label="Test Shot",
        window_start_s=10.0,
        window_end_s=12.0,
        stages=[
            LineageStageArtifact(
                stage_id="stg_raw_assembly",
                node_owner="creative_edit",
                title="Stage 1 Raw",
                contract_assertions=["grade_mode == 'none'"],
                metrics={"p50": 0.25},
            )
        ],
        final_score=7.5,
    )
    saved = save_shot_lineage_run(run, settings, storage)
    assert isinstance(saved, ProjectLineageStore)
    loaded = load_project_lineage("test_proj", settings, storage)
    assert len(loaded.runs) == 1
    assert loaded.runs[0].shot_id == "test_shot_01"
    assert loaded.runs[0].final_score == 7.5
