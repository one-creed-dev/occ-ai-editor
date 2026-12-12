"""Tests for modular stage versioning (surgical re-runs & rollback) and OCC Brain feedback loop."""

from __future__ import annotations

from pathlib import Path

from core.config import OCCSettings
from core.occ_brain import OCCBrain, compute_param_diff
from core.schemas import AudioMixSpec, CritiqueResult, EditTimeline
from core.versioning import StageVersionManager


def test_occ_brain_feedback_updates_profile_and_preserves_history(
    local_settings: OCCSettings,
) -> None:
    brain = OCCBrain(local_settings)
    v1 = brain.load_profile()
    assert v1.version == 1
    initial_contrast = v1.color_defaults.contrast
    initial_temp = v1.color_defaults.temperature_shift

    # Record casual A/B feedback ("Option B is colder and more gritty")
    event = brain.record_feedback(
        project_id="little_history_reel1",
        stage="stage5_color",
        winner_variant="B",
        human_note="Option B is colder and more gritty",
        option_a_params={"contrast": 1.08, "temperature_shift": 0.0, "grain_strength": 6.0},
        option_b_params={"contrast": 1.22, "temperature_shift": -0.20, "grain_strength": 10.0},
        use_llm=False,
    )

    assert event.brain_version_after == 2
    assert "contrast" in event.computed_diff
    assert event.computed_diff["contrast"]["delta_B_minus_A"] == 0.14

    v2 = brain.load_profile()
    assert v2.version == 2
    assert v2.color_defaults.contrast > initial_contrast
    assert v2.color_defaults.temperature_shift < initial_temp

    # Both immutable history snapshots must exist (zero-delete guarantee)
    assert brain.storage.exists(local_settings.bucket_brain, "profile/history/taste_profile_v1.json")
    assert brain.storage.exists(local_settings.bucket_brain, "profile/history/taste_profile_v2.json")

    events = brain.list_feedback_events()
    assert len(events) == 1
    assert events[0].event_id == event.event_id


def test_stage_versioning_surgical_rerun_and_rollback(
    local_settings: OCCSettings,
) -> None:
    vm = StageVersionManager(local_settings)
    vm.init_or_get_project(
        project_id="proj_test",
        song_id="song_1",
        song_title="Little history",
        prompt="30s reel",
        window_label="reel_1",
        window_start_ms=17000,
        window_end_ms=48000,
    )
    base_audio = AudioMixSpec(master_uri="local://occ-raw-footage/s.wav", master_start_ms=17000, master_end_ms=48000)

    def make_tl(stage: str) -> EditTimeline:
        return EditTimeline(
            project_id="proj_test",
            song_id="song_1",
            song_title="Little history",
            prompt="30s reel",
            stage=stage,  # type: ignore[arg-type]
            window_start_ms=17000,
            window_end_ms=48000,
            audio_mix=base_audio,
        )

    vm.save_stage_snapshot(
        project_id="proj_test",
        stage="stage3_rough",
        version=1,
        timeline=make_tl("stage3_rough"),
        params={"cut_style": "single_take"},
        critique=CritiqueResult(),
        parent_ref=None,
        brain_version=1,
    )
    vm.save_stage_snapshot(
        project_id="proj_test",
        stage="stage5_color",
        version=1,
        timeline=make_tl("stage5_color"),
        params={"preset": "occ_gritty_clean"},
        critique=CritiqueResult(),
        parent_ref={"stage": "stage3_rough", "version": 1},
        brain_version=1,
    )
    vm.save_stage_snapshot(
        project_id="proj_test",
        stage="stage6_captions",
        version=1,
        timeline=make_tl("stage6_captions"),
        params={"fade_out_ms": 1200},
        critique=CritiqueResult(),
        parent_ref={"stage": "stage5_color", "version": 1},
        brain_version=1,
    )

    # Surgical Stage 5 v2 re-run leaves Stage 3 untouched at v1 and marks only Stage 6 stale
    vm.save_stage_snapshot(
        project_id="proj_test",
        stage="stage5_color",
        version=2,
        timeline=make_tl("stage5_color"),
        params={"preset": "occ_cold_night"},
        critique=CritiqueResult(),
        parent_ref={"stage": "stage3_rough", "version": 1},
        brain_version=2,
    )

    head = vm.get_head("proj_test")
    assert head is not None
    assert head.active_versions["stage3_rough"] == 1
    assert head.active_versions["stage5_color"] == 2
    assert head.stale_stages == ["stage6_captions"]

    # Instant rollback of Stage 5 back to v1
    rolled = vm.set_active_version("proj_test", "stage5_color", 1)
    assert rolled.active_versions["stage5_color"] == 1
    assert vm.list_stage_versions("proj_test", "stage5_color") == [1, 2]
    assert compute_param_diff({"a": 1}, {"a": 2})["a"]["delta_B_minus_A"] == 1.0


def test_occ_brain_register_lut_reference(
    tmp_path: Path,
    local_settings: OCCSettings,
) -> None:
    lut_file = tmp_path / "Cool_night.cube"
    lut_file.write_text("LUT_3D_SIZE 2\n0 0 0\n", encoding="utf-8")
    brain = OCCBrain(local_settings)
    ref = brain.add_reference(
        category="lut",
        title="Cool_night",
        asset_path=lut_file,
        why_occ_likes_it="Moody late-night London palette",
        tags=["night", "cold"],
    )
    assert ref.category == "lut"
    assert "Cool_night" in brain.load_profile().preferred_luts
