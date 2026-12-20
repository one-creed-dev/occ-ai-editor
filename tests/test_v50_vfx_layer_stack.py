"""Unit tests for v5.0 Hollywood Layer Stack, 10th VFX Captain Node, Generic FCPXML Engine & Matte-Grid."""

from __future__ import annotations

import cv2
import numpy as np

from core.occ_brain import ALL_DAG_NODES, SEEDED_NODE_RULES
from core.schemas import ShotLayerSpec, ShotLayerStack
from nodes.creative_edit.timeline import (
    OCCTimeline,
    TimelineClip,
    auto_detect_reference_polarity,
    import_fcpxml_to_occ_timeline,
)
from nodes.vfx_foundry.matte_grid import _compute_panel_rect


def test_vfx_foundry_dag_node_registered():
    assert "vfx_foundry" in ALL_DAG_NODES
    assert len(ALL_DAG_NODES) >= 9
    vfx_seeds = [r for r in SEEDED_NODE_RULES if r["node_id"] == "vfx_foundry"]
    assert any("seed_vfx_layer_first_sacred_subject" in r["rule_id"] for r in vfx_seeds)


def test_shot_layer_stack_schema():
    stack = ShotLayerStack(
        shot_id="shot_110_glass",
        label="3D Refractive Glass Shatter (1:10)",
        vfx_preset="vfx_3d_lens_shatter",
        start_s=69.5,
        end_s=72.5,
        sacred_subject_untouched=True,
        layers=[
            ShotLayerSpec(layer_id="l0", layer_kind="sacred_subject_matte", owner_node="base_take", blend_mode="normal"),
            ShotLayerSpec(layer_id="l1", layer_kind="refraction_map", owner_node="vfx_foundry", blend_mode="refract_over"),
            ShotLayerSpec(layer_id="l2", layer_kind="physical_vfx_pass", owner_node="vfx_foundry", blend_mode="screen"),
        ],
    )
    assert stack.vfx_preset == "vfx_3d_lens_shatter"
    assert stack.sacred_subject_untouched is True
    assert [layer.layer_kind for layer in stack.layers] == [
        "sacred_subject_matte",
        "refraction_map",
        "physical_vfx_pass",
    ]


def test_generic_fcpxml_timemap_reverse_parser():
    xml_text = """<?xml version="1.0" encoding="UTF-8"?>
<fcpxml version="1.10">
  <resources>
    <format id="r0" frameDuration="1/24s" width="1920" height="1080"/>
    <asset id="r1" name="C0571.MP4" src="file:///tmp/C0571.MP4" start="10s" duration="10s" hasVideo="1"/>
  </resources>
  <library><event><project name="ReverseTest">
    <sequence format="r0" duration="10s">
      <spine>
        <clip name="C0571.MP4" offset="0s" start="13s" duration="2s">
          <video ref="r1" offset="10s" start="10s" duration="10s"/>
          <timeMap>
            <timept time="10s" value="20s" interp="linear"/>
            <timept time="20s" value="10s" interp="linear"/>
          </timeMap>
        </clip>
      </spine>
    </sequence>
  </project></event></library>
</fcpxml>"""
    tl = import_fcpxml_to_occ_timeline(xml_text=xml_text, project_id="rev_test", catalog_clips=[])
    assert len(tl.clips) == 1
    assert tl.clips[0].is_reversed is True
    assert abs(tl.clips[0].speed_factor - (-1.0)) < 0.05
    # Exact <timeMap> evaluation: start=13s maps to value=17s -> source_in_ms = 17s - asset_start(10s) = 7000ms!
    assert abs(tl.clips[0].source_in_ms - 7000) <= 50


def test_generic_auto_detect_reference_polarity(tmp_path):
    # Create a tiny synthetic bright clip + its luminance-inverted reference video -> must auto-detect WITHOUT clip UIDs!
    clip_p = tmp_path / "src_bright.mp4"
    ref_p = tmp_path / "ref_inverted.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    rng = np.random.default_rng(7)
    base_pattern = rng.integers(140, 245, size=(120, 160, 3), dtype=np.uint8)
    base_pattern[:, :60] = 235
    base_pattern[:, 100:] = 150
    inv_pattern = (255 - base_pattern).astype(np.uint8)
    w_src = cv2.VideoWriter(str(clip_p), fourcc, 10.0, (160, 120))
    w_ref = cv2.VideoWriter(str(ref_p), fourcc, 10.0, (160, 120))
    for _ in range(10):
        w_src.write(base_pattern)
        w_ref.write(inv_pattern)
    w_src.release()
    w_ref.release()

    tl = OCCTimeline(
        timeline_id="tl_pol_test",
        project_id="pol_test",
        duration_ms=1000,
        clips=[
            TimelineClip(
                clip_uid="generic_any_uid_999",
                name="src_bright.mp4",
                filename="src_bright.mp4",
                lane=4,
                timeline_start_ms=0,
                timeline_end_ms=1000,
                source_in_ms=0,
                duration_ms=1000,
            )
        ],
    )
    flagged = auto_detect_reference_polarity(tl, ref_p, {"generic_any_uid_999": clip_p})
    assert flagged == ["generic_any_uid_999"]
    assert tl.clips[0].invert_luma is True


def test_matte_grid_pixel_locked_gutters_zero_overlap():
    w, h, g = 1280, 720, 6
    rx0, ry0, rx1, ry1 = _compute_panel_rect("right_tall", w, h, gutter_px=g, right_split_ratio=0.37)
    tx0, ty0, tx1, ty1 = _compute_panel_rect("left_top", w, h, gutter_px=g, right_split_ratio=0.37)
    bx0, by0, bx1, by1 = _compute_panel_rect("left_bottom", w, h, gutter_px=g, right_split_ratio=0.37)
    assert rx0 - tx1 == g
    assert rx0 - bx1 == g
    assert by0 - ty1 == g
    assert tx0 == 0 and ty0 == 0 and rx1 == w and ry1 == h and by1 == h
