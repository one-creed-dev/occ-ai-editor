"""Node 5 Runner (`captions`): Separated kinetic caption generation with bounded safe-zone auto-repair."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from core.occ_brain import OCCBrain
from core.schemas import (
    CaptionEvent,
    CaptionStyleSpec,
    CrossNodeConstraint,
    NodeQCReceipt,
    SongManifest,
)
from nodes.base import NodeToolRegistry, RegisteredTool, run_operational_node_with_qc
from nodes.captions.captions_qc import evaluate_captions_node
from pipeline.stage6_captions_audio import (
    CAPTION_STYLES,
    build_caption_events,
    render_caption_overlay_pngs,
)


def run_captions_node(
    *,
    project_id: str,
    manifest: SongManifest,
    window_start_ms: int,
    window_end_ms: int,
    caption_style_name: str = "occ_freedom_charter",
    burn_captions: bool = True,
    width: int = 1080,
    height: int = 1920,
    node_version: int = 1,
    brain: OCCBrain | None = None,
    constraints: list[CrossNodeConstraint] | None = None,
    style_overrides: dict[str, Any] | None = None,
    render_check_pngs: bool = False,
) -> tuple[dict[str, Any], NodeQCReceipt]:
    """Run Node 5 (`captions`) independently with bounded safe-zone & timing auto-repair."""
    base_style_dict: dict[str, Any] = dict(CAPTION_STYLES.get(caption_style_name, CAPTION_STYLES["occ_freedom_charter"]))
    base_style_dict["style_name"] = caption_style_name
    if style_overrides:
        base_style_dict.update({k: v for k, v in style_overrides.items() if v is not None})

    def _build_captions(params: dict[str, Any]) -> dict[str, Any]:
        spec_fields = set(CaptionStyleSpec.model_fields.keys())
        style_data = {**base_style_dict, **{k: v for k, v in params.items() if k in spec_fields}}
        style = CaptionStyleSpec.model_validate(style_data)
        events: list[CaptionEvent] = (
            build_caption_events(manifest, window_start_ms, window_end_ms, style)
            if burn_captions
            else []
        )
        # Validate exact rendered overlay timestamps (fast in-memory timing or PNG check)
        overlays: list[tuple[Path, float, float]] = []
        if burn_captions and events:
            if render_check_pngs:
                with tempfile.TemporaryDirectory(prefix="occ_cap_qc_") as tmp_s:
                    overlays = render_caption_overlay_pngs(
                        events,
                        style,
                        width=width // 2,
                        height=height // 2,
                        output_dir=Path(tmp_s),
                    )
            else:
                # Mirror exact monotonic non-overlapping slice timing from stage6_captions_audio
                lead = 0.08
                raw_ov: list[tuple[Path, float, float]] = []
                total_slots = sum(max(1, len(ev.words)) for ev in events)
                step = 1 if total_slots <= 190 else 2
                idx = 0
                for ev in events:
                    c_end = max(0.04, ev.end_ms / 1000.0 - lead)
                    if ev.words:
                        for wi in range(0, len(ev.words), step):
                            ws = max(0.0, ev.words[wi].start_ms / 1000.0 - lead)
                            end_slot = min(wi + step - 1, len(ev.words) - 1)
                            we = max(ws + 0.04, ev.words[end_slot].end_ms / 1000.0 - lead)
                            if wi + step < len(ev.words):
                                ns = max(0.0, ev.words[wi + step].start_ms / 1000.0 - lead)
                                we = max(we, min(ns, c_end))
                            else:
                                we = max(we, c_end)
                            if we > ws + 0.02:
                                raw_ov.append((Path(f"cap_{idx:03d}.png"), ws, we))
                                idx += 1
                    else:
                        s0 = max(0.0, ev.start_ms / 1000.0 - lead)
                        raw_ov.append((Path(f"cap_{idx:03d}.png"), s0, max(s0 + 0.04, c_end)))
                        idx += 1
                for p_i, rs, re_ in sorted(raw_ov, key=lambda x: (x[1], x[2])):
                    sv, ev_ = round(rs, 3), round(re_, 3)
                    if overlays:
                        pp, ps, pe = overlays[-1]
                        if pe >= sv - 0.004:
                            npe = round(max(ps + 0.015, sv - 0.005), 3)
                            overlays[-1] = (pp, ps, npe)
                            sv = round(max(sv, npe + 0.005), 3)
                    if ev_ > sv + 0.015:
                        overlays.append((p_i, sv, ev_))

        return {"style": style, "events": events, "overlays": overlays}

    registry = NodeToolRegistry[dict[str, Any]](
        "captions",
        [
            RegisteredTool(
                name="pillow_kinetic_v3_no_overlap",
                tier=1,
                description="Word-highlighted kinetic RGBA caption renderer with -80ms beat lead & half-open non-overlapping timing.",
                default_params={
                    "font_size": base_style_dict.get("font_size", 58),
                    "max_words_per_chunk": base_style_dict.get("max_words_per_chunk", 4),
                    "margin_bottom_px": base_style_dict.get("margin_bottom_px", 440),
                    "margin_right_px": base_style_dict.get("margin_right_px", 150),
                },
                executor=_build_captions,
            ),
            RegisteredTool(
                name="pillow_kinetic_compact_safezone",
                tier=2,
                description="Compact high-legibility safe-zone typography fallback for ultra-dense fast rap bars.",
                default_params={
                    "font_size": 46,
                    "max_words_per_chunk": 3,
                    "margin_bottom_px": 460,
                    "margin_right_px": 165,
                },
                executor=_build_captions,
            ),
        ],
    )

    return run_operational_node_with_qc(
        project_id=project_id,
        node_id="captions",
        node_version=node_version,
        registry=registry,
        evaluator=lambda out, _p, tname: evaluate_captions_node(
            events=out["events"],
            overlays=out["overlays"],
            style=out["style"],
            burn_captions=burn_captions,
            width=width,
            height=height,
            tool_name=tname,
        ),
        base_params={"caption_style_name": caption_style_name, "burn_captions": burn_captions},
        context={"aspect_ratio": "9:16" if height >= width else "16:9"},
        brain=brain,
        constraints=constraints,
        max_param_retries=2,
        max_escalations=1,
    )
