"""DaVinci Resolve FCPXML Importer (`nodes/creative_edit/fcpxml_importer.py`).

Parses DaVinci Resolve FCPXML (v1.8 - v1.11) timelines exported via:
  File -> Export -> Timeline... -> FCPXML 1.10 (.fcpxml)
and maps every clip filename cleanly back to raw masters in our 520-clip GCS `footage_catalog`
with frame-accurate in/out handles and zero baked-in compression or transitions.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from pydantic import BaseModel, Field

from core.schemas import CreativeEditEvent, FootageCatalogItem


class ImportedTimelineClip(BaseModel):
    name: str
    filename: str
    lane: int = 0
    timeline_start_ms: int = Field(ge=0)
    timeline_end_ms: int = Field(ge=0)
    source_in_ms: int = Field(default=0, ge=0)
    duration_ms: int = Field(ge=0)
    matched_clip_id: str | None = None
    matched_raw_uri: str | None = None
    matched_role: str = ""
    is_audio_only: bool = False
    has_speed_ramp: bool = False
    has_blend: bool = False
    has_crop: bool = False


class ImportedTransition(BaseModel):
    name: str
    lane: int = 0
    timeline_start_ms: int = Field(ge=0)
    duration_ms: int = Field(ge=0)


class DaVinciImportResult(BaseModel):
    timeline_name: str
    fps: float = 25.0
    duration_ms: int = 0
    total_video_clips: int = 0
    resolved_count: int = 0
    unresolved_filenames: list[str] = Field(default_factory=list)
    title_count: int = 0
    transitions: list[ImportedTransition] = Field(default_factory=list)
    clips: list[ImportedTimelineClip] = Field(default_factory=list)
    events: list[CreativeEditEvent] = Field(default_factory=list)
    cut_timestamps_s: list[float] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


def parse_fcpxml_time_ms(val: str | None) -> int:
    """Parse FCPXML rational time strings like '1001/30000s', '250/25s', or '12.5s' into milliseconds."""
    if not val:
        return 0
    clean = val.strip().rstrip("s").strip()
    if not clean:
        return 0
    try:
        if "/" in clean:
            frac = Fraction(clean)
            return max(0, int(round(float(frac) * 1000.0)))
        return max(0, int(round(float(clean) * 1000.0)))
    except Exception:
        return 0


def _extract_filename_from_src(src: str | None, fallback_name: str) -> str:
    if src:
        parsed = urlparse(src)
        path_str = unquote(parsed.path or src)
        base = Path(path_str).name
        if base:
            return base
    return Path(fallback_name).name if fallback_name else "unknown.mp4"


def _match_catalog_clip(
    filename: str,
    clip_name: str,
    by_exact_lower: dict[str, FootageCatalogItem],
    by_stem_lower: dict[str, FootageCatalogItem],
) -> FootageCatalogItem | None:
    fn_low = filename.lower()
    if fn_low in by_exact_lower:
        return by_exact_lower[fn_low]
    stem_low = Path(filename).stem.lower()
    if stem_low in by_stem_lower:
        return by_stem_lower[stem_low]
    alt_low = Path(clip_name).name.lower()
    if alt_low in by_exact_lower:
        return by_exact_lower[alt_low]
    alt_stem = Path(clip_name).stem.lower()
    if alt_stem in by_stem_lower:
        return by_stem_lower[alt_stem]
    return None


def import_davinci_fcpxml(
    xml_text: str,
    catalog_clips: list[FootageCatalogItem],
) -> DaVinciImportResult:
    """Parse a DaVinci Resolve `.fcpxml` document and link every video clip to our GCS catalog."""
    root = ET.fromstring(xml_text)

    # Index catalog clips by filename & stem (preferring cloud-rich archive clips when duplicates exist)
    by_exact: dict[str, FootageCatalogItem] = {}
    by_stem: dict[str, FootageCatalogItem] = {}
    for c in catalog_clips:
        fn_k = c.filename.lower()
        st_k = Path(c.filename).stem.lower()
        prefer = c.catalog_profile is not None
        if fn_k not in by_exact or prefer:
            by_exact[fn_k] = c
        if st_k not in by_stem or prefer:
            by_stem[st_k] = c

    # Build resource lookup tables: format_id -> fps, asset_id -> (filename, has_video)
    formats_fps: dict[str, float] = {}
    assets_info: dict[str, tuple[str, bool]] = {}

    resources = root.find("resources")
    if resources is not None:
        for fmt in resources.findall("format"):
            fid = fmt.attrib.get("id", "")
            fdur = fmt.attrib.get("frameDuration", "").strip().rstrip("s")
            if fdur:
                try:
                    frac = Fraction(fdur)
                    if frac > 0:
                        formats_fps[fid] = round(float(1 / frac), 3)
                except Exception:
                    pass
        for asset in resources.findall("asset"):
            aid = asset.attrib.get("id", "")
            aname = asset.attrib.get("name", "")
            src = asset.attrib.get("src")
            if not src:
                mrep = asset.find("media-rep")
                if mrep is not None:
                    src = mrep.attrib.get("src")
            has_video = asset.attrib.get("hasVideo", "1") != "0"
            fn = _extract_filename_from_src(src, aname)
            assets_info[aid] = (fn, has_video)

    project_el = root.find(".//project")
    timeline_name = (
        project_el.attrib.get("name", "DaVinci Timeline")
        if project_el is not None
        else "DaVinci Timeline"
    )
    seq_el = root.find(".//sequence")
    fps = 25.0
    seq_dur_ms = 0
    seq_tc_start_ms = 0
    if seq_el is not None:
        fmt_ref = seq_el.attrib.get("format", "")
        if fmt_ref in formats_fps:
            fps = formats_fps[fmt_ref]
        seq_dur_ms = parse_fcpxml_time_ms(seq_el.attrib.get("duration"))
        seq_tc_start_ms = parse_fcpxml_time_ms(seq_el.attrib.get("tcStart"))

    spine = seq_el.find("spine") if seq_el is not None else root.find(".//spine")
    imported: list[ImportedTimelineClip] = []
    transitions: list[ImportedTransition] = []
    title_count = len(root.findall(".//title"))

    def _to_rel_ms(abs_ms: int) -> int:
        if seq_tc_start_ms > 0 and abs_ms >= seq_tc_start_ms:
            return abs_ms - seq_tc_start_ms
        return max(0, abs_ms)

    def _process_clip_node(
        node: ET.Element,
        *,
        parent_offset_ms: int = 0,
        parent_start_ms: int = 0,
        inherited_lane: int | None = None,
        in_secondary_spine: bool = False,
    ) -> None:
        tag = node.tag.lower()
        if tag in ("asset-clip", "clip", "video"):
            ref = node.attrib.get("ref", "")
            if not ref:
                v_child = node.find("video")
                if v_child is not None:
                    ref = v_child.attrib.get("ref", "")
            cname = node.attrib.get("name", "") or ref
            fn, has_vid = assets_info.get(ref, (_extract_filename_from_src(None, cname), True))
            if Path(fn).suffix.lower() in {".wav", ".mp3", ".m4a", ".aac", ".flac"}:
                has_vid = False

            lane = int(node.attrib.get("lane", str(inherited_lane or 0)) or 0)
            raw_offset_ms = parse_fcpxml_time_ms(node.attrib.get("offset"))
            dur_ms = parse_fcpxml_time_ms(node.attrib.get("duration"))
            src_in_ms = parse_fcpxml_time_ms(node.attrib.get("start"))

            if in_secondary_spine:
                tl_start_ms = max(0, _to_rel_ms(parent_offset_ms) + raw_offset_ms)
            elif lane != 0 and parent_start_ms > 0:
                tl_start_ms = max(0, _to_rel_ms(parent_offset_ms) + (raw_offset_ms - parent_start_ms))
            else:
                tl_start_ms = _to_rel_ms(raw_offset_ms)
            tl_end_ms = tl_start_ms + dur_ms

            if has_vid and dur_ms > 0:
                matched = _match_catalog_clip(fn, cname, by_exact, by_stem)
                imported.append(
                    ImportedTimelineClip(
                        name=cname,
                        filename=matched.filename if matched else fn,
                        lane=lane,
                        timeline_start_ms=tl_start_ms,
                        timeline_end_ms=tl_end_ms,
                        source_in_ms=src_in_ms,
                        duration_ms=dur_ms,
                        matched_clip_id=matched.clip_id if matched else None,
                        matched_raw_uri=matched.raw_uri if matched else None,
                        matched_role=(
                            matched.catalog_profile.content_role
                            if matched and matched.catalog_profile
                            else (matched.classification if matched else "")
                        ),
                        is_audio_only=False,
                        has_speed_ramp=node.find("timeMap") is not None,
                        has_blend=node.find("adjust-blend") is not None,
                        has_crop=node.find("adjust-crop") is not None,
                    )
                )

            # Inspect nested connected B-roll clips attached to this spine clip
            for child in list(node):
                if child.tag.lower() in ("asset-clip", "clip", "video") and child.attrib.get("lane"):
                    _process_clip_node(child, parent_offset_ms=raw_offset_ms, parent_start_ms=src_in_ms)
        elif tag == "transition":
            t_off = parse_fcpxml_time_ms(node.attrib.get("offset"))
            t_dur = parse_fcpxml_time_ms(node.attrib.get("duration"))
            abs_t = (
                max(0, _to_rel_ms(parent_offset_ms) + t_off)
                if in_secondary_spine
                else _to_rel_ms(t_off)
            )
            transitions.append(
                ImportedTransition(
                    name=node.attrib.get("name", "Transition"),
                    lane=inherited_lane or 0,
                    timeline_start_ms=abs_t,
                    duration_ms=t_dur,
                )
            )
        elif tag == "spine":
            sp_lane = int(node.attrib.get("lane", "0") or 0)
            sp_off = parse_fcpxml_time_ms(node.attrib.get("offset"))
            # Resolve secondary spine offset relative to parent gap if needed
            eff_sp_off = (
                parent_offset_ms + (sp_off - parent_start_ms)
                if parent_start_ms > 0 and sp_off >= parent_start_ms
                else sp_off
            )
            for child in list(node):
                _process_clip_node(
                    child,
                    parent_offset_ms=eff_sp_off,
                    parent_start_ms=0,
                    inherited_lane=sp_lane,
                    in_secondary_spine=True,
                )
        elif tag == "gap":
            g_off = parse_fcpxml_time_ms(node.attrib.get("offset"))
            g_start = parse_fcpxml_time_ms(node.attrib.get("start"))
            for child in list(node):
                if child.tag.lower() in ("asset-clip", "clip", "video", "spine", "transition"):
                    _process_clip_node(child, parent_offset_ms=g_off, parent_start_ms=g_start)

    if spine is not None:
        for child in list(spine):
            _process_clip_node(child)

    imported.sort(key=lambda c: (c.timeline_start_ms, c.lane))
    max_end = max((c.timeline_end_ms for c in imported), default=seq_dur_ms)
    seq_dur_ms = max(seq_dur_ms, max_end)

    unresolved: list[str] = []
    events: list[CreativeEditEvent] = []
    cut_ts_set: set[float] = set()

    for idx, ic in enumerate(imported):
        if ic.matched_clip_id is None and ic.filename not in unresolved:
            unresolved.append(ic.filename)
        if ic.timeline_start_ms > 0:
            cut_ts_set.add(round(ic.timeline_start_ms / 1000.0, 3))
        # Lane != 0 or non-performance shots become explicit B-roll cutaway events on top of the spine
        is_broll = ic.lane != 0 or (ic.matched_role and ic.matched_role != "performance_lipsync")
        if is_broll or idx > 0:
            events.append(
                CreativeEditEvent(
                    event_id=f"dv_{idx:03d}",
                    tool="broll_cutaway",
                    timeline_start_ms=ic.timeline_start_ms,
                    timeline_end_ms=ic.timeline_end_ms,
                    clip_ids=[ic.matched_clip_id] if ic.matched_clip_id else [],
                    clip_filenames=[ic.filename],
                    clip_in_ms=ic.source_in_ms,
                    params={
                        "lane": ic.lane,
                        "from_davinci": True,
                        "has_speed_ramp": ic.has_speed_ramp,
                        "has_blend": ic.has_blend,
                        "has_crop": ic.has_crop,
                    },
                    rationale=f"Imported from DaVinci timeline '{timeline_name}' (lane {ic.lane}).",
                    source="davinci_fcpxml",
                )
            )

    resolved_count = sum(1 for c in imported if c.matched_clip_id is not None)
    notes = [
        f"Parsed DaVinci FCPXML '{timeline_name}': {len(imported)} video clip(s) ({resolved_count}/{len(imported)} matched to GCS catalog), {len(transitions)} transition(s), {title_count} title(s).",
    ]
    if unresolved:
        notes.append(f"Unmatched filenames (upload to GCS or swap from catalog): {', '.join(unresolved[:8])}")

    return DaVinciImportResult(
        timeline_name=timeline_name,
        fps=fps,
        duration_ms=seq_dur_ms,
        total_video_clips=len(imported),
        resolved_count=resolved_count,
        unresolved_filenames=unresolved,
        title_count=title_count,
        transitions=transitions,
        clips=imported,
        events=events,
        cut_timestamps_s=sorted(cut_ts_set),
        notes=notes,
    )


def summarize_davinci_for_llm(res: DaVinciImportResult) -> dict[str, Any]:
    """Compact JSON summary of an imported DaVinci timeline for Pro Editor Captain critique & polish."""
    return {
        "timeline_name": res.timeline_name,
        "duration_s": round(res.duration_ms / 1000.0, 2),
        "fps": res.fps,
        "resolved_ratio": f"{res.resolved_count}/{res.total_video_clips}",
        "title_count": res.title_count,
        "transitions": [
            {
                "name": t.name,
                "lane": t.lane,
                "t_s": round(t.timeline_start_ms / 1000.0, 2),
                "dur_s": round(t.duration_ms / 1000.0, 2),
            }
            for t in res.transitions[:20]
        ],
        "cut_timestamps_s": res.cut_timestamps_s[:40],
        "shots": [
            {
                "t": f"{c.timeline_start_ms / 1000.0:.2f}s-{c.timeline_end_ms / 1000.0:.2f}s",
                "file": c.filename,
                "lane": c.lane,
                "role": c.matched_role or "unmatched",
                "clip_id": c.matched_clip_id,
                "fx": [
                    k
                    for k, on in (
                        ("speed_ramp", c.has_speed_ramp),
                        ("blend", c.has_blend),
                        ("crop", c.has_crop),
                    )
                    if on
                ],
            }
            for c in res.clips[:50]
        ],
    }
