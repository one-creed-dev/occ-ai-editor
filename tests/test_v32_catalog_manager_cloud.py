"""Tests for v3.2 Brainy Catalog Manager Agent, stratified sampling, storyboard sheets, and search API."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from core.config import OCCSettings
from core.schemas import (
    ClipTechnicalMetadata,
    FootageCatalogItem,
    RichCatalogProfile,
    SyncResult,
)
from nodes.catalog_manager.agent import (
    CatalogManagerAgent,
    GCSArchiveClipEntry,
    build_clip_storyboard_sheet,
    select_stratified_sample,
)
from pipeline.api import create_app
from pipeline.stage2_footage_catalog import FOOTAGE_COLLECTION


def _make_entry(idx: int, folder: str) -> GCSArchiveClipEntry:
    return GCSArchiveClipEntry(
        canonical_uri=f"gs://occ-raw-footage/archive/tex_drive/{folder}/C{idx:04d}.MP4",
        bucket="occ-raw-footage",
        blob_name=f"archive/tex_drive/{folder}/C{idx:04d}.MP4",
        filename=f"C{idx:04d}.MP4",
        size_bytes=10_000_000 + idx,
        crc32c=f"crc_{idx}",
        source_folder_hints=[folder],
    )


def test_select_stratified_sample_balances_folders() -> None:
    entries = (
        [_make_entry(i, "FolderA") for i in range(15)]
        + [_make_entry(100 + i, "FolderB") for i in range(4)]
        + [_make_entry(200 + i, "FolderC") for i in range(3)]
        + [_make_entry(300 + i, "FolderD") for i in range(10)]
    )
    picked = select_stratified_sample(entries, limit=12)
    assert len(picked) == 12
    folders_represented = {e.source_folder_hints[0] for e in picked}
    assert folders_represented == {"FolderA", "FolderB", "FolderC", "FolderD"}
    # Round-robin ensures no single folder dominates the stratified pilot
    counts = {f: sum(1 for e in picked if e.source_folder_hints[0] == f) for f in folders_represented}
    assert max(counts.values()) <= 4
    assert min(counts.values()) >= 2


def test_build_clip_storyboard_sheet(tmp_path: Path) -> None:
    # Create a tiny synthetic 1.5s video with OpenCV
    vid = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(
        str(vid),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (160, 120),
    )
    for i in range(15):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        frame[:, :, 0] = (i * 15) % 255
        frame[:, :, 2] = 200
        writer.write(frame)
    writer.release()

    out_sheet = tmp_path / "sheet.jpg"
    sheet_path, posters = build_clip_storyboard_sheet(vid, out_sheet, duration_ms=1500, n_frames=6)
    assert sheet_path is not None and sheet_path.exists()
    assert len(posters) >= 1
    img = cv2.imread(str(sheet_path))
    assert img is not None
    assert img.shape[0] > 0 and img.shape[1] > 0


def test_catalog_manager_search_and_api_endpoints(tmp_path: Path) -> None:
    settings = OCCSettings(
        storage_mode="local",
        workspace_dir=tmp_path / "ws",
        offline_no_llm=True,
    )
    app = create_app(settings)
    client = TestClient(app)

    # Seed two richly profiled archive clips directly via local catalog store
    agent = CatalogManagerAgent(settings=settings)
    clip_wire = FootageCatalogItem(
        clip_id="arc_wire_brick_01",
        shoot_id="tex_archive_drive",
        filename="C9001.MP4",
        raw_uri="local://occ-raw-footage/archive/tex_drive/Random/C9001.MP4",
        sha256="abc1",
        technical=ClipTechnicalMetadata(duration_ms=12000, width=1920, height=1080, fps=25.0),
        classification="b_roll",
        sync=SyncResult(matched=False),
        summary_tags=["night", "brick_wall", "council_flats", "walking_tracking"],
        catalog_profile=RichCatalogProfile(
            content_role="walking_tracking",
            source_folder_hints=["Random"],
            duplicate_uris=["gs://occ-raw-footage/archive/tex_drive/Dup/C9001.MP4"],
            visual_elements=["brick_wall", "council_flats", "wet_asphalt", "streetlights"],
            subjects=["hooded_figure"],
            actions=["walking_past_flats"],
            camera_motion="handheld_tracking",
            motion_intensity="kinetic",
            setting="east_london_estate",
            time_of_day="night",
            lighting_mood="sodium_streetlight_gritty",
            editor_pitch="Gritty night tracking shot past red-brick council flats — ideal Wire-style flicker B-roll.",
            vibe_references=["The Wire", "Top Boy", "La Haine"],
            quality_score=8.7,
        ),
    )
    clip_studio = FootageCatalogItem(
        clip_id="arc_sunny_park_02",
        shoot_id="tex_archive_drive",
        filename="C9002.MP4",
        raw_uri="local://occ-raw-footage/archive/tex_drive/Park/C9002.MP4",
        sha256="abc2",
        technical=ClipTechnicalMetadata(duration_ms=9000, width=1920, height=1080, fps=25.0),
        classification="b_roll",
        sync=SyncResult(matched=False),
        summary_tags=["bright_day", "trees", "park"],
        catalog_profile=RichCatalogProfile(
            content_role="b_roll_environment",
            source_folder_hints=["Park"],
            visual_elements=["green_grass", "trees", "blue_sky"],
            setting="public_park",
            time_of_day="bright_day",
            lighting_mood="bright_sunlight",
            editor_pitch="Calm sunny afternoon trees and park benches.",
            quality_score=7.4,
        ),
    )
    agent.footage_service.catalog.upsert(FOOTAGE_COLLECTION, clip_wire.clip_id, clip_wire.model_dump(mode="json"))
    agent.footage_service.catalog.upsert(FOOTAGE_COLLECTION, clip_studio.clip_id, clip_studio.model_dump(mode="json"))

    # Search API ranks the night brick-flats clip #1
    resp = client.post(
        "/api/catalog/search",
        json={"query": "nighttime clips like The Wire with brick walls and council flats", "top_k": 5},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_catalog_clips"] == 2
    assert len(data["hits"]) >= 1
    assert data["hits"][0]["clip_id"] == "arc_wire_brick_01"
    assert data["hits"][0]["clip"]["catalog_profile"]["time_of_day"] == "night"

    # Stats API reports dedup count, role breakdown, and seeded catalog_manager Brain rules
    stats = client.get("/api/catalog/stats")
    assert stats.status_code == 200
    sdata = stats.json()
    assert sdata["total_clips"] == 2
    assert sdata["rich_cataloged_clips"] == 2
    assert sdata["duplicates_merged"] == 1
    assert sdata["by_role"]["walking_tracking"] == 1
    assert len(sdata["brain_rules"]) >= 2

    # Post-production assets are excluded from normal B-roll search unless explicitly requested
    clip_asset = FootageCatalogItem(
        clip_id="arc_vhs_transition_03",
        shoot_id="tex_archive_drive",
        filename="Transition 01.mp4",
        raw_uri="local://occ-raw-footage/archive/tex_drive/Assets/Transition 01.mp4",
        sha256="abc3",
        technical=ClipTechnicalMetadata(duration_ms=2000, width=1920, height=1080, fps=30.0),
        classification="b_roll",
        sync=SyncResult(matched=False),
        summary_tags=["post_production_asset", "vhs", "brick_wall"],
        catalog_profile=RichCatalogProfile(
            content_role="post_production_asset",
            source_origin="post_production_asset",
            visual_elements=["vhs_static", "brick_wall"],
            editor_pitch="VHS glitch transition overlay.",
        ),
    )
    agent.footage_service.catalog.upsert(FOOTAGE_COLLECTION, clip_asset.clip_id, clip_asset.model_dump(mode="json"))

    resp_no_asset = client.post("/api/catalog/search", json={"query": "brick wall night", "top_k": 5})
    assert all(h["clip_id"] != "arc_vhs_transition_03" for h in resp_no_asset.json()["hits"])

    resp_with_asset = client.post("/api/catalog/search", json={"query": "vhs transition overlay", "top_k": 5})
    assert any(h["clip_id"] == "arc_vhs_transition_03" for h in resp_with_asset.json()["hits"])

    # One-click delete removes clip from catalog cleanly
    del_resp = client.delete(f"/api/footage/{clip_asset.clip_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True
    assert client.delete(f"/api/footage/{clip_asset.clip_id}").status_code == 404


def test_catalog_gcs_entry_end_to_end_local_storage(tmp_path: Path) -> None:
    """Exercise the entire catalog_gcs_entry pipeline (download -> probe -> proxy -> storyboard -> signal -> upsert)."""
    settings = OCCSettings(
        storage_mode="local",
        workspace_dir=tmp_path / "ws",
        offline_no_llm=True,
    )
    agent = CatalogManagerAgent(settings=settings)
    # Create a real synthetic video in the local raw bucket mirror
    raw_vid = tmp_path / "C8888.MP4"
    writer = cv2.VideoWriter(str(raw_vid), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    for i in range(20):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        frame[:, :, 1] = 80 + (i * 5) % 120
        writer.write(frame)
    writer.release()

    blob_name = "archive/tex_drive/RandomBroll/C8888.MP4"
    uri = agent.storage.upload_file(raw_vid, settings.bucket_raw_footage, blob_name)
    entry = GCSArchiveClipEntry(
        canonical_uri=uri,
        bucket=settings.bucket_raw_footage,
        blob_name=blob_name,
        filename="C8888.MP4",
        size_bytes=raw_vid.stat().st_size,
        crc32c="mockcrc88",
        source_folder_hints=["RandomBroll"],
    )
    item, skipped = agent.catalog_gcs_entry(entry, shoot_id="tex_archive_drive", skip_existing=True)
    assert not skipped
    assert item.catalog_profile is not None
    assert item.proxy_uri is not None
    assert item.catalog_profile.storyboard_uri is not None
    assert len(item.keyframe_uris) >= 1

    # Second call with skip_existing=True returns cached item instantly
    item2, skipped2 = agent.catalog_gcs_entry(entry, shoot_id="tex_archive_drive", skip_existing=True)
    assert skipped2 is True
    assert item2.clip_id == item.clip_id
