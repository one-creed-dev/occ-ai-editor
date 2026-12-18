"""Brainy Catalog Manager Agent (`nodes/catalog_manager/`):
Deduplicates raw GCS footage archives, generates streamable 360p proxies + 6-frame visual
storyboards, runs strict audio sync against the Song Library, tags objective visual truth via
Gemini Flash Vision guided by OCC Brain rules, supports natural-language creative retrieval
("nighttime clips that look like The Wire — brick walls, flats, movement"), and self-reflects
to propose taxonomy/process upgrades.
"""

from nodes.catalog_manager.agent import (
    CatalogManagerAgent,
    CatalogSearchHit,
    CatalogSearchResponse,
    GCSArchiveClipEntry,
    deduplicate_gcs_videos,
    select_stratified_sample,
)

__all__ = [
    "CatalogManagerAgent",
    "CatalogSearchHit",
    "CatalogSearchResponse",
    "GCSArchiveClipEntry",
    "deduplicate_gcs_videos",
    "select_stratified_sample",
]
