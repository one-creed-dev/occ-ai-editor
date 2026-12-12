"""Searchable metadata catalog backed by Firestore or local JSON collections."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol

from core.config import OCCSettings


class CatalogStore(Protocol):
    """Document store protocol for songs, footage_catalog, shortlists, projects, and brain_events."""

    def upsert(self, collection: str, doc_id: str, data: dict[str, Any]) -> None: ...
    def get(self, collection: str, doc_id: str) -> dict[str, Any] | None: ...
    def list_docs(
        self, collection: str, filters: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]: ...
    def delete(self, collection: str, doc_id: str) -> None: ...


def _matches_filters(doc: dict[str, Any], filters: dict[str, Any]) -> bool:
    for key, expected in filters.items():
        # Support dotted field lookup (e.g. "sync.song_id")
        current: Any = doc
        for part in key.split("."):
            if isinstance(current, dict) and part in current:
                current = current[part]
            else:
                return False
        if current != expected:
            return False
    return True


class LocalJsonCatalogStore:
    """Local filesystem JSON document store mirroring Firestore collections."""

    def __init__(self, workspace_dir: Path) -> None:
        self.root = workspace_dir.resolve() / "catalog"
        self.root.mkdir(parents=True, exist_ok=True)

    def _doc_path(self, collection: str, doc_id: str) -> Path:
        safe_id = doc_id.replace("/", "_")
        return self.root / collection / f"{safe_id}.json"

    def upsert(self, collection: str, doc_id: str, data: dict[str, Any]) -> None:
        path = self._doc_path(collection, doc_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")

    def get(self, collection: str, doc_id: str) -> dict[str, Any] | None:
        path = self._doc_path(collection, doc_id)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def list_docs(
        self, collection: str, filters: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        col_dir = self.root / collection
        if not col_dir.exists():
            return []
        docs: list[dict[str, Any]] = []
        for path in sorted(col_dir.glob("*.json")):
            doc = json.loads(path.read_text(encoding="utf-8"))
            if not filters or _matches_filters(doc, filters):
                docs.append(doc)
        return docs

    def delete(self, collection: str, doc_id: str) -> None:
        path = self._doc_path(collection, doc_id)
        if path.exists():
            path.unlink()


class FirestoreCatalogStore:
    """Google Cloud Firestore metadata store."""

    def __init__(self, project_id: str, database: str = "(default)") -> None:
        from google.cloud import firestore

        self._client = firestore.Client(project=project_id, database=database)

    def upsert(self, collection: str, doc_id: str, data: dict[str, Any]) -> None:
        # Round-trip via JSON so datetimes/enums serialize consistently across local & Firestore
        clean_payload = json.loads(json.dumps(data, default=str))
        self._client.collection(collection).document(doc_id).set(clean_payload)

    def get(self, collection: str, doc_id: str) -> dict[str, Any] | None:
        snap = self._client.collection(collection).document(doc_id).get()
        if not snap.exists:
            return None
        return snap.to_dict()

    def list_docs(
        self, collection: str, filters: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        from google.cloud.firestore_v1 import FieldFilter

        query: Any = self._client.collection(collection)
        if filters:
            for key, value in filters.items():
                query = query.where(filter=FieldFilter(key, "==", value))
        return [snap.to_dict() for snap in query.stream() if snap.exists]

    def delete(self, collection: str, doc_id: str) -> None:
        self._client.collection(collection).document(doc_id).delete()


def build_catalog_store(settings: OCCSettings) -> CatalogStore:
    """Instantiate Firestore or local JSON catalog store matching storage_mode."""
    if settings.storage_mode == "gcs":
        return FirestoreCatalogStore(
            project_id=settings.gcp_project_id,
            database=settings.firestore_database,
        )
    return LocalJsonCatalogStore(workspace_dir=settings.workspace_dir)
