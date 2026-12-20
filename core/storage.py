"""Unified object storage abstraction supporting local workspace mirroring and GCS."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Protocol

from core.config import OCCSettings

_MATERIALIZE_GUARD = threading.Lock()
_MATERIALIZE_LOCKS: dict[str, threading.Lock] = {}


def _lock_for_path(path: Path) -> threading.Lock:
    key = str(path.resolve())
    with _MATERIALIZE_GUARD:
        lock = _MATERIALIZE_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _MATERIALIZE_LOCKS[key] = lock
        return lock


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a local file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


class StorageBackend(Protocol):
    """Abstract storage interface shared by LocalStorageBackend and GCSStorageBackend."""

    def uri_for(self, bucket: str, key: str) -> str: ...
    def exists(self, bucket: str, key: str) -> bool: ...
    def upload_file(self, local_path: Path, bucket: str, key: str) -> str: ...
    def download_file(self, bucket: str, key: str, dest_path: Path) -> Path: ...
    def put_bytes(self, data: bytes, bucket: str, key: str, content_type: str = "application/octet-stream") -> str: ...
    def get_bytes(self, bucket: str, key: str) -> bytes: ...
    def put_json(self, payload: dict[str, Any], bucket: str, key: str) -> str: ...
    def get_json(self, bucket: str, key: str) -> dict[str, Any]: ...
    def list_keys(self, bucket: str, prefix: str = "") -> list[str]: ...
    def materialize_uri(self, uri: str, cache_dir: Path) -> Path: ...


class LocalStorageBackend:
    """Filesystem mirror of GCS buckets under `<workspace_dir>/buckets/<bucket>/<key>`."""

    def __init__(self, workspace_dir: Path) -> None:
        self.root = workspace_dir.resolve() / "buckets"
        self.root.mkdir(parents=True, exist_ok=True)

    def _path_for(self, bucket: str, key: str) -> Path:
        clean_key = key.lstrip("/")
        return self.root / bucket / clean_key

    def uri_for(self, bucket: str, key: str) -> str:
        return f"local://{bucket}/{key.lstrip('/')}"

    def exists(self, bucket: str, key: str) -> bool:
        return self._path_for(bucket, key).exists()

    def upload_file(self, local_path: Path, bucket: str, key: str) -> str:
        dest = self._path_for(bucket, key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if local_path.resolve() != dest.resolve():
            shutil.copy2(local_path, dest)
        return self.uri_for(bucket, key)

    def download_file(self, bucket: str, key: str, dest_path: Path) -> Path:
        src = self._path_for(bucket, key)
        if not src.exists():
            raise FileNotFoundError(f"Object not found in local storage: {bucket}/{key}")
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        if src.resolve() != dest_path.resolve():
            shutil.copy2(src, dest_path)
        return dest_path

    def put_bytes(
        self,
        data: bytes,
        bucket: str,
        key: str,
        content_type: str = "application/octet-stream",
    ) -> str:
        del content_type
        dest = self._path_for(bucket, key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        return self.uri_for(bucket, key)

    def get_bytes(self, bucket: str, key: str) -> bytes:
        src = self._path_for(bucket, key)
        if not src.exists():
            raise FileNotFoundError(f"Object not found in local storage: {bucket}/{key}")
        return src.read_bytes()

    def put_json(self, payload: dict[str, Any], bucket: str, key: str) -> str:
        raw = json.dumps(payload, indent=2, sort_keys=False, default=str).encode("utf-8")
        return self.put_bytes(raw, bucket, key, content_type="application/json")

    def get_json(self, bucket: str, key: str) -> dict[str, Any]:
        return json.loads(self.get_bytes(bucket, key).decode("utf-8"))

    def list_keys(self, bucket: str, prefix: str = "") -> list[str]:
        bucket_dir = self.root / bucket
        if not bucket_dir.exists():
            return []
        clean_prefix = prefix.lstrip("/")
        results: list[str] = []
        for path in sorted(bucket_dir.rglob("*")):
            if path.is_file():
                rel = path.relative_to(bucket_dir).as_posix()
                if rel.startswith(clean_prefix):
                    results.append(rel)
        return results

    def materialize_uri(self, uri: str, cache_dir: Path) -> Path:
        del cache_dir
        if uri.startswith("local://"):
            rest = uri[len("local://") :]
            bucket, _, key = rest.partition("/")
            path = self._path_for(bucket, key)
            if not path.exists():
                raise FileNotFoundError(f"Local storage URI not found: {uri}")
            return path
        local_path = Path(uri)
        if local_path.exists():
            return local_path
        raise FileNotFoundError(f"Cannot resolve URI locally: {uri}")


class GCSStorageBackend:
    """Google Cloud Storage backend targeting the EU OCC buckets."""

    def __init__(self, project_id: str) -> None:
        from google.cloud import storage

        self._client = storage.Client(project=project_id)
        # Short 3s metadata cache so video Range scrubbing stays instant while newly uploaded renders refresh immediately
        self._gen_check_ts: dict[str, float] = {}

    def uri_for(self, bucket: str, key: str) -> str:
        return f"gs://{bucket}/{key.lstrip('/')}"

    def exists(self, bucket: str, key: str) -> bool:
        blob = self._client.bucket(bucket).blob(key.lstrip("/"))
        return bool(blob.exists())

    def upload_file(self, local_path: Path, bucket: str, key: str) -> str:
        blob = self._client.bucket(bucket).blob(key.lstrip("/"))
        # Use 4 MiB resumable chunks + generous timeout so video uploads never time out on residential uplinks
        blob.chunk_size = 4 * 1024 * 1024
        blob.upload_from_filename(str(local_path), timeout=300)
        return self.uri_for(bucket, key)

    def download_file(self, bucket: str, key: str, dest_path: Path) -> Path:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        blob = self._client.bucket(bucket).blob(key.lstrip("/"))
        tmp_path = dest_path.with_name(f".{dest_path.name}.{uuid.uuid4().hex[:8]}.part")
        try:
            blob.download_to_filename(str(tmp_path))
            os.replace(tmp_path, dest_path)
            if blob.generation is not None:
                try:
                    dest_path.with_name(f".{dest_path.name}.gen").write_text(str(blob.generation), encoding="utf-8")
                except OSError:
                    pass
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
        return dest_path

    def put_bytes(
        self,
        data: bytes,
        bucket: str,
        key: str,
        content_type: str = "application/octet-stream",
    ) -> str:
        blob = self._client.bucket(bucket).blob(key.lstrip("/"))
        blob.upload_from_string(data, content_type=content_type)
        return self.uri_for(bucket, key)

    def get_bytes(self, bucket: str, key: str) -> bytes:
        blob = self._client.bucket(bucket).blob(key.lstrip("/"))
        return bytes(blob.download_as_bytes())

    def put_json(self, payload: dict[str, Any], bucket: str, key: str) -> str:
        raw = json.dumps(payload, indent=2, sort_keys=False, default=str).encode("utf-8")
        return self.put_bytes(raw, bucket, key, content_type="application/json")

    def get_json(self, bucket: str, key: str) -> dict[str, Any]:
        return json.loads(self.get_bytes(bucket, key).decode("utf-8"))

    def list_keys(self, bucket: str, prefix: str = "") -> list[str]:
        blobs = self._client.list_blobs(bucket, prefix=prefix.lstrip("/"))
        return sorted(blob.name for blob in blobs)

    def materialize_uri(self, uri: str, cache_dir: Path) -> Path:
        if uri.startswith("gs://"):
            rest = uri[len("gs://") :]
            bucket, _, key = rest.partition("/")
            local_dest = cache_dir / bucket / key
            # Remove broken symlinks so GCS download seamlessly succeeds after local raw deletion
            if local_dest.is_symlink() and not local_dest.exists():
                local_dest.unlink()
            needs_download = not local_dest.exists()
            # CRITICAL: Never serve stale cached renders/lineage/VFX videos after an overwrite in GCS!
            # Immutable raw camera archives (`occ-raw-footage`) stay cached permanently; mutable output buckets
            # validate GCS blob generation every 3 seconds so Studio & Pipeline ALWAYS serve the latest bake.
            if not needs_download and bucket != "occ-raw-footage":
                now = time.monotonic()
                cache_k = f"{bucket}/{key}"
                if now - self._gen_check_ts.get(cache_k, 0.0) >= 3.0:
                    self._gen_check_ts[cache_k] = now
                    try:
                        meta_blob = self._client.bucket(bucket).get_blob(key.lstrip("/"))
                        if meta_blob is not None and meta_blob.generation is not None:
                            gen_file = local_dest.with_name(f".{local_dest.name}.gen")
                            cached_gen = gen_file.read_text(encoding="utf-8").strip() if gen_file.exists() else ""
                            if cached_gen != str(meta_blob.generation):
                                needs_download = True
                    except Exception:
                        pass
            if needs_download:
                with _lock_for_path(local_dest):
                    self.download_file(bucket, key, local_dest)
                    self._gen_check_ts[f"{bucket}/{key}"] = time.monotonic()
            return local_dest
        path = Path(uri)
        if path.exists():
            return path
        raise FileNotFoundError(f"Cannot resolve URI: {uri}")


def build_storage(settings: OCCSettings) -> StorageBackend:
    """Instantiate the configured storage backend (local workspace mirror or GCS)."""
    if settings.storage_mode == "gcs":
        return GCSStorageBackend(project_id=settings.gcp_project_id)
    return LocalStorageBackend(workspace_dir=settings.workspace_dir)
