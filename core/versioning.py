"""Modular, immutable stage versioning & surgical re-run manager.

Layout (mirrored identically across `.occ_workspace/buckets/<bucket>/` and GCS):
  projects/{project_id}/project_head.json
  projects/{project_id}/stages/{stage}/v{N}/
      snapshot.json
      timeline.json
      params.json
      critique.json
      (plus preview.mp4, look.cube, captions.ass, final_clean.mp4, final_sfx.mp4)
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from core.catalog_store import CatalogStore, build_catalog_store
from core.config import OCCSettings
from core.schemas import (
    CritiqueResult,
    EditTimeline,
    ProjectHead,
    StageDecisionTrail,
    StageSnapshot,
    utc_now,
)
from core.storage import StorageBackend, build_storage

PROJECTS_COLLECTION = "projects"
STAGE_ORDER: tuple[Literal["stage3_rough", "stage4_fine", "stage5_color", "stage6_captions"], ...] = (
    "stage3_rough",
    "stage4_fine",
    "stage5_color",
    "stage6_captions",
)
StageName = Literal["stage3_rough", "stage4_fine", "stage5_color", "stage6_captions"]


def _sha256_json(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


class StageVersionManager:
    """Manages immutable per-stage versions and surgical re-runs without touching upstream stages."""

    def __init__(
        self,
        settings: OCCSettings,
        storage: StorageBackend | None = None,
        catalog: CatalogStore | None = None,
    ) -> None:
        self.settings = settings
        self.storage = storage or build_storage(settings)
        self.catalog = catalog or build_catalog_store(settings)

    def _bucket_for_stage(self, stage: StageName) -> str:
        if stage == "stage6_captions":
            return self.settings.bucket_final_renders
        return self.settings.bucket_proxies

    def head_key(self, project_id: str) -> str:
        return f"projects/{project_id}/project_head.json"

    def stage_prefix(self, project_id: str, stage: StageName, version: int) -> str:
        return f"projects/{project_id}/stages/{stage}/v{version}"

    def init_or_get_project(
        self,
        *,
        project_id: str,
        song_id: str,
        song_title: str,
        prompt: str,
        window_label: str,
        window_start_ms: int,
        window_end_ms: int,
    ) -> ProjectHead:
        existing = self.get_head(project_id)
        if existing is not None:
            return existing
        head = ProjectHead(
            project_id=project_id,
            song_id=song_id,
            song_title=song_title,
            prompt=prompt,
            window_label=window_label,
            window_start_ms=window_start_ms,
            window_end_ms=window_end_ms,
        )
        self._save_head(head)
        return head

    def get_head(self, project_id: str) -> ProjectHead | None:
        doc = self.catalog.get(PROJECTS_COLLECTION, project_id)
        if doc is not None:
            return ProjectHead.model_validate(doc)
        key = self.head_key(project_id)
        if self.storage.exists(self.settings.bucket_proxies, key):
            return ProjectHead.model_validate(
                self.storage.get_json(self.settings.bucket_proxies, key)
            )
        return None

    def list_projects(self) -> list[ProjectHead]:
        docs = self.catalog.list_docs(PROJECTS_COLLECTION)
        heads = [ProjectHead.model_validate(d) for d in docs]
        heads.sort(key=lambda h: h.updated_at, reverse=True)
        return heads

    def next_version(self, project_id: str, stage: StageName) -> int:
        versions = self.list_stage_versions(project_id, stage)
        return (max(versions) + 1) if versions else 1

    def list_stage_versions(self, project_id: str, stage: StageName) -> list[int]:
        bucket = self._bucket_for_stage(stage)
        prefix = f"projects/{project_id}/stages/{stage}/v"
        keys = self.storage.list_keys(bucket, prefix=prefix)
        found: set[int] = set()
        for k in keys:
            if k.endswith("/snapshot.json"):
                parts = k.split("/")
                for p in parts:
                    if p.startswith("v") and p[1:].isdigit():
                        found.add(int(p[1:]))
        return sorted(found)

    def get_snapshot(
        self,
        project_id: str,
        stage: StageName,
        version: int | None = None,
    ) -> StageSnapshot | None:
        resolved_v = version
        if resolved_v is None:
            head = self.get_head(project_id)
            if head is None or stage not in head.active_versions:
                return None
            resolved_v = head.active_versions[stage]
        bucket = self._bucket_for_stage(stage)
        key = f"{self.stage_prefix(project_id, stage, resolved_v)}/snapshot.json"
        if not self.storage.exists(bucket, key):
            return None
        return StageSnapshot.model_validate(self.storage.get_json(bucket, key))

    def get_timeline(
        self,
        project_id: str,
        stage: StageName,
        version: int | None = None,
        variant: Literal["A", "B"] = "A",
    ) -> EditTimeline | None:
        snap = self.get_snapshot(project_id, stage, version)
        if snap is None:
            return None
        uri = snap.timeline_uri if variant == "A" else snap.variant_b_timeline_uri
        if not uri:
            return None
        bucket, key = self._parse_bucket_key(uri)
        return EditTimeline.model_validate(self.storage.get_json(bucket, key))

    def save_stage_snapshot(
        self,
        *,
        project_id: str,
        stage: StageName,
        version: int,
        timeline: EditTimeline,
        params: dict[str, Any],
        critique: CritiqueResult,
        parent_ref: dict[str, Any] | None,
        brain_version: int,
        decision_trail: StageDecisionTrail | None = None,
        preview_uri: str | None = None,
        variant_b_timeline: EditTimeline | None = None,
        variant_b_preview_uri: str | None = None,
        final_clean_uri: str | None = None,
        final_sfx_uri: str | None = None,
        lut_uri: str | None = None,
        captions_ass_uri: str | None = None,
    ) -> StageSnapshot:
        """Persist an immutable versioned stage snapshot and update `project_head.json`."""
        bucket = self._bucket_for_stage(stage)
        prefix = self.stage_prefix(project_id, stage, version)

        tl_payload = timeline.model_dump(mode="json")
        tl_uri = self.storage.put_json(tl_payload, bucket, f"{prefix}/timeline.json")
        self.storage.put_json(params, bucket, f"{prefix}/params.json")
        self.storage.put_json(critique.model_dump(mode="json"), bucket, f"{prefix}/critique.json")

        vb_tl_uri: str | None = None
        if variant_b_timeline is not None:
            vb_tl_uri = self.storage.put_json(
                variant_b_timeline.model_dump(mode="json"),
                bucket,
                f"{prefix}/timeline_variant_b.json",
            )

        snap = StageSnapshot(
            project_id=project_id,
            stage=stage,
            version=version,
            timeline_uri=tl_uri,
            preview_uri=preview_uri,
            variant_b_timeline_uri=vb_tl_uri,
            variant_b_preview_uri=variant_b_preview_uri,
            final_clean_uri=final_clean_uri,
            final_sfx_uri=final_sfx_uri,
            lut_uri=lut_uri,
            captions_ass_uri=captions_ass_uri,
            params=params,
            critique=critique,
            decision_trail=decision_trail,
            parent_ref=parent_ref,
            brain_version=brain_version,
            sha256=_sha256_json(tl_payload),
        )
        self.storage.put_json(snap.model_dump(mode="json"), bucket, f"{prefix}/snapshot.json")

        # Update project_head: promote this stage, clear its stale flag, mark downstream stages stale
        head = self.get_head(project_id)
        if head is not None:
            head.active_versions[stage] = version
            stage_idx = STAGE_ORDER.index(stage)
            downstream = [s for s in STAGE_ORDER[stage_idx + 1 :] if s in head.active_versions]
            stale = set(head.stale_stages)
            stale.discard(stage)
            stale.update(downstream)
            head.stale_stages = [s for s in STAGE_ORDER if s in stale]
            head.updated_at = utc_now()
            self._save_head(head)

        return snap

    def set_active_version(self, project_id: str, stage: StageName, version: int) -> ProjectHead:
        """Switch a stage's active pointer to a previous immutable version (instant rollback)."""
        snap = self.get_snapshot(project_id, stage, version)
        if snap is None:
            raise FileNotFoundError(f"Stage snapshot {project_id}/{stage}/v{version} not found.")
        head = self.get_head(project_id)
        if head is None:
            raise FileNotFoundError(f"Project {project_id} not found.")
        head.active_versions[stage] = version
        # Keep upstream pointers aligned with this snapshot's actual parent lineage
        cur = snap
        stale = set(head.stale_stages)
        stale.discard(stage)
        while cur and cur.parent_ref and "stage" in cur.parent_ref and "version" in cur.parent_ref:
            p_stage = str(cur.parent_ref["stage"])
            p_ver = int(cur.parent_ref["version"])
            if p_stage in STAGE_ORDER:
                head.active_versions[p_stage] = p_ver
                stale.discard(p_stage)
                cur = self.get_snapshot(project_id, p_stage, p_ver)  # type: ignore[arg-type]
            else:
                break
        stage_idx = STAGE_ORDER.index(stage)
        downstream = [s for s in STAGE_ORDER[stage_idx + 1 :] if s in head.active_versions]
        stale.update(downstream)
        head.stale_stages = [s for s in STAGE_ORDER if s in stale]
        head.updated_at = utc_now()
        self._save_head(head)
        return head

    def get_project_detail(self, project_id: str) -> dict[str, Any]:
        """Return project head + all version histories across stages (for Dashboard UI)."""
        head = self.get_head(project_id)
        if head is None:
            raise FileNotFoundError(f"Project '{project_id}' not found.")
        stages_detail: dict[str, list[dict[str, Any]]] = {}
        for stage in STAGE_ORDER:
            versions = self.list_stage_versions(project_id, stage)
            snaps: list[dict[str, Any]] = []
            for v in versions:
                snap = self.get_snapshot(project_id, stage, v)
                if snap is not None:
                    snaps.append(snap.model_dump(mode="json"))
            stages_detail[stage] = snaps
        return {
            "head": head.model_dump(mode="json"),
            "stages": stages_detail,
        }

    def _save_head(self, head: ProjectHead) -> None:
        payload = head.model_dump(mode="json")
        self.storage.put_json(payload, self.settings.bucket_proxies, self.head_key(head.project_id))
        self.catalog.upsert(PROJECTS_COLLECTION, head.project_id, payload)

    @staticmethod
    def _parse_bucket_key(uri: str) -> tuple[str, str]:
        for scheme in ("local://", "gs://"):
            if uri.startswith(scheme):
                rest = uri[len(scheme) :]
                bucket, _, key = rest.partition("/")
                return bucket, key
        raise ValueError(f"Unsupported storage URI format: {uri}")
