"""Stage 4: Fine Edit & Generative Sets (v0.1 Passthrough Contract).

In v0.1 (per HANDOFF.MD), Stage 4 passes the locked Stage 3 rough cut cleanly forward
into `stage4_fine/vN` so Stage 5 (Programmatic Color Grade) always consumes a versioned
Stage 4 artifact. In v0.2, green-screen matting, 2D generative backdrops (Imagen/Veo),
beat-transient whip-pans, and the 360p/5s proxy preview gate plug directly in here.
"""

from __future__ import annotations

from core.config import OCCSettings
from core.occ_brain import OCCBrain
from core.schemas import CritiqueResult, StageSnapshot
from core.storage import StorageBackend, build_storage
from core.versioning import StageVersionManager


class Stage4FineEditService:
    """v0.1 passthrough preserving stage isolation between Stage 3 and Stage 5."""

    def __init__(
        self,
        settings: OCCSettings,
        storage: StorageBackend | None = None,
        versioning: StageVersionManager | None = None,
        brain: OCCBrain | None = None,
    ) -> None:
        self.settings = settings
        self.storage = storage or build_storage(settings)
        self.versioning = versioning or StageVersionManager(settings, storage=self.storage)
        self.brain = brain or OCCBrain(settings, storage=self.storage)

    def run(
        self,
        *,
        project_id: str,
        stage3_version: int | None = None,
    ) -> StageSnapshot:
        """Create a versioned `stage4_fine/vN` snapshot pointing to the locked Stage 3 rough cut."""
        s3_snap = self.versioning.get_snapshot(project_id, "stage3_rough", stage3_version)
        if s3_snap is None:
            raise FileNotFoundError(f"No stage3_rough snapshot found for project '{project_id}'.")

        s3_timeline = self.versioning.get_timeline(project_id, "stage3_rough", s3_snap.version, "A")
        if s3_timeline is None:
            raise FileNotFoundError(f"Missing timeline.json for {project_id}/stage3_rough/v{s3_snap.version}.")

        s4_timeline = s3_timeline.model_copy(
            update={
                "stage": "stage4_fine",
                "notes": [
                    *s3_timeline.notes,
                    "Stage 4 v0.1 passthrough (green-screen compositing & generative sets deferred to v0.2).",
                ],
            }
        )
        version = self.versioning.next_version(project_id, "stage4_fine")
        brain_v = self.brain.load_profile().version

        return self.versioning.save_stage_snapshot(
            project_id=project_id,
            stage="stage4_fine",
            version=version,
            timeline=s4_timeline,
            params={
                "mode": "v0.1_passthrough",
                "source_stage3_version": s3_snap.version,
            },
            critique=CritiqueResult(
                passed=True,
                score=s3_snap.critique.score,
                model_used="passthrough",
                summary="Stage 4 passthrough locked cleanly on Stage 3 rough cut (ready for v0.2 VFX).",
            ),
            parent_ref={
                "stage": "stage3_rough",
                "version": s3_snap.version,
                "sha256": s3_snap.sha256,
            },
            brain_version=brain_v,
            preview_uri=s3_snap.preview_uri,
            variant_b_preview_uri=s3_snap.variant_b_preview_uri,
        )
