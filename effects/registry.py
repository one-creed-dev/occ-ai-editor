"""OCC Effects & Edit Rhythm Library (`effects/registry.py`):
Foundation for composable camera motion, beat-synced reframes, film transitions & reference-distilled
effects stored permanently in `gs://occ-brain-preferences/effects/library.json`.

Clean Single Take (`effect_id="none"`) remains the strict default Hard Rule unless explicitly opted in.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from core.config import OCCSettings
from core.storage import StorageBackend, build_storage

EFFECTS_LIBRARY_KEY = "effects/library.json"

EffectCategory = Literal[
    "none",
    "camera_motion",
    "beat_rhythm",
    "film_texture",
    "multi_angle",
    "reference_distilled",
]


class EffectRecipe(BaseModel):
    """Declarative, composable video effect recipe stored in OCC Brain."""

    effect_id: str
    label: str
    category: EffectCategory = "camera_motion"
    description: str = ""
    opt_in_only: bool = True
    params: dict[str, Any] = Field(default_factory=dict)
    source_ref_id: str | None = None
    tags: list[str] = Field(default_factory=list)


BUILT_IN_EFFECTS: dict[str, EffectRecipe] = {
    "none": EffectRecipe(
        effect_id="none",
        label="Pure Single Take (Locked Default)",
        category="none",
        description="Zero artificial camera zoom or cuts — clean locked studio single take.",
        opt_in_only=False,
        params={},
        tags=["default", "clean", "single_take"],
    ),
    "dolly_push_35mm": EffectRecipe(
        effect_id="dolly_push_35mm",
        label="35mm Slow Dolly Push-In",
        category="camera_motion",
        description="Smooth, high-fashion 1.00x → 1.11x optical cinema push-in across the verse.",
        params={"zoom_start": 1.0, "zoom_end": 1.11},
        tags=["camera", "slow_push", "high_fashion"],
    ),
    "handheld_breath": EffectRecipe(
        effect_id="handheld_breath",
        label="Arriflex Handheld Breath",
        category="camera_motion",
        description="Subtle organic shoulder-mounted 35mm breathing drift (gentle 4% overscan micro-sway).",
        params={"overscan": 1.05, "sway_hz": 0.35},
        tags=["camera", "handheld", "organic"],
    ),
    "punchline_zoom_hits": EffectRecipe(
        effect_id="punchline_zoom_hits",
        label="Beat-Synced Punchline Reframe",
        category="beat_rhythm",
        description="Detects downbeats from Stage 1 master audio and pulses a crisp 1.00x → 1.10x crop hit on bars.",
        params={"pulse_zoom": 1.10, "bar_interval": 4},
        tags=["rhythm", "beat_synced", "punchline"],
    ),
    "film_gate_weave": EffectRecipe(
        effect_id="film_gate_weave",
        label="35mm Projector Gate Weave & Flash",
        category="film_texture",
        description="Subtle authentic 35mm mechanical gate micro-weave + warm exposure flash on bar transitions.",
        params={"weave_px": 2.5, "flash_strength": 0.14},
        tags=["35mm", "analog", "texture"],
    ),
    "beat_cut_multi_angle": EffectRecipe(
        effect_id="beat_cut_multi_angle",
        label="Opt-In Beat-Cut Multi-Angle",
        category="multi_angle",
        description="Explicit multi-angle director cut synced to librosa bar boundaries (opt-in override of single-take).",
        params={"cut_style": "multi_angle", "bars_per_cut": 2},
        tags=["multi_angle", "beat_cut", "opt_in"],
    ),
}


def extract_audio_beat_times_s(
    audio_path: Path,
    *,
    start_ms: int = 0,
    end_ms: int | None = None,
) -> list[float]:
    """Detect exact beat timestamps (in seconds relative to window start) via librosa."""
    try:
        import librosa  # type: ignore[import-untyped]
        import numpy as np

        offset_s = max(0.0, start_ms / 1000.0)
        duration_s = max(1.0, (end_ms - start_ms) / 1000.0) if end_ms and end_ms > start_ms else None
        y, sr = librosa.load(str(audio_path), sr=22050, mono=True, offset=offset_s, duration=duration_s)
        if y.size < sr:
            return []
        _tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
        beat_times = librosa.frames_to_time(beat_frames, sr=sr)
        return [round(float(t), 3) for t in np.asarray(beat_times).ravel()]
    except Exception:
        return []


def build_effect_ffmpeg_vf(
    effect_id: str | None,
    *,
    width: int,
    height: int,
    duration_s: float,
    fps: float = 25.0,
    beat_times_s: list[float] | None = None,
) -> str | None:
    """Build a crisp, resolution-preserving FFmpeg video filter fragment for the requested effect."""
    if not effect_id or effect_id == "none":
        return None
    dur = max(1.0, float(duration_s))

    if effect_id == "dolly_push_35mm":
        # Smooth linear zoom from 1.00x -> 1.11x centered cleanly on Tex (zoompan @ exact fps!)
        total_f = max(2, int(round(dur * fps)))
        inc = round(0.11 / total_f, 6)
        return (
            f"zoompan=z='min(1.11,1.0+{inc}*on)':"
            f"x='iw/2-(iw/zoom/2)':y='ih*0.44-(ih/zoom*0.44)':"
            f"d=1:s={width}x{height}:fps={fps:.3f}"
        )

    if effect_id == "handheld_breath":
        # Overscan 6% and apply gentle organic sinusoidal breathing crop (zero black borders!)
        ow = int(round(width * 1.06)) // 2 * 2
        oh = int(round(height * 1.06)) // 2 * 2
        dx = max(2, (ow - width) // 2)
        dy = max(2, (oh - height) // 2)
        return (
            f"scale={ow}:{oh}:flags=bicubic,"
            f"crop={width}:{height}:"
            f"x='{dx}+{dx}*0.55*sin(t*1.45)+{dx}*0.25*cos(t*0.73)':"
            f"y='{dy}+{dy}*0.50*cos(t*1.12)+{dy}*0.20*sin(t*0.58)'"
        )

    if effect_id == "punchline_zoom_hits":
        # Subtle punch-in zoom on detected 4-bar downbeats (or every 4.0s fallback)
        bars = [t for i, t in enumerate(beat_times_s or []) if i % 8 == 0 and t > 0.5]
        if not bars:
            bars = [round(4.0 * k, 2) for k in range(1, max(2, int(dur // 4)))]
        # Build piecewise punch-in envelope (0.65s snappy pop-in & settle)
        terms = "+".join(f"exp(-pow((in_time-{bt:.2f})/0.45,2))" for bt in bars[:10])
        return (
            f"zoompan=z='min(1.12,1.0+0.09*({terms}))':"
            f"x='iw/2-(iw/zoom/2)':y='ih*0.42-(ih/zoom*0.42)':"
            f"d=1:s={width}x{height}:fps={fps:.3f}"
        )

    if effect_id == "film_gate_weave":
        ow = width + 8
        oh = height + 8
        return (
            f"scale={ow}:{oh}:flags=bicubic,"
            f"crop={width}:{height}:"
            f"x='4+2.2*sin(t*11.3)+1.1*cos(t*23.7)':"
            f"y='4+1.8*cos(t*9.1)+0.9*sin(t*19.3)'"
        )

    return None


class EffectsLibraryService:
    """Manages OCC's growing Effects & Edit Rhythm Library in `gs://occ-brain-preferences/effects/`."""

    def __init__(self, settings: OCCSettings, storage: StorageBackend | None = None) -> None:
        self.settings = settings
        self.storage = storage or build_storage(settings)

    def _load_custom(self) -> list[EffectRecipe]:
        if not self.storage.exists(self.settings.bucket_brain, EFFECTS_LIBRARY_KEY):
            return []
        raw = self.storage.get_json(self.settings.bucket_brain, EFFECTS_LIBRARY_KEY)
        return [EffectRecipe.model_validate(item) for item in raw.get("effects", [])]

    def _save_custom(self, custom: list[EffectRecipe]) -> None:
        self.storage.put_json(
            {"effects": [e.model_dump(mode="json") for e in custom]},
            self.settings.bucket_brain,
            EFFECTS_LIBRARY_KEY,
        )

    def list_effects(self) -> list[EffectRecipe]:
        by_id = dict(BUILT_IN_EFFECTS)
        for e in self._load_custom():
            by_id[e.effect_id] = e
        return list(by_id.values())

    def register_custom_effect(
        self,
        *,
        label: str,
        description: str,
        category: EffectCategory = "reference_distilled",
        params: dict[str, Any] | None = None,
        source_ref_id: str | None = None,
        tags: list[str] | None = None,
    ) -> EffectRecipe:
        eid = f"fx_{uuid.uuid4().hex[:8]}"
        rec = EffectRecipe(
            effect_id=eid,
            label=label.strip(),
            category=category,
            description=description.strip(),
            opt_in_only=True,
            params=params or {},
            source_ref_id=source_ref_id,
            tags=tags or ["custom"],
        )
        custom = self._load_custom()
        custom.append(rec)
        self._save_custom(custom)
        return rec
