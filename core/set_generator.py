"""Stage 4 Generative 2D Set Library (Vertex AI `gemini-2.5-flash-image` + OCC Brain GCS persistence).

Manages the curated high-fashion/elusive 2D background sets stored under
`gs://occ-brain-preferences/sets/` (manifest + high-res 9:16 PNG plates) and supports
on-demand natural-language set generation with hard spend guardrails and Vision QC.
"""

from __future__ import annotations

import hashlib
import re
import tempfile
from pathlib import Path
from typing import Any

from core.config import OCCSettings
from core.schemas import GeneratedSetAsset
from core.storage import StorageBackend, build_storage

BYPASS_SET_ID = "bypass_greenscreen"
SETS_INDEX_KEY = "sets/sets_index.json"

DEFAULT_CURATED_SETS: list[dict[str, Any]] = [
    {
        "set_id": "obsidian_studio_cyclorama",
        "label": "Obsidian Cyclorama",
        "description": "Minimal matte charcoal-black infinite fashion studio with soft overhead key falloff.",
        "subtle_motion": False,
        "light_wrap_strength": 0.18,
        "style_tags": ["high_fashion", "minimal", "studio", "elusive"],
        "prompt": (
            "Seamless matte dark obsidian-charcoal photography backdrop wall only, subtle smooth natural "
            "tonal gradient from deep matte charcoal shadows at the edges to soft muted slate-grey studio light "
            "falloff in the center, fine subtle matte plaster texture, completely out-of-focus f/1.8 cinema background. "
            "NO visible lights, NO softboxes, NO ceiling fixtures, NO lamps, NO floor lines, NO people, NO text, "
            "pure high-fashion luxury portrait studio tone, 9:16 vertical."
        ),
    },
    {
        "set_id": "brutalist_concrete_gallery",
        "label": "Brutalist Concrete Gallery",
        "description": "Monolithic raw poured-concrete contemporary London gallery with soft architectural shadows.",
        "subtle_motion": True,
        "light_wrap_strength": 0.22,
        "style_tags": ["brutalist", "editorial", "architectural", "london"],
        "prompt": (
            "Softly blurred out-of-focus moody brutalist dark poured-concrete wall and shadowed architectural corner "
            "in a London contemporary gallery, photographed through an 85mm f/1.4 cinema lens with creamy shallow "
            "depth of field bokeh, deep moody charcoal-grey concrete shadows with a subtle diagonal shaft of cool "
            "natural window light grazing the wall, low-key dark editorial exposure, NO ceiling grid, NO harsh white "
            "skylights, NO symmetrical tunnel, NO people, NO text, photorealistic 9:16 vertical cinema background."
        ),
    },
    {
        "set_id": "london_rainy_night_bokeh",
        "label": "London Night Bokeh",
        "description": "Moody East London night street through an f/1.4 lens — cool slate shadows & soft bokeh.",
        "subtle_motion": True,
        "light_wrap_strength": 0.28,
        "style_tags": ["london", "night", "bokeh", "cinematic", "moody"],
        "prompt": (
            "Atmospheric East London street at night after rain photographed through a fast 50mm f/1.4 cinema lens, "
            "deeply out-of-focus moody bokeh background plate with soft cool slate-blue shadows and subtle warm "
            "distant amber streetlamp highlights reflecting off wet dark stone, eye-level horizon, elusive UK rap "
            "editorial film mood, no people in foreground, no legible text or signs, 9:16 vertical cinema background."
        ),
    },
    {
        "set_id": "warm_editorial_loft",
        "label": "Warm Editorial Loft",
        "description": "Dark textured plaster warehouse loft with understated warm tungsten wall wash.",
        "subtle_motion": False,
        "light_wrap_strength": 0.24,
        "style_tags": ["warm", "editorial", "loft", "high_fashion"],
        "prompt": (
            "Softly out-of-focus dark warm espresso and charcoal Venetian plaster studio wall photographed with an "
            "85mm f/1.4 cinema lens, gentle warm golden-amber late-afternoon sunlight casting an asymmetrical soft "
            "diagonal glow and subtle window blind shadow across the textured dark wall, rich moody filmic depth, "
            "NO doorways, NO symmetrical frames behind center, NO furniture, NO people, NO text, luxury high-fashion "
            "editorial music video background plate, 9:16 vertical."
        ),
    },
    {
        "set_id": "elusive_mist_void",
        "label": "Elusive Mist Void",
        "description": "Runway matte black void with faint silver-grey low mist and subtle rim backlight.",
        "subtle_motion": True,
        "light_wrap_strength": 0.26,
        "style_tags": ["elusive", "runway", "mist", "high_fashion"],
        "prompt": (
            "High-fashion runway stage backdrop, deep matte obsidian dark void with subtle soft cool silver-grey "
            "atmospheric haze and gentle volumetric top-back studio light beam diffusing into darkness, "
            "eye-level 50mm cinema lens, ultra elusive luxury fashion aesthetic, completely empty space, "
            "no people, no text, no logos, photorealistic 9:16 vertical plate."
        ),
    },
]


def _slugify_id(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:36] or "custom_set"


class SetLibraryService:
    """Manages reusable 2D generative studio sets stored in `gs://occ-brain-preferences/sets/`."""

    def __init__(
        self,
        settings: OCCSettings,
        storage: StorageBackend | None = None,
    ) -> None:
        self.settings = settings
        self.storage = storage or build_storage(settings)

    def _load_index(self) -> list[GeneratedSetAsset]:
        if not self.storage.exists(self.settings.bucket_brain, SETS_INDEX_KEY):
            return []
        raw = self.storage.get_json(self.settings.bucket_brain, SETS_INDEX_KEY)
        return [GeneratedSetAsset.model_validate(item) for item in raw.get("sets", [])]

    def _save_index(self, sets: list[GeneratedSetAsset]) -> None:
        self.storage.put_json(
            {"sets": [s.model_dump(mode="json") for s in sets]},
            self.settings.bucket_brain,
            SETS_INDEX_KEY,
        )

    def list_sets(self) -> list[GeneratedSetAsset]:
        return self._load_index()

    def get_set(self, set_id: str) -> GeneratedSetAsset | None:
        return next((s for s in self._load_index() if s.set_id == set_id), None)

    def generate_set_image(
        self,
        *,
        prompt: str,
        output_png: Path,
        reference_image_path: Path | None = None,
        aspect_ratio: str = "9:16",
        strict_edit_mode: bool = False,
    ) -> tuple[Path, str]:
        """Generate a 9:16 photorealistic 2D set plate using Vertex AI `gemini-2.5-flash-image`."""
        output_png.parent.mkdir(parents=True, exist_ok=True)

        if self.settings.offline_no_llm:
            return self._render_offline_editorial_plate(prompt, output_png), "offline_procedural"

        from google import genai
        from google.genai import types

        client = genai.Client(
            vertexai=True,
            project=self.settings.gcp_project_id,
            location=self.settings.gcp_vertex_location,
        )
        model_id = "gemini-2.5-flash-image"
        if strict_edit_mode:
            full_prompt = prompt
        else:
            full_prompt = (
                f"{prompt}\n\n"
                "CRITICAL COMPOSITION RULES:\n"
                "- Empty background set plate ONLY — absolutely NO humans, NO faces, NO silhouettes, NO text, NO watermarks.\n"
                "- Eye-level 50mm cinema lens perspective with realistic shallow depth of field (f/1.8-f/2.2 bokeh) "
                "designed to sit naturally behind a waist-up foreground artist in a vertical 9:16 music reel.\n"
                "- Keep the center-midground clean and uncluttered so a foreground performer stands out cleanly."
            )

        contents: list[Any] = []
        if reference_image_path is not None and reference_image_path.exists():
            mime = "image/png" if reference_image_path.suffix.lower() == ".png" else "image/jpeg"
            contents.append(
                types.Part.from_bytes(data=reference_image_path.read_bytes(), mime_type=mime)
            )
            if not strict_edit_mode:
                full_prompt = (
                    "Use the attached reference image as lighting/color/mood inspiration (do NOT copy any people from it). "
                    + full_prompt
                )
        contents.append(full_prompt)

        import time

        resp = None
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                resp = client.models.generate_content(
                    model=model_id,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        response_modalities=["IMAGE"],
                        image_config=types.ImageConfig(aspect_ratio=aspect_ratio),
                    ),
                )
                break
            except Exception as exc:
                last_exc = exc
                if "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
                    time.sleep(8 * (attempt + 1))
                    continue
                raise
        if resp is None:
            raise RuntimeError(f"Vertex AI image generation failed after retries: {last_exc}")
        for cand in resp.candidates or []:
            for part in cand.content.parts or []:
                inline = getattr(part, "inline_data", None)
                if inline and getattr(inline, "data", None):
                    output_png.write_bytes(inline.data)
                    return output_png, model_id

        raise RuntimeError("Vertex AI gemini-2.5-flash-image returned no image bytes.")

    @staticmethod
    def _render_offline_editorial_plate(prompt: str, output_png: Path) -> Path:
        """Deterministic procedural studio gradient fallback for offline unit tests."""
        import cv2
        import numpy as np

        h, w = 960, 540
        p = prompt.lower()
        img = np.zeros((h, w, 3), dtype=np.uint8)
        yy, xx = np.mgrid[0:h, 0:w]
        dist = np.sqrt(((xx - w * 0.5) / (w * 0.65)) ** 2 + ((yy - h * 0.36) / (h * 0.55)) ** 2)
        glow = np.clip(1.0 - dist, 0.0, 1.0) ** 1.6

        if "warm" in p or "loft" in p:
            base = np.array([22, 26, 36], dtype=np.float32)  # BGR warm dark
            hi = np.array([58, 84, 118], dtype=np.float32)
        elif "london" in p or "night" in p or "bokeh" in p:
            base = np.array([28, 18, 14], dtype=np.float32)  # BGR cool night
            hi = np.array([86, 58, 42], dtype=np.float32)
        else:
            base = np.array([20, 20, 22], dtype=np.float32)  # BGR obsidian studio
            hi = np.array([70, 68, 66], dtype=np.float32)

        for c in range(3):
            img[..., c] = np.clip(base[c] + glow * (hi[c] - base[c]), 0, 255).astype(np.uint8)
        cv2.imwrite(str(output_png), img)
        return output_png

    def create_or_regenerate_set(
        self,
        *,
        label: str,
        prompt: str,
        description: str = "",
        set_id: str | None = None,
        subtle_motion: bool = True,
        light_wrap_strength: float = 0.22,
        style_tags: list[str] | None = None,
        reference_image_path: Path | None = None,
    ) -> GeneratedSetAsset:
        """Generate a 2D set plate, upload permanently to OCC Brain GCS, and register in index."""
        digest = hashlib.sha256(f"{label}:{prompt}".encode()).hexdigest()[:6]
        resolved_id = set_id or f"{_slugify_id(label)}_{digest}"
        with tempfile.TemporaryDirectory(prefix="occ_setgen_") as tmp_str:
            out_png = Path(tmp_str) / f"{resolved_id}.png"
            generated_path, model_used = self.generate_set_image(
                prompt=prompt,
                output_png=out_png,
                reference_image_path=reference_image_path,
                aspect_ratio="9:16",
            )
            key = f"sets/{resolved_id}.png"
            uri = self.storage.upload_file(generated_path, self.settings.bucket_brain, key)
            # Mirror into local cache so preview rendering is instant
            local_mirror = self.settings.workspace_dir.resolve() / "cache" / self.settings.bucket_brain / key
            local_mirror.parent.mkdir(parents=True, exist_ok=True)
            local_mirror.write_bytes(generated_path.read_bytes())

        asset = GeneratedSetAsset(
            set_id=resolved_id,
            label=label,
            description=description or prompt[:110],
            prompt=prompt,
            asset_uri=uri,
            subtle_motion=subtle_motion,
            light_wrap_strength=light_wrap_strength,
            style_tags=style_tags or ["custom", "editorial"],
            model_used=model_used,
        )
        existing = [s for s in self._load_index() if s.set_id != resolved_id]
        existing.append(asset)
        self._save_index(existing)
        return asset

    def ensure_curated_sets(self, force_regenerate: bool = False) -> list[GeneratedSetAsset]:
        """Ensure all 5 curated high-fashion 2D sets exist in OCC Brain GCS (idempotent)."""
        existing = {s.set_id: s for s in self._load_index()}
        results: list[GeneratedSetAsset] = []
        for spec in DEFAULT_CURATED_SETS:
            sid = str(spec["set_id"])
            if not force_regenerate and sid in existing:
                results.append(existing[sid])
                continue
            asset = self.create_or_regenerate_set(
                set_id=sid,
                label=str(spec["label"]),
                description=str(spec["description"]),
                prompt=str(spec["prompt"]),
                subtle_motion=bool(spec["subtle_motion"]),
                light_wrap_strength=float(spec["light_wrap_strength"]),
                style_tags=list(spec["style_tags"]),
            )
            results.append(asset)
        return self._load_index()

    def ensure_blender_3d_sets(self, force_regenerate: bool = False) -> list[GeneratedSetAsset]:
        """Render & register all 4 curated Headless Blender 5.3 3D Cinema Sets in OCC Brain GCS."""
        from core.blender_sets import (
            BLENDER_SET_ENGINE_VERSION,
            CURATED_BLENDER_3D_SETS,
            find_blender_executable,
            render_blender_3d_frames,
        )

        if find_blender_executable() is None:
            return self._load_index()

        existing = {s.set_id: s for s in self._load_index()}
        updated = False
        for sid, b_spec in CURATED_BLENDER_3D_SETS.items():
            if not force_regenerate and sid in existing and existing[sid].render_mode == "blender_3d":
                continue
            with tempfile.TemporaryDirectory(prefix="occ_b3d_seed_") as tmp_s:
                frames = render_blender_3d_frames(
                    spec=b_spec,
                    output_dir=Path(tmp_s),
                    width=540,
                    height=960,
                    frame_indices=[1],
                    total_frames=48,
                    samples=20,
                )
                key = f"sets/{sid}.png"
                uri = self.storage.upload_file(frames[0], self.settings.bucket_brain, key)
                local_mirror = self.settings.workspace_dir.resolve() / "cache" / self.settings.bucket_brain / key
                local_mirror.parent.mkdir(parents=True, exist_ok=True)
                local_mirror.write_bytes(frames[0].read_bytes())

            existing[sid] = GeneratedSetAsset(
                set_id=sid,
                label=b_spec.label,
                description=b_spec.description,
                prompt=f"Blender 5.3 3D architectural world ({b_spec.world_type})",
                render_mode="blender_3d",
                blender_spec=b_spec.model_dump(mode="json"),
                asset_uri=uri,
                subtle_motion=True,
                light_wrap_strength=b_spec.light_wrap_strength,
                style_tags=["blender_3d", "3d_cinema", b_spec.world_type],
                model_used=BLENDER_SET_ENGINE_VERSION,
            )
            updated = True

        if updated:
            # Place Blender 3D Cinema Worlds prominently at the top of the gallery!
            ordered = [s for s in existing.values() if s.render_mode == "blender_3d"] + [
                s for s in existing.values() if s.render_mode != "blender_3d"
            ]
            self._save_index(ordered)
        return self._load_index()

    def create_blender_3d_set(
        self,
        *,
        label: str,
        prompt: str,
        description: str = "",
        gemini: Any | None = None,
    ) -> GeneratedSetAsset:
        """Translate a custom text prompt into a Headless Blender 5.3 3D set, render keyframe & register."""
        from core.blender_sets import BLENDER_SET_ENGINE_VERSION, render_blender_3d_frames
        from nodes.set_matte.blender_qc import translate_prompt_to_blender_set

        digest = hashlib.sha256(f"3d:{label}:{prompt}".encode()).hexdigest()[:6]
        sid = f"blender_{_slugify_id(label)}_{digest}"
        b_spec = translate_prompt_to_blender_set(
            set_id=sid,
            label=label,
            prompt=prompt,
            description=description,
            settings=self.settings,
            gemini=gemini,
        )
        with tempfile.TemporaryDirectory(prefix="occ_b3d_custom_") as tmp_s:
            frames = render_blender_3d_frames(
                spec=b_spec,
                output_dir=Path(tmp_s),
                width=540,
                height=960,
                frame_indices=[1],
                total_frames=48,
                samples=20,
            )
            key = f"sets/{sid}.png"
            uri = self.storage.upload_file(frames[0], self.settings.bucket_brain, key)
            local_mirror = self.settings.workspace_dir.resolve() / "cache" / self.settings.bucket_brain / key
            local_mirror.parent.mkdir(parents=True, exist_ok=True)
            local_mirror.write_bytes(frames[0].read_bytes())

        asset = GeneratedSetAsset(
            set_id=sid,
            label=label,
            description=b_spec.description,
            prompt=prompt,
            render_mode="blender_3d",
            blender_spec=b_spec.model_dump(mode="json"),
            asset_uri=uri,
            subtle_motion=True,
            light_wrap_strength=b_spec.light_wrap_strength,
            style_tags=["blender_3d", "custom_3d", b_spec.world_type],
            model_used=BLENDER_SET_ENGINE_VERSION,
        )
        existing = [s for s in self._load_index() if s.set_id != sid]
        existing.insert(0, asset)
        self._save_index(existing)
        return asset

    def repair_split_background_preserve_bottom(
        self,
        *,
        project_id: str,
        top_image_path: Path,
        bottom_image_path: Path,
        top_crop_bottom_pct: float = 39.7,
        bottom_crop_top_pct: float = 66.4,
        out_width: int = 720,
        out_height: int = 1280,
        extra_directive: str = "",
    ) -> tuple[str, Path, dict[str, Any]]:
        """2D Set Captain: Repair a split-cropped/seamed background by keeping the real bottom horizon
        (e.g., London city lights) LOCKED pixel-for-pixel while seamlessly extending/inpainting the top sky
        across the black seam band down to meet that exact horizon.

        Returns `(gcs_uri, local_png_path, metadata_dict)`.
        """
        import cv2
        import numpy as np

        from nodes.creative_edit.tools import cover_crop_resize

        top_bgr = cv2.imread(str(top_image_path), cv2.IMREAD_COLOR)
        bot_bgr = cv2.imread(str(bottom_image_path), cv2.IMREAD_COLOR)
        if top_bgr is None or bot_bgr is None:
            raise FileNotFoundError(f"Missing background plate(s): {top_image_path}, {bottom_image_path}")

        top_rgb = cover_crop_resize(cv2.cvtColor(top_bgr, cv2.COLOR_BGR2RGB), out_width, out_height)
        bot_rgb = cover_crop_resize(cv2.cvtColor(bot_bgr, cv2.COLOR_BGR2RGB), out_width, out_height)

        y_top_end = int(round(out_height * (1.0 - top_crop_bottom_pct / 100.0)))
        y_bot_start = int(round(out_height * (bottom_crop_top_pct / 100.0)))

        ref_canvas = np.zeros((out_height, out_width, 3), dtype=np.uint8)
        if y_top_end > 0:
            ref_canvas[:y_top_end] = top_rgb[:y_top_end]
        if y_bot_start < out_height:
            ref_canvas[y_bot_start:] = bot_rgb[y_bot_start:]

        aspect_str = "16:9" if out_width >= out_height else "9:16"
        prompt = (
            f"Edit this {aspect_str} noir monochrome night photograph to completely eliminate the solid black "
            "horizontal gap/strip across the middle of the frame. "
            "CRITICAL CONTINUITY RULE: Keep the exact distant city skyline lights in the bottom third of the image "
            "unchanged in position, scale, and perspective, and keep the glowing full moon in the upper right of the "
            "sky in the exact same position. "
            "Seamlessly extend the deep velvet-black nocturnal starry sky, subtle distant stars, and very faint natural "
            "night atmospheric haze continuously all the way down from the upper sky directly into the top edge of the "
            "distant city skyline horizon so it looks like ONE real, unbroken 35mm black-and-white night photograph. "
            "NO horizontal black bar, NO crop line, NO visible seam, NO bright clouds, NO text, NO people."
        )
        if extra_directive.strip():
            prompt += f" Additional director note: {extra_directive.strip()}"

        digest = hashlib.sha256(
            f"v2:{aspect_str}:{project_id}:{top_image_path.name}:{bottom_image_path.name}:{top_crop_bottom_pct:.2f}:{bottom_crop_top_pct:.2f}:{extra_directive}".encode()
        ).hexdigest()[:10]
        gcs_key = f"creative_edit/{project_id}/sets/seamless_horizon_{digest}.png"

        with tempfile.TemporaryDirectory(prefix="occ_sky_inpaint_") as tmp_s:
            tmp_dir = Path(tmp_s)
            ref_png = tmp_dir / "split_ref.png"
            gen_png = tmp_dir / "gemini_seamless.png"
            final_png = tmp_dir / f"seamless_horizon_{digest}.png"

            cv2.imwrite(str(ref_png), cv2.cvtColor(ref_canvas, cv2.COLOR_RGB2BGR))
            _, model_used = self.generate_set_image(
                prompt=prompt,
                output_png=gen_png,
                reference_image_path=ref_png,
                aspect_ratio=aspect_str,
                strict_edit_mode=True,
            )
            gen_bgr = cv2.imread(str(gen_png), cv2.IMREAD_COLOR)
            if gen_bgr is None:
                raise RuntimeError("Set Captain sky inpaint produced unreadable image.")
            gen_rgb = cover_crop_resize(cv2.cvtColor(gen_bgr, cv2.COLOR_BGR2RGB), out_width, out_height)

            # Match upper sky luminance cleanly, PIXEL-LOCK BOTH the real top sky+moon (above seam)
            # AND the real bottom London skyline (below seam), feathering Gemini's seamless starry sky
            # smoothly across the exact middle seam zone!
            gen_f = gen_rgb.astype(np.float32)
            top_f = top_rgb.astype(np.float32)
            bot_f = bot_rgb.astype(np.float32)

            # Match generated middle sky brightness to real top sky darkness so the transition is invisible
            ref_sky_mean = float(top_f[max(0, y_top_end - 40) : max(1, y_top_end)].mean())
            gen_sky_mean = float(gen_f[max(0, y_top_end - 40) : max(1, y_bot_start)].mean())
            if gen_sky_mean > 1.0 and ref_sky_mean > 1.0:
                scale = float(np.clip(ref_sky_mean / gen_sky_mean, 0.45, 1.8))
                gen_f = np.clip(gen_f * scale, 0.0, 255.0)

            feather_h = max(24, int(round(out_height * 0.055)))
            # Top lock: keep real top sky & full moon untouched down to y_top_end - feather_h, then cosine-blend into gen_f
            y_top_blend_end = max(1, y_top_end - int(round(out_height * 0.008)))
            y_top_blend_start = max(0, y_top_blend_end - feather_h)
            alpha_top = np.zeros((out_height, 1, 1), dtype=np.float32)
            alpha_top[:y_top_blend_start, :, :] = 1.0
            if y_top_blend_end > y_top_blend_start:
                t = np.linspace(0.0, 1.0, y_top_blend_end - y_top_blend_start, dtype=np.float32)
                alpha_top[y_top_blend_start:y_top_blend_end, 0, 0] = 0.5 + 0.5 * np.cos(np.pi * t)

            # Bottom lock: keep real London city lights pixel-locked from y_bot_start + 1% downward!
            y_bot_blend_end = min(out_height - 1, y_bot_start + int(round(out_height * 0.012)))
            y_bot_blend_start = max(y_top_blend_end, y_bot_blend_end - feather_h)
            alpha_bot = np.zeros((out_height, 1, 1), dtype=np.float32)
            alpha_bot[y_bot_blend_end:, :, :] = 1.0
            if y_bot_blend_end > y_bot_blend_start:
                t = np.linspace(0.0, 1.0, y_bot_blend_end - y_bot_blend_start, dtype=np.float32)
                alpha_bot[y_bot_blend_start:y_bot_blend_end, 0, 0] = 0.5 - 0.5 * np.cos(np.pi * t)

            mid_w = np.clip(1.0 - alpha_top - alpha_bot, 0.0, 1.0)
            final_f = top_f * alpha_top + gen_f * mid_w + bot_f * alpha_bot
            final_u8 = np.clip(final_f + 0.5, 0, 255).astype(np.uint8)
            cv2.imwrite(str(final_png), cv2.cvtColor(final_u8, cv2.COLOR_RGB2BGR))

            gcs_uri = self.storage.upload_file(final_png, self.settings.bucket_proxies, gcs_key)
            local_mirror = self.settings.workspace_dir.resolve() / "cache" / self.settings.bucket_proxies / gcs_key
            local_mirror.parent.mkdir(parents=True, exist_ok=True)
            local_mirror.write_bytes(final_png.read_bytes())

        gap_band = final_u8[max(0, y_top_end - 8) : min(out_height, y_bot_start + 8)]
        row_means = gap_band.mean(axis=(1, 2))
        max_row_jump = float(np.max(np.abs(np.diff(row_means)))) if len(row_means) > 1 else 0.0
        zero_black_rows = int(np.sum(row_means < 1.5))

        meta = {
            "gcs_uri": gcs_uri,
            "model_used": model_used,
            "preserved_bottom_from_pct": bottom_crop_top_pct,
            "old_black_gap_pct": round(max(0.0, bottom_crop_top_pct - (100.0 - top_crop_bottom_pct)), 2),
            "max_horizon_row_jump": round(max_row_jump, 2),
            "zero_black_rows_in_gap": zero_black_rows,
        }
        return gcs_uri, local_mirror, meta
