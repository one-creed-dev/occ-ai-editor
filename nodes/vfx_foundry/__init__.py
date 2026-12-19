"""Node 10: Hollywood Layer-First VFX Captain (`vfx_foundry`).

SACRED LAW (OCC Brain `seed_vfx_layer_first_sacred_subject`):
- NEVER AI-replace or regenerate real camera footage of the artist (Tex).
- Build physical, transparent RGBA + optical refraction / face-tracked wipe / 2.5D parallax layers
  using real 3D tools (Blender 5.3 Cycles physics + MediaPipe 3D FaceMesh/Hands + OpenCV optical compositor),
  then composite cleanly around untouched real footage before unified color grading.
"""

from __future__ import annotations

from nodes.vfx_foundry.matte_grid import MatteGridPanel, render_matte_grid_split

__all__ = ["MatteGridPanel", "render_matte_grid_split"]
