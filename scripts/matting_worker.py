"""Stateless GCS -> GCS RVM matting worker (runs locally OR inside Cloud Run Jobs with L4 GPU).

Usage:
    python scripts/matting_worker.py \
        --input-uri gs://occ-proxies-and-intermediates/projects/little_history_reel_3/stages/stage3_rough/v2/preview.mp4 \
        --matte-key little_history_reel_3_c0889_960p \
        --height 960
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from core.config import get_settings
from core.matting_engine import extract_video_matte
from core.storage import build_storage


def main() -> None:
    parser = argparse.ArgumentParser(description="OCC RVM Green-Screen Matting Worker")
    parser.add_argument("--input-uri", required=True, help="GCS or local:// URI of source clip")
    parser.add_argument("--matte-key", required=True, help="Cache key under mattes/<matte-key>/")
    parser.add_argument("--height", type=int, default=960, help="Target output height (960 or 1920)")
    parser.add_argument("--is-log", action="store_true", default=True, help="Apply S-Log3 -> Rec.709 normalization")
    args = parser.parse_args()

    settings = get_settings()
    storage = build_storage(settings)
    models_dir = settings.workspace_dir.resolve() / "models"
    cache_dir = settings.workspace_dir.resolve() / "cache"

    src_local = storage.materialize_uri(args.input_uri, cache_dir)
    with tempfile.TemporaryDirectory(prefix="occ_matte_worker_") as tmp_str:
        out_dir = Path(tmp_str) / args.matte_key
        res = extract_video_matte(
            input_video_path=src_local,
            output_dir=out_dir,
            models_dir=models_dir,
            target_height=args.height,
            is_log_profile=args.is_log,
            is_green_screen=True,
        )
        prefix = f"mattes/{args.matte_key}"
        a_uri = storage.upload_file(res.alpha_video_path, settings.bucket_proxies, f"{prefix}/alpha.mp4")
        f_uri = storage.upload_file(res.fg_despilled_path, settings.bucket_proxies, f"{prefix}/fg_despilled.mp4")
        ma_uri = storage.upload_file(res.mid_alpha_png, settings.bucket_proxies, f"{prefix}/mid_alpha.png")
        mf_uri = storage.upload_file(res.mid_fg_png, settings.bucket_proxies, f"{prefix}/mid_fg.png")
        print(f"Matte complete ({res.frame_count} frames @ {res.width}x{res.height}):")
        print(f"  alpha={a_uri}")
        print(f"  fg={f_uri}")
        print(f"  mid_alpha={ma_uri}")
        print(f"  mid_fg={mf_uri}")


if __name__ == "__main__":
    main()
