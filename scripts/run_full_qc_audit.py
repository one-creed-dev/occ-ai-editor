"""Full-Matrix Pre-Delivery Internal VFX & Editorial QC Audit.

Audits every active project's cached matte and composites across ALL curated & custom
background sets (dark studio, bright watercolor, warm loft, London night, brutalist, mist),
running:
  - Full-timeline programmatic checks (temporal flicker, missing hood/sleeve, green spill,
    black-crush %, edge fuzziness width)
  - 6-frame diagnostic contact sheets (`ORIG | MAGENTA VFX CHECK | FINAL COMP`)
  - Optional multi-frame Gemini Vision verification

Usage:
    python scripts/run_full_qc_audit.py --projects little_history_reel_1 little_history_reel_2 little_history_reel_3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.config import get_settings
from core.gemini_client import GeminiRouter
from core.matting_engine import composite_still_preview
from core.qc_reviewer import audit_final_render_exposure, audit_matte_and_composite
from core.set_generator import BYPASS_SET_ID, SetLibraryService
from core.storage import build_storage
from core.versioning import StageVersionManager


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full multi-frame VFX & editorial QC audit.")
    parser.add_argument(
        "--projects",
        nargs="+",
        default=["little_history_reel_1", "little_history_reel_2", "little_history_reel_3"],
    )
    parser.add_argument("--with-vision", action="store_true", help="Also run Gemini Vision on every 6-frame sheet.")
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Directory for saved 6-frame diagnostic contact sheets & JSON report.",
    )
    args = parser.parse_args()

    settings = get_settings()
    storage = build_storage(settings)
    vm = StageVersionManager(settings, storage=storage)
    set_lib = SetLibraryService(settings, storage=storage)
    gemini = GeminiRouter(settings) if args.with_vision else None

    out_dir = Path(args.out_dir) if args.out_dir else (settings.workspace_dir / "qc_audit_reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = settings.workspace_dir.resolve() / "cache"

    all_sets = [s for s in set_lib.list_sets() if s.set_id != BYPASS_SET_ID]
    summary_rows: list[dict] = []
    any_failed = False

    for pid in args.projects:
        head = vm.get_head(pid)
        if head is None:
            print(f"[SKIP] Project {pid} not found.")
            continue
        s4_ver = head.active_versions.get("stage4_fine")
        s6_ver = head.active_versions.get("stage6_captions")
        if not s4_ver:
            print(f"[SKIP] Project {pid} has no active Stage 4.")
            continue
        s4_snap = vm.get_snapshot(pid, "stage4_fine", s4_ver)
        s4_tl = vm.get_timeline(pid, "stage4_fine", s4_ver, "A")
        if not s4_snap or not s4_tl or not s4_tl.background_set or not s4_tl.background_set.matte_key:
            print(f"[SKIP] Project {pid} is in bypass mode (no matte).")
            continue

        matte_key = s4_tl.background_set.matte_key
        matte_dir = cache_dir / "mattes" / matte_key
        fg_mp4 = matte_dir / "fg_despilled.mp4"
        alpha_mp4 = matte_dir / "alpha.mp4"
        comp_mp4 = storage.materialize_uri(s4_tl.background_set.composited_video_uri, cache_dir)
        sheet_out = out_dir / f"{pid}_s4v{s4_ver}_{s4_tl.background_set.set_id}_sheet.jpg"

        report = audit_matte_and_composite(
            fg_despilled_mp4=fg_mp4,
            alpha_mp4=alpha_mp4,
            composited_mp4=comp_mp4,
            set_label=s4_tl.background_set.label,
            contact_sheet_out=sheet_out,
            settings=settings if args.with_vision else None,
            gemini=gemini,
            is_green_screen=True,
            sample_count=32,
        )

        # Also check every single background set against this clip's mid_fg + mid_alpha!
        set_previews: list[str] = []
        mid_fg = matte_dir / "mid_fg.png"
        mid_alpha = matte_dir / "mid_alpha.png"
        if mid_fg.exists() and mid_alpha.exists():
            import cv2
            import numpy as np

            tiles = []
            for s in all_sets:
                bg_local = storage.materialize_uri(s.asset_uri, cache_dir)
                tile_jpg = out_dir / f"_tile_{pid}_{s.set_id}.jpg"
                composite_still_preview(
                    mid_fg_png=mid_fg,
                    mid_alpha_png=mid_alpha,
                    background_image_path=bg_local,
                    out_jpg=tile_jpg,
                    target_size=(270, 480),
                )
                img = cv2.imread(str(tile_jpg))
                if img is not None:
                    cv2.rectangle(img, (0, 0), (270, 24), (12, 12, 14), -1)
                    cv2.putText(img, s.label[:24], (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (245, 245, 245), 1, cv2.LINE_AA)
                    tiles.append(img)
                tile_jpg.unlink(missing_ok=True)
                set_previews.append(s.set_id)
            if tiles:
                cv2.imwrite(str(out_dir / f"{pid}_all_sets_matrix.jpg"), np.hstack(tiles))

        # Check Stage 6 final exposure too
        s6_exp = {}
        if s6_ver:
            s6_snap = vm.get_snapshot(pid, "stage6_captions", s6_ver)
            if s6_snap and s6_snap.final_clean_uri:
                s6_mp4 = storage.materialize_uri(s6_snap.final_clean_uri, cache_dir)
                s6_exp = audit_final_render_exposure(s6_mp4)

        row = {
            "project_id": pid,
            "stage4_version": s4_ver,
            "matte_engine": s4_snap.params.get("matte_engine_version"),
            "set_id": s4_tl.background_set.set_id,
            "passed": report.passed and s6_exp.get("ok", True),
            "score": report.score,
            "flicker_pct": report.max_temporal_flicker_pct,
            "missing_fg_pct": report.max_missing_subject_pct,
            "edge_spill": report.max_edge_green_spill,
            "s4_black_crush_pct": report.foreground_black_crush_pct,
            "s6_black_crush_pct": s6_exp.get("black_crush_pct"),
            "edge_width_px": report.avg_edge_width_px,
            "sets_checked": len(set_previews),
            "sheet": str(sheet_out),
            "issues": report.issues,
        }
        summary_rows.append(row)
        status = "PASS" if row["passed"] else "FAIL"
        if not row["passed"]:
            any_failed = True
        print(
            f"[{status}] {pid} (s4=v{s4_ver}, {row['matte_engine']}, set={row['set_id']}) "
            f"score={row['score']} flicker={row['flicker_pct']:.2f}% missing={row['missing_fg_pct']:.2f}% "
            f"spill={row['edge_spill']:.3f} crush_s4={row['s4_black_crush_pct']:.1f}% "
            f"crush_s6={row['s6_black_crush_pct']}% edge={row['edge_width_px']:.1f}px"
        )
        for iss in report.issues:
            print(f"   ISSUE: {iss}")

    (out_dir / "qc_audit_summary.json").write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    print(f"\nSaved audit report & contact sheets to: {out_dir}")
    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
