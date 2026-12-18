"""Build data/road_dataset_split (train / val / test) from the cleaned dataset, grouped by video.

Usage:  python scripts/make_split.py [--config config/split.yaml] [--force]
The source dataset is never modified. Same config + same source -> identical split (fixed seed).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import split_dataset as sd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "split.yaml")
    ap.add_argument("--force", action="store_true", help="delete the output folder first if it exists")
    ap.add_argument("--override-seed", type=int, default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    src_root, out_root = ROOT / cfg["source"]["root"], ROOT / cfg["output"]
    seed = cfg["seed"] if args.override_seed is None else args.override_seed
    if cfg.get("group_by") != "video_prefix":
        sys.exit("only group_by: video_prefix is implemented")
    if out_root.exists():
        if not args.force:
            sys.exit(f"{out_root} already exists; use --force to rebuild it")
        shutil.rmtree(out_root)

    items = sd.collect_items(src_root, cfg["source"]["splits"], cfg["source"]["image_extensions"])
    assignment = sd.assign_videos([i["stem"] for i in items], cfg["ratios"], seed)
    print(f"[split] {len(items)} images, {len({sd.video_id(i['stem']) for i in items})} videos, seed {seed}")

    sd.materialize(items, assignment, out_root, cfg.get("mode", "hardlink"))
    sd.write_dataset_yaml(out_root)
    sd.write_manifest(items, assignment, cfg["ratios"], seed, cfg["source"]["root"], out_root)

    chk = cfg["checks"]
    report = sd.check_split(items, assignment, cfg["ratios"], out_root, chk["count_tolerance_frac"],
                            chk["brightness_sample"], seed, cfg["source"]["image_extensions"])
    (out_root / "split_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n{'split':6} {'images':>7} {'target':>7} {'dev%':>6} {'videos':>7} {'empty':>6} {'errors':>6} "
          f"{'old_tr':>7} {'old_val':>7} {'bright':>7}")
    for s, e in report["splits"].items():
        print(f"{s:6} {e['images']:7d} {e['target']:7.0f} {e['deviation_pct']:6.2f} {e['videos']:7d} "
              f"{e['empty_labels']:6d} {e['format_errors']:6d} {e['from_old_train']:7d} {e['from_old_val']:7d} "
              f"{e['mean_brightness']:7.1f}")
    print(f"shared videos train/val/test: {report['shared_videos_train_val']}/"
          f"{report['shared_videos_train_test']}/{report['shared_videos_val_test']}")
    if report["problems"]:
        print("\nPROBLEMS:")
        for p in report["problems"]:
            print(" -", p)
        sys.exit(1)
    print(f"\nOK -> {out_root}")


if __name__ == "__main__":
    main()
