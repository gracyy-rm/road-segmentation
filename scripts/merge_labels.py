"""Build data/road_dataset_merged from data/road_dataset_split (one road instance per image).

Usage:  python scripts/merge_labels.py [--config config/merge.yaml] [--force]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import merge_labels as ml  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "merge.yaml")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    src, out = ROOT / cfg["source"], ROOT / cfg["output"]
    if out.exists():
        if not a.force:
            sys.exit(f"{out} exists; use --force")
        shutil.rmtree(out)
    stats = ml.build(src, out, cfg["min_area_frac"], mode=cfg.get("mode", "hardlink"))
    for f in ("dataset.yaml", "splits.json"):
        shutil.copy2(src / f, out / f)
    (out / "merge_report.json").write_text(json.dumps({"min_area_frac": cfg["min_area_frac"], **stats}, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
