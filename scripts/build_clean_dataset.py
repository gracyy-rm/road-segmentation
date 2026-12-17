"""Build a cleaned copy of the YOLO-seg dataset, leaving out images listed under `drop:` in the fixes file.

Usage:  python scripts/build_clean_dataset.py [--config config/local_dataset.yaml] [--force]
The source dataset is never modified. Re-run after every review session.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.label_review import load_fixes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "local_dataset.yaml")
    ap.add_argument("--force", action="store_true", help="delete the output folder first if it exists")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    ds = cfg["dataset"]
    src_root = ROOT / ds["root"]
    out_root = ROOT / cfg["clean"]["root"]
    fixes = load_fixes(ROOT / cfg["review"]["fixes_file"])
    exts = {e.lower() for e in ds["image_extensions"]}

    if out_root.exists():
        if not args.force:
            sys.exit(f"{out_root} already exists; use --force to rebuild it")
        shutil.rmtree(out_root)

    for split in ds["splits"]:
        drop = set(fixes["drop"].get(split, []))
        img_out, lbl_out = out_root / "images" / split, out_root / "labels" / split
        img_out.mkdir(parents=True)
        lbl_out.mkdir(parents=True)
        kept = dropped = 0
        for img in sorted((src_root / "images" / split).iterdir()):
            if img.suffix.lower() not in exts:
                continue
            if img.stem in drop:
                dropped += 1
                continue
            shutil.copy2(img, img_out / img.name)
            shutil.copy2(src_root / "labels" / split / f"{img.stem}.txt", lbl_out / f"{img.stem}.txt")
            kept += 1
        missing = drop - {p.stem for p in (src_root / "images" / split).iterdir()}
        if missing:
            sys.exit(f"[{split}] drop list has stems not in the dataset: {sorted(missing)[:5]}")
        print(f"{split}: kept {kept}, dropped {dropped}")

    shutil.copy2(src_root / "dataset.yaml", out_root / "dataset.yaml")
    print(f"clean dataset written to {out_root.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
