"""Merge the road fragments of each YOLO-seg label file into ONE polygon (one instance per image).

BDD road masks are cut by cars into many pieces and the converter keeps each piece as its own instance
(about 2.5 per image, over half tiny). Instance recall then caps near 0.5 although pixel IoU is ~0.91.
Here: drop slivers below `min_area_frac` of the image, then join the remaining pieces into one polygon
with Ultralytics' `merge_multi_segment` (thin bridges between pieces; rasterising gives the union).
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np


def parse_label(text: str) -> list[np.ndarray]:
    polys = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 7:
            polys.append(np.asarray(parts[1:], dtype=float).reshape(-1, 2))
    return polys


def poly_area(p: np.ndarray) -> float:
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def merge_polygons(polys: list[np.ndarray], min_area_frac: float) -> list[np.ndarray]:
    """Return [] (no road), or ONE polygon of shape (n, 2). Always keeps the largest piece."""
    if not polys:
        return []
    areas = [poly_area(p) for p in polys]
    keep = [p for p, a in zip(polys, areas) if a >= min_area_frac] or [polys[int(np.argmax(areas))]]
    if len(keep) == 1:
        return [keep[0]]
    from ultralytics.data.converter import merge_multi_segment
    merged = merge_multi_segment([p.copy() for p in keep])
    return [np.concatenate(merged).reshape(-1, 2)] if merged else [keep[0]]


def merge_label_text(text: str, min_area_frac: float) -> str:
    out = merge_polygons(parse_label(text), min_area_frac)
    return "".join("0 " + " ".join(f"{v:.6f}" for v in p.reshape(-1)) + "\n" for p in out)


def _place(src: Path, dst: Path, mode: str) -> None:
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def build(src_root: Path, out_root: Path, min_area_frac: float, splits=("train", "val", "test"),
          mode: str = "hardlink") -> dict:
    stats = {}
    for s in splits:
        (out_root / "images" / s).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / s).mkdir(parents=True, exist_ok=True)
        n = before = after = 0
        for img in sorted((src_root / "images" / s).iterdir()):
            _place(img, out_root / "images" / s / img.name, mode)
            txt = (src_root / "labels" / s / f"{img.stem}.txt").read_text()
            new = merge_label_text(txt, min_area_frac)
            (out_root / "labels" / s / f"{img.stem}.txt").write_text(new)
            n += 1
            before += len(parse_label(txt))
            after += new.count("\n")
        stats[s] = {"images": n, "polygons_before": before, "polygons_after": after}
    return stats
