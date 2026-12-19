"""Build GT / prediction jsons (cv-toolkit's per-image format) from YOLO-seg labels and a trained model.

All polygons are written in pixel coordinates of the original image.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png"}
CLASS_NAMES = {0: "road"}


def list_images(dataset_dir: str | Path, split: str, limit: int | None = None) -> list[Path]:
    imgs = sorted(p for p in (Path(dataset_dir) / "images" / split).iterdir() if p.suffix.lower() in IMG_EXTS)
    return imgs[:limit] if limit else imgs


def read_yolo_polygons(label_path: Path, width: int, height: int) -> list[tuple[int, list[float]]]:
    """YOLO-seg label file -> [(class_id, [x1, y1, x2, y2, ...] in pixels)]; empty/missing file -> []."""
    if not label_path.exists():
        return []
    out = []
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 7:          # class + >= 3 points
            continue
        coords = np.array(parts[1:], dtype=float).reshape(-1, 2) * (width, height)
        out.append((int(parts[0]), [round(float(v), 2) for v in coords.ravel()]))
    return out


def brightness_attributes(image: Image.Image, dark_below: float, dim_below: float) -> dict:
    """Day/night proxy: mean of the HSV V channel (= max over RGB), bucketed."""
    small = image.convert("RGB").resize((160, 90))
    v = float(np.asarray(small).max(axis=2).mean())
    bucket = "dark" if v < dark_below else "dim" if v < dim_below else "bright"
    return {"brightness": round(v, 1), "brightness_bucket": bucket}


def load_bdd_attributes(path: str | Path | None) -> dict[str, dict]:
    """BDD100K det/label json (list of {name, attributes}) -> {stem: attributes}."""
    if not path:
        return {}
    items = json.loads(Path(path).read_text())
    return {Path(it["name"]).stem: it.get("attributes", {}) for it in items if "name" in it}


def gt_record(image_path: Path, label_path: Path, size: tuple[int, int], attributes: dict) -> dict:
    w, h = size
    return {
        "image_id": image_path.stem,
        "image_path": str(image_path.resolve()).replace("\\", "/"),
        "image_width": w,
        "image_height": h,
        "attributes": attributes,
        "annotations": [
            {"class_id": cid, "label": CLASS_NAMES.get(cid, str(cid)), "segmentation": [poly]}
            for cid, poly in read_yolo_polygons(label_path, w, h)
        ],
    }


def pred_record(image_path: Path, result, size: tuple[int, int]) -> dict:
    """Ultralytics result -> prediction json (one polygon per predicted instance)."""
    w, h = size
    preds = []
    if result.masks is not None and len(result.masks.xy):
        confs = result.boxes.conf.cpu().numpy()
        clss = result.boxes.cls.cpu().numpy().astype(int)
        for poly, conf, cid in zip(result.masks.xy, confs, clss):
            if len(poly) < 3:
                continue
            preds.append({
                "class_id": int(cid),
                "label": CLASS_NAMES.get(int(cid), str(cid)),
                "confidence": round(float(conf), 5),
                "segmentation": [[round(float(v), 2) for v in poly.ravel()]],
            })
    return {"image_id": image_path.stem, "image_width": w, "image_height": h, "predictions": preds}
