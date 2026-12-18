"""Re-split a YOLO-seg dataset into train / val / test, keeping every video inside one split.

BDD100K file names are `<video id>-<frame id>`. Frames of one video look almost identical, so a random
image-level split would leak between train and test. We assign whole videos instead.
"""
from __future__ import annotations

import json
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

SPLITS = ("train", "val", "test")


def video_id(stem: str) -> str:
    return stem.split("-")[0]


# --------------------------------------------------------------------------- collect
def collect_items(root: Path, source_splits, exts) -> list[dict]:
    """All image/label pairs of the source dataset: [{stem, origin, image, label}] sorted by stem."""
    exts = {e.lower() for e in exts}
    items = []
    for split in source_splits:
        for img in sorted((root / "images" / split).iterdir()):
            if img.suffix.lower() not in exts:
                continue
            lbl = root / "labels" / split / f"{img.stem}.txt"
            if not lbl.exists():
                raise FileNotFoundError(f"missing label for {img}")
            items.append({"stem": img.stem, "origin": split, "image": img, "label": lbl})
    stems = [i["stem"] for i in items]
    if len(stems) != len(set(stems)):
        raise ValueError("duplicate image stems across the source splits")
    return sorted(items, key=lambda i: i["stem"])


# --------------------------------------------------------------------------- assignment
def assign_videos(stems: list[str], ratios: dict[str, float], seed: int = 0) -> dict[str, str]:
    """stem -> split. Whole videos move together; sizes follow `ratios` as closely as videos allow.

    Big videos are placed first, each into a random split chosen with probability proportional to
    that split's remaining capacity (so the biggest videos do not all land in train); small videos
    then fill the gaps.
    """
    if abs(sum(ratios.values()) - 1.0) > 1e-6:
        raise ValueError(f"ratios must sum to 1, got {ratios}")
    groups: dict[str, list[str]] = defaultdict(list)
    for s in stems:
        groups[video_id(s)].append(s)

    rng = random.Random(seed)
    order = sorted(groups)
    rng.shuffle(order)
    order.sort(key=lambda v: -len(groups[v]))        # stable: random order inside equal sizes

    n = len(stems)
    target = {k: ratios[k] * n for k in ratios}
    count = {k: 0 for k in ratios}
    out: dict[str, str] = {}
    for vid in order:
        size = len(groups[vid])
        fits = [k for k in ratios if count[k] + size <= target[k] * 1.02]
        pool = fits or [max(ratios, key=lambda k: target[k] - count[k])]
        weights = [max(target[k] - count[k], 1e-9) for k in pool]
        pick = rng.choices(pool, weights=weights)[0]
        count[pick] += size
        for s in groups[vid]:
            out[s] = pick
    return out


# --------------------------------------------------------------------------- write
def _place(src: Path, dst: Path, mode: str) -> None:
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def materialize(items: list[dict], assignment: dict[str, str], out_root: Path, mode: str = "hardlink") -> None:
    for split in SPLITS:
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)
    for it in items:
        split = assignment[it["stem"]]
        _place(it["image"], out_root / "images" / split / it["image"].name, mode)
        _place(it["label"], out_root / "labels" / split / it["label"].name, mode)


def write_dataset_yaml(out_root: Path) -> Path:
    path = out_root / "dataset.yaml"
    path.write_text(yaml.safe_dump({"path": ".", "train": "images/train", "val": "images/val",
                                    "test": "images/test", "names": {0: "road"}}, sort_keys=False), encoding="utf-8")
    return path


def write_manifest(items, assignment, ratios, seed, source_root, out_root: Path) -> Path:
    path = out_root / "splits.json"
    path.write_text(json.dumps({
        "source": str(source_root), "seed": seed, "ratios": ratios,
        "counts": {s: sum(1 for v in assignment.values() if v == s) for s in SPLITS},
        "assignment": assignment,
        "origin": {i["stem"]: i["origin"] for i in items},
    }, indent=0), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- checks
def mean_brightness(paths: list[Path]) -> float:
    """Mean of the HSV V channel (max over BGR) at 160x90, averaged over the images."""
    vals = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is not None:
            vals.append(float(cv2.resize(img, (160, 90)).max(axis=2).mean()))
    return float(np.mean(vals)) if vals else float("nan")


def check_split(items, assignment, ratios, out_root: Path, tol_frac: float, brightness_sample: int,
                seed: int, exts) -> dict:
    """Verify the written dataset; returns a report dict with `problems` (empty list = all good)."""
    from .validate_dataset import validate_split

    problems: list[str] = []
    n = len(items)
    by_split = {s: [i for i in items if assignment[i["stem"]] == s] for s in SPLITS}
    report: dict = {"total_images": n, "splits": {}}

    videos = {s: {video_id(i["stem"]) for i in by_split[s]} for s in SPLITS}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        shared = videos[a] & videos[b]
        report[f"shared_videos_{a}_{b}"] = len(shared)
        if shared:
            problems.append(f"{len(shared)} videos appear in both {a} and {b}")
    stems_all = [i["stem"] for s in SPLITS for i in by_split[s]]
    if len(stems_all) != len(set(stems_all)) or len(stems_all) != n:
        problems.append("a stem is missing or appears in more than one split")

    rng = random.Random(seed)
    for s in SPLITS:
        rep = validate_split(out_root, s, exts)
        target = ratios[s] * n
        dev = (rep.n_images - target) / target
        entry = {
            "images": rep.n_images, "target": round(target, 1), "deviation_pct": round(100 * dev, 2),
            "videos": len(videos[s]), "empty_labels": rep.n_empty_labels, "format_errors": rep.n_errors,
            "from_old_train": sum(1 for i in by_split[s] if i["origin"] == "train"),
            "from_old_val": sum(1 for i in by_split[s] if i["origin"] == "val"),
        }
        sample = rng.sample(sorted(rep.image_paths.values()), min(brightness_sample, rep.n_images))
        entry["mean_brightness"] = round(mean_brightness(sample), 1)
        report["splits"][s] = entry
        if abs(dev) > tol_frac:
            problems.append(f"{s}: {rep.n_images} images is {100 * dev:+.2f}% from target {target:.0f}")
        if rep.n_errors or rep.images_without_label or rep.labels_without_image:
            problems.append(f"{s}: {rep.n_errors} format errors, {len(rep.images_without_label)} images without "
                            f"label, {len(rep.labels_without_image)} labels without image")
        if rep.n_empty_labels == 0:
            problems.append(f"{s}: no empty-label (background) images")
    report["problems"] = problems
    return report
