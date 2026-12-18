"""Helpers for the training pipeline (config, subset, data yaml, metrics).

All paths come from the YAML config so the same code runs locally and on Kaggle.
"""
from __future__ import annotations

import copy
import random
import shutil
import subprocess
from pathlib import Path

import yaml

IMG_EXTS = {".jpg", ".jpeg", ".png"}


# --------------------------------------------------------------------------- config
def _deep_merge(base: dict, child: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in child.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path) -> dict:
    """Load a YAML config; `extends: other.yaml` (relative to this file) is deep-merged under it."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = cfg.pop("extends", None)
    if parent:
        cfg = _deep_merge(load_config(path.parent / parent), cfg)
    return cfg


def apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    """Apply `a.b=value` overrides (value parsed as YAML, so 5, 0.1, true, null work)."""
    for item in overrides or []:
        key, _, raw = item.partition("=")
        if not _:
            raise ValueError(f"override must look like a.b=value, got {item!r}")
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return cfg


# --------------------------------------------------------------------------- environment
def resolve_device(device) -> str | int:
    """'auto' -> 0 if CUDA is available else 'cpu'; anything else is passed through."""
    if device in (None, "auto"):
        import torch

        return 0 if torch.cuda.is_available() else "cpu"
    return device


def git_commit(repo: str | Path = ".") -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo, capture_output=True, text=True, check=True,
        )
        return out.stdout.strip()
    except Exception:
        return None


# --------------------------------------------------------------------------- dataset
def _pairs(root: Path, split: str) -> list[tuple[Path, Path]]:
    img_dir, lbl_dir = root / "images" / split, root / "labels" / split
    pairs = []
    for img in sorted(img_dir.iterdir()):
        if img.suffix.lower() in IMG_EXTS:
            pairs.append((img, lbl_dir / (img.stem + ".txt")))
    return pairs


def copy_dataset(src: str | Path, dst: str | Path) -> Path:
    """Copy a dataset to a writable location (Kaggle input is read-only). Skips if already there."""
    src, dst = Path(src), Path(dst)
    if not (dst / "images").exists():
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("*.cache"))
    return dst


def make_subset(src: str | Path, dst: str | Path, n_train: int, n_val: int, seed: int = 0) -> Path:
    """Copy a seeded random sample of image/label pairs into `dst` (rebuilt each time).

    Includes at least one empty-label image per split when the source has one.
    """
    src, dst = Path(src), Path(dst)
    if dst.exists():
        shutil.rmtree(dst)
    rng = random.Random(seed)
    for split, n in (("train", n_train), ("val", n_val)):
        pairs = _pairs(src, split)
        empty = [p for p in pairs if not p[1].exists() or p[1].stat().st_size == 0]
        rng.shuffle(pairs)
        chosen = pairs[:n]
        if empty and n > 0 and not any(p in empty for p in chosen):
            chosen[-1] = rng.choice(empty)
        (dst / "images" / split).mkdir(parents=True)
        (dst / "labels" / split).mkdir(parents=True)
        for img, lbl in chosen:
            shutil.copy2(img, dst / "images" / split / img.name)
            out_lbl = dst / "labels" / split / lbl.name
            if lbl.exists():
                shutil.copy2(lbl, out_lbl)
            else:
                out_lbl.write_text("")
    return dst


def write_data_yaml(dataset_dir: str | Path, out_path: str | Path) -> Path:
    """Write a data.yaml with an ABSOLUTE dataset path (dataset.yaml's `path: .` breaks from repo root)."""
    dataset_dir = Path(dataset_dir).resolve()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "path": dataset_dir.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "names": {0: "road"},
    }
    if (dataset_dir / "images" / "test").is_dir():   # new split (Step 5) has a held-out test folder
        data["test"] = "images/test"
    out_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return out_path


# --------------------------------------------------------------------------- metrics
def collect_metrics(metrics) -> dict:
    """Pull mask/box metrics from an Ultralytics validation result (`results.seg` / `results.box`)."""
    def g(obj, name):
        v = getattr(obj, name, None)
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    seg, box = getattr(metrics, "seg", None), getattr(metrics, "box", None)
    return {
        "mask_map50": g(seg, "map50"),
        "mask_map50_95": g(seg, "map"),
        "mask_precision": g(seg, "mp"),
        "mask_recall": g(seg, "mr"),
        "box_map50": g(box, "map50"),
        "box_map50_95": g(box, "map"),
    }
