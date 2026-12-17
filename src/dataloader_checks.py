"""Automated checks for the Ultralytics segmentation dataloader (Step 2).

Tested against ultralytics 8.4.244 (relies on ``YOLODataset`` internals: ``im_files``, ``labels``,
``__getitem__`` output keys ``img/masks/cls/batch_idx/ratio_pad``).
"""
from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np
import torch


def check_batch_invariants(batch: dict[str, Any], imgsz: int, overlap_masks: bool | None = None) -> dict[str, Any]:
    """Return a flat dict of facts about a collated batch plus an ``ok`` flag and ``problems`` list."""
    img, cls, bidx, masks = batch["img"], batch["cls"], batch["batch_idx"], batch["masks"]
    b = img.shape[0]
    n = int(bidx.numel())
    problems: list[str] = []

    if tuple(img.shape) != (b, 3, imgsz, imgsz):
        problems.append(f"img shape {tuple(img.shape)} != (B, 3, {imgsz}, {imgsz})")
    cls_vals = sorted(set(cls.reshape(-1).tolist()))
    if not set(cls_vals) <= {0.0}:
        problems.append(f"unexpected class ids {cls_vals}")
    if cls.shape[0] != n or batch["bboxes"].shape[0] != n:
        problems.append("cls / bboxes / batch_idx lengths disagree")
    if n and (int(bidx.min()) < 0 or int(bidx.max()) >= b):
        problems.append("batch_idx outside [0, B)")
    expected_masks = b if overlap_masks else n
    if overlap_masks is not None and masks.shape[0] != expected_masks:
        problems.append(f"masks has {masks.shape[0]} entries, expected {expected_masks}")
    if masks.ndim != 3:
        problems.append(f"masks ndim {masks.ndim} != 3")
    bb = batch["bboxes"]
    if bb.numel() and (float(bb.min()) < 0 or float(bb.max()) > 1.0 + 1e-4):
        problems.append("bboxes outside [0, 1]")

    return {
        "batch_size": b,
        "img_shape": tuple(img.shape),
        "img_dtype": str(img.dtype),
        "img_min_max": (int(img.min()), int(img.max())),
        "cls_unique": cls_vals,
        "n_instances": n,
        "instances_per_image": [int((bidx == i).sum()) for i in range(b)],
        "mask_shape": tuple(masks.shape),
        "mask_dtype": str(masks.dtype),
        "mask_max": int(masks.max()) if masks.numel() else 0,
        "ok": not problems,
        "problems": problems,
    }


def find_empty_label_indices(dataset) -> list[int]:
    """Indices of dataset samples whose label has no instances."""
    return [i for i, lb in enumerate(dataset.labels) if len(lb["cls"]) == 0]


def check_empty_samples(dataset, indices: list[int]) -> list[dict[str, Any]]:
    """Load empty-label samples through ``dataset[i]``; each must give cls (0, 1) and an all-zero mask."""
    out = []
    for i in indices:
        s = dataset[i]
        mask_sum = int(s["masks"].sum()) if s["masks"].numel() else 0
        out.append({
            "index": i,
            "file": s["im_file"],
            "img_shape": tuple(s["img"].shape),
            "cls_shape": tuple(s["cls"].shape),
            "mask_shape": tuple(s["masks"].shape),
            "mask_sum": mask_sum,
            "ok": tuple(s["cls"].shape) == (0, 1) and mask_sum == 0 and tuple(s["img"].shape[0:1]) == (3,),
        })
    return out


def _reference_mask(label: dict[str, Any], ratio_pad, imgsz: int, mask_size: int) -> np.ndarray:
    """Independently rasterize a label's polygons into the letterboxed frame at mask resolution."""
    (rw, rh), (pad_w, pad_h) = ratio_pad
    h0, w0 = label["shape"]
    ref = np.zeros((mask_size, mask_size), np.uint8)
    k = mask_size / imgsz
    for seg in label["segments"]:
        pts = np.asarray(seg, np.float64).copy()  # normalized xy
        pts[:, 0] = (pts[:, 0] * w0 * rw + pad_w) * k
        pts[:, 1] = (pts[:, 1] * h0 * rh + pad_h) * k
        cv2.fillPoly(ref, [np.round(pts).astype(np.int32)], 1)
    return ref


def val_alignment_iou(dataset, indices: list[int], imgsz: int = 640) -> list[dict[str, Any]]:
    """For un-augmented (val) samples compare the loader's mask with an independent rasterization.

    Also checks the image itself: the loader's letterboxed image vs. our own resize+pad of the source file
    (mean abs pixel difference, so a shifted image or mask is caught on either side).
    Returns per-sample dicts with ``iou`` (1.0 when both masks are empty), computed at ``imgsz`` resolution
    after nearest-upsampling the loader mask.
    """
    if dataset.augment:
        raise ValueError("val_alignment_iou needs an un-augmented dataset (val split)")
    rows = []
    for i in indices:
        s = dataset[i]
        lb = dataset.labels[i]
        m = s["masks"]
        mask_size = m.shape[-1]
        got = (m > 0).any(0).numpy() if m.shape[0] else np.zeros((mask_size, mask_size), bool)
        # Compare at full letterbox resolution: the loader's mask is 4x downsampled, so comparing at its own
        # resolution would mostly measure edge quantization (a 1-cell shift = 4 px) rather than alignment.
        got = cv2.resize(got.astype(np.uint8), (imgsz, imgsz), interpolation=cv2.INTER_NEAREST).astype(bool)
        ref = _reference_mask(lb, s["ratio_pad"], imgsz, imgsz).astype(bool)
        # Pixels where the masks disagree by more than one mask cell: pure quantization never produces these.
        tol = imgsz // mask_size
        kern = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
        far_px = int((got & ~cv2.dilate(ref.astype(np.uint8), kern).astype(bool)).sum()
                     + (ref & ~cv2.dilate(got.astype(np.uint8), kern).astype(bool)).sum())
        union = int((got | ref).sum())
        iou = 1.0 if union == 0 else int((got & ref).sum()) / union

        src = cv2.imread(s["im_file"])
        h0, w0 = src.shape[:2]
        (rw, rh), (pad_w, pad_h) = s["ratio_pad"]
        new_w, new_h = round(w0 * rw), round(h0 * rh)
        resized = cv2.resize(src, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        top, left = int(round(pad_h - 0.1)), int(round(pad_w - 0.1))
        canvas = np.full((imgsz, imgsz, 3), 114, np.uint8)
        canvas[top:top + new_h, left:left + new_w] = resized
        loaded = s["img"].permute(1, 2, 0).numpy()[..., ::-1]  # RGB -> BGR
        img_diff = float(np.abs(loaded.astype(np.int16) - canvas.astype(np.int16)).mean())
        rows.append({"index": i, "file": s["im_file"], "iou": iou, "img_mean_abs_diff": img_diff,
                     "far_px": far_px, "ref_px": int(ref.sum()), "got_px": int(got.sum())})
    return rows


def time_batches(loader, n: int = 5) -> float:
    """Mean seconds per batch over the first ``n`` batches (includes the first-batch warm-up)."""
    t0 = time.perf_counter()
    count = 0
    for count, _ in enumerate(loader, 1):
        if count >= n:
            break
    return (time.perf_counter() - t0) / max(count, 1)


def summarize_alignment(rows: list[dict[str, Any]], iou_min: float, min_ref_px: int = 2000,
                       far_frac: float = 0.001) -> dict[str, Any]:
    """Pass/fail over ``val_alignment_iou`` rows.

    A judged sample fails when IoU < ``iou_min`` *and* more than ``far_frac`` of its area disagrees beyond the quantization tolerance.
    Samples whose reference mask is smaller than ``min_ref_px`` (at imgsz resolution) are reported but not
    judged: at the loader's 4x-downsampled mask resolution a sliver of a few dozen pixels is dominated by
    quantization, so its IoU says nothing about alignment.
    """
    judged = [r for r in rows if r["ref_px"] >= min_ref_px]
    # IoU alone punishes fragmented / thin shapes (long boundary x 1-cell quantization error), so a sample
    # also passes when at most ``far_frac`` (0.1%) of the reference area disagrees by more than one mask cell.
    failed = [r for r in judged if r["iou"] < iou_min and r["far_px"] > far_frac * r["ref_px"]]
    ious = np.array([r["iou"] for r in judged]) if judged else np.array([1.0])
    return {
        "n_checked": len(rows), "n_judged": len(judged), "n_failed": len(failed),
        "iou_min": float(ious.min()), "iou_mean": float(ious.mean()),
        "max_img_diff": max((r["img_mean_abs_diff"] for r in rows), default=0.0),
        "failed": failed, "ok": not failed,
    }


def montage(paths, tile_w: int = 420, cols: int = 3) -> np.ndarray:
    """Tile saved overlay images into one BGR array (keeps notebook outputs small)."""
    tiles = []
    for p in paths:
        im = cv2.imread(str(p))
        s = tile_w / im.shape[1]
        tiles.append(cv2.resize(im, (tile_w, int(im.shape[0] * s)), interpolation=cv2.INTER_AREA))
    th = max(t.shape[0] for t in tiles)
    rows = []
    for r in range(0, len(tiles), cols):
        row = tiles[r:r + cols]
        row += [np.zeros((th, tile_w, 3), np.uint8)] * (cols - len(row))
        rows.append(np.hstack([np.pad(t, ((0, th - t.shape[0]), (0, 0), (0, 0))) for t in row]))
    return np.vstack(rows)
