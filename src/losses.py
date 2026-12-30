"""BCE + Dice + Boundary mask loss for YOLO11-seg.

Ultralytics trains the instance masks with BCE only. `use_mask_loss(dice, boundary, bce)` replaces that one method
so each matched mask costs `bce * BCE + dice * Dice + boundary * Boundary`, all measured inside the ground-truth box. Box, class and DFL losses
are untouched, and nothing custom is saved in best.pt, so the weights load without this file.

Written against ultralytics 8.4 (`v8SegmentationLoss.calculate_segmentation_loss`).
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics.utils.loss import v8SegmentationLoss
from ultralytics.utils.ops import crop_mask, xyxy2xywh


def dice_loss(logits: torch.Tensor, gt: torch.Tensor, region: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    """Dice loss of each mask (N, H, W), counting only pixels where `region` is 1. Returns shape (N,)."""
    prob = logits.float().sigmoid() * region     # float32: half precision overflows when summing pixels
    gt = gt * region
    inter = (prob * gt).sum(dim=(1, 2))
    total = prob.sum(dim=(1, 2)) + gt.sum(dim=(1, 2))
    return 1.0 - (2.0 * inter + smooth) / (total + smooth)


def edge_distance(gt: torch.Tensor) -> torch.Tensor:
    """For each mask (N, H, W): every pixel's distance (in pixels) to the true road edge."""
    maps = []
    for m in gt.cpu().numpy().astype(np.uint8):
        if m.min() == m.max():                  # all road or all background: there is no edge
            maps.append(np.ones(m.shape, np.float32))
            continue
        maps.append(cv2.distanceTransform(m, cv2.DIST_L2, 5) + cv2.distanceTransform(1 - m, cv2.DIST_L2, 5))
    return torch.from_numpy(np.stack(maps)).to(gt.device)


def boundary_loss(logits: torch.Tensor, gt: torch.Tensor, dist: torch.Tensor, region: torch.Tensor) -> torch.Tensor:
    """Boundary loss (Kervadec et al., 2019): a wrong pixel costs more the farther it is from the true edge.

    Divided by the total distance inside `region`, so each mask's value is 0 (perfect) to 1. Returns shape (N,).
    """
    dist = dist * region
    error = (logits.float().sigmoid() - gt).abs()
    return (error * dist).sum(dim=(1, 2)) / dist.sum(dim=(1, 2)).clamp(min=1.0)


def use_mask_loss(dice_weight: float = 0.0, boundary_weight: float = 0.0, bce_weight: float = 1.0) -> None:
    """Make every YOLO11-seg model in this process train its masks with the weighted sum of BCE, Dice and Boundary."""

    def calculate_segmentation_loss(self, fg_mask, masks, target_gt_idx, target_bboxes, batch_idx, proto,
                                    pred_masks, imgsz):
        _, _, mask_h, mask_w = proto.shape
        boxes = target_bboxes / imgsz[[1, 0, 1, 0]]                  # 0-1
        areas = xyxy2xywh(boxes)[..., 2:].prod(-1)                   # box area, 0-1
        boxes = boxes * boxes.new_tensor([mask_w, mask_h, mask_w, mask_h])   # mask pixels

        loss = proto.new_zeros(())
        for i in range(fg_mask.shape[0]):                            # one image at a time
            fg = fg_mask[i]
            if not fg.any():
                continue
            obj = target_gt_idx[i][fg]                               # object of each matched anchor
            if self.overlap:                                         # masks: (B, H, W), pixel value = object + 1
                gt = (masks[i] == (obj + 1).view(-1, 1, 1)).float()
            else:                                                    # masks: (all objects, H, W)
                gt = masks[batch_idx.view(-1) == i][obj]
            logits = torch.einsum("nc,chw->nhw", pred_masks[i][fg], proto[i])
            box = boxes[i][fg]

            bce = F.binary_cross_entropy_with_logits(logits, gt, reduction="none")
            bce = crop_mask(bce, box).mean(dim=(1, 2)) / areas[i][fg]   # same as Ultralytics
            region = crop_mask(torch.ones_like(gt), box)
            total = bce_weight * bce
            if dice_weight:
                total = total + dice_weight * dice_loss(logits, gt, region)
            if boundary_weight:
                ids, which = obj.unique(return_inverse=True)         # many anchors share one object
                first = torch.stack([(which == k).nonzero()[0, 0] for k in range(len(ids))])
                dist = edge_distance(gt[first])[which]
                total = total + boundary_weight * boundary_loss(logits, gt, dist, region)
            loss = loss + total.sum()

        return loss / fg_mask.sum()

    v8SegmentationLoss.calculate_segmentation_loss = calculate_segmentation_loss
