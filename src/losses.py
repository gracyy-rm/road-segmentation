"""BCE + Dice mask loss for YOLO11-seg.

Ultralytics trains the instance masks with BCE only. `use_dice_loss(w)` replaces that one method so each
matched mask costs `BCE + w * Dice`, both measured inside the ground-truth box. Box, class and DFL losses
are untouched, and nothing custom is saved in best.pt, so the weights load without this file.

Written against ultralytics 8.4 (`v8SegmentationLoss.calculate_segmentation_loss`).
"""
from __future__ import annotations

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


def use_dice_loss(weight: float) -> None:
    """Make every YOLO11-seg model in this process train its masks with BCE + weight * Dice."""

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
            dice = dice_loss(logits, gt, crop_mask(torch.ones_like(gt), box))
            loss = loss + (bce + weight * dice).sum()

        return loss / fg_mask.sum()

    v8SegmentationLoss.calculate_segmentation_loss = calculate_segmentation_loss
