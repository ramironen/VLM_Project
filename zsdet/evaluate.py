"""Detection metrics: proposal recall and COCO-style AP / AP50."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .utils import box_iou


@dataclass
class EvalResult:
    """Summary metrics for one object over a set of images."""

    ap50: float
    ap: float
    proposal_recall50: float
    n_gt: int
    n_det: int


def proposal_recall(
    gt_boxes: list[np.ndarray],
    proposal_boxes: np.ndarray,
    iou_thresh: float = 0.5,
) -> float:
    """Fraction of GT boxes that have at least one proposal above the IoU threshold."""
    if not gt_boxes:
        return 1.0
    if proposal_boxes.size == 0:
        return 0.0
    hits = 0
    for gt in gt_boxes:
        ious = [box_iou(gt, proposal_boxes[i]) for i in range(len(proposal_boxes))]
        if max(ious) >= iou_thresh:
            hits += 1
    return hits / len(gt_boxes)


def average_precision(
    gt_boxes: list[np.ndarray],
    det_boxes: list[np.ndarray],
    det_scores: list[float],
    iou_thresh: float = 0.5,
) -> float:
    """VOC-style average precision at one IoU threshold for a single object class."""
    if not gt_boxes:
        return 1.0 if not det_boxes else 0.0
    if not det_boxes:
        return 0.0

    order = np.argsort(-np.asarray(det_scores))
    det_boxes = [det_boxes[i] for i in order]
    matched = [False] * len(gt_boxes)
    tps, fps = [], []
    for det in det_boxes:
        ious = [box_iou(det, gt) for gt in gt_boxes]
        j = int(np.argmax(ious))
        if ious[j] >= iou_thresh and not matched[j]:
            matched[j] = True
            tps.append(1)
            fps.append(0)
        else:
            tps.append(0)
            fps.append(1)
    tps = np.cumsum(tps)
    fps = np.cumsum(fps)
    recalls = tps / len(gt_boxes)
    precisions = tps / np.maximum(tps + fps, 1e-8)
    # VOC-style AP (all points)
    mrec = np.concatenate([[0.0], recalls, [1.0]])
    mpre = np.concatenate([[0.0], precisions, [0.0]])
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def coco_ap(
    gt_boxes: list[np.ndarray],
    det_boxes: list[np.ndarray],
    det_scores: list[float],
) -> float:
    """Mean AP over IoU thresholds 0.50:0.05:0.95 (COCO-style)."""
    thrs = np.arange(0.5, 1.0, 0.05)
    return float(np.mean([average_precision(gt_boxes, det_boxes, det_scores, t) for t in thrs]))


def evaluate_object(
    gt_boxes_per_image: list[list[np.ndarray]],
    det_boxes_per_image: list[list[np.ndarray]],
    det_scores_per_image: list[list[float]],
    proposal_boxes_per_image: list[np.ndarray] | None = None,
) -> EvalResult:
    """Aggregate AP50/AP and optional proposal recall for one object across images."""
    # flatten for AP across images of one object
    gt_all, det_all, score_all = [], [], []
    for gts, dets, scores in zip(gt_boxes_per_image, det_boxes_per_image, det_scores_per_image):
        gt_all.extend(gts)
        det_all.extend(dets)
        score_all.extend(scores)

    # Approximate multi-image AP by concatenating; good enough for small HOPE val.
    ap50 = average_precision(gt_all, det_all, score_all, 0.5)
    ap = coco_ap(gt_all, det_all, score_all)

    if proposal_boxes_per_image is None:
        prop_rec = float("nan")
    else:
        recs = [
            proposal_recall(gts, props)
            for gts, props in zip(gt_boxes_per_image, proposal_boxes_per_image)
        ]
        prop_rec = float(np.mean(recs)) if recs else 1.0

    return EvalResult(
        ap50=ap50,
        ap=ap,
        proposal_recall50=prop_rec,
        n_gt=len(gt_all),
        n_det=len(det_all),
    )
