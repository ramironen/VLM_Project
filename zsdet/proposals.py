"""Class-agnostic object proposals via Segment Anything (automatic mask generator)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

from .utils import mask_to_box


@dataclass
class Proposal:
    """One candidate region from SAM: box, binary mask, and proposal confidence."""

    box_xyxy: np.ndarray
    mask: np.ndarray  # uint8 HxW {0,1}
    score: float


_SAM_TYPE_FROM_NAME = {
    "vit_b": "vit_b",
    "vit_l": "vit_l",
    "vit_h": "vit_h",
    "sam_vit_b": "vit_b",
    "sam_vit_l": "vit_l",
    "sam_vit_h": "vit_h",
}


class SamProposer:
    """Wrap SamAutomaticMaskGenerator to produce class-agnostic object proposals."""

    def __init__(
        self,
        checkpoint: str | Path,
        model_type: str = "vit_b",
        device: torch.device | str = "cuda",
        points_per_side: int = 16,
        pred_iou_thresh: float = 0.7,
        stability_score_thresh: float = 0.85,
        min_mask_region_area: int = 100,
        box_nms_thresh: float = 0.7,
    ):
        """Load a SAM checkpoint and configure the automatic mask generator."""
        model_type = _SAM_TYPE_FROM_NAME.get(model_type, model_type)
        sam = sam_model_registry[model_type](checkpoint=str(checkpoint))
        sam.to(device=device)
        self.generator = SamAutomaticMaskGenerator(
            model=sam,
            points_per_side=points_per_side,
            pred_iou_thresh=pred_iou_thresh,
            stability_score_thresh=stability_score_thresh,
            min_mask_region_area=min_mask_region_area,
            box_nms_thresh=box_nms_thresh,
        )

    def propose(self, rgb: np.ndarray) -> list[Proposal]:
        """Run SAM on one RGB frame and return proposal boxes/masks/scores."""
        masks = self.generator.generate(rgb)
        proposals: list[Proposal] = []
        for m in masks:
            seg = m["segmentation"].astype(np.uint8)
            box = mask_to_box(seg)
            if box is None:
                continue
            # SAM returns XYWH
            x, y, w, h = m["bbox"]
            box = np.array([x, y, x + w, y + h], dtype=np.float32)
            proposals.append(
                Proposal(
                    box_xyxy=box,
                    mask=seg,
                    score=float(m.get("predicted_iou", m.get("stability_score", 0.0))),
                )
            )
        return proposals
