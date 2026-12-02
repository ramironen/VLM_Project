"""Label-free score calibration and weighted fusion (nn.Module for Stage-2 swap)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .scores import ScoreBundle


@dataclass
class Calibration:
    """Per-modality median/MAD used to put CAD/photo/text scores on a common scale."""

    median: dict[str, float]
    mad: dict[str, float]

    def save(self, path) -> None:
        """Write calibration stats to a .pt file."""
        torch.save({"median": self.median, "mad": self.mad}, path)

    @staticmethod
    def load(path) -> "Calibration":
        """Load calibration stats from a .pt file."""
        data = torch.load(path, map_location="cpu", weights_only=False)
        return Calibration(median=data["median"], mad=data["mad"])


def fit_calibration(scores_list: list[ScoreBundle]) -> Calibration:
    """Fit median/MAD over many proposal scores without needing GT labels."""
    keys = ("cad", "photo", "text")
    stacks = {k: torch.cat([getattr(s, k).detach().cpu().reshape(-1) for s in scores_list]) for k in keys}
    median: dict[str, float] = {}
    mad: dict[str, float] = {}
    for k, v in stacks.items():
        if v.numel() == 0:
            median[k] = 0.0
            mad[k] = 1.0
            continue
        med = float(v.median())
        mad_v = float((v - med).abs().median())
        median[k] = med
        mad[k] = max(mad_v, 1e-3)
    return Calibration(median=median, mad=mad)


def standardize(scores: ScoreBundle, calib: Calibration) -> ScoreBundle:
    """Convert raw modality scores to robust z-scores using calibration stats."""

    def z(name: str, t: torch.Tensor) -> torch.Tensor:
        return (t - calib.median[name]) / calib.mad[name]

    return ScoreBundle(cad=z("cad", scores.cad), photo=z("photo", scores.photo), text=z("text", scores.text))


class FusionScorer(nn.Module):
    """Weighted sum of calibrated modality scores; Stage 2 can replace this module."""

    def __init__(self, w_cad: float = 1.0, w_photo: float = 1.0, w_text: float = 0.5, threshold: float = 2.0):
        """Store fusion weights and the acceptance threshold."""
        super().__init__()
        self.w_cad = float(w_cad)
        self.w_photo = float(w_photo)
        self.w_text = float(w_text)
        self.threshold = float(threshold)

    def forward(self, scores: ScoreBundle, calib: Calibration | None = None) -> torch.Tensor:
        """Return one fused score per proposal (optionally after calibration)."""
        if calib is not None:
            scores = standardize(scores, calib)
        return self.w_cad * scores.cad + self.w_photo * scores.photo + self.w_text * scores.text

    def select(
        self,
        boxes: torch.Tensor,
        scores: ScoreBundle,
        calib: Calibration | None,
        iou_thresh: float = 0.5,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Threshold fused scores and run NMS; return kept boxes and scores."""
        fused = self.forward(scores, calib)
        keep = fused >= self.threshold
        boxes_k = boxes[keep]
        scores_k = fused[keep]
        if boxes_k.numel() == 0:
            return boxes_k, scores_k
        from .utils import nms

        idx = nms(boxes_k.cpu().numpy(), scores_k.cpu().numpy(), iou_thresh)
        idx_t = torch.tensor(idx, device=boxes.device, dtype=torch.long)
        return boxes_k[idx_t], scores_k[idx_t]
