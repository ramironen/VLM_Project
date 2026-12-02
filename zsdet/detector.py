"""Online detector: proposals -> dual embeddings -> fused scores -> boxes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .encoders import DinoEncoder, SiglipEncoder
from .fusion import Calibration, FusionScorer
from .onboard import ObjectPriors
from .proposals import SamProposer
from .scores import ScoreBundle, compute_scores
from .utils import box_crop, ensure_dir, masked_crop


@dataclass
class Detection:
    """One final detection after fusion/threshold/NMS, with per-modality debug scores."""

    box_xyxy: np.ndarray
    score: float
    cad_score: float
    photo_score: float
    text_score: float


@dataclass
class FrameCache:
    """Cached proposals and crop embeddings for one frame (avoids re-running SAM/encoders)."""

    boxes: np.ndarray
    masks: list[np.ndarray]
    proposal_scores: np.ndarray
    dino: torch.Tensor
    siglip: torch.Tensor

    def save(self, path: Path) -> None:
        """Persist this frame cache to disk (embeddings stored on CPU)."""
        torch.save(
            {
                "boxes": self.boxes,
                "masks": self.masks,
                "proposal_scores": self.proposal_scores,
                "dino": self.dino.cpu(),
                "siglip": self.siglip.cpu(),
            },
            path,
        )

    @staticmethod
    def load(path: Path, device: torch.device) -> "FrameCache":
        """Load a frame cache and move embeddings to the requested device."""
        data = torch.load(path, map_location=device, weights_only=False)
        return FrameCache(
            boxes=data["boxes"],
            masks=data["masks"],
            proposal_scores=data["proposal_scores"],
            dino=data["dino"].to(device),
            siglip=data["siglip"].to(device),
        )


class ZeroShotDetector:
    """Stage-1 online detector: propose, embed, score against priors, fuse, NMS."""

    def __init__(
        self,
        proposer: SamProposer,
        dino: DinoEncoder,
        siglip: SiglipEncoder,
        fusion: FusionScorer,
        device: torch.device,
        cad_topk: int = 5,
        cache_dir: str | Path | None = None,
    ):
        """Wire models and optional on-disk frame-cache directory."""
        self.proposer = proposer
        self.dino = dino
        self.siglip = siglip
        self.fusion = fusion
        self.device = device
        self.cad_topk = cad_topk
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            ensure_dir(self.cache_dir)

    def _cache_path(self, key: str) -> Path:
        """Path for one frame's cache file under cache_dir."""
        assert self.cache_dir is not None
        return self.cache_dir / f"{key}.pt"

    def precompute_frame(self, rgb: np.ndarray, key: str | None = None) -> FrameCache:
        """Run SAM + encoders for one frame, or reload from cache if key exists."""
        if key and self.cache_dir:
            path = self._cache_path(key)
            if path.exists():
                return FrameCache.load(path, self.device)

        proposals = self.proposer.propose(rgb)
        boxes = np.array([p.box_xyxy for p in proposals], dtype=np.float32) if proposals else np.zeros((0, 4), np.float32)
        masks = [p.mask for p in proposals]
        prop_scores = np.array([p.score for p in proposals], dtype=np.float32) if proposals else np.zeros((0,), np.float32)

        dino_crops = [masked_crop(rgb, p.box_xyxy, p.mask, margin=0.05, fill=0) for p in proposals]
        sig_crops = [box_crop(rgb, p.box_xyxy, margin=0.1) for p in proposals]
        dino_feats = self.dino.embed_images(dino_crops)
        sig_feats = self.siglip.embed_images(sig_crops)

        cache = FrameCache(
            boxes=boxes,
            masks=masks,
            proposal_scores=prop_scores,
            dino=dino_feats,
            siglip=sig_feats,
        )
        if key and self.cache_dir:
            cache.save(self._cache_path(key))
        return cache

    def score_frame(self, cache: FrameCache, priors: ObjectPriors) -> ScoreBundle:
        """Compute CAD/photo/text scores for every cached proposal against one object's priors."""
        return compute_scores(
            dino_query=cache.dino,
            siglip_query=cache.siglip,
            cad_gallery=priors.cad_gallery.to(self.device),
            photo_gallery=priors.photo_gallery.to(self.device),
            text_vec=priors.text_vec.to(self.device),
            generic_text_vec=priors.generic_text_vec.to(self.device),
            cad_topk=self.cad_topk,
        )

    def detect(
        self,
        rgb: np.ndarray,
        priors: ObjectPriors,
        calib: Calibration | None = None,
        key: str | None = None,
        iou_thresh: float = 0.5,
    ) -> list[Detection]:
        """Full online path: cache/propose → score → fuse → threshold/NMS → Detection list."""
        cache = self.precompute_frame(rgb, key=key)
        if cache.boxes.shape[0] == 0:
            return []
        scores = self.score_frame(cache, priors)
        boxes_t = torch.from_numpy(cache.boxes).to(self.device)
        keep_boxes, keep_scores = self.fusion.select(boxes_t, scores, calib, iou_thresh=iou_thresh)
        if keep_boxes.numel() == 0:
            return []

        # map back modality scores for debugging
        fused_all = self.fusion(scores, calib)
        dets: list[Detection] = []
        for box, score in zip(keep_boxes.cpu().numpy(), keep_scores.cpu().numpy()):
            # find nearest original proposal index
            ious = _ious_to_all(box, cache.boxes)
            idx = int(np.argmax(ious))
            dets.append(
                Detection(
                    box_xyxy=box.astype(np.float32),
                    score=float(score),
                    cad_score=float(scores.cad[idx].cpu()),
                    photo_score=float(scores.photo[idx].cpu()),
                    text_score=float(scores.text[idx].cpu()),
                )
            )
        # silence unused
        _ = fused_all
        return dets


def _ious_to_all(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """IoU of one box against every box in an (N,4) array."""
    from .utils import box_iou

    return np.array([box_iou(box, b) for b in boxes], dtype=np.float32)


def build_encoders_from_config(cfg: dict, device: torch.device) -> tuple[DinoEncoder, SiglipEncoder]:
    """Construct frozen DINOv2 and SigLIP encoders from config (no SAM)."""
    m = cfg["models"]
    return DinoEncoder(m["dino"], device), SiglipEncoder(m["siglip"], device)


def build_proposer_from_config(cfg: dict, device: torch.device) -> SamProposer:
    """Construct the SAM automatic-mask proposer from config."""
    m = cfg["models"]
    p = cfg.get("proposals", {})
    return SamProposer(
        checkpoint=m["sam_checkpoint"],
        model_type=m.get("sam_type", "vit_b"),
        device=device,
        points_per_side=int(p.get("points_per_side", 16)),
        pred_iou_thresh=float(p.get("pred_iou_thresh", 0.7)),
        stability_score_thresh=float(p.get("stability_score_thresh", 0.85)),
        min_mask_region_area=int(p.get("min_mask_region_area", 100)),
        box_nms_thresh=float(p.get("box_nms_thresh", 0.7)),
    )


def build_models_from_config(
    cfg: dict, device: torch.device, with_sam: bool = True
) -> tuple[SamProposer | None, DinoEncoder, SiglipEncoder, FusionScorer]:
    """Build optional SAM + encoders + FusionScorer from a hope.yaml-style config."""
    f = cfg.get("fusion", {})
    dino, siglip = build_encoders_from_config(cfg, device)
    proposer = build_proposer_from_config(cfg, device) if with_sam else None
    fusion = FusionScorer(
        w_cad=float(f.get("w_cad", 1.0)),
        w_photo=float(f.get("w_photo", 1.0)),
        w_text=float(f.get("w_text", 0.5)),
        threshold=float(f.get("threshold", 2.0)),
    )
    return proposer, dino, siglip, fusion
