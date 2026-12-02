"""Per-proposal CAD / photo / text similarity scores."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .encoders import cosine_max, cosine_topk_mean


@dataclass
class ScoreBundle:
    """Per-proposal similarity scores for the three modalities (same length tensors)."""

    cad: torch.Tensor
    photo: torch.Tensor
    text: torch.Tensor


def compute_scores(
    dino_query: torch.Tensor,
    siglip_query: torch.Tensor,
    cad_gallery: torch.Tensor,
    photo_gallery: torch.Tensor,
    text_vec: torch.Tensor,
    generic_text_vec: torch.Tensor,
    cad_topk: int = 5,
) -> ScoreBundle:
    """Score each proposal against CAD gallery, photo gallery, and text (minus generic)."""
    cad = cosine_topk_mean(dino_query, cad_gallery, k=cad_topk)
    photo = cosine_max(dino_query, photo_gallery)
    # contrast against a generic prompt to widen the dynamic range
    pos = (siglip_query @ text_vec.T).squeeze(-1)
    neg = (siglip_query @ generic_text_vec.T).squeeze(-1)
    text = pos - neg
    return ScoreBundle(cad=cad, photo=photo, text=text)
