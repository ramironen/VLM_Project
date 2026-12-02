"""Frozen DINOv2 and SigLIP wrappers."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, AutoProcessor

from .utils import l2_normalize


def _as_feature_tensor(out) -> torch.Tensor:
    """Turn a Tensor or transformers ModelOutput into a 2D feature tensor."""
    if torch.is_tensor(out):
        return out
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    if hasattr(out, "last_hidden_state"):
        return out.last_hidden_state[:, 0]
    raise TypeError(f"Unsupported feature type: {type(out)}")


class DinoEncoder:
    """Frozen DINOv2 image encoder used for CAD/photo appearance matching."""

    def __init__(self, model_id: str, device: torch.device):
        """Load processor + model weights onto the given device."""
        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(device).eval()

    @torch.inference_mode()
    def embed_images(self, images: list[np.ndarray], batch_size: int = 16) -> torch.Tensor:
        """Embed RGB crops into L2-normalized CLS vectors (N, D)."""
        if not images:
            return torch.empty(0, self.model.config.hidden_size, device=self.device)
        feats = []
        for start in range(0, len(images), batch_size):
            batch = [Image.fromarray(im) for im in images[start : start + batch_size]]
            inputs = self.processor(images=batch, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            out = self.model(**inputs)
            # CLS token
            cls = out.last_hidden_state[:, 0]
            feats.append(l2_normalize(cls.float()))
        return torch.cat(feats, dim=0)


class SiglipEncoder:
    """Frozen SigLIP encoder for text–image similarity on proposal crops."""

    def __init__(self, model_id: str, device: torch.device):
        """Load processor + model weights onto the given device."""
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(device).eval()

    @torch.inference_mode()
    def embed_images(self, images: list[np.ndarray], batch_size: int = 16) -> torch.Tensor:
        """Embed RGB crops into L2-normalized SigLIP image features (N, D)."""
        if not images:
            dim = self.model.config.vision_config.hidden_size
            return torch.empty(0, dim, device=self.device)
        feats = []
        for start in range(0, len(images), batch_size):
            batch = [Image.fromarray(im) for im in images[start : start + batch_size]]
            inputs = self.processor(images=batch, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items() if k != "input_ids"}
            out = self.model.get_image_features(**inputs)
            feats.append(l2_normalize(_as_feature_tensor(out).float()))
        return torch.cat(feats, dim=0)

    @torch.inference_mode()
    def embed_texts(self, texts: list[str]) -> torch.Tensor:
        """Embed text prompts into L2-normalized SigLIP text features (T, D)."""
        inputs = self.processor(
            text=texts,
            padding="max_length",
            truncation=True,
            max_length=64,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        out = self.model.get_text_features(**inputs)
        return l2_normalize(_as_feature_tensor(out).float())


def cosine_topk_mean(query: torch.Tensor, gallery: torch.Tensor, k: int = 5) -> torch.Tensor:
    """For each query, mean of the top-k cosine similarities against a gallery."""
    if gallery.numel() == 0:
        return torch.zeros(query.shape[0], device=query.device)
    sims = query @ gallery.T
    k = min(k, sims.shape[1])
    vals, _ = torch.topk(sims, k=k, dim=1)
    return vals.mean(dim=1)


def cosine_max(query: torch.Tensor, gallery: torch.Tensor) -> torch.Tensor:
    """For each query, maximum cosine similarity against a gallery."""
    if gallery.numel() == 0:
        return torch.zeros(query.shape[0], device=query.device)
    return (query @ gallery.T).max(dim=1).values
