"""Shared helpers: I/O, boxes, crops, config loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from PIL import Image


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file into a nested dict."""
    with open(path) as f:
        return yaml.safe_load(f)


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (and parents) if needed, then return it as a Path."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_device(prefer: str = "cuda") -> torch.device:
    """Pick CUDA when available and requested, otherwise CPU."""
    if prefer == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def xyxy_to_xywh(box: np.ndarray) -> np.ndarray:
    """Convert an [x1,y1,x2,y2] box to [x,y,w,h]."""
    x1, y1, x2, y2 = box
    return np.array([x1, y1, x2 - x1, y2 - y1], dtype=np.float32)


def clip_box(box: np.ndarray, width: int, height: int) -> np.ndarray:
    """Clamp a box to image bounds and keep at least a 1-pixel size."""
    x1, y1, x2, y2 = box.astype(np.float32)
    x1 = float(np.clip(x1, 0, width - 1))
    y1 = float(np.clip(y1, 0, height - 1))
    x2 = float(np.clip(x2, 0, width - 1))
    y2 = float(np.clip(y2, 0, height - 1))
    if x2 <= x1:
        x2 = min(width - 1, x1 + 1)
    if y2 <= y1:
        y2 = min(height - 1, y1 + 1)
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def expand_box(box: np.ndarray, margin: float, width: int, height: int) -> np.ndarray:
    """Grow a box by a fractional margin on each side, then clip to the image."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    dx, dy = w * margin, h * margin
    return clip_box(np.array([x1 - dx, y1 - dy, x2 + dx, y2 + dy], dtype=np.float32), width, height)


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection-over-union of two [x1,y1,x2,y2] boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return float(inter / (area_a + area_b - inter + 1e-8))


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> list[int]:
    """Greedy non-maximum suppression; returns kept indices in score order."""
    if len(boxes) == 0:
        return []
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        ious = np.array([box_iou(boxes[i], boxes[j]) for j in order[1:]])
        order = order[1:][ious < iou_thresh]
    return keep


def masked_crop(
    rgb: np.ndarray,
    box: np.ndarray,
    mask: np.ndarray | None = None,
    margin: float = 0.05,
    fill: int = 0,
) -> np.ndarray:
    """Crop around a box and optionally zero out background using a mask (for DINOv2)."""
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = expand_box(box, margin, w, h).astype(int)
    crop = rgb[y1:y2, x1:x2].copy()
    if mask is not None:
        m = mask[y1:y2, x1:x2]
        if m.ndim == 3:
            m = m[..., 0]
        crop[m == 0] = fill
    return crop


def box_crop(rgb: np.ndarray, box: np.ndarray, margin: float = 0.1) -> np.ndarray:
    """Crop around a box with margin and keep the full background (for SigLIP)."""
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = expand_box(box, margin, w, h).astype(int)
    return rgb[y1:y2, x1:x2].copy()


def mask_to_box(mask: np.ndarray) -> np.ndarray | None:
    """Tight [x1,y1,x2,y2] box around nonzero mask pixels, or None if empty."""
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float32)


def save_image(path: str | Path, rgb: np.ndarray) -> None:
    """Write an RGB numpy array to disk as an image file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path)


def l2_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1e-8) -> torch.Tensor:
    """L2-normalize a tensor along one dimension (for cosine similarity)."""
    return x / (x.norm(dim=dim, keepdim=True).clamp_min(eps))
