"""Build and save offline priors for one object (CAD gallery + photo gallery + text)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .encoders import DinoEncoder, SiglipEncoder
from .render import render_cad_views
from .utils import ensure_dir, mask_to_box, masked_crop


@dataclass
class ObjectPriors:
    """Cached offline priors: DINOv2 galleries for CAD/photos plus SigLIP text vectors."""

    obj_id: int | None
    name: str
    text: str
    cad_gallery: torch.Tensor
    photo_gallery: torch.Tensor
    text_vec: torch.Tensor
    generic_text_vec: torch.Tensor
    meta: dict

    def save(self, out_dir: str | Path) -> Path:
        """Save priors.pt (CPU tensors) and a small meta.json next to it."""
        out_dir = ensure_dir(out_dir)
        torch.save(
            {
                "obj_id": self.obj_id,
                "name": self.name,
                "text": self.text,
                "cad_gallery": self.cad_gallery.cpu(),
                "photo_gallery": self.photo_gallery.cpu(),
                "text_vec": self.text_vec.cpu(),
                "generic_text_vec": self.generic_text_vec.cpu(),
                "meta": self.meta,
            },
            out_dir / "priors.pt",
        )
        (out_dir / "meta.json").write_text(json.dumps(self.meta, indent=2))
        return out_dir / "priors.pt"

    @staticmethod
    def load(path: str | Path, device: torch.device | None = None) -> "ObjectPriors":
        """Load priors from a directory or priors.pt path onto the requested device."""
        path = Path(path)
        if path.is_dir():
            path = path / "priors.pt"
        data = torch.load(path, map_location=device or "cpu", weights_only=False)
        return ObjectPriors(
            obj_id=data["obj_id"],
            name=data["name"],
            text=data["text"],
            cad_gallery=data["cad_gallery"],
            photo_gallery=data["photo_gallery"],
            text_vec=data["text_vec"],
            generic_text_vec=data["generic_text_vec"],
            meta=data.get("meta", {}),
        )


def _masked_photo_crops(
    photos: list[tuple[np.ndarray, np.ndarray]],
) -> list[np.ndarray]:
    """Turn reference (rgb, mask) pairs into background-removed crops for DINOv2."""
    crops = []
    for rgb, mask in photos:
        box = mask_to_box(mask)
        if box is None:
            continue
        crops.append(masked_crop(rgb, box, mask, margin=0.05, fill=0))
    return crops


def _masked_render_crops(render_paths: list[Path]) -> list[np.ndarray]:
    """Turn CAD render PNGs (+ sibling masks) into background-removed crops."""
    crops = []
    for rgb_path in render_paths:
        mask_path = rgb_path.with_name(rgb_path.stem + "_mask.png")
        rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
        if mask_path.exists():
            mask = np.asarray(Image.open(mask_path).convert("L"))
            box = mask_to_box(mask)
            if box is None:
                continue
            crops.append(masked_crop(rgb, box, mask, margin=0.02, fill=0))
        else:
            crops.append(rgb)
    return crops


def build_object_priors(
    *,
    name: str,
    text: str,
    cad_path: str | Path,
    dino: DinoEncoder,
    siglip: SiglipEncoder,
    out_dir: str | Path,
    photos: list[tuple[np.ndarray, np.ndarray]] | None = None,
    photo_paths: list[Path] | None = None,
    texture_path: str | Path | None = None,
    obj_id: int | None = None,
    n_views: int = 42,
    grey_cad: bool = False,
    generic_text: str = "a photo of an object",
    max_photos: int | None = 5,
) -> ObjectPriors:
    """Render CAD, embed CAD+photos with DINOv2, embed text with SigLIP, and save priors."""
    out_dir = ensure_dir(out_dir)
    render_dir = ensure_dir(out_dir / "renders")

    render_paths = render_cad_views(
        cad_path=cad_path,
        out_dir=render_dir,
        n_views=n_views,
        grey=grey_cad,
        texture_path=texture_path,
    )
    cad_crops = _masked_render_crops(render_paths)

    if photos is None:
        photos = []
        if photo_paths:
            # expect sibling masks named *_mask.png or same stem in masks/
            for p in photo_paths:
                rgb = np.asarray(Image.open(p).convert("RGB"))
                mask_p = p.with_name(p.stem + "_mask.png")
                if mask_p.exists():
                    mask = np.asarray(Image.open(mask_p).convert("L"))
                else:
                    mask = np.ones(rgb.shape[:2], dtype=np.uint8) * 255
                photos.append((rgb, mask))
    if max_photos is not None and len(photos) > max_photos:
        photos = photos[:max_photos]

    photo_crops = _masked_photo_crops(photos)
    cad_gallery = dino.embed_images(cad_crops)
    photo_gallery = dino.embed_images(photo_crops) if photo_crops else torch.empty(
        0, cad_gallery.shape[1], device=cad_gallery.device
    )
    text_vecs = siglip.embed_texts([text, generic_text])

    priors = ObjectPriors(
        obj_id=obj_id,
        name=name,
        text=text,
        cad_gallery=cad_gallery,
        photo_gallery=photo_gallery,
        text_vec=text_vecs[0:1],
        generic_text_vec=text_vecs[1:2],
        meta={
            "obj_id": obj_id,
            "name": name,
            "text": text,
            "n_cad": int(cad_gallery.shape[0]),
            "n_photo": int(photo_gallery.shape[0]),
            "n_views": n_views,
            "grey_cad": grey_cad,
            "cad_path": str(cad_path),
        },
    )
    priors.save(out_dir)
    return priors
