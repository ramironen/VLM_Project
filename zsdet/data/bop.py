"""BOP-format loaders for the HOPE dataset (and a thin generic object layout)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image


@dataclass
class Instance:
    """One ground-truth object occurrence in a frame (id, box, visibility, mask)."""

    obj_id: int
    bbox_xyxy: np.ndarray  # float32 [x1, y1, x2, y2]
    visib_fract: float
    mask_path: Path | None = None


@dataclass
class Frame:
    """One RGB validation/test image plus its visible GT instances."""

    scene_id: int
    im_id: int
    rgb_path: Path
    instances: list[Instance]
    width: int
    height: int

    def load_rgb(self) -> np.ndarray:
        """Load the frame RGB image as an HxWx3 uint8 array."""
        return np.asarray(Image.open(self.rgb_path).convert("RGB"))


@dataclass
class ObjectPriorsPaths:
    """Filesystem paths and text for one object's offline priors (CAD + photos + text)."""

    obj_id: int
    name: str
    cad_path: Path
    texture_path: Path | None
    photo_dirs: list[Path]
    text: str


class HopeDataset:
    """Read HOPE CAD models, onboarding photos, and validation frames in BOP layout."""

    def __init__(self, root: str | Path, split: str = "val"):
        """Open a HOPE root folder and cache camera size, model info, and object names."""
        self.root = Path(root)
        self.split = split
        self.split_dir = self.root / split
        if not self.split_dir.is_dir():
            raise FileNotFoundError(f"Missing split directory: {self.split_dir}")

        camera = json.loads((self.root / "camera.json").read_text())
        self.width = int(camera["width"])
        self.height = int(camera["height"])
        self.models_info = json.loads((self.root / "models" / "models_info.json").read_text())
        self.names = _load_object_names(self.root / "dataset_info.md")

    @property
    def object_ids(self) -> list[int]:
        """Sorted list of the 28 HOPE object ids."""
        return sorted(int(k) for k in self.models_info.keys())

    def scene_ids(self) -> list[int]:
        """Sorted scene folder ids under the active split (e.g. val)."""
        return sorted(int(p.name) for p in self.split_dir.iterdir() if p.is_dir())

    def model_path(self, obj_id: int) -> Path:
        """Path to the textured CAD mesh (.ply) for one object."""
        return self.root / "models" / f"obj_{obj_id:06d}.ply"

    def texture_path(self, obj_id: int) -> Path | None:
        """Path to the CAD texture PNG if it exists, else None."""
        path = self.root / "models" / f"obj_{obj_id:06d}.png"
        return path if path.exists() else None

    def onboarding_dirs(self, obj_id: int) -> list[Path]:
        """Folders of clean reference photos for one object (up/down views)."""
        dirs = []
        for view in ("up", "down"):
            path = self.root / "onboarding_static" / f"obj_{obj_id:06d}_{view}"
            if path.is_dir():
                dirs.append(path)
        return dirs

    def object_priors(self, obj_id: int, text: str | None = None) -> ObjectPriorsPaths:
        """Bundle CAD/photo paths and a text description for onboarding one object."""
        name = self.names.get(obj_id, f"object_{obj_id}")
        return ObjectPriorsPaths(
            obj_id=obj_id,
            name=name,
            cad_path=self.model_path(obj_id),
            texture_path=self.texture_path(obj_id),
            photo_dirs=self.onboarding_dirs(obj_id),
            text=text if text is not None else _default_text(name),
        )

    def iter_frames(
        self,
        scene_ids: list[int] | None = None,
        min_visib: float = 0.1,
    ) -> Iterator[Frame]:
        """Yield frames (optionally limited to scene ids), dropping low-visibility GTs."""
        scenes = scene_ids if scene_ids is not None else self.scene_ids()
        for scene_id in scenes:
            yield from self._iter_scene_frames(scene_id, min_visib=min_visib)

    def _iter_scene_frames(self, scene_id: int, min_visib: float) -> Iterator[Frame]:
        """Parse one scene's BOP JSON files into Frame objects."""
        scene_dir = self.split_dir / f"{scene_id:06d}"
        gt = json.loads((scene_dir / "scene_gt.json").read_text())
        gt_info = json.loads((scene_dir / "scene_gt_info.json").read_text())
        rgb_dir = scene_dir / "rgb"
        mask_dir = scene_dir / "mask_visib"

        for im_key in sorted(gt.keys(), key=lambda x: int(x)):
            im_id = int(im_key)
            rgb_path = rgb_dir / f"{im_id:06d}.png"
            if not rgb_path.exists():
                rgb_path = rgb_dir / f"{im_id:06d}.jpg"
            instances: list[Instance] = []
            for inst_idx, (ann, info) in enumerate(zip(gt[im_key], gt_info[im_key])):
                visib = float(info.get("visib_fract", 1.0))
                if visib < min_visib:
                    continue
                x, y, w, h = info["bbox_visib"]
                if w <= 1 or h <= 1:
                    continue
                mask_path = mask_dir / f"{im_id:06d}_{inst_idx:06d}.png"
                instances.append(
                    Instance(
                        obj_id=int(ann["obj_id"]),
                        bbox_xyxy=np.array([x, y, x + w, y + h], dtype=np.float32),
                        visib_fract=visib,
                        mask_path=mask_path if mask_path.exists() else None,
                    )
                )
            yield Frame(
                scene_id=scene_id,
                im_id=im_id,
                rgb_path=rgb_path,
                instances=instances,
                width=self.width,
                height=self.height,
            )

    def load_onboarding_photos(
        self,
        obj_id: int,
        max_photos: int | None = None,
        seed: int = 0,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Load reference (rgb, mask) pairs for one object, optionally subsampled."""
        pairs: list[tuple[np.ndarray, np.ndarray]] = []
        for photo_dir in self.onboarding_dirs(obj_id):
            rgb_dir = photo_dir / "rgb"
            mask_dir = photo_dir / "mask_visib"
            names = sorted(p.stem for p in rgb_dir.iterdir() if p.suffix.lower() in {".jpg", ".png"})
            for stem in names:
                rgb_path = next(p for p in rgb_dir.glob(f"{stem}.*"))
                mask_candidates = list(mask_dir.glob(f"{stem}_*.png"))
                if not mask_candidates:
                    mask_candidates = list(mask_dir.glob(f"{stem}.png"))
                if not mask_candidates:
                    continue
                rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
                mask = np.asarray(Image.open(mask_candidates[0]).convert("L"))
                pairs.append((rgb, mask))
        if max_photos is not None and len(pairs) > max_photos:
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(pairs), size=max_photos, replace=False)
            pairs = [pairs[i] for i in sorted(idx)]
        return pairs


def _load_object_names(path: Path) -> dict[int, str]:
    """Parse object-id → canonical name from HOPE dataset_info.md."""
    if not path.exists():
        return {}
    names: dict[int, str] = {}
    in_table = False
    for line in path.read_text().splitlines():
        if "| Object ID |" in line and "Canonical name" in line:
            in_table = True
            continue
        if not in_table:
            continue
        if line.startswith("|") and "---" not in line:
            parts = [p.strip() for p in line.strip("|").split("|")]
            if len(parts) >= 2 and parts[0].isdigit():
                names[int(parts[0])] = parts[1]
        elif names and not line.startswith("|"):
            break
    return names


def _default_text(name: str) -> str:
    """Build a simple SigLIP-style text prompt from a canonical object name."""
    nice = name.replace("&", " and ").replace("_", " ")
    return f"a photo of a toy grocery product called {nice}"
