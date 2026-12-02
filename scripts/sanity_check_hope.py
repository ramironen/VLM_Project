"""Draw GT boxes/masks for a few HOPE validation frames.

Usage:
    .venv/bin/python scripts/sanity_check_hope.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from zsdet.data.bop import HopeDataset
from zsdet.utils import ensure_dir, load_config


def main():
    """CLI: draw GT boxes/masks and one onboarding crop to verify the HOPE loader."""
    cfg = load_config(ROOT / "configs/hope.yaml")
    ds = HopeDataset(ROOT / cfg["dataset"]["root"], split=cfg["dataset"]["split"])
    out = ensure_dir(ROOT / cfg["paths"]["outputs_dir"] / "sanity")
    print(f"objects: {ds.object_ids}")
    print(f"names sample: {dict(list(ds.names.items())[:5])}")
    print(f"scenes: {ds.scene_ids()}")

    for i, frame in enumerate(ds.iter_frames(scene_ids=[1], min_visib=cfg["dataset"]["min_visib"])):
        if i >= 2:
            break
        rgb = frame.load_rgb()
        canvas = Image.fromarray(rgb)
        draw = ImageDraw.Draw(canvas)
        for inst in frame.instances:
            x1, y1, x2, y2 = inst.bbox_xyxy.tolist()
            name = ds.names.get(inst.obj_id, str(inst.obj_id))
            draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=3)
            draw.text((x1, max(0, y1 - 12)), f"{inst.obj_id}:{name}", fill=(0, 255, 0))
            if inst.mask_path and inst.mask_path.exists():
                mask = np.asarray(Image.open(inst.mask_path).convert("L")) > 0
                overlay = np.array(canvas)
                overlay[mask] = (0.6 * overlay[mask] + 0.4 * np.array([255, 0, 0])).astype(np.uint8)
                canvas = Image.fromarray(overlay)
                draw = ImageDraw.Draw(canvas)
        path = out / f"scene{frame.scene_id:06d}_im{frame.im_id:06d}.png"
        canvas.save(path)
        print(f"wrote {path} ({len(frame.instances)} instances)")

    # also dump one onboarding photo
    photos = ds.load_onboarding_photos(1, max_photos=1)
    if photos:
        rgb, mask = photos[0]
        vis = rgb.copy()
        vis[mask == 0] = 0
        Image.fromarray(vis).save(out / "onboarding_obj000001.png")
        print(f"wrote {out / 'onboarding_obj000001.png'}")


if __name__ == "__main__":
    main()
