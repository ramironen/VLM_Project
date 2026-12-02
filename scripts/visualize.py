"""Visualize detections on HOPE frames or a custom image folder.

Examples:
    .venv/bin/python scripts/visualize.py --obj-id 1 --scene 6
    .venv/bin/python scripts/visualize.py --priors cache/priors/bracket --frames my_frames/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from zsdet.data.bop import HopeDataset
from zsdet.detector import ZeroShotDetector, build_models_from_config
from zsdet.fusion import Calibration, FusionScorer
from zsdet.onboard import ObjectPriors
from zsdet.utils import ensure_dir, get_device, load_config


def draw_dets(rgb, dets, title=""):
    """Draw detection boxes and per-modality scores onto an RGB image."""
    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img)
    for d in dets:
        x1, y1, x2, y2 = d.box_xyxy.tolist()
        draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=3)
        draw.text(
            (x1, max(0, y1 - 12)),
            f"{d.score:.2f} c={d.cad_score:.2f} p={d.photo_score:.2f} t={d.text_score:.2f}",
            fill=(255, 0, 0),
        )
    if title:
        draw.text((5, 5), title, fill=(255, 255, 0))
    return img


def main():
    """CLI: run detection and save overlay images for HOPE or custom frames."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/hope.yaml")
    parser.add_argument("--obj-id", type=int, default=1)
    parser.add_argument("--scene", type=int, default=6)
    parser.add_argument("--priors", type=str, default=None)
    parser.add_argument("--frames", type=str, default=None, help="folder of RGB images")
    args = parser.parse_args()

    cfg_tuned = ROOT / "outputs/hope_tuned.yaml"
    cfg = load_config(cfg_tuned if cfg_tuned.exists() else ROOT / args.config)
    device = get_device(cfg.get("device", "cuda"))
    proposer, dino, siglip, _ = build_models_from_config(cfg, device)
    fusion = FusionScorer(
        cfg["fusion"]["w_cad"], cfg["fusion"]["w_photo"], cfg["fusion"]["w_text"], cfg["fusion"]["threshold"]
    )
    detector = ZeroShotDetector(
        proposer, dino, siglip, fusion, device,
        cad_topk=cfg["scoring"]["cad_topk"],
        cache_dir=ROOT / cfg["paths"]["cache_dir"] / "frames",
    )
    calib_path = ROOT / cfg["paths"]["outputs_dir"] / "calibration.pt"
    calib = Calibration.load(calib_path) if calib_path.exists() else None

    if args.priors:
        priors = ObjectPriors.load(args.priors, device=device)
    else:
        priors = ObjectPriors.load(ROOT / cfg["paths"]["priors_dir"] / f"obj_{args.obj_id:06d}", device=device)

    out = ensure_dir(ROOT / cfg["paths"]["outputs_dir"] / "viz")

    if args.frames:
        frame_dir = Path(args.frames)
        paths = sorted(p for p in frame_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        for p in paths:
            import numpy as np

            rgb = np.asarray(Image.open(p).convert("RGB"))
            dets = detector.detect(rgb, priors, calib=calib, key=None)
            draw_dets(rgb, dets, title=p.name).save(out / f"custom_{p.stem}.png")
            print(f"{p.name}: {len(dets)} dets")
        return

    ds = HopeDataset(ROOT / cfg["dataset"]["root"], split=cfg["dataset"]["split"])
    for frame in ds.iter_frames(scene_ids=[args.scene], min_visib=cfg["dataset"]["min_visib"]):
        key = f"s{frame.scene_id:06d}_i{frame.im_id:06d}"
        rgb = frame.load_rgb()
        dets = detector.detect(rgb, priors, calib=calib, key=key)
        path = out / f"{key}_obj{args.obj_id:06d}.png"
        draw_dets(rgb, dets, title=f"obj {args.obj_id}").save(path)
        print(f"wrote {path} ({len(dets)} dets)")


if __name__ == "__main__":
    main()
