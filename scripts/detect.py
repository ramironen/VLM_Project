"""Run detection for a custom onboarded object on an image or folder.

Usage:
    .venv/bin/python scripts/detect.py \\
        --priors cache/priors/bracket --image frame.jpg --out outputs/det.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from zsdet.detector import ZeroShotDetector, build_models_from_config
from zsdet.fusion import Calibration, FusionScorer
from zsdet.onboard import ObjectPriors
from zsdet.utils import ensure_dir, get_device, load_config


def main():
    """CLI: detect a custom onboarded object in one image or a folder of frames."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/hope.yaml")
    parser.add_argument("--priors", required=True)
    parser.add_argument("--image", type=str, default=None)
    parser.add_argument("--frames", type=str, default=None)
    parser.add_argument("--out", type=str, default="outputs/detect")
    args = parser.parse_args()

    cfg_tuned = ROOT / "outputs/hope_tuned.yaml"
    cfg = load_config(cfg_tuned if cfg_tuned.exists() else ROOT / args.config)
    device = get_device(cfg.get("device", "cuda"))
    proposer, dino, siglip, _ = build_models_from_config(cfg, device)
    fusion = FusionScorer(
        cfg["fusion"]["w_cad"], cfg["fusion"]["w_photo"], cfg["fusion"]["w_text"], cfg["fusion"]["threshold"]
    )
    detector = ZeroShotDetector(
        proposer, dino, siglip, fusion, device, cad_topk=cfg["scoring"]["cad_topk"]
    )
    priors = ObjectPriors.load(args.priors, device=device)
    calib_path = ROOT / cfg["paths"]["outputs_dir"] / "calibration.pt"
    calib = Calibration.load(calib_path) if calib_path.exists() else None

    out = ensure_dir(ROOT / args.out)
    images = []
    if args.image:
        images = [Path(args.image)]
    elif args.frames:
        d = Path(args.frames)
        images = sorted(p for p in d.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    else:
        parser.error("provide --image or --frames")

    results = []
    for path in images:
        rgb = np.asarray(Image.open(path).convert("RGB"))
        dets = detector.detect(rgb, priors, calib=calib)
        img = Image.fromarray(rgb)
        draw = ImageDraw.Draw(img)
        for d in dets:
            x1, y1, x2, y2 = d.box_xyxy.tolist()
            draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=3)
            draw.text((x1, max(0, y1 - 12)), f"{d.score:.2f}", fill=(255, 0, 0))
        out_img = out / f"{path.stem}_det.png"
        img.save(out_img)
        results.append(
            {
                "image": str(path),
                "detections": [
                    {
                        "box_xyxy": d.box_xyxy.tolist(),
                        "score": d.score,
                        "cad": d.cad_score,
                        "photo": d.photo_score,
                        "text": d.text_score,
                    }
                    for d in dets
                ],
            }
        )
        print(f"{path.name}: {len(dets)} detections -> {out_img}")
    (out / "detections.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
