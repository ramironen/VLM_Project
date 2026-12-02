"""Cache SAM proposals + DINOv2/SigLIP crop embeddings for HOPE val frames.

Usage:
    .venv/bin/python scripts/precompute.py --scenes 1 2 3 4 5 6 7 8 9 10
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from zsdet.data.bop import HopeDataset
from zsdet.detector import ZeroShotDetector, build_models_from_config
from zsdet.utils import ensure_dir, get_device, load_config


def main():
    """CLI: cache SAM proposals and DINOv2/SigLIP embeddings for HOPE frames."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/hope.yaml")
    parser.add_argument("--scenes", type=int, nargs="*", default=None)
    args = parser.parse_args()

    cfg = load_config(ROOT / args.config)
    device = get_device(cfg.get("device", "cuda"))
    ds = HopeDataset(ROOT / cfg["dataset"]["root"], split=cfg["dataset"]["split"])
    scenes = args.scenes or ds.scene_ids()

    proposer, dino, siglip, fusion = build_models_from_config(cfg, device)
    cache_dir = ensure_dir(ROOT / cfg["paths"]["cache_dir"] / "frames")
    detector = ZeroShotDetector(
        proposer, dino, siglip, fusion, device,
        cad_topk=cfg["scoring"]["cad_topk"],
        cache_dir=cache_dir,
    )

    n = 0
    for frame in ds.iter_frames(scene_ids=scenes, min_visib=cfg["dataset"]["min_visib"]):
        key = f"s{frame.scene_id:06d}_i{frame.im_id:06d}"
        path = cache_dir / f"{key}.pt"
        if path.exists():
            print(f"[skip] {key}")
            continue
        print(f"[cache] {key} <- {frame.rgb_path}")
        rgb = frame.load_rgb()
        cache = detector.precompute_frame(rgb, key=key)
        print(f"  proposals={len(cache.boxes)}")
        n += 1
    print(f"done, newly cached={n}")


if __name__ == "__main__":
    main()
