"""Fit label-free calibration and grid-search fusion weights on tune scenes.

Usage:
    .venv/bin/python scripts/calibrate_and_tune.py
    .venv/bin/python scripts/calibrate_and_tune.py --obj-ids 1 --scenes 1
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from zsdet.data.bop import HopeDataset
from zsdet.detector import FrameCache, ZeroShotDetector, build_encoders_from_config
from zsdet.evaluate import evaluate_object
from zsdet.fusion import Calibration, FusionScorer, fit_calibration
from zsdet.onboard import ObjectPriors
from zsdet.utils import ensure_dir, get_device, load_config


def main():
    """CLI: fit label-free calibration and grid-search fusion weights on tune scenes."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/hope.yaml")
    parser.add_argument("--obj-ids", type=int, nargs="*", default=None)
    parser.add_argument("--scenes", type=int, nargs="*", default=None, help="override tune scenes")
    parser.add_argument("--quick", action="store_true", help="smaller weight/threshold grid")
    args = parser.parse_args()

    cfg = load_config(ROOT / args.config)
    device = get_device(cfg.get("device", "cuda"))
    ds = HopeDataset(ROOT / cfg["dataset"]["root"], split=cfg["dataset"]["split"])
    tune_scenes = args.scenes or cfg["dataset"]["tune_scenes"]
    cache_dir = ROOT / cfg["paths"]["cache_dir"] / "frames"
    priors_dir = ROOT / cfg["paths"]["priors_dir"]
    out_dir = ensure_dir(ROOT / cfg["paths"]["outputs_dir"])

    # Scoring-only path: do not load SAM (expects precomputed caches).
    dino, siglip = build_encoders_from_config(cfg, device)
    fusion = FusionScorer(
        cfg["fusion"]["w_cad"], cfg["fusion"]["w_photo"], cfg["fusion"]["w_text"], cfg["fusion"]["threshold"]
    )
    detector = ZeroShotDetector(
        proposer=None,  # type: ignore[arg-type]
        dino=dino,
        siglip=siglip,
        fusion=fusion,
        device=device,
        cad_topk=cfg["scoring"]["cad_topk"],
        cache_dir=cache_dir,
    )

    obj_ids = args.obj_ids or ds.object_ids
    frames = []
    missing = []
    for frame in ds.iter_frames(scene_ids=tune_scenes, min_visib=cfg["dataset"]["min_visib"]):
        key = f"s{frame.scene_id:06d}_i{frame.im_id:06d}"
        if (cache_dir / f"{key}.pt").exists():
            frames.append(frame)
        else:
            missing.append(key)
    if missing:
        print(f"[warn] skipping {len(missing)} uncached frames; run scripts/precompute.py first")
    if not frames:
        raise SystemExit("No cached frames available for calibration.")

    first_prior = None
    for oid in obj_ids:
        p = priors_dir / f"obj_{oid:06d}" / "priors.pt"
        if p.exists():
            first_prior = ObjectPriors.load(p, device=device)
            break
    if first_prior is None:
        raise SystemExit("No priors found. Run scripts/onboard.py first.")

    scores_list = []
    for frame in frames:
        key = f"s{frame.scene_id:06d}_i{frame.im_id:06d}"
        cache = FrameCache.load(cache_dir / f"{key}.pt", device)
        if cache.boxes.shape[0] == 0:
            continue
        scores_list.append(detector.score_frame(cache, first_prior))

    calib = fit_calibration(scores_list)
    calib_path = out_dir / "calibration.pt"
    calib.save(calib_path)
    print(f"saved {calib_path}: median={calib.median} mad={calib.mad}")

    if args.quick:
        weight_grid = [0.0, 1.0]
        thr_grid = [1.0, 2.0, 3.0]
    else:
        weight_grid = [0.0, 0.5, 1.0, 1.5]
        thr_grid = [1.0, 1.5, 2.0, 2.5, 3.0]

    best = None
    for w_cad, w_photo, w_text, thr in itertools.product(weight_grid, weight_grid, weight_grid, thr_grid):
        if w_cad == 0 and w_photo == 0 and w_text == 0:
            continue
        scorer = FusionScorer(w_cad, w_photo, w_text, thr)
        aps = []
        for oid in obj_ids:
            prior_path = priors_dir / f"obj_{oid:06d}" / "priors.pt"
            if not prior_path.exists():
                continue
            priors = ObjectPriors.load(prior_path, device=device)
            gt_per, det_per, score_per = [], [], []
            for frame in frames:
                key = f"s{frame.scene_id:06d}_i{frame.im_id:06d}"
                cache = FrameCache.load(cache_dir / f"{key}.pt", device)
                gts = [inst.bbox_xyxy for inst in frame.instances if inst.obj_id == oid]
                gt_per.append(gts)
                if cache.boxes.shape[0] == 0:
                    det_per.append([])
                    score_per.append([])
                    continue
                scores = detector.score_frame(cache, priors)
                boxes_t = torch.from_numpy(cache.boxes).to(device)
                keep_boxes, keep_scores = scorer.select(
                    boxes_t, scores, calib, iou_thresh=cfg["fusion"]["nms_iou"]
                )
                det_per.append(list(keep_boxes.cpu().numpy()) if keep_boxes.numel() else [])
                score_per.append(list(keep_scores.cpu().numpy()) if keep_scores.numel() else [])
            res = evaluate_object(gt_per, det_per, score_per)
            aps.append(res.ap50)
        mean_ap = float(sum(aps) / max(len(aps), 1))
        cand = {
            "w_cad": w_cad,
            "w_photo": w_photo,
            "w_text": w_text,
            "threshold": thr,
            "mean_ap50": mean_ap,
        }
        if best is None or mean_ap > best["mean_ap50"]:
            best = cand
            print(f"new best {best}")

    (out_dir / "best_fusion.json").write_text(json.dumps(best, indent=2))
    tuned = dict(cfg)
    tuned["fusion"] = dict(cfg["fusion"])
    tuned["fusion"].update({k: best[k] for k in ("w_cad", "w_photo", "w_text", "threshold")})
    with open(out_dir / "hope_tuned.yaml", "w") as f:
        yaml.safe_dump(tuned, f, sort_keys=False)
    print(f"wrote {out_dir / 'best_fusion.json'}")


if __name__ == "__main__":
    main()
