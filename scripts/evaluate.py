"""Evaluate fused detector on HOPE eval scenes (and optional ablations).

Usage:
    .venv/bin/python scripts/evaluate.py
    .venv/bin/python scripts/evaluate.py --ablate
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from zsdet.data.bop import HopeDataset
from zsdet.detector import FrameCache, ZeroShotDetector, build_encoders_from_config
from zsdet.evaluate import evaluate_object
from zsdet.fusion import Calibration, FusionScorer
from zsdet.onboard import ObjectPriors
from zsdet.utils import ensure_dir, get_device, load_config


def run_eval(cfg, ds, detector, calib, obj_ids, scenes, fusion: FusionScorer, label: str):
    """Evaluate one fusion setting over objects/scenes; return per-object rows and means."""
    cache_dir = ROOT / cfg["paths"]["cache_dir"] / "frames"
    priors_dir = ROOT / cfg["paths"]["priors_dir"]
    frames = list(ds.iter_frames(scene_ids=scenes, min_visib=cfg["dataset"]["min_visib"]))
    rows = []
    for oid in obj_ids:
        prior_path = priors_dir / f"obj_{oid:06d}" / "priors.pt"
        if not prior_path.exists():
            print(f"[skip] missing priors for {oid}")
            continue
        priors = ObjectPriors.load(prior_path, device=detector.device)
        gt_per, det_per, score_per, prop_per = [], [], [], []
        for frame in frames:
            key = f"s{frame.scene_id:06d}_i{frame.im_id:06d}"
            path = cache_dir / f"{key}.pt"
            if not path.exists():
                print(f"[skip frame] missing cache {key}; run scripts/precompute.py")
                gt_per.append([inst.bbox_xyxy for inst in frame.instances if inst.obj_id == oid])
                det_per.append([])
                score_per.append([])
                prop_per.append(np.zeros((0, 4), dtype=np.float32))
                continue
            cache = FrameCache.load(path, detector.device)
            gts = [inst.bbox_xyxy for inst in frame.instances if inst.obj_id == oid]
            gt_per.append(gts)
            prop_per.append(cache.boxes)
            if cache.boxes.shape[0] == 0:
                det_per.append([])
                score_per.append([])
                continue
            scores = detector.score_frame(cache, priors)
            boxes_t = torch.from_numpy(cache.boxes).to(detector.device)
            keep_boxes, keep_scores = fusion.select(
                boxes_t, scores, calib, iou_thresh=cfg["fusion"]["nms_iou"]
            )
            det_per.append(list(keep_boxes.cpu().numpy()) if keep_boxes.numel() else [])
            score_per.append(list(keep_scores.cpu().numpy()) if keep_scores.numel() else [])
        res = evaluate_object(gt_per, det_per, score_per, prop_per)
        row = {
            "obj_id": oid,
            "name": ds.names.get(oid, str(oid)),
            "ap50": res.ap50,
            "ap": res.ap,
            "proposal_recall50": res.proposal_recall50,
            "n_gt": res.n_gt,
            "n_det": res.n_det,
            "setting": label,
        }
        rows.append(row)
        print(
            f"[{label}] obj {oid:02d} {row['name']:<16} "
            f"AP50={res.ap50:.3f} AP={res.ap:.3f} propR={res.proposal_recall50:.3f}"
        )
    if rows:
        mean = {
            "setting": label,
            "mean_ap50": sum(r["ap50"] for r in rows) / len(rows),
            "mean_ap": sum(r["ap"] for r in rows) / len(rows),
            "mean_proposal_recall50": sum(r["proposal_recall50"] for r in rows) / len(rows),
        }
        print(f"[{label}] MEAN AP50={mean['mean_ap50']:.3f} AP={mean['mean_ap']:.3f}")
        return rows, mean
    return rows, {}


def main():
    """CLI: report AP/AP50 (and optional modality ablations) on eval scenes."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/hope.yaml")
    parser.add_argument("--tuned", default="outputs/hope_tuned.yaml")
    parser.add_argument("--ablate", action="store_true")
    parser.add_argument("--obj-ids", type=int, nargs="*", default=None)
    args = parser.parse_args()

    cfg_path = ROOT / args.tuned if (ROOT / args.tuned).exists() else ROOT / args.config
    cfg = load_config(cfg_path)
    device = get_device(cfg.get("device", "cuda"))
    ds = HopeDataset(ROOT / cfg["dataset"]["root"], split=cfg["dataset"]["split"])
    obj_ids = args.obj_ids or ds.object_ids
    scenes = cfg["dataset"]["eval_scenes"]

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
        cache_dir=ROOT / cfg["paths"]["cache_dir"] / "frames",
    )
    calib_path = ROOT / cfg["paths"]["outputs_dir"] / "calibration.pt"
    calib = Calibration.load(calib_path) if calib_path.exists() else None

    out_dir = ensure_dir(ROOT / cfg["paths"]["outputs_dir"])
    all_rows = []
    means = []

    rows, mean = run_eval(cfg, ds, detector, calib, obj_ids, scenes, fusion, "full")
    all_rows.extend(rows)
    means.append(mean)

    if args.ablate:
        for label, (wc, wp, wt) in {
            "cad_only": (1, 0, 0),
            "photo_only": (0, 1, 0),
            "text_only": (0, 0, 1),
            "cad_photo": (1, 1, 0),
            "cad_text": (1, 0, 1),
            "photo_text": (0, 1, 1),
        }.items():
            f = FusionScorer(wc, wp, wt, cfg["fusion"]["threshold"])
            rows, mean = run_eval(cfg, ds, detector, calib, obj_ids, scenes, f, label)
            all_rows.extend(rows)
            means.append(mean)

    (out_dir / "eval_rows.json").write_text(json.dumps(all_rows, indent=2))
    (out_dir / "eval_means.json").write_text(json.dumps(means, indent=2))
    print(f"wrote {out_dir / 'eval_means.json'}")


if __name__ == "__main__":
    main()
