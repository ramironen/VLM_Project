"""Step-by-step walkthrough of the ONLINE pipeline on ONE frame, saving one picture per block.

Blocks shown (same code as the real detector, nothing re-implemented):
  1. camera frame in (+ ground truth boxes of the target object)
  2. SAM proposals (masks + boxes)
  3. crops: DINOv2 masked crop and SigLIP box crop for chosen proposals
  4. three RAW scores per proposal (CAD, photo, text) as histograms
  5. CALIBRATED scores (robust z-score per modality)
  6. weighted sum -> fused score, with the threshold
  7. threshold + NMS -> final boxes and confidence

Example:
    .venv/bin/python scripts/walkthrough.py --obj-id 1 --scene 6 --im-id 0
    .venv/bin/python scripts/walkthrough.py --obj-id 11 --scene 7 --im-id 3 --live   # run SAM now
Output: outputs/walkthrough/s<scene>_i<im>_obj<id>/*.png and table.txt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from zsdet.data.bop import HopeDataset
from zsdet.detector import FrameCache, ZeroShotDetector, build_models_from_config
from zsdet.fusion import Calibration, FusionScorer, fit_calibration, standardize
from zsdet.onboard import ObjectPriors
from zsdet.scores import compute_scores
from zsdet.utils import box_crop, box_iou, ensure_dir, get_device, load_config, masked_crop, nms

GREEN, RED, YELLOW, GREY = "#00c853", "#e53935", "#ffb300", "#9e9e9e"


def draw_box(ax, box, color, lw=2, label=None, ls="-"):
    """Draw one [x1,y1,x2,y2] box (and optional label) on a matplotlib axis."""
    x1, y1, x2, y2 = [float(v) for v in box]
    ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=color, lw=lw, ls=ls))
    if label:
        ax.text(x1, max(y1 - 4, 0), label, color=color, fontsize=8, weight="bold",
                bbox=dict(facecolor="black", alpha=0.5, pad=1, lw=0))


def show(rgb, title, size=(11, 7)):
    """Create a figure with the image, axes off, and a title."""
    fig, ax = plt.subplots(figsize=size)
    ax.imshow(rgb)
    ax.set_title(title, fontsize=11)
    ax.axis("off")
    return fig, ax


def get_cache(rgb, key, cfg, device, cache_dir, live):
    """Load the cached proposals/embeddings, or run SAM + DINOv2 + SigLIP now."""
    path = cache_dir / f"{key}.pt"
    if not live and path.exists():
        print(f"[cache] using {path.name} (SAM + encoders were already run offline for this frame)")
        return FrameCache.load(path, device)
    print("[live] running SAM + DINOv2 + SigLIP on this frame ...")
    proposer, dino, siglip, fusion = build_models_from_config(cfg, device)
    det = ZeroShotDetector(proposer, dino, siglip, fusion, device, cad_topk=cfg["scoring"]["cad_topk"],
                           cache_dir=None if live else cache_dir)
    return det.precompute_frame(rgb, key=None if live else key)


def fit_calib_from_tune_scenes(ds, cfg, priors, device, cache_dir):
    """Label-free calibration: median/MAD of raw scores over cached tune-scene proposals."""
    bundles, n_frames = [], 0
    for fr in ds.iter_frames(scene_ids=cfg["dataset"]["tune_scenes"], min_visib=cfg["dataset"]["min_visib"]):
        p = cache_dir / f"s{fr.scene_id:06d}_i{fr.im_id:06d}.pt"
        if not p.exists():
            continue
        c = FrameCache.load(p, device)
        if c.boxes.shape[0] == 0:
            continue
        bundles.append(score(c, priors, cfg, device))
        n_frames += 1
    if not bundles:
        return None, 0
    return fit_calibration(bundles), n_frames


def score(cache, priors, cfg, device):
    """CAD / photo / text raw scores for every proposal (same call as the detector)."""
    return compute_scores(
        dino_query=cache.dino, siglip_query=cache.siglip,
        cad_gallery=priors.cad_gallery.to(device), photo_gallery=priors.photo_gallery.to(device),
        text_vec=priors.text_vec.to(device), generic_text_vec=priors.generic_text_vec.to(device),
        cad_topk=cfg["scoring"]["cad_topk"],
    )


def main():
    """CLI: run one frame and save a picture for each online block."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/hope.yaml")
    ap.add_argument("--obj-id", type=int, default=1, help="target object to look for")
    ap.add_argument("--scene", type=int, default=6)
    ap.add_argument("--im-id", type=int, default=0)
    ap.add_argument("--live", action="store_true", help="run SAM/encoders now instead of using the cache")
    ap.add_argument("--calib", choices=["refit", "saved"], default="refit",
                    help="refit: fit median/MAD now from cached tune scenes (default); saved: outputs/calibration.pt")
    ap.add_argument("--w-cad", type=float, default=None)
    ap.add_argument("--w-photo", type=float, default=None)
    ap.add_argument("--w-text", type=float, default=None)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--n-crops", type=int, default=6)
    ap.add_argument("--device", default=None,
                    help="cpu or cuda (default: config). CPU is enough for cached frames (no --live)")
    args = ap.parse_args()

    tuned = ROOT / "outputs/hope_tuned.yaml"
    cfg = load_config(tuned if tuned.exists() else ROOT / args.config)
    device = get_device(args.device or cfg.get("device", "cuda"))
    cache_dir = ROOT / cfg["paths"]["cache_dir"] / "frames"
    f = cfg["fusion"]
    w_cad = f["w_cad"] if args.w_cad is None else args.w_cad
    w_photo = f["w_photo"] if args.w_photo is None else args.w_photo
    w_text = f["w_text"] if args.w_text is None else args.w_text
    thr = f["threshold"] if args.threshold is None else args.threshold
    nms_iou = f.get("nms_iou", 0.5)
    fusion = FusionScorer(w_cad, w_photo, w_text, thr)

    ds = HopeDataset(ROOT / cfg["dataset"]["root"], split=cfg["dataset"]["split"])
    frame = next((fr for fr in ds.iter_frames(scene_ids=[args.scene], min_visib=cfg["dataset"]["min_visib"])
                  if fr.im_id == args.im_id), None)
    if frame is None:
        raise SystemExit(f"scene {args.scene} image {args.im_id} not found")
    key = f"s{frame.scene_id:06d}_i{frame.im_id:06d}"
    out = ensure_dir(ROOT / cfg["paths"]["outputs_dir"] / "walkthrough" / f"{key}_obj{args.obj_id:06d}")

    priors = ObjectPriors.load(ROOT / cfg["paths"]["priors_dir"] / f"obj_{args.obj_id:06d}", device=device)
    name = priors.name
    gt_target = [i.bbox_xyxy for i in frame.instances if i.obj_id == args.obj_id]
    gt_other = [(i.obj_id, i.bbox_xyxy) for i in frame.instances if i.obj_id != args.obj_id]

    # ---------------------------------------------------------------- 1. input frame
    rgb = frame.load_rgb()
    fig, ax = show(rgb, f"STEP 1 - camera frame in ({key}).  Looking for obj {args.obj_id} ({name}).  "
                        f"Green = ground truth of the target ({len(gt_target)}), white = other objects")
    for oid, b in gt_other:
        draw_box(ax, b, "white", lw=1)
    for b in gt_target:
        draw_box(ax, b, GREEN, lw=3, label=f"GT {name}")
    fig.savefig(out / "01_input.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    # ---------------------------------------------------------------- 2. SAM proposals
    cache = get_cache(rgb, key, cfg, device, cache_dir, args.live)
    boxes = np.asarray(cache.boxes)
    n = len(boxes)
    if n == 0:
        raise SystemExit("SAM produced no proposals for this frame.")
    rng = np.random.default_rng(0)
    overlay = rgb.astype(np.float32).copy()
    for m in cache.masks:
        m = np.asarray(m).astype(bool)  # cached masks are uint8 {0,1}; uint8 indexing would select rows (huge array)
        col = rng.integers(40, 255, 3)
        overlay[m] = 0.45 * overlay[m] + 0.55 * col
    fig, axs = plt.subplots(1, 2, figsize=(18, 7))
    axs[0].imshow(overlay.astype(np.uint8))
    axs[0].set_title(f"STEP 2a - SAM proposals as masks: {n} regions")
    axs[1].imshow(rgb)
    axs[1].set_title("STEP 2b - the same proposals as boxes (SAM does NOT know what the objects are)")
    for b in boxes:
        draw_box(axs[1], b, "#00b0ff", lw=0.8)
    for a in axs:
        a.axis("off")
    fig.savefig(out / "02_sam_proposals.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    # ---------------------------------------------------------------- scores / calibration / fusion
    raw = score(cache, priors, cfg, device)
    if args.calib == "saved" and (ROOT / "outputs/calibration.pt").exists():
        calib, calib_note = Calibration.load(ROOT / "outputs/calibration.pt"), "saved outputs/calibration.pt"
    else:
        calib, nfr = fit_calib_from_tune_scenes(ds, cfg, priors, device, cache_dir)
        calib_note = f"refit now on {nfr} cached tune-scene frames (no labels)"
        if calib is None:
            calib, calib_note = Calibration.load(ROOT / "outputs/calibration.pt"), "saved outputs/calibration.pt (no tune frames cached)"
    z = standardize(raw, calib)
    fused = fusion(raw, calib)

    r = {k: getattr(raw, k).detach().cpu().numpy() for k in ("cad", "photo", "text")}
    zz = {k: getattr(z, k).detach().cpu().numpy() for k in ("cad", "photo", "text")}
    fz = fused.detach().cpu().numpy()
    iou_gt = np.array([max([box_iou(b, g) for g in gt_target], default=0.0) for b in boxes])
    is_gt = iou_gt >= 0.5
    passing = fz >= thr

    # NMS, step by step (same logic as FusionScorer.select)
    kept_local = nms(boxes[passing], fz[passing], nms_iou) if passing.any() else []
    pass_idx = np.where(passing)[0]
    kept = set(int(pass_idx[i]) for i in kept_local)
    sel_boxes, sel_scores = fusion.select(torch.from_numpy(boxes).to(device), raw, calib, iou_thresh=nms_iou)
    assert len(sel_boxes) == len(kept), "walkthrough NMS differs from FusionScorer.select"

    # ---------------------------------------------------------------- 3. crops
    order = np.argsort(-fz)
    chosen: list[int] = []
    if is_gt.any():
        chosen.append(int(np.argmax(iou_gt)))
    for i in order:
        if len(chosen) >= args.n_crops - 1:
            break
        if int(i) not in chosen:
            chosen.append(int(i))
    low = int(order[-1])
    if low not in chosen:
        chosen.append(low)
    chosen = chosen[: args.n_crops]
    k = len(chosen)
    fig, axs = plt.subplots(2, k, figsize=(2.6 * k, 6.4), squeeze=False)
    for j, i in enumerate(chosen):
        dcrop = masked_crop(rgb, boxes[i], cache.masks[i], margin=0.05, fill=0)
        scrop = box_crop(rgb, boxes[i], margin=0.1)
        axs[0, j].imshow(dcrop)
        axs[1, j].imshow(scrop)
        rank = int(np.where(order == i)[0][0]) + 1
        tag = ("GT match, " if is_gt[i] else "") + (f"rank {rank}/{n}" if i != low else f"lowest, rank {rank}/{n}")
        axs[0, j].set_title(f"#{i} ({tag})\nIoU(GT)={iou_gt[i]:.2f}", fontsize=8,
                            color=GREEN if is_gt[i] else "black")
        axs[1, j].set_xlabel(f"c={r['cad'][i]:.2f} p={r['photo'][i]:.2f} t={r['text'][i]:.3f}", fontsize=8)
        for a in axs[:, j]:
            a.set_xticks([]); a.set_yticks([])
    axs[0, 0].set_ylabel("DINOv2 input\n(object cut out by SAM mask)", fontsize=9)
    axs[1, 0].set_ylabel("SigLIP input\n(box + context)", fontsize=9)
    fig.suptitle("STEP 3 - two crops per proposal.  Row 1 -> DINOv2 (CAD + photo scores).  "
                 "Row 2 -> SigLIP (text score).  Raw scores under each crop", fontsize=10)
    fig.savefig(out / "03_crops.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    # ---------------------------------------------------------------- 4/5. raw and calibrated scores
    names = {"cad": "CAD  (mean of top-5 cosine vs CAD gallery)",
             "photo": "photo  (max cosine vs photo gallery)",
             "text": "text  (SigLIP cos(text) - cos(generic))"}
    for fname, data, title, step in (("04_scores_raw.png", r, "STEP 4 - RAW scores (each modality has its own scale)", 4),
                                     ("05_scores_calibrated.png", zz, "STEP 5 - CALIBRATED: z = (score - median) / MAD  (same scale for all)", 5)):
        fig, axs = plt.subplots(1, 3, figsize=(17, 4.2))
        for a, m in zip(axs, ("cad", "photo", "text")):
            a.hist(data[m], bins=30, color="#90a4ae")
            for v in data[m][is_gt]:
                a.axvline(v, color=GREEN, lw=2)
            if step == 4:
                a.axvline(calib.median[m], color="#1565c0", ls="--", lw=1.5, label=f"median={calib.median[m]:.3f}, MAD={calib.mad[m]:.3f}")
                a.legend(fontsize=8)
            else:
                a.axvline(0, color="#1565c0", ls="--", lw=1.5, label="0 = typical proposal")
                a.legend(fontsize=8)
            a.set_title(names[m] + (f"\nweight w={dict(cad=w_cad, photo=w_photo, text=w_text)[m]}" if step == 5 else ""), fontsize=9)
            a.set_xlabel("score" if step == 4 else "z-score")
        fig.suptitle(title + "   |   green lines = proposals that really overlap the target (IoU >= 0.5)   |   calibration: " + calib_note, fontsize=9)
        fig.savefig(out / fname, dpi=110, bbox_inches="tight")
        plt.close(fig)

    # ---------------------------------------------------------------- 6. weighted sum
    fig, ax = plt.subplots(figsize=(15, 4.5))
    srt = np.argsort(-fz)
    cols = [GREEN if is_gt[i] else GREY for i in srt]
    ax.bar(range(n), fz[srt], color=cols)
    ax.axhline(thr, color=RED, ls="--", lw=2, label=f"threshold = {thr}")
    ax.set_title(f"STEP 6 - fused = {w_cad}*z_cad + {w_photo}*z_photo + {w_text}*z_text, proposals sorted by score.  "
                 f"Green = overlaps the target (IoU>=0.5).  {int(passing.sum())} of {n} pass the threshold", fontsize=10)
    ax.set_xlabel("proposal rank")
    ax.set_ylabel("fused score")
    ax.legend()
    fig.savefig(out / "06_fusion.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    # ---------------------------------------------------------------- 7. threshold + NMS
    fig, ax = show(rgb, f"STEP 7 - threshold + NMS.  grey = below threshold, yellow = passed but removed by NMS "
                        f"(IoU>{nms_iou} with a higher box), red = FINAL detections (with confidence), green = ground truth")
    for i in range(n):
        if not passing[i]:
            draw_box(ax, boxes[i], GREY, lw=0.5)
    for i in np.where(passing)[0]:
        if int(i) not in kept:
            draw_box(ax, boxes[i], YELLOW, lw=1.5, ls="--")
    for b in gt_target:
        draw_box(ax, b, GREEN, lw=4)
    for i in sorted(kept, key=lambda q: -fz[q]):
        draw_box(ax, boxes[i], RED, lw=2.5, label=f"conf {fz[i]:.2f}")
    fig.savefig(out / "07_final.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    # ---------------------------------------------------------------- table
    lines = [f"frame {key} | target obj {args.obj_id} ({name}) | GT boxes: {len(gt_target)} | proposals: {n}",
             f"weights cad={w_cad} photo={w_photo} text={w_text} | threshold={thr} | nms_iou={nms_iou}",
             f"calibration: {calib_note}",
             f"  median={ {k: round(v, 4) for k, v in calib.median.items()} }",
             f"  mad   ={ {k: round(v, 4) for k, v in calib.mad.items()} }", "",
             "top 12 proposals by fused score:",
             "  idx  IoU(GT) | raw c      p      t     | z   c     p     t    | fused  | status"]
    for i in order[:12]:
        status = "FINAL" if int(i) in kept else ("removed by NMS" if passing[i] else "below threshold")
        lines.append(f"  {i:3d}  {iou_gt[i]:6.2f}  | {r['cad'][i]:6.3f} {r['photo'][i]:6.3f} {r['text'][i]:6.3f} | "
                     f"{zz['cad'][i]:5.2f} {zz['photo'][i]:5.2f} {zz['text'][i]:5.2f} | {fz[i]:6.2f} | {status}")
    best_gt_rank = (int(np.where(order == int(np.argmax(iou_gt)))[0][0]) + 1) if is_gt.any() else None
    lines += ["", f"final detections: {len(kept)}  | true positives (IoU>=0.5): "
                  f"{sum(bool(is_gt[i]) for i in kept)}  | GT proposal best rank: {best_gt_rank}"]
    (out / "table.txt").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\nPictures saved in {out}/ :")
    for p in sorted(out.glob("*.png")):
        print("  ", p.name)


if __name__ == "__main__":
    main()
