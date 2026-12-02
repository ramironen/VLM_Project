# zsdet — Zero-shot instance detection (Stage 1)

Training-free detector that fuses **CAD renders**, **reference photos**, and a **text description** to find previously unseen object instances in RGB frames.

## Pipeline

```text
OFFLINE (once per object)                         ONLINE (each camera frame)
-------------------------                         ---------------------------
CAD (.ply) ──► multi-view RGB renders ─┐
                                       ├─► DINOv2 ──► CAD-render gallery ──┐
Reference photos + masks ─────────────┘                                   │
                                                                          ▼
Text description ──► SigLIP text encoder ──► text vector ──►  score vs crop
                                                                          │
Camera frame ──► SAM proposals ──► crops ─┬─► DINOv2 ──► CAD score ───────┤
                                          │              photo score ─────┤
                                          └─► SigLIP image ──► text score ┤
                                                                          ▼
                                              calibrate → weighted sum → threshold + NMS
                                                                          ▼
                                                              2D boxes + confidence
```

(GitHub also renders the Mermaid version below; if Mermaid does not show in your viewer, use the ASCII diagram above.)

```mermaid
flowchart TD
    subgraph offline [Offline onboarding, once per object]
        CAD[CAD model] --> Render[Multi-view renderer]
        Render --> DinoT[DINOv2]
        Photos[Reference photos + masks] --> DinoT
        DinoT --> GalCad[Render gallery]
        DinoT --> GalPhoto[Photo gallery]
        Text[Text description] --> SigT[SigLIP text encoder]
        SigT --> TextVec[Text vector]
    end
    subgraph online [Online, per frame]
        Frame[Camera frame] --> SAM[SAM proposals]
        SAM --> Crops[Candidate crops]
        Crops --> DinoQ[DINOv2]
        Crops --> SigQ[SigLIP image encoder]
        DinoQ --> ScoreCad[CAD score]
        DinoQ --> ScorePhoto[Photo score]
        SigQ --> ScoreText[Text score]
        ScoreCad --> Fuse[Calibrate + weighted sum]
        ScorePhoto --> Fuse
        ScoreText --> Fuse
        Fuse --> Select[Threshold + NMS]
        Select --> Out[Boxes + confidence]
    end
    GalCad --> ScoreCad
    GalPhoto --> ScorePhoto
    TextVec --> ScoreText
```

### What each block does

**Offline (build 3 cached priors per object)**

| Block | What it does |
|-------|----------------|
| **CAD model** | 3D mesh (`.ply`), outside `val/` (e.g. `data/hope/models/`). Not used as raw 3D online. |
| **Multi-view renderer** | Renders the CAD from many viewpoints (~42 RGB images + masks). |
| **Reference photos + masks** | Few real photos of the object alone, background removed with masks. |
| **DINOv2 (offline)** | Embeds CAD renders and reference photo crops into vectors. |
| **Render gallery** | Cached DINOv2 vectors of the CAD renders (not the PNGs at runtime). |
| **Photo gallery** | Cached DINOv2 vectors of the reference photos. |
| **Text description** | Short language prompt (from `configs/hope_descriptions.yaml`). |
| **SigLIP text encoder** | Embeds that prompt once. |
| **Text vector** | Cached SigLIP text embedding (+ a generic “an object” vector for contrast). |

**Online (per frame)**

| Block | What it does |
|-------|----------------|
| **Camera frame** | Live / val RGB image. |
| **SAM proposals** | Class-agnostic candidate object regions (masks/boxes). |
| **Candidate crops** | Image patches cut from those proposals. |
| **DINOv2 (online)** | Embeds each crop for appearance matching. |
| **SigLIP image encoder** | Embeds each crop for text–image matching (same SigLIP weights as text, image tower). |
| **CAD score** | Crop vs render gallery (top-k mean cosine similarity). |
| **Photo score** | Crop vs photo gallery (max cosine similarity). |
| **Text score** | Crop vs text vector minus generic text. |
| **Calibrate** | Put the three scores on a common scale (median/MAD per modality). |
| **Weighted sum** | `fused = w_cad·z_cad + w_photo·z_photo + w_text·z_text`. |
| **Threshold** | Drop crops with fused score below the cutoff. |
| **NMS** | Remove overlapping duplicate boxes; keep the best. |
| **Boxes + confidence** | Final detections. |

Each crop is compared **separately** to the three priors; then:

1. **Calibrate** — CAD / photo / text scores live on different scales. Subtract median and divide by MAD (from many proposals, no labels).
2. **Weighted sum** — one fused score per crop. Weights from a small grid search on tune scenes (not neural fine-tuning).
3. **Threshold** — keep only `fused ≥ threshold`.
4. **NMS** — if boxes overlap, keep the highest score.

## Setup

```bash
cd ~/VLM_Project
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install open3d segment-anything
```

Download HOPE (~3.2 GB):

```bash
.venv/bin/python scripts/download_hope.py
```

Download the SAM checkpoint (ViT-B, ~375 MB, Meta's official release). It is saved to `weights/checkpoints/` and skipped if already present:

```bash
.venv/bin/python scripts/download_sam.py
```

If you need a specific CUDA build of PyTorch, install it from pytorch.org before `pip install -r requirements.txt`.

## Run order (HOPE)

```bash
# 1) visual sanity check of GT boxes / onboarding photos
.venv/bin/python scripts/sanity_check_hope.py

# 2) build priors for one object (or --all)
.venv/bin/python scripts/onboard.py --obj-id 1

# 3) cache proposals + embeddings for all val scenes
.venv/bin/python scripts/precompute.py

# 4) calibrate scores + tune fusion on scenes 1-5
.venv/bin/python scripts/calibrate_and_tune.py --obj-ids 1

# 5) evaluate on scenes 6-10 (+ ablations)
.venv/bin/python scripts/evaluate.py --obj-ids 1
.venv/bin/python scripts/evaluate.py --obj-ids 1 --ablate

# 6) visualize
.venv/bin/python scripts/visualize.py --obj-id 1 --scene 6
```

For a full HOPE run, drop `--obj-ids` / use `--all` on onboard (slow first time: model downloads + CAD renders).

## Your own object

```bash
.venv/bin/python scripts/onboard.py \
  --cad path/to/part.ply \
  --photos path/to/ref_photos/ \
  --text "a red metal bracket" \
  --name bracket

# optional: photos with sibling masks named foo_mask.png
.venv/bin/python scripts/detect.py \
  --priors cache/priors/bracket \
  --frames path/to/frames/ \
  --out outputs/detect
```

## Layout

- `zsdet/` — library (BOP loader, renderer, SAM, DINOv2, SigLIP, fusion, detector, metrics)
- `scripts/` — CLI entry points
- `configs/` — HOPE settings + object text descriptions
- `data/` — HOPE dataset (gitignored)
- `cache/` — priors + frame embeddings (gitignored)
- `outputs/` — metrics and visualizations (gitignored)

## Notes

- Stage 1 fusion is a calibrated weighted sum (`FusionScorer`). Stage 2 will swap in cross-attention and scene-relative text.
- Default SAM is ViT-B for 16 GB VRAM. Change `models.sam` / checkpoint in config if needed.
- Local git is initialized; GitHub remote is not set until you ask.
