---
title: "Stage 1 - Training-Free CAD + Photo + Text Fusion Detector"
subtitle: "Pipeline summary (from architecture discussion)"
geometry: margin=2cm
fontsize: 11pt
---

# 1. Pipeline (block diagram)

![Stage 1 pipeline: offline priors (left) and online detection (right). Dashed green arrows = cached galleries/text vector used for scoring.](stage1_pipeline.png)

**Offline** (left) builds three cached priors per object. **Online** (right) proposes crops, scores each crop three ways, fuses, and outputs boxes. Dashed green lines connect the offline caches into the three score blocks. CAD meshes live under `data/hope/models/` (outside `val/`). Val scenes provide RGB + GT boxes only.

## What each block does

| Block | Role |
|-------|------|
| CAD model (`.ply`) | 3D mesh; rendered to images, not fed as raw 3D online |
| Multi-view renderer | ~42 RGB views (+ masks) of the CAD |
| Reference photos + masks | Few real photos of the object alone |
| DINOv2 (offline) | Embeds CAD renders and photo crops -> galleries |
| Render / photo galleries | Cached DINOv2 **vectors** (not PNGs at runtime) |
| Text -> SigLIP text | One text embedding (+ generic “an object” for contrast) |
| SAM proposals | Class-agnostic candidate regions in the live frame |
| Crops | Patches cut from proposals (see §4) |
| DINOv2 / SigLIP (online) | Embed each crop for appearance / text matching |
| Three scores -> fuse -> NMS | Separate comparisons, then one decision (see §3) |

\newpage

# 2. Offline output = 3 embeddings (not raw images)

| # | Prior | How it is built | What is stored |
|---|--------|-----------------|----------------|
| 1 | **Text vector** | SigLIP **text** encoder on the description | One vector (+ generic text vector) |
| 2 | **Photo gallery** | DINOv2 on masked reference photos | Set of DINOv2 vectors |
| 3 | **CAD-render gallery** | CAD -> RGB renders -> DINOv2 | Set of DINOv2 vectors (~42) |

Renders **do** go through DINOv2 offline. Online, DINOv2 only embeds live crops; those are compared to the **cached** galleries (no re-rendering).

SigLIP: **same checkpoint**, two towers - text offline, image online.

# 3. After the three scores: calibrate -> weighted sum -> threshold + NMS -> box + confidence

Each crop gets three scores (CAD, photo, text). Then:

1. **Calibrate** - Scores sit on different scales. For each modality: subtract median, divide by MAD (from many proposals; no GT labels). Puts scores on a common scale.
2. **Weighted sum** -  
   `fused = w_cad*z_cad + w_photo*z_photo + w_text*z_text`  
   One number per crop. Weights from a small grid search on tune scenes (**not** neural fine-tuning).
3. **Threshold** - Keep only crops with `fused >= threshold`. Below -> treat as not the target / noise.
4. **NMS** - If several kept boxes overlap the same object, keep the highest fused score, drop duplicates.
5. **Output** - Surviving **2D bounding boxes** + **confidence** (= fused score). Empty list => object not present.

\newpage

# 4. Crops (what is compared)

SAM gives candidate regions. From each region we make **two** crops:

| Crop type | Used by | Why |
|-----------|---------|-----|
| **Masked crop** | DINOv2 | Background removed (black fill); matches CNOS-style appearance matching |
| **Box crop** (small margin) | SigLIP image | Full rectangular patch; text-image models work poorly on fully blacked-out backgrounds |

So: same proposal, two crop variants, two encoders.

# 5. How each score is calculated

For **one** proposal crop, three **independent** comparisons:

1. **CAD score** - Cosine similarity of DINOv2(crop) to every vector in the CAD-render gallery -> mean of the **top-5** similarities.
2. **Photo score** - Cosine similarity of DINOv2(crop) to every photo-gallery vector -> **max** similarity.
3. **Text score** - Cosine(SigLIP image(crop), text vector) **minus** Cosine(SigLIP image(crop), generic “a photo of an object”). Contrast widens the dynamic range.

Then fuse as in §3. Not one joint embedding: **three separate scores -> one fused decision**.

---

*Stage 1 uses frozen SAM / DINOv2 / SigLIP. HOPE’s 28 objects are for evaluation, not network training. Scene-relative text and learned cross-attention fusion are deferred to Stage 2.*
