"""Build offline priors for HOPE objects or a custom CAD/photo/text object.

Examples:
    # one HOPE object
    .venv/bin/python scripts/onboard.py --obj-id 1

    # all HOPE objects
    .venv/bin/python scripts/onboard.py --all

    # your own object
    .venv/bin/python scripts/onboard.py \\
        --cad part.ply --photos photos/ --text "a red metal bracket" --name bracket
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from zsdet.data.bop import HopeDataset
from zsdet.detector import build_encoders_from_config
from zsdet.onboard import build_object_priors
from zsdet.utils import ensure_dir, get_device, load_config


def _load_descriptions(path: Path) -> dict[int, str]:
    """Load HOPE object-id → text description mapping from YAML."""
    raw = yaml.safe_load(path.read_text())
    return {int(k): str(v) for k, v in raw.items()}


def main():
    """CLI: onboard one/all HOPE objects or a custom CAD+photos+text object."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/hope.yaml")
    parser.add_argument("--obj-id", type=int, default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--cad", type=str, default=None, help="custom CAD path (.ply/.obj)")
    parser.add_argument("--photos", type=str, default=None, help="folder of reference photos")
    parser.add_argument("--text", type=str, default=None)
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--grey-cad", action="store_true")
    parser.add_argument("--max-photos", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(ROOT / args.config)
    device = get_device(cfg.get("device", "cuda"))
    print(f"device={device}")

    dino, siglip = build_encoders_from_config(cfg, device)

    priors_root = ensure_dir(ROOT / cfg["paths"]["priors_dir"])
    on_cfg = cfg["onboarding"]
    max_photos = args.max_photos if args.max_photos is not None else on_cfg["max_photos"]
    grey = args.grey_cad or on_cfg.get("grey_cad", False)

    if args.cad:
        name = args.name or Path(args.cad).stem
        text = args.text or f"a photo of {name}"
        photo_paths = []
        if args.photos:
            photo_dir = Path(args.photos)
            photo_paths = sorted(
                p for p in photo_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            )
        out = priors_root / name
        print(f"onboarding custom object -> {out}")
        build_object_priors(
            name=name,
            text=text,
            cad_path=args.cad,
            dino=dino,
            siglip=siglip,
            out_dir=out,
            photo_paths=photo_paths,
            n_views=on_cfg["n_views"],
            grey_cad=grey,
            generic_text=on_cfg["generic_text"],
            max_photos=max_photos,
        )
        return

    ds = HopeDataset(ROOT / cfg["dataset"]["root"], split=cfg["dataset"]["split"])
    descriptions = _load_descriptions(ROOT / cfg["paths"]["descriptions"])
    obj_ids = ds.object_ids if args.all else [args.obj_id]
    if obj_ids[0] is None:
        parser.error("provide --obj-id, --all, or --cad")

    for obj_id in obj_ids:
        text = descriptions.get(obj_id) or args.text
        if text is None:
            text = f"a photo of {ds.names.get(obj_id, obj_id)}"
        photos = ds.load_onboarding_photos(obj_id, max_photos=max_photos)
        out = priors_root / f"obj_{obj_id:06d}"
        print(f"onboarding obj {obj_id} ({ds.names.get(obj_id)}) -> {out}")
        build_object_priors(
            name=ds.names.get(obj_id, f"obj_{obj_id}"),
            text=text,
            cad_path=ds.model_path(obj_id),
            texture_path=ds.texture_path(obj_id),
            dino=dino,
            siglip=siglip,
            out_dir=out,
            photos=photos,
            obj_id=obj_id,
            n_views=on_cfg["n_views"],
            grey_cad=grey,
            generic_text=on_cfg["generic_text"],
            max_photos=None,  # already sampled
        )


if __name__ == "__main__":
    main()
