"""Download the parts of the BOP HOPE dataset used by Stage 1 (about 3.2 GB).

Usage:
    python scripts/download_hope.py [--root data]

Result:
    data/hope/camera.json, dataset_info.md, ...
    data/hope/models/             28 textured CAD models
    data/hope/val/                10 cluttered scenes with ground truth
    data/hope/onboarding_static/  reference photos of each object alone
"""

import argparse
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "bop-benchmark/hope"

# archive name -> (directory to extract into, a path that exists once extracted)
ARCHIVES = {
    "hope_base.zip": ("", "hope/camera.json"),
    "hope_models.zip": ("hope", "hope/models/models_info.json"),
    "hope_val_realsense.zip": ("hope", "hope/val"),
    "hope_onboarding_static.zip": ("hope", "hope/onboarding_static"),
}


def main():
    """CLI: download and extract the HOPE archives used by Stage 1."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", default="data", help="directory that will contain hope/")
    parser.add_argument("--keep-zips", action="store_true", help="keep the downloaded archives")
    args = parser.parse_args()

    root = Path(args.root)
    zips = root / "_zips"
    zips.mkdir(parents=True, exist_ok=True)

    for name, (subdir, marker) in ARCHIVES.items():
        if (root / marker).exists():
            print(f"[skip] {name}: {root / marker} already exists")
            continue
        print(f"[download] {name}")
        path = hf_hub_download(REPO, name, repo_type="dataset", local_dir=zips)
        print(f"[extract]  {name} -> {root / subdir}")
        with zipfile.ZipFile(path) as archive:
            archive.extractall(root / subdir)
        if not args.keep_zips:
            Path(path).unlink()

    print(f"Done. Dataset is in {root / 'hope'}")


if __name__ == "__main__":
    main()
