"""Download the official SAM checkpoint (ViT-B, about 375 MB) used by Stage 1.

Usage:
    python scripts/download_sam.py [--config configs/hope.yaml]

Result:
    weights/checkpoints/sam_vit_b_01ec64.pth   (path taken from the config)
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from zsdet.utils import load_config  # noqa: E402

# Official Meta release: https://github.com/facebookresearch/segment-anything
SAM_URLS = {
    "vit_b": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
}
SAM_SIZES = {"vit_b": 375_042_383}  # bytes, as reported by the server


def download(url: str, dest: Path, expected: int) -> None:
    """Stream url to dest with a progress line; write to a .part file first."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    done = 0
    with urllib.request.urlopen(url) as resp, open(tmp, "wb") as out:
        while chunk := resp.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            print(f"\r[download] {done / 1e6:7.1f} / {expected / 1e6:.1f} MB", end="", flush=True)
    print()
    if done != expected:
        tmp.unlink()
        raise SystemExit(f"download incomplete: got {done} bytes, expected {expected}")
    tmp.replace(dest)


def main():
    """CLI: download the SAM checkpoint named in the config, unless it is already there."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/hope.yaml")
    args = parser.parse_args()

    cfg = load_config(ROOT / args.config)
    sam_type = cfg["models"].get("sam_type", "vit_b")
    if sam_type not in SAM_URLS:
        raise SystemExit(f"no download URL for sam_type={sam_type!r}; supported: {list(SAM_URLS)}")
    dest = ROOT / cfg["models"]["sam_checkpoint"]
    expected = SAM_SIZES[sam_type]

    if dest.exists() and dest.stat().st_size == expected:
        print(f"[skip] {dest} already exists with the expected size")
        return
    print(f"[download] SAM {sam_type} -> {dest}")
    download(SAM_URLS[sam_type], dest, expected)
    print(f"Done. Checkpoint is in {dest}")


if __name__ == "__main__":
    main()
