"""Rope-band crops at half resolution for the self-supervised variant (design study, review round 5).

  python crop_band.py        (reads every full-resolution frame from the dataset drive; 16 processes)

For each image (INDEX order): rows band_centre +- 224 px (band centre measured per image in
../round4/cache/fullres_measurements.npz; the rope is about 350 px wide), columns 64..1856, resized by 0.5 to
224 x 896 px (4 tiles of 224 x 224). Writes cache/band224x896.npy (uint8, images x 224 x 896 x 3) and
figures/crop_examples.png.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import os
from PIL import Image

V2 = Path(__file__).resolve().parents[2]
DATASET_ROOT = Path(os.environ.get("ROPE_DATASET", V2 / "data" / "RopeDataset"))  # paths in data/index.npz are relative to this
HERE = Path(__file__).resolve().parent
OUT = HERE / "cache" / "band224x896.npy"
H, W, HALF, X0, X1 = 224, 896, 224, 64, 1856


def crop(args):
    path, centre = args
    try:
        im = Image.open(path).convert("RGB")
    except Exception:
        return np.zeros((H, W, 3), np.uint8), False
    c = int(round(centre))
    top = min(max(c - HALF, 0), im.height - 2 * HALF)
    return np.asarray(im.crop((X0, top, X1, top + 2 * HALF)).resize((W, H), Image.BILINEAR, reducing_gap=2.0)), True


if __name__ == "__main__":
    ix = np.load(V2 / "data/index.npz")
    centre = np.load(HERE.parent / "round4/cache/fullres_measurements.npz")["values"][:, 4]
    n = len([str(DATASET_ROOT / p) for p in ix["path"]])
    arr = np.lib.format.open_memmap(OUT, mode="w+", dtype=np.uint8, shape=(n, H, W, 3))
    ok = np.zeros(n, bool)
    with Pool(16) as pool:
        for i, (a, good) in enumerate(pool.imap(crop, zip([str(DATASET_ROOT / p) for p in ix["path"]], centre), chunksize=16)):
            arr[i] = a; ok[i] = good
            if i % 2000 == 0:
                print(i, flush=True)
    arr.flush()
    np.save(HERE / "cache/band_ok.npy", ok)
    print("failed reads:", int((~ok).sum()), flush=True)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rope = ix["rope"]
    fig, axes = plt.subplots(4, 1, figsize=(9, 9))
    for ax, r in zip(axes, (1, 4, 5, 7)):
        idx = np.flatnonzero(rope == r)
        sel = idx[[0, len(idx) - 1]]
        ax.imshow(np.concatenate([arr[sel[0]], arr[sel[1]]], 0)); ax.axis("off")
        ax.set_title(f"Rope {r + 1}: first (top) and last (bottom) image, band crop 224 x 896", fontsize=8)
    fig.tight_layout(); fig.savefig(HERE / "figures/crop_examples.png", dpi=120)
    print("done", flush=True)
