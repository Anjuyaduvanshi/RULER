"""Cache every rope photo at 256x256 on the fast drive, in features.h5's order.

The data drive is a slow HDD, and full training reads every image each epoch. 256x256
is the size the earlier configuration resizes to before its 224 random crop. Safe to rerun: finished
images are skipped.
"""

import time
from pathlib import Path

import h5py
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from extract_features import build_manifest
from stops import FEATURES

CACHE = FEATURES.parent / "images256.npy"
DONE = FEATURES.parent / "images256_done.npy"
SIZE = 256


class Photos(Dataset):
    def __init__(self, paths: list[str], indices: np.ndarray):
        self.paths, self.indices = paths, indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        index = int(self.indices[i])
        image = Image.open(self.paths[index]).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
        return index, torch.from_numpy(np.asarray(image, dtype=np.uint8).copy())


def main() -> None:
    images, _ = build_manifest()
    with h5py.File(FEATURES, "r") as f:
        if not np.array_equal(f["time"][:], np.array([row["time"] for row in images])):
            raise ValueError("Image order differs from features.h5")

    n = len(images)
    mode = "r+" if Path(CACHE).exists() else "w+"
    cache = np.lib.format.open_memmap(CACHE, mode=mode, dtype=np.uint8, shape=(n, SIZE, SIZE, 3))
    done = np.load(DONE) if Path(DONE).exists() else np.zeros(n, dtype=bool)
    todo = np.flatnonzero(~done)
    print(f"to cache: {len(todo)} of {n}", flush=True)

    loader = DataLoader(Photos([row["path"] for row in images], todo), batch_size=64, num_workers=8)
    start, finished = time.time(), 0
    for step, (indices, batch) in enumerate(loader):
        cache[indices.numpy()] = batch.numpy()
        done[indices.numpy()] = True
        finished += len(indices)
        if step % 50 == 0 or finished == len(todo):
            cache.flush()
            np.save(DONE, done)
            rate = finished / (time.time() - start)
            print(f"{finished}/{len(todo)}  {rate:.1f} img/s  eta {(len(todo) - finished) / rate / 60:.0f} min", flush=True)
    cache.flush()
    np.save(DONE, done)
    print("all done:", bool(done.all()))


if __name__ == "__main__":
    main()
