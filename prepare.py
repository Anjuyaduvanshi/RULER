"""Prepare the inputs: photo index, 256 x 256 photo cache and frozen ViT-H/14 tokens.

  python prepare.py index              # scan DATASET_ROOT -> data/index.npz (seconds)
  python prepare.py images             # photos -> IMAGES, 256 x 256 uint8 (about 7 GB; slow on the HDD)
  python prepare.py tokens --gpu 0|1   # IMAGES -> TOKENS with the frozen ViT-H/14; run on both GPUs at once

Stops are recovered from the photo timestamps, not the rig's image numbers. Slots (position along the rope) come from trigger numbers, so a missing photo does not shift later ones.
"""
import argparse
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from config import DATASET_ROOT, EMBED_DIM, IMAGES, INDEX, MEAN, N_SLOTS, ROPES, STD, STOP_GAP_SECONDS, TOKENS, VIT_MODEL

FILENAME = re.compile(r"image_(\d+)_(\d{8})_(\d{6})_(\d+)\.\w+$")
SIZE = 256


def scan_rope(folder: Path) -> list[dict]:
    """The rope's photos in time order, each with its stop number."""
    rows = []
    for path in folder.iterdir():
        m = FILENAME.search(path.name)
        if m:
            stamp = datetime.strptime(m[2] + m[3], "%Y%m%d%H%M%S").timestamp()
            rows.append({"path": str(path.relative_to(DATASET_ROOT)), "number": int(m[1]), "time": stamp + int(m[4]) / 1000})
    rows.sort(key=lambda row: row["time"])
    stop = 0
    for i, row in enumerate(rows):
        if i and row["time"] - rows[i - 1]["time"] > STOP_GAP_SECONDS:
            stop += 1
        row["stop"] = stop
    return rows


def assign_slots(rope, stop, numbers, times) -> np.ndarray:
    """Position within the stop. Stops after the first use trigger numbers, so gaps stay gaps."""
    slots = np.full(len(rope), -1, dtype=np.int16)
    for r, name in enumerate(ROPES):
        members = np.flatnonzero(rope == r)
        size = int((stop[members] == 0).sum())
        for s in np.unique(stop[members]):
            current = members[stop[members] == s]
            order = current[np.argsort(times[current])]
            if name == "NewRope3" or s == 0:  # NewRope3's numbers are scrambled; first stops vary in size
                offset = N_SLOTS - len(order) if s == 0 and len(order) <= N_SLOTS else 0
                ranks = np.arange(len(order)) + offset
                if name == "NewRope3" and s != 0 and len(order) == 1:
                    ranks = np.array([N_SLOTS - 1])
                slots[order] = np.clip(ranks if len(order) <= N_SLOTS else ranks - 1, 0, N_SLOTS - 1)
            else:
                slots[order] = (numbers[order] - size - 1) % N_SLOTS
    return slots


def manifest() -> list[dict]:
    folders = {re.search(r"NewRope(\d+)", f.name).group(1): f for f in DATASET_ROOT.iterdir() if "NewRope" in f.name}
    rows = []
    for r, name in enumerate(ROPES):
        for row in scan_rope(folders[name[len("NewRope"):]]):
            rows.append({**row, "rope": r})
    return rows


def make_index() -> None:
    rows = manifest()
    rope = np.array([x["rope"] for x in rows], dtype=np.int64)
    stop = np.array([x["stop"] for x in rows], dtype=np.int64)
    numbers = np.array([x["number"] for x in rows], dtype=np.int64)
    times = np.array([x["time"] for x in rows])
    slot = assign_slots(rope, stop, numbers, times)
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    np.savez(INDEX, rope=rope, stop=stop, number=numbers, time=times, slot=slot, path=np.array([x["path"] for x in rows]))
    print(f"{len(rows)} photos, {len(ROPES)} ropes ->", INDEX)


def make_images() -> None:
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset

    paths = [DATASET_ROOT / p for p in np.load(INDEX)["path"]]  # paths in the index are relative to DATASET_ROOT

    class Photos(Dataset):
        def __len__(self):
            return len(paths)

        def __getitem__(self, i):
            image = Image.open(paths[i]).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
            return i, torch.from_numpy(np.asarray(image, dtype=np.uint8).copy())

    cache = np.lib.format.open_memmap(IMAGES, mode="w+", dtype=np.uint8, shape=(len(paths), SIZE, SIZE, 3))
    for step, (idx, batch) in enumerate(DataLoader(Photos(), batch_size=64, num_workers=8)):
        cache[idx.numpy()] = batch.numpy()
        if step % 50 == 0:
            print(f"{int(idx[-1]) + 1}/{len(paths)}", flush=True)
    cache.flush()


def make_tokens(gpu: int) -> None:
    """Each photo at 224 x 224 through the frozen ViT-H/14; the 16 x 16 patch tokens averaged to a 4 x 4 grid.
    GPU g does every second photo starting at g, so two processes fill one file."""
    import timm
    import torch
    import torch.nn.functional as F

    device = f"cuda:{gpu}"
    vit = timm.create_model(VIT_MODEL, pretrained=True, num_classes=0, global_pool="").to(device).eval().half()
    cache = np.load(IMAGES, mmap_mode="r")
    n = len(cache)
    if gpu == 0:
        out = np.lib.format.open_memmap(TOKENS, mode="r+" if TOKENS.exists() else "w+", dtype=np.float16, shape=(n, 16, EMBED_DIM))
    else:
        while not TOKENS.exists():
            time.sleep(5)
        time.sleep(5)
        out = np.load(TOKENS, mmap_mode="r+")
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    rows = np.arange(gpu, n, 2)
    with torch.inference_mode():
        for start in range(0, len(rows), 128):
            idx = rows[start:start + 128]
            image = torch.from_numpy(np.ascontiguousarray(cache[idx])).to(device).permute(0, 3, 1, 2).float() / 255
            image = F.interpolate(image, size=(224, 224), mode="bilinear", antialias=True, align_corners=False)
            tokens = vit.forward_features(((image - mean) / std).half())[:, 1:, :]
            grid = tokens.reshape(len(idx), 16, 16, EMBED_DIM).permute(0, 3, 1, 2)
            out[idx] = F.avg_pool2d(grid.float(), 4).flatten(2).transpose(1, 2).half().cpu().numpy()
            if start % 6400 == 0:
                print(gpu, start, len(rows), flush=True)
    out.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("index", "images", "tokens"))
    p.add_argument("--gpu", type=int, default=0)
    a = p.parse_args()
    {"index": make_index, "images": make_images, "tokens": lambda: make_tokens(a.gpu)}[a.step]()
