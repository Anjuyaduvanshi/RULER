"""Extract frozen ViT-H/14 features for the wire-rope fatigue images.

Stops are recovered from filename timestamps, not image numbers: the rig's numbering
is out of time order in NewRope3 and does not match a fixed images-per-stop count.

Two views are stored per image:
  global_cls, global_mean : whole image squashed to 224x224 (matches the earlier configuration's input)
  tiles_mean              : TILES crops along the rope band, keeping more fibre detail

The weights are ImageNet-21k only. the earlier configuration's checkpoint was trained on every rope,
so using it here would leak held-out ropes into leave-one-rope-out evaluation.
"""

import argparse
import json
import re
import time
from datetime import datetime
from pathlib import Path

import os

import h5py
import numpy as np
import timm
import torch
from PIL import Image
from timm.data import resolve_model_data_config
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

# raw images: set ROPE_DATASET, or place (or link) the dataset at data/RopeDataset
DATASET_ROOT = Path(os.environ.get("ROPE_DATASET", Path(__file__).resolve().parents[2] / "data" / "RopeDataset"))
MODEL_NAME = "vit_huge_patch14_224.orig_in21k"
FILENAME = re.compile(r"image_(\d+)_(\d{8})_(\d{6})_(\d+)\.\w+$")
STOP_GAP_SECONDS = 7.0  # within-stop gaps are ~1.4s, between-stop pauses are 39s or more
EMBED_DIM = 1280
TILES = 4
BAND_HEIGHT = 500  # px of the 1200-px-high photo, enough to include frayed fibres
BAND_SAMPLES = 40


def rope_number(folder: Path) -> int:
    return int(re.search(r"NewRope(\d+)", folder.name).group(1))


def scan_rope(folder: Path) -> list[dict]:
    """Return the rope's images in time order, each tagged with its real stop id."""
    rows = []
    for path in folder.iterdir():
        match = FILENAME.search(path.name)
        if match is None:
            continue
        stamp = datetime.strptime(match[2] + match[3], "%Y%m%d%H%M%S").timestamp()
        rows.append(
            {"path": str(path), "index": int(match[1]), "time": stamp + int(match[4]) / 1000}
        )
    rows.sort(key=lambda row: row["time"])

    stop_id = 0
    for i, row in enumerate(rows):
        if i > 0 and row["time"] - rows[i - 1]["time"] > STOP_GAP_SECONDS:
            stop_id += 1
        row["stop_id"] = stop_id
    return rows


def find_band_center(rows: list[dict]) -> int:
    """Median height of the rope, which is much bluer than the dark background."""
    picks = np.linspace(0, len(rows) - 1, BAND_SAMPLES).astype(int)
    centers = []
    for i in picks:
        image = np.asarray(Image.open(rows[i]["path"]).convert("RGB"), dtype=np.float32)
        blueness = (image[..., 2] - image[..., 0]).mean(axis=1)
        weights = np.clip(blueness - np.median(blueness), 0, None)
        centers.append((weights * np.arange(len(weights))).sum() / weights.sum())
    return int(np.median(centers))


def build_manifest() -> tuple[list[dict], list[dict]]:
    images, ropes = [], []
    for folder in sorted(DATASET_ROOT.iterdir(), key=rope_number):
        rows = scan_rope(folder)
        rope_id = len(ropes)
        center = find_band_center(rows)
        for row in rows:
            row["rope"] = rope_id
            row["band_center"] = center
        images.extend(rows)
        ropes.append(
            {
                "rope_id": f"NewRope{rope_number(folder)}",
                "n_images": len(rows),
                "n_stops": rows[-1]["stop_id"] + 1,
                "band_center": center,
            }
        )
    return images, ropes


class RopeImages(Dataset):
    def __init__(self, images: list[dict], indices: np.ndarray, size: int, mean, std):
        self.images, self.indices = images, indices
        self.to_input = T.Compose(
            [
                T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC),
                T.ToTensor(),
                T.Normalize(mean, std),
            ]
        )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        index = int(self.indices[i])
        row = self.images[index]
        image = Image.open(row["path"]).convert("RGB")
        width, height = image.size
        top = int(np.clip(row["band_center"] - BAND_HEIGHT // 2, 0, height - BAND_HEIGHT))
        tile_width = width // TILES
        views = [self.to_input(image)]
        for k in range(TILES):
            box = (k * tile_width, top, (k + 1) * tile_width, top + BAND_HEIGHT)
            views.append(self.to_input(image.crop(box)))
        return index, torch.stack(views)


def create_store(path: Path, images: list[dict], ropes: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        n = len(images)
        f.create_dataset("global_cls", (n, EMBED_DIM), dtype="f2")
        f.create_dataset("global_mean", (n, EMBED_DIM), dtype="f2")
        f.create_dataset("tiles_mean", (n, TILES, EMBED_DIM), dtype="f2")
        f.create_dataset("done", (n,), dtype="bool")
        f["rope"] = np.array([row["rope"] for row in images], dtype="i4")
        f["stop_id"] = np.array([row["stop_id"] for row in images], dtype="i4")
        f["time"] = np.array([row["time"] for row in images], dtype="f8")
        f["image_number"] = np.array([row["index"] for row in images], dtype="i4")
        f.attrs["ropes"] = json.dumps(ropes)
        f.attrs["model"] = MODEL_NAME


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("experiments/rope/features.h5"))
    parser.add_argument("--limit", type=int, default=0, help="time an evenly spaced subset")
    parser.add_argument("--batch-size", type=int, default=32, help="images, each with 5 views")
    parser.add_argument("--num-workers", type=int, default=4, help="the data drive is a HDD")
    args = parser.parse_args()

    images, ropes = build_manifest()
    for rope in ropes:
        print(rope)
    print(f"images={len(images)} stops={sum(rope['n_stops'] for rope in ropes)}")

    if not args.out.exists():
        create_store(args.out, images, ropes)
    with h5py.File(args.out, "r") as f:
        if len(f["done"]) != len(images):
            raise ValueError(f"{args.out} was built from a different image list")
        todo = np.flatnonzero(~f["done"][:])
    if args.limit:
        todo = todo[np.linspace(0, len(todo) - 1, args.limit).astype(int)]
    print(f"to extract: {len(todo)}")
    if len(todo) == 0:
        return

    device = torch.device("cuda")
    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=0, global_pool="")
    model = model.eval().to(device)
    config = resolve_model_data_config(model)
    print("input config:", config)
    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)

    dataset = RopeImages(images, todo, config["input_size"][-1], config["mean"], config["std"])
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        prefetch_factor=2,
    )

    start, finished = time.time(), 0
    with h5py.File(args.out, "r+") as f, torch.inference_mode():
        for indices, views in loader:
            b, v = views.shape[:2]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tokens = model(views.flatten(0, 1).to(device, non_blocking=True))
            cls = tokens[:, 0].float().view(b, v, -1)
            mean = tokens[:, 1:].mean(dim=1).float().view(b, v, -1)

            order = np.argsort(indices.numpy())
            sorted_indices = indices.numpy()[order]
            f["global_cls"][sorted_indices] = cls[:, 0].cpu().numpy()[order]
            f["global_mean"][sorted_indices] = mean[:, 0].cpu().numpy()[order]
            f["tiles_mean"][sorted_indices] = mean[:, 1:].cpu().numpy()[order]
            f["done"][sorted_indices] = True
            f.flush()

            finished += b
            rate = finished / (time.time() - start)
            if finished % (args.batch_size * 10) < b or finished == len(todo):
                eta = (len(todo) - finished) / rate / 60
                print(f"{finished}/{len(todo)}  {rate:.1f} img/s  eta {eta:.1f} min", flush=True)


if __name__ == "__main__":
    main()
