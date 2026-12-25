"""Physical measurements from each rope photo, plus how each section changes over a test.

Measured on the 256x256 cache, where one pixel is about 7.5 x 4.7 full-size pixels. Output:
experiments/rope/measurements.npz, one row per image. Slots are positions within a stop,
worked out from trigger numbers so a missing photo does not shift the later ones.
"""

import json
from multiprocessing import Pool

import h5py
import numpy as np

from stops import FEATURES

CACHE = FEATURES.parent / "images256.npy"
OUT = FEATURES.parent / "measurements.npz"
MEASURES = [
    "width", "centre", "edge_rough", "fray", "protrusion", "blue_frac", "dark_frac", "white_frac",
    "grey_mean", "grey_std", "sharpness", "blue_excess", "worst_block_dark", "braid_strength", "braid_pitch",
]
N_SLOTS = 9


def box(values: np.ndarray, size: int, axis: int) -> np.ndarray:
    kernel = np.ones(size) / size
    return np.apply_along_axis(lambda v: np.convolve(v, kernel, mode="same"), axis, values)


def measure(image: np.ndarray) -> list[float]:
    rgb = image.astype(np.float32)
    grey = rgb.mean(axis=2)
    gx = np.abs(np.diff(grey, axis=1, prepend=grey[:, :1]))
    gy = np.abs(np.diff(grey, axis=0, prepend=grey[:1]))
    busy = box(box(gx + gy, 5, 0), 5, 1)
    threshold = np.median(busy[:40]) + 0.3 * (np.quantile(busy, 0.95) - np.median(busy[:40]))
    mask = busy > threshold

    blocks = range(0, 256, 8)
    tops, bottoms = [], []
    for x in blocks:
        rows = np.flatnonzero(mask[:, x : x + 8].mean(axis=1) > 0.5)
        if len(rows):
            tops.append(rows[0])
            bottoms.append(rows[-1])
    if len(tops) < 8:
        return [np.nan] * len(MEASURES)
    tops, bottoms = np.array(tops, dtype=np.float32), np.array(bottoms, dtype=np.float32)
    top, bottom = np.median(tops), np.median(bottoms)
    width = bottom - top
    if width < 20:
        return [np.nan] * len(MEASURES)

    core = rgb[int(top) + 2 : int(bottom) - 1]
    core_grey = core.mean(axis=2)
    blue_excess = core[..., 2] - core[..., 0]
    saturation = core.max(axis=2) - core.min(axis=2)

    outside = mask.copy()
    outside[int(top) : int(bottom) + 1] = False
    above, below = top - tops, bottoms - bottom

    laplacian = (
        4 * core_grey[1:-1, 1:-1] - core_grey[:-2, 1:-1] - core_grey[2:, 1:-1] - core_grey[1:-1, :-2] - core_grey[1:-1, 2:]
    )
    dark = core_grey < 30
    rows, cols = dark.shape
    block_dark = dark[: rows // 8 * 8, :248].reshape(rows // 8, 8, 31, 8).mean(axis=(1, 3))

    # Braid pattern: autocorrelation along the rope. Damage weakens the repeat.
    signal = core_grey - core_grey.mean(axis=1, keepdims=True)
    spectrum = np.abs(np.fft.rfft(signal, n=512, axis=1)) ** 2
    auto = np.fft.irfft(spectrum.mean(axis=0))[:128]
    auto = auto / (auto[0] + 1e-6)
    pitch = int(np.argmax(auto[20:100]) + 20)

    return [
        width, (top + bottom) / 2, (tops.std() + bottoms.std()) / 2, outside.sum() / 256,
        max(above.max(), below.max()), (blue_excess > 15).mean(), dark.mean(),
        ((core_grey > 70) & (saturation < 30)).mean(), core_grey.mean(), core_grey.std(), laplacian.var(),
        blue_excess.mean(), block_dark.max(), auto[pitch], pitch,
    ]


def shift_from(args) -> float:
    """Sideways shift in pixels between two photos of one slot, from phase correlation."""
    a, b = args
    a = np.load(CACHE, mmap_mode="r")[a].astype(np.float32).mean(axis=2)[80:176]
    b = np.load(CACHE, mmap_mode="r")[b].astype(np.float32).mean(axis=2)[80:176]
    cross = np.fft.rfft2(a - a.mean()) * np.conj(np.fft.rfft2(b - b.mean()))
    corr = np.fft.irfft2(cross / (np.abs(cross) + 1e-6), s=a.shape)[0]
    peak = int(np.argmax(corr))
    return float(peak if peak < 128 else peak - 256)


def run_measure(index: int) -> list[float]:
    return measure(np.asarray(np.load(CACHE, mmap_mode="r")[index]))


def assign_slots(rope, stop, numbers, times, names) -> np.ndarray:
    """Position within the stop. Stops after the first use trigger numbers, so gaps stay gaps."""
    slots = np.full(len(rope), -1, dtype=np.int16)
    for r, name in enumerate(names):
        members = np.flatnonzero(rope == r)
        first = members[stop[members] == 0]
        size = len(first)
        for s in np.unique(stop[members]):
            current = members[stop[members] == s]
            order = current[np.argsort(times[current])]
            if name == "NewRope3" or s == 0:  # its numbers are scrambled; first stops vary in size
                offset = N_SLOTS - len(order) if s == 0 and len(order) <= N_SLOTS else 0
                ranks = np.arange(len(order)) + offset
                if name == "NewRope3" and s != 0 and len(order) == 1:
                    ranks = np.array([N_SLOTS - 1])
                slots[order] = np.clip(ranks if len(order) <= N_SLOTS else ranks - 1, 0, N_SLOTS - 1)
            else:
                slots[order] = (numbers[order] - size - 1) % N_SLOTS
    return slots


def main() -> None:
    with h5py.File(FEATURES, "r") as f:
        rope, stop, numbers, times = f["rope"][:], f["stop_id"][:], f["image_number"][:], f["time"][:]
        names = [m["rope_id"] for m in json.loads(f.attrs["ropes"])]
    slots = assign_slots(rope, stop, numbers, times, names)
    with Pool(24) as pool:
        values = np.array(pool.map(run_measure, range(len(rope)), chunksize=64), dtype=np.float32)
        print("measured; photos with no reading:", int(np.isnan(values[:, 0]).sum()), flush=True)

        # Sideways shift between the same slot in consecutive stops.
        where = {(r, s, k): i for i, (r, s, k) in enumerate(zip(rope.tolist(), stop.tolist(), slots.tolist()))}
        pairs, targets = [], []
        for (r, s, k), i in where.items():
            previous = where.get((r, s - 1, k))
            if previous is not None:
                pairs.append((i, previous))
                targets.append(i)
        shifts = np.zeros(len(rope), dtype=np.float32)
        shifts[targets] = pool.map(shift_from, pairs, chunksize=64)
    np.savez(OUT, values=values, measures=MEASURES, slot=slots, shift=shifts, rope=rope, stop=stop)
    print("slot counts:", np.bincount(slots[slots >= 0]).tolist(), flush=True)
    for c, name in enumerate(MEASURES):
        print(f"{name:18s} median {np.nanmedian(values[:, c]):8.3f}  p5 {np.nanquantile(values[:, c], 0.05):8.3f}  p95 {np.nanquantile(values[:, c], 0.95):8.3f}")


if __name__ == "__main__":
    main()
