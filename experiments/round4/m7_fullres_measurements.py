"""R4-M7(a), step 1: rope-specific condition indicators measured on the FULL-RESOLUTION frames (1920 x 1200), in the
spirit of Falconer et al. (2020, 2021): rope width (diameter), edge roughness and the braid (strand) pitch with
sub-pixel precision, whose change over life is a local length / elongation proxy.

  python m7_fullres_measurements.py         (reads every image from the dataset drive; about 10 min with 12 processes)

Rope mask: blueness b = B - (R + G)/2 (the rope is blue on a dark background). For every 32-px column block the rope
edges are the first and last crossings of the half level between background and rope blueness, linearly interpolated
(sub-pixel). Width = median over blocks of bottom - top; roughness = mean SD of the two edges over the blocks.
Pitch: autocorrelation along the rope of the grey level of the central 60% of the band (row means removed), first
maximum within lags 300-800 px, refined by a parabola through the peak and its two neighbours.
Writes cache/fullres_measurements.npz (one row per image, INDEX order) and figures/m7_measurements.png.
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
sys.path.insert(0, str(V2))
NAMES = ["width", "edge_roughness", "pitch", "pitch_strength", "band_centre"]


def measure(path):
    try:
        a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    except Exception:
        return [np.nan] * len(NAMES)
    b = a[..., 2] - 0.5 * (a[..., 0] + a[..., 1])
    tops, bots = [], []
    for x in range(0, a.shape[1] - 31, 32):
        prof = np.convolve(b[:, x:x + 32].mean(1), np.ones(9) / 9, mode="same")
        lo, hi = np.median(np.r_[prof[20:150], prof[-150:-20]]), np.quantile(prof, 0.9)
        if hi - lo < 10:
            continue
        lev = 0.5 * (lo + hi)
        above = np.flatnonzero(prof > lev)
        if len(above) < 50:
            continue
        i0, i1 = above[0], above[-1]
        t = i0 - 1 + (lev - prof[i0 - 1]) / (prof[i0] - prof[i0 - 1] + 1e-9) if i0 > 0 else float(i0)
        u = i1 + (prof[i1] - lev) / (prof[i1] - prof[i1 + 1] + 1e-9) if i1 + 1 < len(prof) else float(i1)
        tops.append(t); bots.append(u)
    if len(tops) < 20:
        return [np.nan] * len(NAMES)
    tops, bots = np.array(tops), np.array(bots)
    top, bot = np.median(tops), np.median(bots)
    width = bot - top
    rough = 0.5 * (tops.std() + bots.std())
    h = bot - top
    core = a[int(top + 0.2 * h):int(bot - 0.2 * h)].mean(2)
    sig = core - core.mean(1, keepdims=True)
    spec = np.abs(np.fft.rfft(sig, n=4096, axis=1)) ** 2
    ac = np.fft.irfft(spec.mean(0))[:1000]
    ac = ac / (ac[0] + 1e-9)
    k = 300 + int(np.argmax(ac[300:800]))
    y0, y1, y2 = ac[k - 1], ac[k], ac[k + 1]
    den = y0 - 2 * y1 + y2
    pitch = k + (0.5 * (y0 - y2) / den if den != 0 else 0.0)
    return [width, rough, pitch, y1, 0.5 * (top + bot)]


if __name__ == "__main__":
    ix = np.load(V2 / "data/index.npz")
    paths = [str(DATASET_ROOT / p) for p in ix["path"]]
    with Pool(12) as pool:
        vals = np.array(pool.map(measure, paths, chunksize=32), dtype=np.float32)
    (HERE / "cache").mkdir(exist_ok=True)
    np.savez(HERE / "cache/fullres_measurements.npz", values=vals, names=NAMES)
    print("images without a reading:", int(np.isnan(vals[:, 0]).sum()), "of", len(vals))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from data import load_labels
    L = load_labels()
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.2))
    for ax, k in zip(axes, [0, 1, 2]):
        for r in range(11):
            m = (L["rope"] == r) & L["keep"]
            st = L["stop"][m]; f = st / st.max()
            ok = ~np.isnan(vals[m, k])
            bins = np.linspace(0, 1, 21); c = np.digitize(f[ok], bins)
            ax.plot([f[ok][c == q].mean() for q in np.unique(c)], [vals[m, k][ok][c == q].mean() for q in np.unique(c)], lw=0.8, label=str(r + 1))
        ax.set_title(NAMES[k], fontsize=7); ax.set_xlabel("Fraction of life used")
    axes[0].set_ylabel("px (full resolution)"); axes[2].legend(frameon=False, fontsize=5, ncol=2)
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures/m7_measurements.png", dpi=200, bbox_inches="tight")
