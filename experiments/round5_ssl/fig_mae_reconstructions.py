"""Supplementary figure: what the rope-pretrained masked autoencoder (75% masking) reconstructs on held-out ropes.

  MPLBACKEND=Agg python fig_mae_reconstructions.py

Uses the reconstruction images saved by mae_pretrain.py (figures/mae_fold{K}.png: for the rope held out in fold K, four
images as original, with 75% of the patches hidden, and reconstructed). The image tiles are cut out of those files and
shown for three held-out ropes, two images each, with the text set in Times New Roman at 14 pt (fig14.py).
Writes Rope_RUL_v2/figures/fig_mae_reconstructions.{pdf,png}.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
V2 = HERE.parents[2]
sys.path.insert(0, str(V2))
from fig14 import to14  # noqa: E402

ROPES = [(1, "Rope 2, 60 kN"), (5, "Rope 6, 200 kN"), (9, "Rope 10, 280 kN")]  # (fold = rope index, label)
IMAGES = (0, 2)  # which of the four saved images of each rope
ROWS = ("original", "75% of patches hidden", "reconstruction")


def runs(idx, min_len=50):
    out, start, prev = [], idx[0], idx[0]
    for v in idx[1:]:
        if v != prev + 1:
            out.append((start, prev)); start = v
        prev = v
    out.append((start, prev))
    return [r for r in out if r[1] - r[0] > min_len]


def tiles(path):
    """The 3 x 4 image tiles of a saved reconstruction figure (rows: original, masked, reconstruction)."""
    im = mpimg.imread(path)[..., :3]
    dark = im.mean(-1) < 0.97
    rows, cols = runs(np.where(dark.sum(1) > 200)[0]), runs(np.where(dark.sum(0) > 150)[0])
    assert len(rows) == 3 and len(cols) == 4, (path, rows, cols)
    return [[im[r0:r1 + 1, c0:c1 + 1] for (c0, c1) in cols] for (r0, r1) in rows]


fig, axes = plt.subplots(len(ROPES), 3 * len(IMAGES), figsize=(7.2, 3.9))
for i, (fold, label) in enumerate(ROPES):
    t = tiles(HERE / "figures" / f"mae_fold{fold}.png")
    for a, img in enumerate(IMAGES):
        for r, name in enumerate(ROWS):
            ax = axes[i, 3 * a + r]
            ax.imshow(t[r][img]); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                ax.set_title(name, fontsize=6)
    axes[i, 0].set_ylabel(label, fontsize=6)
fig.tight_layout(pad=0.3, w_pad=0.3, h_pad=0.6)
to14(fig)
out = V2 / "figures" / "fig_mae_reconstructions"
for ext in ("pdf", "png"):
    fig.savefig(out.with_suffix("." + ext), dpi=200, bbox_inches="tight")
print("wrote", out.with_suffix(".png"))
