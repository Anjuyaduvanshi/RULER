"""R6-M1(a)1, pixel-level control: frozen ViT-H/14 tokens of images in which either the rope band or the background
is blanked out BEFORE encoding (token-level splits are not clean, because the 32 attention layers mix information
across the whole image). Same backbone, resizing, normalisation and 4 x 4 pooling as Rope_RUL_v2/prepare.py.

  python extract_masked.py --mode bg|rope --gpu G

Rope rows: 80-183 of the 256-pixel image (the rope lies in rows 88-175; band centres 572-661 of 1200 rows at the
1st/99th percentile, rope about 350 px wide, so a margin of 8 rows). bg: rope rows set to the ImageNet mean colour
(zero after normalisation), i.e. only the background is seen; rope: all other rows set to it, i.e. only the rope band.
Check: the unmasked path reproduces the stored tokens on 256 images. Writes cache/vit_tokens_{mode}.npy (float16,
images x 16 x 1280, INDEX order) and figures/masked_examples_{mode}.png.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F

V2 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(V2))
from config import EMBED_DIM, IMAGES, MEAN, STD, TOKENS, VIT_MODEL  # noqa: E402

HERE = Path(__file__).resolve().parent
R0, R1 = 80, 184

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", required=True); ap.add_argument("--gpu", type=int, default=0)
    a = ap.parse_args()
    device = f"cuda:{a.gpu}"
    vit = timm.create_model(VIT_MODEL, pretrained=True, num_classes=0, global_pool="").to(device).eval().half()
    cache = np.load(IMAGES, mmap_mode="r"); n = len(cache)
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1); std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    keep = torch.zeros(256, dtype=torch.bool, device=device)
    keep[R0:R1] = True
    if a.mode == "bg":
        keep = ~keep

    def encode(idx, masked=True):
        x = torch.from_numpy(np.ascontiguousarray(cache[idx])).to(device).permute(0, 3, 1, 2).float() / 255
        if masked:
            x = torch.where(keep.view(1, 1, 256, 1), x, mean.expand_as(x[:1]))
        x = F.interpolate(x, size=(224, 224), mode="bilinear", antialias=True, align_corners=False)
        t = vit.forward_features(((x - mean) / std).half())[:, 1:, :]
        g = t.reshape(len(idx), 16, 16, EMBED_DIM).permute(0, 3, 1, 2)
        return F.avg_pool2d(g.float(), 4).flatten(2).transpose(1, 2), x

    with torch.inference_mode():
        ref = np.load(TOKENS, mmap_mode="r")
        idx = np.arange(0, n, n // 256)[:256]
        t, _ = encode(idx, masked=False)
        err = float((t.half().float().cpu() - torch.from_numpy(np.asarray(ref[idx], np.float32))).abs().max())
        print("max abs difference to stored tokens (unmasked):", err, flush=True)
        out = np.lib.format.open_memmap(HERE / f"cache/vit_tokens_{a.mode}.npy", mode="w+", dtype=np.float16, shape=(n, 16, EMBED_DIM))
        for s in range(0, n, 128):
            idx = np.arange(s, min(s + 128, n))
            t, x = encode(idx)
            out[idx] = t.half().cpu().numpy()
            if s == 0:
                ex = ((x[:2] * std + mean) * 0 + x[:2]).permute(0, 2, 3, 1).cpu().numpy()
        out.flush()
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(6, 3))
    for ax, im in zip(axes, ex):
        ax.imshow(np.clip(im, 0, 1)); ax.axis("off")
    fig.suptitle(f"Encoder input, mode '{a.mode}' (first two images)", fontsize=9)
    fig.savefig(HERE / f"figures/masked_examples_{a.mode}.png", dpi=120); print("done", flush=True)
