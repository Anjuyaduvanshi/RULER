"""Self-supervised rope pretraining (design study, review round 5): masked autoencoder (MAE, He et al. 2022) on
rope-band tiles, one model per leave-one-rope-out fold, the held-out rope's images excluded.

  python mae_pretrain.py --fold K --gpu G [--epochs 40]

Encoder: ViT-B/16 initialised from the published MAE ImageNet weights (timm 'vit_base_patch16_224.mae') and
pretrained further on 224 x 224 tiles of the rope band (cache/band224x896.npy, made by crop_band.py): random
horizontal tile position, random horizontal and vertical flips, 75% of patches masked, normalised-pixel loss on the
masked patches, 4-block decoder of width 512. AdamW (lr 1e-4, weight decay 0.05, batch 128), 1 warm-up epoch, cosine.
No labels, loads or cycle counts are used.
Features: the trained encoder (no masking) on the 4 tiles of every image; the 14 x 14 patch tokens of a tile are
average-pooled to 2 x 2, giving 16 tokens of size 768 per image (INDEX order) -> cache/ssl_tokens_fold{K}.npy (float16).
--mask 0.5 trains with 50% masking and writes the same files with the suffix _m50.
Also writes logs/mae_fold{K}.json (loss per epoch) and figures/mae_fold{K}.png (reconstructions of held-out images).
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F
from timm.models.vision_transformer import Block
from torch import nn

V2 = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
BAND = HERE / "cache" / "band224x896.npy"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
P, T = 16, 224


class MAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = timm.create_model("vit_base_patch16_224.mae", pretrained=True)
        d, dd = self.enc.embed_dim, 512
        self.dec_embed = nn.Linear(d, dd)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dd))
        self.dec_pos = nn.Parameter(torch.zeros(1, 1 + (T // P) ** 2, dd))
        self.dec_blocks = nn.ModuleList([Block(dd, 16, 4.0, qkv_bias=True) for _ in range(4)])
        self.dec_norm = nn.LayerNorm(dd)
        self.dec_pred = nn.Linear(dd, P * P * 3)
        nn.init.normal_(self.mask_token, std=0.02)
        nn.init.normal_(self.dec_pos, std=0.02)

    def encode(self, x, keep=None):
        e = self.enc
        x = e.patch_embed(x) + e.pos_embed[:, 1:]
        if keep is not None:
            x = torch.gather(x, 1, keep[..., None].expand(-1, -1, x.shape[-1]))
        cls = (e.cls_token + e.pos_embed[:, :1]).expand(x.shape[0], -1, -1)
        return e.norm(e.blocks(torch.cat([cls, x], 1)))

    def forward(self, imgs, ratio=0.75):
        b, n = imgs.shape[0], (T // P) ** 2
        n_keep = int(n * (1 - ratio))
        order = torch.rand(b, n, device=imgs.device).argsort(1)
        restore = order.argsort(1)
        keep = order[:, :n_keep]
        lat = self.dec_embed(self.encode(imgs, keep))
        tokens = torch.cat([lat[:, 1:], self.mask_token.expand(b, n - n_keep, -1)], 1)
        tokens = torch.gather(tokens, 1, restore[..., None].expand(-1, -1, tokens.shape[-1]))
        x = torch.cat([lat[:, :1], tokens], 1) + self.dec_pos
        for blk in self.dec_blocks:
            x = blk(x)
        pred = self.dec_pred(self.dec_norm(x))[:, 1:]
        target = patchify(imgs)
        target = (target - target.mean(-1, keepdim=True)) / (target.var(-1, keepdim=True) + 1e-6).sqrt()
        mask = torch.ones(b, n, device=imgs.device)
        mask[:, :n_keep] = 0
        mask = torch.gather(mask, 1, restore)
        loss = (((pred - target) ** 2).mean(-1) * mask).sum() / mask.sum()
        return loss, pred, mask


def patchify(x):
    b = x.shape[0]
    h = T // P
    return x.reshape(b, 3, h, P, h, P).permute(0, 2, 4, 3, 5, 1).reshape(b, h * h, P * P * 3)


def unpatchify(p):
    b, h = p.shape[0], T // P
    return p.reshape(b, h, h, P, P, 3).permute(0, 5, 1, 3, 2, 4).reshape(b, 3, T, T)


def to_input(u8, device):
    x = torch.as_tensor(u8, device=device).permute(0, 3, 1, 2).float() / 255.0
    return (x - MEAN.to(device)) / STD.to(device)


def main(fold, gpu, epochs, batch=128, lr=1e-4, ratio=0.75):
    sfx = "" if abs(ratio - 0.75) < 1e-9 else f"_m{round(ratio * 100)}"
    device = f"cuda:{gpu}"
    torch.manual_seed(1234 + fold)
    rng = np.random.default_rng(1234 + fold)
    ix = np.load(V2 / "data/index.npz")
    ok = np.load(HERE / "cache/band_ok.npy")
    band = np.load(BAND, mmap_mode="r")
    train = np.flatnonzero((ix["rope"] != fold) & ok)
    held = np.flatnonzero((ix["rope"] == fold) & ok)
    model = MAE().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, betas=(0.9, 0.95))
    steps_per_epoch = len(train) // batch
    total = epochs * steps_per_epoch

    def lr_at(step):
        if step < steps_per_epoch:
            return lr * (step + 1) / steps_per_epoch
        return 1e-6 + 0.5 * (lr - 1e-6) * (1 + math.cos(math.pi * (step - steps_per_epoch) / (total - steps_per_epoch)))

    t0, log, step = time.time(), [], 0
    model.train()
    for ep in range(epochs):
        perm = rng.permutation(train)
        losses = []
        for i in range(steps_per_epoch):
            idx = np.sort(perm[i * batch:(i + 1) * batch])
            x0 = rng.integers(0, 896 - T + 1, len(idx))
            tiles = np.stack([band[j, :, a:a + T] for j, a in zip(idx, x0)])
            if rng.random() < 0.5:
                tiles = tiles[:, :, ::-1]
            if rng.random() < 0.5:
                tiles = tiles[:, ::-1]
            imgs = to_input(np.ascontiguousarray(tiles), device)
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _, _ = model(imgs, ratio)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            losses.append(loss.item())
            step += 1
        log.append(float(np.mean(losses)))
        print(f"fold {fold} epoch {ep + 1}/{epochs} loss {log[-1]:.4f} {(time.time() - t0) / 60:.1f} min", flush=True)

    # reconstructions of held-out images (never seen in pretraining)
    model.eval()
    sel = held[np.linspace(0, len(held) - 1, 4).astype(int)]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        imgs = to_input(np.stack([band[j, :, 336:560] for j in sel]), device)
        torch.manual_seed(0)
        _, pred, mask = model(imgs, ratio)
    tgt = patchify(imgs.float())
    pred = pred.float() * (tgt.var(-1, keepdim=True) + 1e-6).sqrt() + tgt.mean(-1, keepdim=True)
    rec = unpatchify(torch.where(mask[..., None] > 0, pred, tgt))
    masked = unpatchify(tgt * (1 - mask[..., None]))
    show = lambda t: ((t * STD.to(device) + MEAN.to(device)).clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy())
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 4, figsize=(10, 7.5))
    for c in range(4):
        for r, (img, name) in enumerate(((show(imgs), "original"), (show(masked), f"{round(ratio * 100)}% masked"), (show(rec), "reconstruction"))):
            axes[r, c].imshow(img[c]); axes[r, c].axis("off")
            if c == 0:
                axes[r, c].set_title(name, fontsize=9, loc="left")
    fig.suptitle(f"MAE ({round(ratio * 100)}% masking) pretrained without rope {fold + 1}: held-out images of rope {fold + 1}", fontsize=10)
    fig.tight_layout(); fig.savefig(HERE / f"figures/mae_fold{fold}{sfx}.png", dpi=110); plt.close(fig)

    # features of every image: 4 tiles x (2 x 2 pooled patch tokens) = 16 tokens of size 768
    n = len(ix["rope"])
    feats = np.lib.format.open_memmap(HERE / f"cache/ssl_tokens_fold{fold}{sfx}.npy", mode="w+", dtype=np.float16, shape=(n, 16, 768))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, n, 64):
            chunk = np.asarray(band[i:i + 64])
            tiles = np.concatenate([chunk[:, :, k * T:(k + 1) * T] for k in range(4)])  # (4b, 224, 224, 3), tile-major
            tok = model.encode(to_input(tiles, device))[:, 1:].float()  # (4b, 196, 768)
            tok = F.adaptive_avg_pool2d(tok.transpose(1, 2).reshape(-1, 768, 14, 14), 2).flatten(2).transpose(1, 2)
            b = len(chunk)
            tok = tok.reshape(4, b, 4, 768).permute(1, 0, 2, 3).reshape(b, 16, 768)
            feats[i:i + b] = tok.cpu().numpy().astype(np.float16)
    feats.flush()
    (HERE / f"logs/mae_fold{fold}{sfx}.json").write_text(json.dumps({"fold": fold, "mask_ratio": ratio, "epochs": epochs, "loss": log, "n_train_images": int(len(train)),
                                                              "minutes": (time.time() - t0) / 60}))
    print(f"fold {fold} done {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--mask", type=float, default=0.75, help="masking ratio; outputs get the suffix _m<percent> unless 0.75")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    main(a.fold, a.gpu, a.epochs, ratio=a.mask)
