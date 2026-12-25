"""Self-supervised rope pretraining with I-JEPA (Assran et al. 2023), one model per leave-one-rope-out fold, the
held-out rope's images excluded. Counterpart of ../round5_ssl/mae_pretrain.py: same encoder and initial weights, same
rope-band tiles (../round5_ssl/cache/band224x896.npy, half resolution, aspect ratio kept), same augmentation, optimiser,
schedule, epochs and feature format; only the objective differs. Settings fixed before any run (2026-12-23):

  Context encoder  ViT-B/16 initialised from timm 'vit_base_patch16_224.mae' (as the MAE), trained.
  Target encoder   EMA copy of the context encoder, momentum rising linearly from 0.996 to 1.0; no gradient.
  Masks (per batch) 4 target blocks on the 14 x 14 patch grid, each 15-20% of the patches, aspect ratio 0.75-1.5;
                   one context block of 85-100% of the patches (aspect 1) with the target patches removed.
  Predictor        narrow ViT: Linear(768, 384), learned positional embeddings, 6 blocks (384 wide, 12 heads),
                   mask tokens at the target positions, Linear(384, 768).
  Loss             smooth L1 between the predicted and the layer-normalised target-encoder features of the target
                   patches (as in the I-JEPA reference code).
  Training         AdamW lr 1e-4, weight decay 0.05, betas (0.9, 0.95), batch 128 (2 x 64 with gradient accumulation
                   if 128 does not fit next to the other jobs), 1 warm-up epoch, cosine; 40 epochs; bfloat16;
                   random horizontal tile position, random horizontal and vertical flips. No labels, loads or cycles.
  Features         the TARGET encoder (no masking) on the 4 tiles of every image; 14 x 14 patch tokens pooled to 2 x 2,
                   giving 16 tokens of size 768 per image (INDEX order) -> cache/ijepa_tokens_fold{K}.npy (float16).
  Also logs the loss per epoch and the mean per-dimension standard deviation of the target features (collapse check).

  python ijepa_pretrain.py --fold K --gpu G
"""
import argparse
import copy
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
R5 = HERE.parent / "round5_ssl"
BAND = R5 / "cache" / "band224x896.npy"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
P, T, G = 16, 224, 14  # patch, tile, grid


def block_mask(rng, scale, aspect):
    """Indices of a random rectangular block on the G x G grid covering about `scale` of the patches."""
    s = rng.uniform(*scale)
    a = math.exp(rng.uniform(math.log(aspect[0]), math.log(aspect[1])))
    h = max(1, min(G, int(round(math.sqrt(s * G * G * a)))))
    w = max(1, min(G, int(round(math.sqrt(s * G * G / a)))))
    top, left = rng.integers(0, G - h + 1), rng.integers(0, G - w + 1)
    return {r * G + c for r in range(top, top + h) for c in range(left, left + w)}


def sample_masks(rng):
    targets = [sorted(block_mask(rng, (0.15, 0.2), (0.75, 1.5))) for _ in range(4)]
    context = block_mask(rng, (0.85, 1.0), (1.0, 1.0)) - set().union(*map(set, targets))
    if len(context) < 10:  # safety: keep a usable context
        context = set(range(G * G)) - set().union(*map(set, targets))
    return sorted(context), targets


class Predictor(nn.Module):
    def __init__(self, d=768, pd=384, depth=6):
        super().__init__()
        self.inp = nn.Linear(d, pd)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, pd))
        self.pos = nn.Parameter(torch.zeros(1, G * G, pd))
        self.blocks = nn.ModuleList([Block(pd, 12, 4.0, qkv_bias=True) for _ in range(depth)])
        self.norm = nn.LayerNorm(pd)
        self.out = nn.Linear(pd, d)
        nn.init.normal_(self.mask_token, std=0.02)
        nn.init.normal_(self.pos, std=0.02)

    def forward(self, ctx, ctx_idx, tgt_idx):
        b = ctx.shape[0]
        x = self.inp(ctx) + self.pos[:, ctx_idx]
        m = self.mask_token.expand(b, len(tgt_idx), -1) + self.pos[:, tgt_idx]
        x = torch.cat([x, m], 1)
        for blk in self.blocks:
            x = blk(x)
        return self.out(self.norm(x[:, -len(tgt_idx):]))


def encode(enc, x, keep=None):
    x = enc.patch_embed(x) + enc.pos_embed[:, 1:]
    if keep is not None:
        x = x[:, keep]
    cls = (enc.cls_token + enc.pos_embed[:, :1]).expand(x.shape[0], -1, -1)
    return enc.norm(enc.blocks(torch.cat([cls, x], 1)))[:, 1:]


def to_input(u8, device):
    x = torch.as_tensor(u8, device=device).permute(0, 3, 1, 2).float() / 255.0
    return (x - MEAN.to(device)) / STD.to(device)


def main(fold, gpu, epochs=40, batch=128, lr=1e-4, smoke=False):
    device = f"cuda:{gpu}"
    out = HERE / "cache" / f"ijepa_tokens_fold{fold}.npy"
    if not smoke and out.exists() and (HERE / f"logs/ijepa_fold{fold}.json").exists():
        print("fold", fold, "already done", flush=True)
        return
    torch.manual_seed(1234 + fold)
    rng = np.random.default_rng(1234 + fold)
    ix = np.load(V2 / "data/index.npz")
    ok = np.load(R5 / "cache/band_ok.npy")
    band = np.load(BAND, mmap_mode="r")
    train = np.flatnonzero((ix["rope"] != fold) & ok)
    enc = timm.create_model("vit_base_patch16_224.mae", pretrained=True).to(device)
    tgt_enc = copy.deepcopy(enc).requires_grad_(False)
    pred = Predictor().to(device)
    params = list(enc.parameters()) + list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.05, betas=(0.9, 0.95))
    steps_per_epoch = 5 if smoke else len(train) // batch
    total = epochs * steps_per_epoch
    accum = 1

    def lr_at(step):
        if step < steps_per_epoch:
            return lr * (step + 1) / steps_per_epoch
        return 1e-6 + 0.5 * (lr - 1e-6) * (1 + math.cos(math.pi * (step - steps_per_epoch) / (total - steps_per_epoch)))

    def loss_on(imgs, ctx_idx, targets):
        with torch.no_grad():
            h = F.layer_norm(encode(tgt_enc, imgs).float(), (768,))
        ctx = encode(enc, imgs, torch.as_tensor(ctx_idx, device=device))
        loss = 0.0
        for t in targets:
            ti = torch.as_tensor(t, device=device)
            loss = loss + F.smooth_l1_loss(pred(ctx, torch.as_tensor(ctx_idx, device=device), ti).float(), h[:, ti])
        return loss / len(targets), h

    t0, log, spread, step = time.time(), [], [], 0
    enc.train(); pred.train()
    for ep in range(epochs):
        perm = rng.permutation(train)
        losses, sds = [], []
        for i in range(steps_per_epoch):
            idx = np.sort(perm[i * batch:(i + 1) * batch])
            x0 = rng.integers(0, 896 - T + 1, len(idx))
            tiles = np.stack([band[j, :, a:a + T] for j, a in zip(idx, x0)])
            if rng.random() < 0.5:
                tiles = tiles[:, :, ::-1]
            if rng.random() < 0.5:
                tiles = tiles[:, ::-1]
            imgs = to_input(np.ascontiguousarray(tiles), device)
            ctx_idx, targets = sample_masks(rng)
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            while True:
                try:
                    opt.zero_grad(set_to_none=True)
                    tot = 0.0
                    for part in imgs.chunk(accum):
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            loss, h = loss_on(part, ctx_idx, targets)
                        (loss / accum).backward()
                        tot += loss.item() / accum
                    break
                except torch.cuda.OutOfMemoryError:
                    if accum >= 4:
                        raise
                    accum *= 2
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    print(f"out of memory: gradient accumulation {accum} x {batch // accum}", flush=True)
            torch.nn.utils.clip_grad_norm_(params, 3.0)
            opt.step()
            m = 0.996 + (1.0 - 0.996) * step / max(total - 1, 1)
            with torch.no_grad():
                for pt, pc in zip(tgt_enc.parameters(), enc.parameters()):
                    pt.mul_(m).add_(pc.detach(), alpha=1 - m)
            losses.append(tot)
            sds.append(float(h.reshape(-1, 768).std(0).mean()))
            step += 1
        log.append(float(np.mean(losses)))
        spread.append(float(np.mean(sds)))
        print(f"fold {fold} epoch {ep + 1}/{epochs} loss {log[-1]:.4f} target sd {spread[-1]:.3f} "
              f"{(time.time() - t0) / 60:.1f} min (accum {accum})", flush=True)

    if smoke:
        print('smoke test ok, peak memory', round(torch.cuda.max_memory_allocated(device) / 2**30, 1), 'GB', flush=True)
        return
    # features of every image from the target encoder: 4 tiles x (2 x 2 pooled patch tokens) = 16 tokens of size 768
    tgt_enc.eval()
    n = len(ix["rope"])
    feats = np.lib.format.open_memmap(out, mode="w+", dtype=np.float16, shape=(n, 16, 768))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, n, 64):
            chunk = np.asarray(band[i:i + 64])
            tiles = np.concatenate([chunk[:, :, k * T:(k + 1) * T] for k in range(4)])
            tok = encode(tgt_enc, to_input(tiles, device)).float()
            tok = F.adaptive_avg_pool2d(tok.transpose(1, 2).reshape(-1, 768, G, G), 2).flatten(2).transpose(1, 2)
            b = len(chunk)
            feats[i:i + b] = tok.reshape(4, b, 4, 768).permute(1, 0, 2, 3).reshape(b, 16, 768).cpu().numpy().astype(np.float16)
    feats.flush()
    (HERE / f"logs/ijepa_fold{fold}.json").write_text(json.dumps({
        "fold": fold, "epochs": epochs, "loss": log, "target_sd": spread, "accum": accum,
        "n_train_images": int(len(train)), "minutes": (time.time() - t0) / 60}))
    print(f"fold {fold} done {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--smoke", action="store_true", help="5 steps, 1 epoch, nothing written")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    main(a.fold, a.gpu, 1 if a.smoke else a.epochs, smoke=a.smoke)
