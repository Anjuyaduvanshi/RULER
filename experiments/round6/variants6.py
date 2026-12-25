"""Round-6 design study (reviewer round 6, R6-M1/M2/M6): copy of ../round5_ssl/variants_ssl.py with the round-6
variants added; outputs only in this folder (out/<variant>/<fold>.json). Nothing in Rope_RUL_v2 is modified.

Round-6 variants (all post hoc; same protocol, settings and seeds as the final model):
  imgonly_bg / imgonly_band      images only (no load, no cycles run, no load-classifier loss) on the 8 ViT-H/14
                                 background tokens (rows 0 and 3 of the 4 x 4 grid; the rope lies in rows 88-175 of
                                 256 px, i.e. in grid rows 1-2) or on the 8 rope-band tokens (rows 1-2)   (R6-M1a1)
  vit_delta[_bg|_band]           full model (load + cycles run) on ViT-H/14 tokens as change from the mean of the
                                 rope's first 5 inspections at the same camera position, maximum over the images
                                 (as ssl_delta, but with the model's own ViT-H/14 features); _bg/_band: token subset
                                 (R6-M2b, c)
  imgonly_vit_delta[_bg|_band]   images only on the same change tokens (R6-M1a1)
  ssl_delta_meanpool             MAE change tokens (75%) with mean instead of maximum over the images (R6-M2b)
  ssl_maxpool                    raw MAE tokens (75%) with maximum instead of mean over the images (R6-M2b)
  imgonly_ssl_delta_m50          images only on the MAE change tokens of the 50%-masked MAE (R6-M6.3)
  imgonly_pixbg / imgonly_pixrope  images only on ViT-H/14 tokens of images whose rope band (pixbg) or background
                                 (pixrope) was blanked before encoding (extract_masked.py)   (R6-M1a1)
  vit_delta_pixbg                full model, change tokens of the background-only images, maximum (R6-M2c)
Round-5 header follows.

Round-5 design study: the proposed model on self-supervised rope features (copy of ../round4/variants.py with the
round-5 variants added; outputs only in this folder).

  python variants_ssl.py --variant NAME --fold K --gpu G        (K = test rope 0..10, or lolo60 / lolo150 / lolo200)

Same protocol as Rope_RUL_v2/train.py (copied below, not modified there): leave-one-rope-out, 20 epochs, final
weights, seeds 42 + test + 100 * seed, AdamW 3e-5, batch 8 inspections, same loss. Each seed's predictions are stored.

Round-5 variants (tokens from mae_pretrain.py, MAE pretrained without the fold's test rope, d = 768):
  ssl        rope-pretrained tokens (16 per image: 4 band tiles x 2 x 2) in place of the frozen ViT-H/14 tokens
  ssl_m50, ssl_delta_m50  the same, from the MAE pretrained with 50% masking
  imgonly    images only: the final model with the load input and the cycles run set to one constant for every rope,
             and no load-classifier loss (frozen ViT-H/14 tokens)
  imgonly_ssl_delta  the same, on the ssl_delta tokens (75% masking, change from the first 5 inspections, worst section)
  ssl_delta  the same tokens minus the mean tokens of the rope's own first 5 inspections at the same camera position
             (available early in a rope's life, no labels), and the maximum instead of the mean over the images
             (worst section)
Round-4 variants (R4 = reviewer round 4), kept unchanged:
  proposed   the final model, re-run with per-seed predictions stored (R4-M1.4)
  const      every image's 16 tokens replaced by the mean tokens of the training images of the fold (R4-M1.1)
  swap       each inspection's images replaced by those of another rope at the nearest fraction of life
             (a same-load rope if one exists, else any other rope; training ropes never see the test rope) (R4-M1.2)
  catload    the earlier configuration's categorical load embedding and per-class gate, nearest trained class (R4-M1.3)
  residual   log N = log N_lookup(L) + g(.): RUL head outputs g (zero-initialised), N_lookup from the load-life lookup
             (inner leave-one-out for training ropes) (R4-M4c)
  tiles      4 tokens per image from frozen ViT-H/14 features of 4 crops of the rope band at about 2.2x reduction
             (features.h5 'tiles_mean', computed earlier for the comparison methods) instead of the full frame (R4-M2c)
  dinov2     DINOv2 ViT-B/14 tokens (self-supervised backbone, d = 768) of the full frame, pooled to 4 x 4 (R4-M2c)
  maxpool    maximum instead of mean over the images of an inspection (R4-m1)
  noweight   boundary weights w(q) = 1 in the loss (R4-m2)
  lolo       proposed model, all ropes of one load level held out (R4-M6b); folds lolo60 / lolo150 / lolo200
Writes out/<variant>/<fold>.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

V2 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(V2))
import model as model_module  # noqa: E402
from config import (EPOCHS, LAMBDA_HUBER, LAMBDA_LOAD_CLS, LAMBDA_MSE_AUX, LOAD_KN_LEVELS, LR, MAX_PHOTOS, SEEDS,  # noqa: E402
                    STOPS_PER_BATCH, TOKENS, WARMUP_EPOCHS, WEIGHT_DECAY)
from data import load_labels  # noqa: E402
from model import RopeRUL, boundary_weights  # noqa: E402
from train import nearest_load_indices  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
SSL_VARIANTS = ("ssl", "ssl_delta", "ssl_m50", "ssl_delta_m50", "imgonly_ssl_delta",
                "ssl_delta_meanpool", "ssl_maxpool", "imgonly_ssl_delta_m50")
IMGONLY = ("imgonly", "imgonly_ssl_delta", "imgonly_bg", "imgonly_band", "imgonly_vit_delta", "imgonly_vit_delta_bg",
           "imgonly_vit_delta_band", "imgonly_ssl_delta_m50", "imgonly_pixbg", "imgonly_pixrope")  # no load, no cycles run, no load-classifier loss
VIT_DELTA = ("vit_delta", "vit_delta_bg", "vit_delta_band", "imgonly_vit_delta", "imgonly_vit_delta_bg", "imgonly_vit_delta_band",
             "vit_delta_pixbg")
PIXMASK = {"imgonly_pixbg": "bg", "imgonly_pixrope": "rope", "vit_delta_pixbg": "bg"}
BG_ROWS = [0, 1, 2, 3, 12, 13, 14, 15]    # grid rows 0 and 3 of the 4 x 4 token grid (row-major): background only
BAND_ROWS = [4, 5, 6, 7, 8, 9, 10, 11]    # grid rows 1 and 2: the rope band
MAXPOOL = ("maxpool", "ssl_delta", "ssl_delta_m50", "imgonly_ssl_delta", "ssl_maxpool", "imgonly_ssl_delta_m50") + VIT_DELTA
SSL = HERE.parent / "round5_ssl" / "cache"
FEATURES_H5 = Path(__file__).resolve().parents[2] / "data" / "prepared" / "features.h5"
DINO_TOKENS = HERE.parent / "round4" / "cache" / "dinov2_base_tokens.npy"
LOLO = {"lolo60": [0, 1, 6], "lolo150": [3, 4, 8], "lolo200": [2, 5]}


class Variant(RopeRUL):
    """RopeRUL with optional changes. All RopeRUL modules are created first, in the same order, so the default
    variant has the same initial weights for a seed as the final model."""

    def __init__(self, load_mode="continuous", head="standard", pool="mean"):
        super().__init__()
        self.load_mode, self.head, self.pool = load_mode, head, pool
        if load_mode == "categorical":  # as comparison/code/dart_model.py: class embedding -> proj; one gate per class
            self.load_emb = nn.Embedding(len(LOAD_KN_LEVELS), self.load_in[0].out_features)
            self.gates = nn.Parameter(torch.zeros(len(LOAD_KN_LEVELS)))
        if head == "residual":  # g = log N / N_lookup; starts at g = 0, i.e. at the lookup
            last = self.rul_head[2]
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
            self.rul_head[3] = nn.Identity()

    def fuse(self, visual, load):
        if self.load_mode == "continuous":
            return super().fuse(visual, load)
        idx = load.long()
        token = self.proj(self.load_emb(idx)).unsqueeze(1)
        alpha = torch.sigmoid(self.gates[idx])[:, None, None]
        context = torch.cat([token, token], dim=1)
        attn, _ = self.cross_attn(self.norm1(visual), context, context, need_weights=False)
        fused = visual + alpha * attn
        return (fused + self.ffn(self.norm2(fused))).mean(dim=1)

    def inspections(self, visual, load, mask):
        if self.pool == "mean":
            return super().inspections(visual, load, mask)
        b, n = mask.shape
        feats = self.fuse(visual.flatten(0, 1), load.repeat_interleave(n)).view(b, n, -1)
        return feats.masked_fill(~mask[:, :, None], float("-inf")).max(dim=1).values


def lookup_life(loads, lives, train, target_load):
    """Image-free load-life lookup (manuscript Sec. 6.4): mean life at the load, else log-log interpolation, clipped."""
    L = np.array(sorted(set(loads[train].tolist())), dtype=float)
    N = np.array([lives[[i for i in train if loads[i] == l]].mean() for l in L])
    x = np.clip(target_load, L.min(), L.max())
    return float(np.exp(np.interp(np.log(x), np.log(L), np.log(N))))


def change_tokens(tok):
    """Tokens minus the mean tokens of the same rope's first 5 inspections at the same camera position (as round 5;
    computed per rope in float32, returned as float16)."""
    ix = np.load(V2 / "data/index.npz")
    out = np.empty(tok.shape, np.float16)
    for r in np.unique(ix["rope"]):
        rows = np.flatnonzero(ix["rope"] == r)
        t = np.asarray(tok[rows], dtype=np.float32)
        st, sl = ix["stop"][rows], ix["slot"][rows]
        early = np.isin(st, np.unique(st)[:5])
        allmean = t[early].mean(0)
        for s in np.unique(sl):
            e = early & (sl == s)
            t[sl == s] -= t[e].mean(0) if e.any() else allmean
        out[rows] = t.astype(np.float16)
    return out


def build_tokens(variant, L, train_idx, fold=None):
    """(images, K, d) float16 array in INDEX order."""
    if variant in SSL_VARIANTS:
        sfx = "_m50" if variant.endswith("_m50") else ""
        tok = np.load(SSL / f"ssl_tokens_fold{int(fold)}{sfx}.npy")
        if "ssl_delta" in variant:
            tok = change_tokens(tok)
        return tok
    if variant in PIXMASK:
        tok = np.load(HERE / "cache" / f"vit_tokens_{PIXMASK[variant]}.npy", mmap_mode="r")
        return change_tokens(tok) if variant in VIT_DELTA else np.ascontiguousarray(tok)
    if variant in ("imgonly_bg", "imgonly_band") or variant in VIT_DELTA:
        tok = np.load(TOKENS, mmap_mode="r")
        if variant.endswith("_bg"):
            tok = tok[:, BG_ROWS]
        elif variant.endswith("_band"):
            tok = tok[:, BAND_ROWS]
        return change_tokens(tok) if variant in VIT_DELTA else np.ascontiguousarray(tok)
    if variant == "tiles":
        import h5py
        ix = np.load(V2 / "data/index.npz")
        with h5py.File(FEATURES_H5, "r") as f:
            assert np.array_equal(f["rope"][:], ix["rope"]) and np.allclose(f["time"][:], ix["time"]), "order differs"
            return f["tiles_mean"][:]
    if variant == "dinov2":
        return np.load(DINO_TOKENS)
    tok = np.load(TOKENS)
    if variant == "const":
        mean = tok[train_idx].astype(np.float32).mean(axis=0).astype(np.float16)
        tok = np.broadcast_to(mean, tok.shape)
    return tok


def run(variant: str, fold: str, gpu: int, seeds: int = SEEDS) -> None:
    device = f"cuda:{gpu}"
    t0 = time.time()
    L = load_labels()
    rope, stop, keep, lives, loads = L["rope"], L["stop"], L["keep"], L["lives"], L["loads"]
    tests = LOLO[fold] if fold in LOLO else [int(fold)]
    seed_base = 42 + (min(tests) if fold in LOLO else tests[0])
    train_ropes = [r for r in range(len(L["names"])) if r not in tests]
    train_idx = np.flatnonzero(np.isin(rope, train_ropes) & keep)
    test_idx = np.flatnonzero(np.isin(rope, tests) & keep)
    all_idx = np.concatenate([train_idx, test_idx])
    n_train = len(train_idx)
    max_rem = float(L["rem_cycles"][train_idx].max())

    load_idx_np = nearest_load_indices(loads, train_ropes)
    load_idx = torch.as_tensor(load_idx_np, device=device)
    log_loads = np.log(loads.astype(np.float64))
    log_load = torch.as_tensor((log_loads - log_loads[train_ropes].mean()) / log_loads[train_ropes].std(), dtype=torch.float32, device=device)
    log_load = log_load.clamp(float(log_load[train_ropes].min()), float(log_load[train_ropes].max()))
    load_input = load_idx.float() if variant == "catload" else log_load  # what fuse() receives per rope
    if variant in IMGONLY:
        load_input = torch.zeros_like(log_load)  # the same value for every rope: no load information

    if variant == "dinov2" or variant in SSL_VARIANTS:
        model_module.EMBED_DIM = 768  # RopeRUL reads this module global when it builds its layers
    tokens = torch.as_tensor(np.ascontiguousarray(build_tokens(variant, L, train_idx, fold)), device=device)
    gidx = torch.as_tensor(all_idx, device=device)
    rope_t = torch.as_tensor(rope[all_idx], device=device)
    rul_t = torch.as_tensor(L["rul_norm"][all_idx], device=device)
    rem_t = torch.as_tensor(np.minimum(L["rem_cycles"][all_idx] / max_rem, 1.0), dtype=torch.float32, device=device)
    elapsed = lives[rope[all_idx]] - L["rem_cycles"][all_idx]
    a = np.log1p(elapsed)
    cycles_t = torch.as_tensor((a - a[:n_train].mean()) / a[:n_train].std(), dtype=torch.float32, device=device)
    if variant in IMGONLY:
        cycles_t = torch.zeros_like(cycles_t)  # no cycles-run information

    # residual variant: reference life per photo (inner leave-one-out lookup for training ropes, lookup for test ropes)
    n_ref = np.empty(len(all_idx))
    for r in range(len(L["names"])):
        pool_r = [q for q in train_ropes if q != r]
        n_ref[rope[all_idx] == r] = lookup_life(loads, lives.astype(float), pool_r, loads[r])
    nref_t = torch.as_tensor(n_ref, dtype=torch.float32, device=device)
    elapsed_t = torch.as_tensor(elapsed, dtype=torch.float32, device=device)

    stop_key = rope[all_idx].astype(np.int64) * 100000 + stop[all_idx]
    groups = {}
    for part, pos in (("train", np.arange(n_train)), ("test", np.arange(n_train, len(all_idx)))):
        keys, inverse = np.unique(stop_key[pos], return_inverse=True)
        g, fill = np.full((len(keys), MAX_PHOTOS), -1, dtype=np.int64), np.zeros(len(keys), dtype=np.int64)
        for p, k in zip(pos, inverse):
            if fill[k] < MAX_PHOTOS:
                g[k, fill[k]] = p
                fill[k] += 1
        groups[part] = g

    # image rows used for the tokens: the inspection's own photos, or (swap) those of a partner inspection
    img_groups = {k: v.copy() for k, v in groups.items()}
    swap_info = []
    if variant == "swap":
        rng = np.random.default_rng(1000 + seed_base)
        frac = elapsed / lives[rope[all_idx]]
        rows_of = {}  # rope -> (fractions, group part, row index), over the ropes the fold may use for that part
        for part in ("train", "test"):
            for row, g in enumerate(groups[part]):
                r = int(rope[all_idx][g[0]])
                rows_of.setdefault(r, []).append((frac[g[0]], part, row))
        for part in ("train", "test"):
            for row, g in enumerate(groups[part]):
                r = int(rope[all_idx][g[0]])
                cands = [q for q in train_ropes if q != r and loads[q] == loads[r]] or [q for q in train_ropes if q != r]
                q = int(rng.choice(cands))
                fr = np.array([x[0] for x in rows_of[q]])
                j = int(np.argmin(np.abs(fr - frac[g[0]])))
                _, qpart, qrow = rows_of[q][j]
                img_groups[part][row] = groups[qpart][qrow]
                swap_info.append(abs(fr[j] - frac[g[0]]))
    groups = {k: torch.as_tensor(v, device=device) for k, v in groups.items()}
    img_groups = {k: torch.as_tensor(v, device=device) for k, v in img_groups.items()}

    def inspect(model, lab_rows, img_rows):
        mask, first, safe = img_rows >= 0, lab_rows[:, 0], img_rows.clamp(min=0)
        return model.inspections(tokens[gidx[safe]].float(), load_input[rope_t[first]], mask), first

    def predict(model):
        model.eval()
        with torch.no_grad():
            lab, img = groups["test"], img_groups["test"]
            s = torch.cat([inspect(model, a_, b_)[0] for a_, b_ in zip(lab.split(128), img.split(128))])
            first = lab[:, 0]
            s = model.cycles_block(s, cycles_t[first])
            heads = model.heads(s)
            if variant == "residual":
                rem = (nref_t[first] * torch.exp(heads["rem_norm"]) - elapsed_t[first]).clamp(min=0) / max_rem
            else:
                rem = heads["rem_norm"]
            used = 1.0 - heads["rul_norm"]
        model.train()
        return rem.float().cpu().numpy(), used.float().cpu().numpy()

    def loss_of(out, at):
        w = boundary_weights(rul_t[at]) if variant != "noweight" else torch.ones_like(rul_t[at])
        huber = (F.huber_loss(out["rul_norm"], rul_t[at], delta=0.1, reduction="none") * w).mean()
        if variant == "residual":
            rem_pred = (nref_t[at] * torch.exp(out["rem_norm"]) - elapsed_t[at]) / max_rem
        else:
            rem_pred = out["rem_norm"]
        return (LAMBDA_HUBER * huber + LAMBDA_MSE_AUX * F.mse_loss(rem_pred, rem_t[at])
                + (0.0 if variant in IMGONLY else LAMBDA_LOAD_CLS) * F.cross_entropy(out["load_logits"], load_idx[rope_t[at]]))

    kwargs = {"catload": dict(load_mode="categorical"), "residual": dict(head="residual")}.get(variant, {})
    if variant in MAXPOOL:
        kwargs = dict(pool="max")
    n_stops = len(groups["train"])
    preds, used_preds, losses = [], [], []
    for seed in range(seeds):
        torch.manual_seed(seed_base + 100 * seed)
        model = Variant(**kwargs).to(device)
        optimizer = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS - WARMUP_EPOCHS, eta_min=1e-7)
        losses.append([])
        for epoch in range(1, EPOCHS + 1):
            epoch_loss = []
            if epoch <= WARMUP_EPOCHS:
                for group in optimizer.param_groups:
                    group["lr"] = LR * epoch / WARMUP_EPOCHS
            perm = torch.randperm(n_stops).numpy()
            for i in range(0, n_stops - STOPS_PER_BATCH + 1, STOPS_PER_BATCH):
                batch = torch.as_tensor(perm[i:i + STOPS_PER_BATCH], device=device)
                s, at = inspect(model, groups["train"][batch], img_groups["train"][batch])
                s = torch.stack([model.cycles_block(s[j:j + 1], cycles_t[at[j:j + 1]])[0] for j in range(len(batch))])
                loss = loss_of(model.training_heads(s), at)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss.append(loss.item())
            losses[-1].append(float(np.mean(epoch_loss)))
            if epoch > WARMUP_EPOCHS:
                scheduler.step()
        rem, used = predict(model)
        preds.append(rem)
        used_preds.append(used)

    first = groups["test"][:, 0].cpu().numpy()
    out = {"variant": variant, "fold": fold, "tests": tests, "max_rem": max_rem,
           "test_rope": rope[all_idx][first].tolist(), "true_rem": L["rem_cycles"][all_idx][first].tolist(),
           "elapsed": elapsed[first].tolist(),
           "rem_per_seed": [(p * max_rem).tolist() for p in preds], "used_per_seed": [u.tolist() for u in used_preds],
           "loss": losses, "minutes": (time.time() - t0) / 60, "gpu": gpu,
           "swap_max_fraction_gap": float(max(swap_info)) if swap_info else None}
    (OUT / variant).mkdir(parents=True, exist_ok=True)
    (OUT / variant / f"{fold}.json").write_text(json.dumps(out))
    print(variant, fold, f"{out['minutes']:.1f} min", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True)
    p.add_argument("--fold", required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--seeds", type=int, default=SEEDS)
    a = p.parse_args()
    torch.set_num_threads(2)
    run(a.variant, a.fold, a.gpu, a.seeds)
