"""Small image-free learned baseline (reviews of 2026-12-22, R1-M2 / R2-C1): a multilayer perceptron on the two
record inputs only, the standardised and clipped log load and the standardised log(1 + cycles run), with the same
two outputs and the same targets as the proposed model (share of life left with the boundary-weighted Huber loss,
remaining cycles / r_max with the MSE term, weights 1 and 0.1; no load classifier).

Settings fixed before running (no choice is made on any test rope): 2 -> 32 -> 32 (GELU) -> two sigmoid outputs
(1,218 parameters), AdamW lr 1e-3, weight decay 1e-4, batch 64 inspections, 100 epochs, final weights, 3 seeds
(42 + test + 100 * seed), leave-one-rope-out. Inputs and targets are built exactly as in Rope_RUL_v2/train.py.

  python imagefree_mlp.py            writes out/imagefree_mlp/<rope>.json (same format as variants8.py)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

V2 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(V2))
from data import load_labels  # noqa: E402
from model import boundary_weights  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "imagefree_mlp"
EPOCHS, LR, WD, BATCH, SEEDS, HIDDEN = 100, 1e-3, 1e-4, 64, 3, 32


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(2, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, HIDDEN), nn.GELU())
        self.rem = nn.Linear(HIDDEN, 1)
        self.left = nn.Linear(HIDDEN, 1)

    def forward(self, x):
        h = self.body(x)
        return torch.sigmoid(self.rem(h)).squeeze(1), torch.sigmoid(self.left(h)).squeeze(1)


def run(test: int) -> None:
    t0 = time.time()
    L = load_labels()
    rope, stop, keep, lives, loads = L["rope"], L["stop"], L["keep"], L["lives"], L["loads"]
    train_ropes = [r for r in range(len(L["names"])) if r != test]
    # one row per inspection (stop): first photo of each kept stop
    key = rope.astype(np.int64) * 100000 + stop
    _, first = np.unique(np.where(keep, key, -1), return_index=True)
    first = first[keep[first]]
    r_of = rope[first]
    tr, te = np.isin(r_of, train_ropes), r_of == test
    rem_cycles = L["rem_cycles"][first].astype(np.float64)
    elapsed = lives[r_of] - rem_cycles
    left = L["rul_norm"][first].astype(np.float64)
    max_rem = rem_cycles[tr].max()

    log_loads = np.log(loads.astype(np.float64))
    ll = (log_loads - log_loads[train_ropes].mean()) / log_loads[train_ropes].std()
    ll = np.clip(ll, ll[train_ropes].min(), ll[train_ropes].max())
    a = np.log1p(elapsed)
    # train.py standardises log cycles over the training photos; weight each stop by its photo count to match
    photos = np.array([np.sum((key == key[f]) & keep) for f in first])
    mu = np.average(a[tr], weights=photos[tr])
    sd = np.sqrt(np.average((a[tr] - mu) ** 2, weights=photos[tr]))
    x = np.stack([ll[r_of], (a - mu) / sd], 1).astype(np.float32)
    xt, xe = torch.as_tensor(x[tr]), torch.as_tensor(x[te])
    yrem = torch.as_tensor(np.minimum(rem_cycles[tr] / max_rem, 1.0), dtype=torch.float32)
    yleft = torch.as_tensor(left[tr], dtype=torch.float32)

    preds, used = [], []
    for seed in range(SEEDS):
        torch.manual_seed(42 + test + 100 * seed)
        model = MLP()
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
        n = len(xt)
        for _ in range(EPOCHS):
            perm = torch.randperm(n)
            for i in range(0, n - BATCH + 1, BATCH):
                b = perm[i:i + BATCH]
                rem_hat, left_hat = model(xt[b])
                huber = (F.huber_loss(left_hat, yleft[b], delta=0.1, reduction="none") * boundary_weights(yleft[b])).mean()
                loss = huber + 0.1 * F.mse_loss(rem_hat, yrem[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            rem_hat, left_hat = model(xe)
        preds.append((rem_hat.numpy() * max_rem).tolist())
        used.append((1 - left_hat.numpy()).tolist())
    order = np.argsort(stop[first][te])
    out = {"variant": "imagefree_mlp", "fold": str(test), "tests": [test], "max_rem": float(max_rem),
           "test_rope": r_of[te][order].tolist(), "true_rem": rem_cycles[te][order].tolist(),
           "elapsed": elapsed[te][order].tolist(),
           "rem_per_seed": [np.array(p)[order].tolist() for p in preds],
           "used_per_seed": [np.array(u)[order].tolist() for u in used],
           "parameters": sum(p.numel() for p in MLP().parameters()), "minutes": (time.time() - t0) / 60}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{test}.json").write_text(json.dumps(out))
    print("imagefree_mlp", test, f"{out['minutes']:.1f} min", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    for k in (range(11) if len(sys.argv) < 2 else [int(v) for v in sys.argv[1:]]):
        run(k)
