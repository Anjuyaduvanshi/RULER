"""Leave-one-rope-out training of the final model: train on the other 10 ropes, predict every stop of the held-out rope.

  python train.py --rope 0..10 --gpu 0|1      (run_all.sh runs all 11 ropes on both GPUs)

Each fold trains for all 20 epochs with 3 seeds and uses the final weights; nothing is chosen on the test rope.
Writes results/predictions/rope<k>.json with, per stop, log(1 + predicted remaining cycles) and the predicted
fraction of life used (from the earlier configuration's stage head, which predicts the share of life left), and the training loss
per epoch. Saves the figure figures/training/rope<k>: loss per epoch for each seed, and true vs predicted RUL and
fraction of life used on the held-out rope.
"""
import argparse
import json

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

import plots
from config import EPOCHS, LOAD_KN_LEVELS, LR, MAX_PHOTOS, PREDICTIONS, SEEDS, STOPS_PER_BATCH, TOKENS, WARMUP_EPOCHS, WEIGHT_DECAY
from data import load_labels, truth
from model import RopeRUL, loss_fn


def nearest_load_indices(loads, train_ropes):
    """Load class of each rope for the auxiliary classifier: its own load if trained, else the nearest trained one."""
    trained = sorted({int(loads[r]) for r in train_ropes})
    return np.array([LOAD_KN_LEVELS.index(min(trained, key=lambda t: abs(t - int(x)))) for x in loads])


def run(test: int, gpu: int) -> None:
    device = f"cuda:{gpu}"
    L = load_labels()
    rope, stop, keep, lives = L["rope"], L["stop"], L["keep"], L["lives"]
    train_ropes = [r for r in range(len(L["names"])) if r != test]
    train_idx = np.flatnonzero(np.isin(rope, train_ropes) & keep)
    test_idx = np.flatnonzero((rope == test) & keep)
    all_idx = np.concatenate([train_idx, test_idx])
    n_train = len(train_idx)
    max_rem = float(L["rem_cycles"][train_idx].max())

    # load: log load standardised on the training ropes, held within their range
    load_idx = torch.as_tensor(nearest_load_indices(L["loads"], train_ropes), device=device)
    log_loads = np.log(L["loads"].astype(np.float64))
    log_load = torch.as_tensor((log_loads - log_loads[train_ropes].mean()) / log_loads[train_ropes].std(), dtype=torch.float32, device=device)
    log_load = log_load.clamp(float(log_load[train_ropes].min()), float(log_load[train_ropes].max()))

    tokens = torch.as_tensor(np.load(TOKENS), device=device)
    gidx = torch.as_tensor(all_idx, device=device)
    rope_t = torch.as_tensor(rope[all_idx], device=device)
    rul_t = torch.as_tensor(L["rul_norm"][all_idx], device=device)
    rem_t = torch.as_tensor(np.minimum(L["rem_cycles"][all_idx] / max_rem, 1.0), dtype=torch.float32, device=device)

    # cycles run: log(1 + cycles), standardised on the training photos
    a = np.log1p(lives[rope[all_idx]] - L["rem_cycles"][all_idx])
    cycles_t = torch.as_tensor((a - a[:n_train].mean()) / a[:n_train].std(), dtype=torch.float32, device=device)

    # each stop's photos as one padded row of positions into all_idx (-1 = no photo), stops in rope-then-stop order
    stop_key = rope[all_idx].astype(np.int64) * 100000 + stop[all_idx]
    groups = {}
    for part, pos in (("train", np.arange(n_train)), ("test", np.arange(n_train, len(all_idx)))):
        keys, inverse = np.unique(stop_key[pos], return_inverse=True)
        g, fill = np.full((len(keys), MAX_PHOTOS), -1, dtype=np.int64), np.zeros(len(keys), dtype=np.int64)
        for p, k in zip(pos, inverse):
            if fill[k] < MAX_PHOTOS:
                g[k, fill[k]] = p
                fill[k] += 1
        groups[part] = torch.as_tensor(g, device=device)

    def inspect(model, units):
        """Inspection vectors s_t for a batch of stops (rows of `groups`), and each stop's first photo position."""
        mask, first, safe = units >= 0, units[:, 0], units.clamp(min=0)
        return model.inspections(tokens[gidx[safe]].float(), log_load[rope_t[first]], mask), first

    def predict(model):
        model.eval()
        with torch.no_grad():
            units = groups["test"]
            s = torch.cat([inspect(model, c)[0] for c in units.split(128)])
            s = model.cycles_block(s, cycles_t[units[:, 0]])
            heads = model.heads(s)
            rem = heads["rem_norm"].float().cpu().numpy()
            used = 1.0 - heads["rul_norm"].float().cpu().numpy()  # stage head predicts the share of life left
        model.train()
        return rem, used

    n_stops = len(groups["train"])
    preds, used_preds, losses = [], [], []
    for seed in range(SEEDS):
        torch.manual_seed(42 + test + 100 * seed)
        model = RopeRUL().to(device)
        optimizer = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS - WARMUP_EPOCHS, eta_min=1e-7)
        losses.append([])
        for epoch in range(1, EPOCHS + 1):
            epoch_loss = []
            if epoch <= WARMUP_EPOCHS:
                for group in optimizer.param_groups:
                    group["lr"] = LR * epoch / WARMUP_EPOCHS
            perm = torch.randperm(n_stops).numpy()  # 8 stops at random from the training ropes
            for i in range(0, n_stops - STOPS_PER_BATCH + 1, STOPS_PER_BATCH):
                batch = perm[i:i + STOPS_PER_BATCH]
                rows = groups["train"][torch.as_tensor(batch, device=device)]
                s, at = inspect(model, rows)
                s = torch.stack([model.cycles_block(s[j:j + 1], cycles_t[at[j:j + 1]])[0] for j in range(len(batch))])
                out = model.training_heads(s)
                loss = loss_fn(out, rul_t[at], rem_t[at], load_idx[rope_t[at]])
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

    log_pred = np.log1p(np.mean(preds, axis=0) * max_rem)
    life_used = np.mean(used_preds, axis=0)
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    (PREDICTIONS / f"rope{test}.json").write_text(json.dumps({"rope": L["names"][test], "pred": log_pred.tolist(), "life_used": life_used.tolist(), "loss": losses}))
    rem, elapsed = truth(L, test)
    plots.training(losses, elapsed, rem, np.expm1(log_pred), elapsed / L["lives"][test], life_used, f"{L['names'][test]} left out",
                   plots.FIGURES / "training" / f"rope{test}")
    print(L["names"][test], "done", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rope", type=int, required=True)
    p.add_argument("--gpu", type=int, default=0)
    a = p.parse_args()
    torch.set_num_threads(2)
    run(a.rope, a.gpu)
