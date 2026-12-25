"""The stage-aware (2607.28115) and survival-fusion (2610.06128) architectures on unseen ropes.

Stage-aware: Conv1D(16, 3) + MaxPool + LSTM(32) + Dense(16), and Dense(32) + one pre-norm
Transformer block (2 heads, ff 64) + pooling + Dense(16), both with softplus outputs, then
validation-fitted OWA of the two. Adam 1e-3, MSE, batch 32, 100 epochs, patience 10. The target is
the paper's linear-quadratic-exponential curve, fitted per training rope, or clock-linear.

Fusion: Conv1D with 10, 10 and 1 filters + Dense(100) on 50-stop windows, MSE. A one-hidden-layer
network (10 units) with Huber loss predicts the error size from validation ropes. Weibull fitted by
maximum likelihood, baseline exponential at 1/MTBF, fused as P(F|W) P(F|S) / P(F).

Where the papers leave something open, and where ropes differ from their data:
- Rope stops replace vibration windows and engine cycles. Inputs are the stop features in
  rope_features.py, with the q most monotone measurements screened on training ropes.
- Not stated, fixed here: sequence length L = 16, q = 30, dropout 0.2, CNN kernel 10.
- Early stopping and OWA use 2 held-out ropes, not the random window split the stage paper calls
  optimistic. Each result averages 3 seeds.
- The fused rows also include a Weibull with load, since rope life depends on load.

Run one process per GPU with --shard 0 or 1, then --merge.
"""

import argparse
import json
import math
import warnings

import numpy as np
import torch
from scipy import optimize, stats
from scipy.ndimage import median_filter
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn

from model_tests import OUT, WITHIN, load_data, to_remaining
from rul_cycles import rope_weights, score, summarize
from wear_models import life_prior

RESULTS = OUT / "paper_sequence"
SEQ_LEN, SCREEN_Q, CNN_WINDOW = 16, 30, 50
SEEDS = 3
MAX_EPOCHS, PATIENCE, BATCH = 100, 10, 32
VAL_ROPES = 2
GRID_STEP = 10.0


class CNNLSTM(nn.Module):
    def __init__(self, inputs: int):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(inputs, 16, 3, padding=1), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2))
        self.lstm = nn.LSTM(16, 32, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1), nn.Softplus())

    def forward(self, x):
        out, _ = self.lstm(self.conv(x.transpose(1, 2)).transpose(1, 2))
        return self.head(out[:, -1]).squeeze(-1)


class SmallTransformer(nn.Module):
    def __init__(self, inputs: int):
        super().__init__()
        self.embed = nn.Linear(inputs, 32)
        position = torch.arange(SEQ_LEN).unsqueeze(1)
        scale = torch.exp(torch.arange(0, 32, 2) * (-math.log(10000.0) / 32))
        pe = torch.zeros(SEQ_LEN, 32)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(position * scale), torch.cos(position * scale)
        self.register_buffer("pe", pe)
        self.block = nn.TransformerEncoderLayer(32, 2, 64, dropout=0.2, batch_first=True, norm_first=True)
        self.head = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1), nn.Softplus())

    def forward(self, x):
        return self.head(self.block(self.embed(x) + self.pe).mean(dim=1)).squeeze(-1)


class CNN1D(nn.Module):
    """Three convolutions with 10, 10 and 1 filters, then Dense(100), ReLU throughout."""

    def __init__(self, inputs: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(inputs, 10, 10, padding="same"), nn.ReLU(), nn.Conv1d(10, 10, 10, padding="same"), nn.ReLU(),
            nn.Conv1d(10, 1, 10, padding="same"), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Linear(CNN_WINDOW, 100), nn.ReLU(), nn.Linear(100, 1))

    def forward(self, x):
        return self.head(self.conv(x.transpose(1, 2)).squeeze(1)).squeeze(-1)


def windows(x, rope, length):
    """Causal windows: each stop with the stops before it, repeating the first when short."""
    out = np.empty((len(x), length, x.shape[1]), dtype=np.float32)
    for r in np.unique(rope):
        members = np.flatnonzero(rope == r)
        for position, i in enumerate(members):
            start = np.maximum(position - length + 1 + np.arange(length), 0)
            start = np.minimum(start, position)
            out[i] = x[members[start]]
    return out


def screen(x, rope, ropes, q):
    """Rank measurements by monotonicity and trend on training ropes (paper eq. 6)."""
    scores = np.zeros(x.shape[1])
    for r in ropes:
        f = x[rope == r]
        t = np.arange(len(f))
        total = np.abs(np.diff(f, axis=0)).sum(axis=0) + 1e-9
        monotone = np.abs(f[-1] - f[0]) / total
        rho = np.array([abs(stats.spearmanr(f[:, j], t)[0]) if f[:, j].std() > 0 else 0 for j in range(f.shape[1])])
        scores += monotone + np.nan_to_num(rho)
    return np.argsort(-scores)[:q]


def stage_curve(u, u1, u2, a, b, g):
    r2 = 1 - a * u2 - b * (u2 - u1) ** 2
    return np.where(u <= u1, 1 - a * u, np.where(u <= u2, 1 - a * u - b * (u - u1) ** 2, r2 * np.exp(-g * (u - u2))))


def stage_target(f):
    """Health indicator, chronological stages and the fitted curve for one complete rope."""
    n = len(f)
    h = PCA(1, random_state=0).fit_transform(StandardScaler().fit_transform(f))[:, 0]
    if stats.spearmanr(h, np.arange(n))[0] < 0:
        h = -h
    h = median_filter(h, size=min(11, max(3, n // 8) | 1), mode="nearest")
    u = np.arange(n) / max(n - 1, 1)
    z = 1 - (h - h.min()) / (h.max() - h.min() + 1e-9)
    labels = KMeans(3, n_init=10, random_state=0).fit_predict(h[:, None])
    order = np.argsort([np.median(np.flatnonzero(labels == k)) for k in range(3)])
    rank = np.argsort(order)[labels]
    rank = np.maximum.accumulate(rank)  # chronological repair: 1 -> 2 -> 3
    u1 = u[np.searchsorted(rank, 1)] if (rank >= 1).any() else 1 / 3
    u2 = u[np.searchsorted(rank, 2)] if (rank >= 2).any() else 2 / 3
    u1, u2 = float(np.clip(u1, 0.05, 0.85)), float(np.clip(u2, u1 + 0.05, 0.95))
    fit = optimize.least_squares(
        lambda p: stage_curve(u, u1, u2, *p) - z, x0=(0.3, 0.5, 5.0), bounds=([0, 0, 0], [5, 50, 200])
    )
    return np.clip(stage_curve(u, u1, u2, *fit.x), 0, 1)


def train(make_model, x, y, weights, fit_idx, val_idx, seed, device, target_scale=1.0):
    torch.manual_seed(seed)
    model = make_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    fit_t = torch.from_numpy(fit_idx).to(device)
    val_t = torch.from_numpy(val_idx).to(device)
    best, state, wait = np.inf, None, 0
    for epoch in range(MAX_EPOCHS):
        model.train()
        for batch in fit_t[torch.randperm(len(fit_t), device=device)].split(BATCH):
            if len(batch) < 2:
                continue
            loss = (weights[batch] * (model(x[batch]) - y[batch]) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            val = (weights[val_t] * (model(x[val_t]) - y[val_t]) ** 2).mean().item()
        if val < best:
            best, state, wait = val, {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(state)
    model.eval()
    return model


@torch.inference_mode()
def run(model, x, idx, device):
    out = [model(x[torch.from_numpy(part).to(device)]).cpu().numpy() for part in np.array_split(idx, max(1, len(idx) // 512))]
    return np.concatenate(out)


def owa_weight(a, b, y):
    """Paper eq. 22, on validation predictions."""
    low, high = np.minimum(a, b), np.maximum(a, b)
    d = low - high
    return float(np.clip(np.sum(d * (y - high)) / (np.sum(d**2) + 1e-9), 0, 1))


def owa(a, b, w):
    return w * np.minimum(a, b) + (1 - w) * np.maximum(a, b)


def stage_fold(d, t, device):
    rope, elapsed, rem, lives, loads = d["rope"], d["elapsed"], d["rem"], d["lives"], d["loads"]
    x = d["all"]
    others = np.array([r for r in range(len(d["names"])) if r != t])
    val_ropes = np.random.default_rng(1000 + t).choice(others, VAL_ROPES, replace=False)
    fit_ropes = np.setdiff1d(others, val_ropes)
    fit_mask = np.isin(rope, fit_ropes)
    measures = x[:, :-2]
    chosen = screen(measures, rope, others, SCREEN_Q)

    u = elapsed / lives[rope]
    stage = np.empty(len(rope), dtype=np.float32)
    for r in range(len(d["names"])):
        if r != t:  # the test rope's curve is never built
            stage[rope == r] = stage_target(measures[rope == r][:, chosen])
    targets = {"clock": (1 - u).astype(np.float32), "stage": stage}

    grid = np.linspace(0, 1, 201)
    inputs = np.hstack([measures[:, chosen], x[:, -2:]])
    scaler = StandardScaler().fit(inputs[fit_mask])
    seq = torch.from_numpy(windows(np.clip(scaler.transform(inputs), -8, 8).astype(np.float32), rope, SEQ_LEN)).to(device)
    weights = torch.from_numpy(np.where(fit_mask | np.isin(rope, val_ropes), 1 / np.bincount(rope)[rope], 0).astype(np.float32) * 400).to(device)
    fit_idx, val_idx = np.flatnonzero(fit_mask), np.flatnonzero(np.isin(rope, val_ropes))
    test_idx = np.flatnonzero(rope == t)
    prior_fit, _ = life_prior(loads[others], lives[others], loads[t])

    results = {}
    for tname, target in targets.items():
        # Mean curve over training ropes turns predicted health back into share of life.
        curves = [np.interp(grid, u[rope == r], target[rope == r]) for r in others]
        curve = np.minimum.accumulate(np.mean(curves, axis=0))
        to_u = lambda r_hat: np.interp(-np.clip(r_hat, 0, 1), -curve, grid)
        y = torch.from_numpy(target).to(device)
        preds = {"CNN-LSTM": [], "Transformer": []}
        vals = {"CNN-LSTM": [], "Transformer": []}
        for seed in range(SEEDS):
            for name, maker in (("CNN-LSTM", lambda: CNNLSTM(seq.shape[2])), ("Transformer", lambda: SmallTransformer(seq.shape[2]))):
                model = train(maker, seq, y, weights, fit_idx, val_idx, seed, device)
                preds[name].append(run(model, seq, test_idx, device))
                vals[name].append(run(model, seq, val_idx, device))
        branch = {k: np.mean(v, axis=0) for k, v in preds.items()}
        val_branch = {k: np.mean(v, axis=0) for k, v in vals.items()}
        w = owa_weight(val_branch["CNN-LSTM"], val_branch["Transformer"], target[val_idx])
        branch["OWA fusion"] = owa(branch["CNN-LSTM"], branch["Transformer"], w)
        val_branch["OWA fusion"] = owa(val_branch["CNN-LSTM"], val_branch["Transformer"], w)
        for name in branch:
            errors = []
            for r in val_ropes:
                m = rope[val_idx] == r
                keep = others[others != r]
                prior_val, _ = life_prior(loads[keep], lives[keep], loads[r])
                remaining = to_remaining(to_u(val_branch[name][m]), elapsed[val_idx][m], np.exp(prior_val))
                errors.append(np.random.default_rng(int(r)).choice(np.log1p(rem[val_idx][m]) - np.log1p(remaining), 500))
            low, high = np.quantile(np.concatenate(errors), [0.1, 0.9])
            pred = np.log1p(to_remaining(to_u(branch[name]), elapsed[test_idx], np.exp(prior_fit)))
            results[f"{name}, {tname} target"] = score(rem[test_idx], lives[t], pred, pred + low, pred + high) | {"pred": pred.tolist()}
    return results


def weibull_density(tau, age, shape, scale):
    t = age + tau
    return np.exp(np.log(shape / scale) + (shape - 1) * np.log(t / scale + 1e-12) - (t / scale) ** shape + (age / scale) ** shape)


def weibull_with_load(lives, loads):
    design = np.column_stack([np.ones(len(lives)), np.log(loads)])
    coef, *_ = np.linalg.lstsq(design, np.log(lives), rcond=None)
    residual = np.log(lives) - design @ coef
    shape = 1.2825 / max(residual.std(ddof=2), 0.05)  # Gumbel: sd = pi / (sqrt(6) * k)
    return coef, shape


def fusion_fold(d, t, device):
    rope, elapsed, rem, lives, loads = d["rope"], d["elapsed"], d["rem"], d["lives"], d["loads"]
    x = d["all"]
    others = np.array([r for r in range(len(d["names"])) if r != t])
    val_ropes = np.random.default_rng(1000 + t).choice(others, VAL_ROPES, replace=False)
    fit_mask = np.isin(rope, np.setdiff1d(others, val_ropes))
    scaler = StandardScaler().fit(x[fit_mask])
    seq = torch.from_numpy(windows(np.clip(scaler.transform(x), -8, 8).astype(np.float32), rope, CNN_WINDOW)).to(device)
    scale = float(rem[fit_mask].max())
    y = torch.from_numpy((rem / scale).astype(np.float32)).to(device)
    weights = torch.from_numpy((1 / np.bincount(rope)[rope]).astype(np.float32) * 400).to(device)
    fit_idx, val_idx, test_idx = np.flatnonzero(fit_mask), np.flatnonzero(np.isin(rope, val_ropes)), np.flatnonzero(rope == t)

    mean_test, mean_val = [], []
    for seed in range(SEEDS):
        model = train(lambda: CNN1D(seq.shape[2]), seq, y, weights, fit_idx, val_idx, seed, device)
        mean_test.append(run(model, seq, test_idx, device))
        mean_val.append(run(model, seq, val_idx, device))
    mu_test, mu_val = np.mean(mean_test, axis=0) * scale, np.mean(mean_val, axis=0) * scale

    # Error size as a function of the predicted RUL, from validation ropes only.
    torch.manual_seed(0)
    sigma_net = nn.Sequential(nn.Linear(1, 10), nn.ReLU(), nn.Linear(10, 1), nn.Softplus()).to(device)
    optimizer = torch.optim.Adam(sigma_net.parameters(), lr=1e-2)
    inp = torch.from_numpy((mu_val / scale).astype(np.float32))[:, None].to(device)
    target = torch.from_numpy((np.abs(rem[val_idx] - mu_val) / scale).astype(np.float32)).to(device)
    for _ in range(500):
        loss = nn.functional.huber_loss(sigma_net(inp).squeeze(-1), target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.inference_mode():
        sigma = sigma_net(torch.from_numpy((mu_test / scale).astype(np.float32))[:, None].to(device)).squeeze(-1).cpu().numpy() * scale
    sigma = np.maximum(sigma, GRID_STEP)

    grid = np.arange(0, 3 * lives.max(), GRID_STEP)
    age = elapsed[test_idx][:, None]
    gaussian = np.exp(-0.5 * ((grid - mu_test[:, None]) / sigma[:, None]) ** 2) / sigma[:, None]
    train_lives = lives[others]
    shape, _, scale_w = stats.weibull_min.fit(train_lives, floc=0)
    wear = weibull_density(grid, age, shape, scale_w)
    coef, shape_load = weibull_with_load(train_lives, loads[others])
    scale_load = np.exp(coef[0] + coef[1] * np.log(loads[t]) + 0.5772 / shape_load)
    wear_load = weibull_density(grid, age, shape_load, scale_load)
    lam = 1 / train_lives.mean()
    baseline = lam * np.exp(-lam * grid)

    rem_test = rem[test_idx]
    results, extra = {}, {}
    for name, density in (
        ("1D-CNN alone", gaussian),
        ("Weibull alone", wear),
        ("Weibull with load alone", wear_load),
        ("1D-CNN + Weibull fusion", wear * gaussian / baseline),
        ("1D-CNN + Weibull with load fusion", wear_load * gaussian / baseline),
    ):
        density = np.nan_to_num(density, nan=0.0, posinf=0.0)
        density = density / (density.sum(axis=1, keepdims=True) * GRID_STEP + 1e-300)
        cdf = np.cumsum(density, axis=1) * GRID_STEP
        mean = (density * grid).sum(axis=1) * GRID_STEP
        low = np.array([np.interp(0.1, c, grid) for c in cdf])
        high = np.array([np.interp(0.9, c, grid) for c in cdf])
        fail = np.array([np.interp(WITHIN, grid, c) for c in cdf])
        row = score(rem_test, lives[t], np.log1p(mean), np.log1p(low), np.log1p(high))
        soon = rem_test <= WITHIN
        row["auc_within"] = roc_auc_score(soon, fail) if 0 < soon.sum() < len(soon) else float("nan")
        row["pred"] = np.log1p(mean).tolist()
        results[name] = row
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    RESULTS.mkdir(parents=True, exist_ok=True)
    d = load_data()
    names = list(d["names"])

    if args.merge:
        groups = {"stage": {}, "fusion": {}}
        for family in groups:
            for t in range(len(names)):
                path = RESULTS / f"{family}_rope{t}.json"
                if not path.exists():
                    print(f"{family}: rope {t} missing")
                    continue
                for name, row in json.loads(path.read_text()).items():
                    groups[family].setdefault(name, []).append(row)
            for name, rows in groups[family].items():
                summarize(name, rows)
                print("  per rope % life: " + " ".join(f"{r['pct_life']:.0f}" for r in rows))
                if "auc_within" in rows[0]:
                    print(f"  fails within {WITHIN} cycles, mean AUC: {np.nanmean([r['auc_within'] for r in rows]):.3f}")
        return

    device = "cuda:0"
    for family, fold in (("stage", stage_fold), ("fusion", fusion_fold)):
        for t in range(len(names)):
            path = RESULTS / f"{family}_rope{t}.json"
            if t % 2 != args.shard or path.exists():
                continue
            result = fold(d, t, device)
            path.write_text(json.dumps(result, default=float))
            best = min(result.items(), key=lambda kv: kv[1]["pct_life"])
            print(f"{family} {names[t]} done, best {best[0]}: {best[1]['pct_life']:.0f}% of life", flush=True)


if __name__ == "__main__":
    main()
