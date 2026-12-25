"""Models from MODELS_TO_TEST.md that use a GPU, tested on unseen ropes.

Run one process per GPU with --shard 0 or 1. Each test rope is handled by one shard, and each
writes <name>__rope<k>.json, which --merge combines. Every variant was fixed before seeing
results, and all choices use only the training ropes.

- m1 gaussian: small network predicting a mean and uncertainty on the measurement features,
  the setup in FatigueCV (2607.28695).
- m5 frozen ViT: the same head on frozen ViT features, as in 2506.13430.
- m4 tabicl: a pretrained tabular foundation model (2606.05481), given the training ropes as context.
  TabPFN needs a license only the user can accept, so TabICL stands in for it.
- m4 lightgbm: gradient-boosted trees, the comparison that paper uses.
"""

import argparse
import json
import warnings

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from torch import nn

from model_tests import OUT, load_data
from rul_cycles import rope_weights, score, summarize
from stops import load_stops

MEMBERS = 5
VAL_ROPES = 2
EPOCHS = 300
CONTEXT_ROWS = 3000


class GaussianHead(nn.Module):
    def __init__(self, inputs: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(inputs, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 2))

    def forward(self, x):
        mean, log_var = self.net(x).unbind(-1)
        return mean, log_var.clamp(-6, 4)


def gaussian_fold(x, y, rope, test, device):
    others = np.array(sorted(set(rope.tolist()) - {test}))
    rng = np.random.default_rng(1000 + test)
    x_t = torch.from_numpy(x).to(device)
    y_t = torch.from_numpy(y).to(device)
    means, variances = [], []
    for member in range(MEMBERS):
        torch.manual_seed(member)
        val = rng.choice(others, VAL_ROPES, replace=False)
        fit = np.isin(rope, others) & ~np.isin(rope, val)
        fit_idx = torch.from_numpy(np.flatnonzero(fit)).to(device)
        val_idx = torch.from_numpy(np.flatnonzero(np.isin(rope, val))).to(device)
        weights = torch.from_numpy(rope_weights(rope[fit]).astype(np.float32)).to(device)
        val_weights = torch.from_numpy(rope_weights(rope[np.isin(rope, val)]).astype(np.float32)).to(device)
        model = GaussianHead(x.shape[1]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
        best, state = np.inf, None
        for epoch in range(EPOCHS):
            model.train()
            mean, log_var = model(x_t[fit_idx])
            loss = (weights * (0.5 * log_var + 0.5 * (y_t[fit_idx] - mean) ** 2 / log_var.exp())).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if epoch % 5 == 0:
                model.eval()
                with torch.inference_mode():
                    mean, log_var = model(x_t[val_idx])
                    current = (val_weights * (0.5 * log_var + 0.5 * (y_t[val_idx] - mean) ** 2 / log_var.exp())).mean().item()
                if current < best:
                    best, state = current, {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(state)
        model.eval()
        with torch.inference_mode():
            mean, log_var = model(x_t[torch.from_numpy(np.flatnonzero(rope == test)).to(device)])
        means.append(mean.cpu().numpy())
        variances.append(log_var.exp().cpu().numpy())
    means, variances = np.array(means), np.array(variances)
    pred = means.mean(axis=0)
    spread = np.sqrt(variances.mean(axis=0) + means.var(axis=0))
    return pred, pred - 1.2816 * spread, pred + 1.2816 * spread


def standardized(x, train):
    scaler = StandardScaler().fit(x[train])
    return np.clip(scaler.transform(x), -8, 8).astype(np.float32)


def vit_inputs(x_images, extra, train):
    scaler = StandardScaler().fit(x_images[train])
    pca = PCA(128, whiten=True, random_state=0).fit(scaler.transform(x_images[train]))
    z = np.clip(pca.transform(scaler.transform(x_images)), -8, 8)
    return np.hstack([z, standardized(extra, train)]).astype(np.float32)


def tabicl_fold(x, y, rope, test, device):
    from tabicl import TabICLRegressor

    train = np.flatnonzero(rope != test)
    # Equal rows per rope in the context, so long tests don't dominate.
    rng = np.random.default_rng(test)
    per_rope = CONTEXT_ROWS // len(np.unique(rope[train]))
    context = np.concatenate([
        rng.permutation(np.flatnonzero(rope == r))[:per_rope] for r in np.unique(rope[train])
    ])
    model = TabICLRegressor(device=device, random_state=0)
    model.fit(x[context], y[context])
    quantiles = model.predict(x[rope == test], output_type="quantiles", alphas=[0.1, 0.5, 0.9])
    return quantiles[:, 1], quantiles[:, 0], quantiles[:, 2]


def lightgbm_fold(x, y, rope, test, device):
    import lightgbm as lgb

    train = rope != test
    params = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=30, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0, verbose=-1, n_jobs=8, random_state=0)
    weights = rope_weights(rope[train])
    outputs = []
    for objective in ({"objective": "huber"}, {"objective": "quantile", "alpha": 0.1}, {"objective": "quantile", "alpha": 0.9}):
        model = lgb.LGBMRegressor(**params, **objective).fit(x[train], y[train], sample_weight=weights)
        outputs.append(model.predict(x[rope == test]))
    return tuple(outputs)


def variants(d, x_images):
    return {
        "m1 gaussian, measurements": ("gaussian", d["all"], None),
        "m5 frozen ViT gaussian": ("gaussian", x_images, np.hstack([d["log_load"], d["log_age"]])),
        "m5 frozen ViT + measurements gaussian": ("gaussian", x_images, d["all"]),
        "m4 tabicl, measurements": ("tabicl", d["all"], None),
        "m4 lightgbm, measurements": ("lightgbm", d["all"], None),
    }


def slug(name):
    return name.replace(" ", "_").replace(",", "").replace("+", "and")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--only", default="")
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    d = load_data()
    rope, y, rem, lives = d["rope"], d["y"].astype(np.float32), d["rem"], d["lives"]
    images = load_stops("tiles")["x"]
    OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"  # CUDA_VISIBLE_DEVICES picks the card

    table = variants(d, images)
    if args.merge:
        for name in table:
            files = [OUT / f"{slug(name)}__rope{t}.json" for t in range(len(d["names"]))]
            if not all(f.exists() for f in files):
                print(f"{name}: incomplete, {sum(f.exists() for f in files)}/11")
                continue
            rows = [json.loads(f.read_text()) for f in files]
            summarize(name, rows)
            print("  per rope % life: " + " ".join(f"{r['pct_life']:.0f}" for r in rows))
        return

    for name, (kind, x, extra) in table.items():
        if args.only and args.only not in name:
            continue
        for t in range(len(d["names"])):
            if t % 2 != args.shard:
                continue
            target = OUT / f"{slug(name)}__rope{t}.json"
            if target.exists():
                continue
            train = rope != t
            if kind == "gaussian":
                inputs = standardized(x, train) if extra is None else vit_inputs(x, extra, train)
                pred, low, high = gaussian_fold(inputs, y, rope, t, device)
            elif kind == "tabicl":
                pred, low, high = tabicl_fold(x, y, rope, t, device)
            else:
                pred, low, high = lightgbm_fold(x, y, rope, t, device)
            row = score(rem[rope == t], lives[t], pred, low, high)
            target.write_text(json.dumps({k: float(v) for k, v in row.items()}))
            np.save(OUT / f"{slug(name)}__rope{t}.npy", np.stack([pred, low, high]))
            print(f"{name} {d['names'][t]}: {row['mae']:.0f} cycles, {row['pct_life']:.0f}% of life, cover {row['cover80']:.0f}%", flush=True)


if __name__ == "__main__":
    main()
