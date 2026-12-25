"""Three papers on scarce run-to-failure data, built as published and tested on unseen ropes.

Parameterized static regression, PSR (Cheng et al., 2504.09206):
- AER: encoder [R, 32, 16, 8], decoder mirrored, output [8, 1], ReLU, dropout 0.1, Adam 1e-2, B=200.
- MLP: the same with no decoder (gamma = 0).
- ResGUR: 4 static gated-unit layers of 100, then [16, 8, 1], Adam 1e-3, B=100.
- Each batch samples from one rope. Labels are linear, or Weibull with beta=5, theta=T/1.7.
- Parametrical rectification fits each rope's life from all its predictions so far.
- Not in the paper: epochs and patience, reconstruction weight 1, and 2 held-out ropes for early
  stopping and for the 80% range. Inputs are the 169 stop features, not engine sensors.

Mode-dependent RVM and similarity (Li et al., ISA Transactions 2025):
- K-means on times at n=10 equally spaced health values, online mode by nearest centre, RVM (sparse
  Bayesian regression) with a kernel library per mode, trajectory similarity, Bayesian ensemble,
  remaining life where the fused health curve crosses the failure level, with Monte Carlo ranges.
- Changes: the window is 20 samples across the last 40% of history, because 20 stops are too short to
  extrapolate; kernel values are rescaled to the rope's age, because the bearing widths don't transfer;
  clusters are chosen by silhouette from 2 or 3; prediction runs on about 80 stops per rope, held between;
  a curve that never reaches the failure level gives the longest training rope's life as remaining life,
  which the paper doesn't cover.
- Similarity alone is also reported, as in the paper. Its range comes from each matched rope's own crossing.

Hierarchical Bayesian model (Jia et al., 2601.15942):
- Step 1 samples each past rope's parameters with a flat prior, Step 2 samples hyperparameters (mean and
  full covariance) from Eq. 6, Step 3 updates the test rope, and life comes from threshold crossing.
- Model: health = a + exp(b) * (cycles / 1000)^exp(c), since the paper's models are for cracks and batteries.
- Changes: likelihoods use 20 to 60 evenly spaced stops because neighbouring stops are correlated, each stop's
  chain is 1,500 steps started from the last stop's, and a weak prior keeps the covariance finite.
- "with load" makes the hyperparameter mean depend on log load. The paper has no load.

Health indicators, fixed in advance: mean and worst section change from the photos, and a wear fraction
from ridge trained on other ropes (held-out predictions for past ropes). The papers leave this choice open.
"""

import argparse
import json
import warnings

import numpy as np
import torch
from joblib import Parallel, delayed
from scipy.optimize import least_squares
from sklearn.cluster import KMeans
from sklearn.linear_model import ARDRegression, BayesianRidge
from sklearn.metrics import silhouette_score
from torch import nn

from model_tests import OUT as TESTS, fit_ridge, indicators, inner_oof, load_data, predict, report, rolling_mean
from rul_cycles import score, summarize

RESULTS = TESTS / "scarce"
HEALTH = ("mean section change", "worst section change", "ridge wear fraction")
EVAL_STOPS = 80
RUL_GRID = 200
MC_PATHS = 30
SEEDS = 3
VAL_ROPES = 2


def health_indicator(d, kind, t):
    """Health for every stop, from models that never saw rope t. Scaled by the training ropes."""
    rope = d["rope"]
    train = rope != t
    if kind == "ridge wear fraction":
        fraction = d["elapsed"] / d["lives"][rope]
        alpha, oof = inner_oof(d["all"][train], fraction[train], rope[train])
        model = fit_ridge(d["all"][train], fraction[train], rope[train], alpha)
        raw = np.empty(len(rope))
        raw[train], raw[~train] = oof, predict(model, d["all"][~train])
        return rolling_mean(raw[:, None], rope, 10)[:, 0]
    raw = indicators(d, kind)
    return raw / (raw[train].std() + 1e-9)


def trajectories(d, health, t):
    ages = d["elapsed"]
    return {r: (ages[d["rope"] == r].astype(np.float64), health[d["rope"] == r].astype(np.float64)) for r in range(len(d["names"])) if r != t}


def failure_level(library):
    return float(np.median([h[-5:].mean() for _, h in library.values()]))


def fill_between(n, rul, ages, chosen):
    """Prediction at a stop is the last evaluated one, minus the cycles since. Past stops only."""
    held = np.searchsorted(chosen, np.arange(n), side="right") - 1
    return np.clip(rul[held] - (ages - ages[chosen[held]]), 0, None)


def scored(d, t, median, low, high):
    test = d["rope"] == t
    pred = np.log1p(median)
    return score(d["rem"][test], d["lives"][t], pred, np.log1p(low), np.log1p(high)), pred


# Li et al.
KERNELS = [("poly", p) for p in (0.5, 1, 1.5, 2, 3, 4)] + [("exp", w) for w in (0.25, 0.5, 1, 2, 4)]


def time_features(age, hi, levels):
    """Time at each health level, as first time then differences."""
    rising = np.maximum.accumulate(hi)
    keep = np.r_[True, np.diff(rising) > 0]
    times = np.interp(levels, rising[keep], age[keep])
    above = levels > rising[-1]
    if above.any():
        half = len(age) // 2
        rate = (age[-1] - age[half]) / max(rising[-1] - rising[half], 1e-6)
        times[above] = age[-1] + (levels[above] - rising[-1]) * rate
    return np.r_[times[0], np.diff(times)]


def design(kernel, u, centres):
    gap = np.abs(u[:, None] - centres[None, :])
    return gap ** kernel[1] if kernel[0] == "poly" else np.exp(np.minimum(gap / kernel[1], 12))


def fit_rvm(kernel, age, hi):
    now = age[-1]
    phi = design(kernel, age / now, age / now)
    scale = phi.max(axis=0) + 1e-9
    model = ARDRegression(max_iter=60, fit_intercept=True).fit(phi / scale, hi)
    return model, kernel, now, age / now, scale


def rvm_predict(fit, times):
    model, kernel, now, centres, scale = fit
    return model.predict(design(kernel, times / now, centres) / scale, return_std=True)


def window(age, hi, end):
    """20 samples over the last 40% of history."""
    first = int(end * 0.6)
    chosen = np.unique(np.linspace(first, end, 20).astype(int))
    return age[chosen], hi[chosen]


def kernel_library(library, members, top=2):
    keep = set()
    for r in members:
        age, hi = library[r]
        errors = []
        for kernel in KERNELS:
            total = 0.0
            for cut in (0.3, 0.5, 0.7):
                end = int(len(age) * cut)
                fit = fit_rvm(kernel, *window(age, hi, end))
                future = np.linspace(end, len(age) - 1, 15).astype(int)
                total += np.mean((rvm_predict(fit, age[future])[0] - hi[future]) ** 2)
            errors.append(total)
        keep.update(np.argsort(errors)[:top].tolist())
    return [KERNELS[i] for i in sorted(keep)]


def extrapolated(age, hi, at):
    out = np.interp(at, age, hi)
    past = at > age[-1]
    if past.any():
        half = len(age) // 2
        out[past] = hi[-1] + (at[past] - age[-1]) * (hi[-1] - hi[half]) / max(age[-1] - age[half], 1.0)
    return out


def similarity(library, members, win_age, win_hi):
    span = win_age - win_age[-1]
    matches = []
    for r in members:
        age, hi = library[r]
        ends = np.linspace(max(-span[0], age[1]), age[-1], 100)
        distance = np.array([np.sqrt(np.mean((np.interp(end + span, age, hi) - win_hi) ** 2)) for end in ends])
        best = int(np.argmin(distance))
        matches.append((r, ends[best], distance[best]))
    weights = 1 / (np.array([m[2] for m in matches]) + 1e-6)
    weights /= weights.sum()

    def curve(ahead):
        return sum(w * extrapolated(*library[m[0]], m[1] + ahead) for w, m in zip(weights, matches))

    def each(ahead):
        return [extrapolated(*library[m[0]], m[1] + ahead) for m in matches]
    return curve, each


def li_fold(d, kind, t, ensemble=True):
    health = health_indicator(d, kind, t)
    library = trajectories(d, health, t)
    level = failure_level(library)
    start = float(np.median([h[:5].mean() for _, h in library.values()]))
    levels = np.linspace(start, level, 10)
    step = levels[1] - levels[0]
    features = np.array([time_features(*library[r], levels) for r in library])
    ropes = list(library)
    clusterings = [KMeans(k, n_init=10, random_state=0).fit(features) for k in (2, 3)]
    cluster = max(clusterings, key=lambda c: silhouette_score(features, c.labels_))
    members = {k: [r for r, label in zip(ropes, cluster.labels_) if label == k] for k in range(cluster.n_clusters)}
    kernels = {k: kernel_library(library, members[k]) for k in members}
    typical = float(np.median([a[-1] for a, _ in library.values()]))
    longest = max(a[-1] for a, _ in library.values())
    rul_grid = np.geomspace(5, longest, RUL_GRID)
    crossing = lambda path: rul_grid[int(np.argmax(path >= level))] if (path >= level).any() else rul_grid[-1]

    test = d["rope"] == t
    age, hi = d["elapsed"][test].astype(np.float64), health[test].astype(np.float64)
    n = len(age)
    chosen = np.unique(np.linspace(0, n - 1, EVAL_STOPS).astype(int))
    rng = np.random.default_rng(t)
    median, low, high = np.empty(len(chosen)), np.empty(len(chosen)), np.empty(len(chosen))
    for i, end in enumerate(chosen):
        if end < 20:
            guess = max(typical - age[end], 0)
            median[i], low[i], high[i] = guess, 0.5 * guess, 1.5 * guess
            continue
        win_age, win_hi = window(age, hi, end)
        seen = np.maximum(np.maximum.accumulate(hi[: end + 1])[-1], start)
        known = max(int((seen - start) // step) + 1, 1)
        online = time_features(age[: end + 1], hi[: end + 1], levels[: min(known + 1, 10)])
        mode = int(np.argmin(np.linalg.norm(cluster.cluster_centers_[:, : len(online)] - online, axis=1)))

        curve, each = similarity(library, members[mode], win_age, win_hi)
        similar = curve(rul_grid)
        if not ensemble:
            matched = [crossing(path) for path in each(rul_grid)]
            median[i], low[i], high[i] = crossing(similar), np.quantile(matched, 0.1), np.quantile(matched, 0.9)
            continue
        fits = [fit_rvm(kernel, win_age, win_hi) for kernel in kernels[mode]]
        errors = [np.mean((rvm_predict(fit, win_age)[0] - win_hi) ** 2) for fit in fits]
        fit = fits[int(np.argmin(errors))]
        z = np.column_stack([rvm_predict(fit, win_age)[0], curve(win_age - win_age[-1])])
        blend = BayesianRidge(fit_intercept=False).fit(z, win_hi)

        future = age[end] + rul_grid
        rvm_mean, rvm_std = rvm_predict(fit, future)
        lives = np.empty(MC_PATHS)
        for path in range(MC_PATHS):
            eta = rng.multivariate_normal(blend.coef_, blend.sigma_)
            fused = eta[0] * (rvm_mean + rng.standard_normal() * rvm_std) + eta[1] * similar
            lives[path] = crossing(fused)
        median[i], low[i], high[i] = np.median(lives), np.quantile(lives, 0.1), np.quantile(lives, 0.9)
    fill = lambda v: fill_between(n, v, age, chosen)
    return scored(d, t, fill(median), fill(low), fill(high))


# Jia et al.
BOUNDS = np.array([[-50, 50], [-10, 10], [-3, 3], [-8, 3]], dtype=np.float64)


def degradation(theta, cycles):
    """theta: draws x 4. Returns draws x points."""
    return theta[:, [0]] + np.exp(theta[:, [1]]) * (cycles[None, :] / 1000.0) ** np.exp(theta[:, [2]])


def log_likelihood(theta, cycles, hi):
    sigma = np.exp(theta[:, [3]])
    return -0.5 * (((hi[None, :] - degradation(theta, cycles)) / sigma) ** 2).sum(axis=1) - len(hi) * theta[:, 3]


def sample_rope(age, hi, rng, keep=300, steps=8000):
    """Step 1: flat-prior posterior for one rope."""
    chosen = np.unique(np.linspace(0, len(age) - 1, 60).astype(int))
    cycles, values = age[chosen], hi[chosen]
    fit = least_squares(
        lambda p: p[0] + np.exp(p[1]) * (cycles / 1000.0) ** np.exp(p[2]) - values,
        [values[0], 0.0, 0.0], bounds=(BOUNDS[:3, 0], BOUNDS[:3, 1]),
    )
    sigma = max(float(np.std(fit.fun)), 1e-3)
    current = np.r_[fit.x, np.log(sigma)][None, :]
    current_ll = log_likelihood(current, cycles, values)[0]
    scale, samples, accepted = np.array([0.05, 0.05, 0.05, 0.1]), [], 0
    for step in range(steps):
        proposal = current + scale * rng.standard_normal(4)
        if np.all(proposal[0] >= BOUNDS[:, 0]) and np.all(proposal[0] <= BOUNDS[:, 1]):
            ll = log_likelihood(proposal, cycles, values)[0]
            if np.log(rng.random()) < ll - current_ll:
                current, current_ll = proposal, ll
                accepted += 1
        if step < steps // 2 and step % 100 == 99:
            scale *= 1.2 if accepted / 100 > 0.3 else 0.85
            accepted = 0
        if step >= steps // 2:
            samples.append(current[0].copy())
    samples = np.array(samples)
    return samples[np.linspace(0, len(samples) - 1, keep).astype(int)]


def hyper_samples(rope_samples, loads, use_load, rng, steps=12000, keep=400):
    """Step 2: samples of the mean (optionally a line in log load) and covariance, from Eq. 6."""
    centre = np.median([s.mean(axis=0) for s in rope_samples], axis=0)
    spread = np.std([s.mean(axis=0) for s in rope_samples], axis=0) + 0.05
    standard = [(s - centre) / spread for s in rope_samples]
    centred_load = loads - loads.mean()
    rows = np.tril_indices(4)
    extra = 4 if use_load else 0
    size = 4 + extra + len(rows[0])

    def unpack(x):
        slope = x[4:8] if use_load else np.zeros(4)
        lower = np.zeros((4, 4))
        lower[rows] = x[4 + extra :]
        lower[np.diag_indices(4)] = np.exp(lower[np.diag_indices(4)])
        return x[:4], slope, lower

    def log_post(x):
        mean, slope, lower = unpack(x)
        diag = np.diag(lower)
        prior = -0.5 * np.sum((np.log(diag) / 3.0) ** 2) - 0.5 * np.sum((slope / 5.0) ** 2) - 0.5 * np.sum((mean / 10.0) ** 2)
        total = prior
        for s, load in zip(standard, centred_load):
            residual = np.linalg.solve(lower, (s - mean - slope * load).T)
            logs = -0.5 * (residual**2).sum(axis=0) - np.log(diag).sum()
            total += np.logaddexp.reduce(logs) - np.log(len(logs))
        return total

    current = np.zeros(size)
    current_lp = log_post(current)
    scale, accepted, samples = 0.1, 0, []
    for step in range(steps):
        proposal = current + scale * rng.standard_normal(size)
        lp = log_post(proposal)
        if np.log(rng.random()) < lp - current_lp:
            current, current_lp = proposal, lp
            accepted += 1
        if step < steps // 2 and step % 200 == 199:
            scale *= 1.15 if accepted / 200 > 0.25 else 0.85
            accepted = 0
        if step >= steps // 2:
            samples.append(current.copy())
    samples = np.array(samples)
    picked = samples[np.linspace(0, len(samples) - 1, keep).astype(int)]
    return [unpack(x) for x in picked], centre, spread, loads.mean()


def hbm_fold(d, kind, use_load, t, steps=1500):
    health = health_indicator(d, kind, t)
    library = trajectories(d, health, t)
    level = failure_level(library)
    rng = np.random.default_rng(100 + t)
    ropes = list(library)
    samples = [sample_rope(*library[r], rng) for r in ropes]
    log_loads = np.log(d["loads"][ropes])
    hypers, centre, spread, mean_load = hyper_samples(samples, log_loads, use_load, rng)
    offset = np.log(d["loads"][t]) - mean_load
    means = np.array([mean + slope * offset for mean, slope, _ in hypers])
    inverses = np.array([np.linalg.inv(lower) for _, _, lower in hypers])
    log_dets = np.array([np.log(np.diag(lower)).sum() for _, _, lower in hypers])

    def log_prior(theta):
        """Eq. 10's prior: the mixture over hyperparameter samples."""
        residual = np.einsum("sij,sj->si", inverses, (theta - centre) / spread - means)
        return np.logaddexp.reduce(-0.5 * (residual**2).sum(axis=1) - log_dets)

    test = d["rope"] == t
    age, hi = d["elapsed"][test].astype(np.float64), health[test].astype(np.float64)
    n = len(age)
    chosen = np.unique(np.linspace(0, n - 1, EVAL_STOPS).astype(int))
    longest = 3 * max(a[-1] for a, _ in library.values())
    median, low, high = np.empty(len(chosen)), np.empty(len(chosen)), np.empty(len(chosen))
    current = np.clip(centre, BOUNDS[:, 0], BOUNDS[:, 1])
    scale = 0.1 * spread
    for i, end in enumerate(chosen):
        used = np.unique(np.linspace(0, end, min(end + 1, 20)).astype(int))
        cycles, values = age[used], hi[used]
        target = lambda x: log_likelihood(x[None, :], cycles, values)[0] + log_prior(x)
        current_lp, accepted, kept = target(current), 0, []
        for step in range(steps):
            proposal = current + scale * rng.standard_normal(4)
            if np.all(proposal >= BOUNDS[:, 0]) and np.all(proposal <= BOUNDS[:, 1]):
                lp = target(proposal)
                if np.log(rng.random()) < lp - current_lp:
                    current, current_lp = proposal, lp
                    accepted += 1
            if step < steps // 2 and step % 100 == 99:
                scale = scale * (1.2 if accepted / 100 > 0.3 else 0.85)
                accepted = 0
            if step >= steps // 2 and step % 5 == 0:
                kept.append(current.copy())
        theta = np.array(kept)
        gap = np.maximum(level - theta[:, 0], 1e-9)
        eol = 1000.0 * np.exp(np.minimum((np.log(gap) - theta[:, 1]) / np.exp(theta[:, 2]), 20))
        remaining = np.clip(eol - age[end], 0, longest)
        median[i], low[i], high[i] = np.median(remaining), np.quantile(remaining, 0.1), np.quantile(remaining, 0.9)
    fill = lambda v: fill_between(n, v, age, chosen)
    return scored(d, t, fill(median), fill(low), fill(high))


# Cheng et al.
class AER(nn.Module):
    def __init__(self, inputs, decoder=True):
        super().__init__()
        block = lambda a, b: [nn.Linear(a, b), nn.ReLU(), nn.Dropout(0.1)]
        self.encoder = nn.Sequential(*block(inputs, 32), *block(32, 16), *block(16, 8))
        self.decoder = nn.Sequential(*block(8, 16), *block(16, 32), nn.Linear(32, inputs)) if decoder else None
        self.output = nn.Linear(8, 1)

    def forward(self, x):
        latent = self.encoder(x)
        return self.output(latent).squeeze(1), self.decoder(latent) if self.decoder is not None else None


class GatedUnit(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.a, self.b, self.c = nn.Linear(size, size), nn.Linear(size, size), nn.Linear(size, size)

    def forward(self, x):
        c = torch.sigmoid(self.a(x)) * torch.tanh(self.b(x))
        return x + torch.sigmoid(self.c(x)) * torch.tanh(c)


class ResGUR(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.first = nn.Linear(inputs, 100)
        self.units = nn.Sequential(*[GatedUnit(100) for _ in range(4)])
        self.output = nn.Sequential(nn.Linear(100, 16), nn.ReLU(), nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 1))

    def forward(self, x):
        return self.output(self.units(self.first(x))).squeeze(1), None


PSR = {
    "PSR AER, linear": ("aer", "linear", True),
    "PSR AER, Weibull": ("aer", "weibull", True),
    "PSR MLP, linear": ("mlp", "linear", True),
    "PSR ResGUR, linear": ("resgur", "linear", True),
    "PSR AER, linear, no rectification": ("aer", "linear", False),
}
WEIBULL_BETA, WEIBULL_RATIO = 5.0, 1.7
EPOCHS, PATIENCE = 300, 30


def label(kind, age, life, scale):
    if kind == "linear":
        return (life - age) / scale
    return np.exp(-((age / (life / WEIBULL_RATIO)) ** WEIBULL_BETA))


def rectify(kind, predicted, age, scale, use, longest):
    """Remaining cycles at each stop, with each life fitted to all predictions so far."""
    if kind == "linear":
        if not use:
            return np.clip(predicted * scale, 0, None)
        life = np.cumsum(predicted * scale + age) / np.arange(1, len(age) + 1)
    else:
        # Eq. 9: least squares on the labels themselves, over a grid of theta. Labels near 1 leave theta
        # unbounded early in life, so life is capped at the longest training rope, as in Li et al. above.
        grid = np.geomspace(5.0, longest / WEIBULL_RATIO, 400)
        errors = (predicted[:, None] - np.exp(-((age[:, None] / grid) ** WEIBULL_BETA))) ** 2
        life = WEIBULL_RATIO * grid[np.argmin(np.cumsum(errors, axis=0), axis=1)]
    return np.clip(life - age, 0, None)


def psr_fold(d, name, t, device):
    arch, labelling, use = PSR[name]
    rope, age = d["rope"], d["elapsed"].astype(np.float64)
    others = [r for r in range(len(d["names"])) if r != t]
    train = np.isin(rope, others)
    x = d["all"]
    mean, std = x[train].mean(axis=0), x[train].std(axis=0) + 1e-6
    x_all = torch.from_numpy(np.clip((x - mean) / std, -8, 8).astype(np.float32)).to(device)
    scale = float(d["lives"][others].mean())
    longest = float(d["lives"][others].max())
    rng = np.random.default_rng(1000 + t)
    rule = lambda m: label(labelling, age[m], d["lives"][rope[m]], scale)
    test = rope == t
    outs, errors = [], []
    for seed in range(SEEDS):
        torch.manual_seed(seed)
        val = rng.choice(others, VAL_ROPES, replace=False).tolist()
        fit = [r for r in others if r not in val]
        y = torch.from_numpy(rule(np.ones(len(rope), dtype=bool)).astype(np.float32)).to(device)
        model = (ResGUR(x.shape[1]) if arch == "resgur" else AER(x.shape[1], arch == "aer")).to(device)
        lr, batch = (1e-3, 100) if arch == "resgur" else (1e-2, 200)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        index = {r: torch.from_numpy(np.flatnonzero(rope == r)).to(device) for r in range(len(d["names"]))}
        best, state, wait = np.inf, None, 0
        for _ in range(EPOCHS):
            model.train()
            for r in rng.permutation(fit):
                members = index[int(r)]
                chosen = members[torch.randint(len(members), (min(len(members), batch),), device=device)]
                pred, rebuilt = model(x_all[chosen])
                loss = ((pred - y[chosen]) ** 2).mean()
                if rebuilt is not None:
                    loss = loss + ((rebuilt - x_all[chosen]) ** 2).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            model.eval()
            with torch.inference_mode():
                current = np.mean([((model(x_all[index[r]])[0] - y[index[r]]) ** 2).mean().item() for r in val])
            if current < best:
                best, state, wait = current, {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
            else:
                wait += 1
                if wait >= PATIENCE:
                    break
        model.load_state_dict(state)
        model.eval()
        with torch.inference_mode():
            for r in val:
                m = rope == r
                remaining = rectify(labelling, model(x_all[index[r]])[0].cpu().numpy().astype(np.float64), age[m], scale, use, longest)
                errors.append((np.log1p(d["rem"][m]) - np.log1p(remaining), np.full(m.sum(), 1.0 / m.sum())))
            outs.append(rectify(labelling, model(x_all[index[t]])[0].cpu().numpy().astype(np.float64), age[test], scale, use, longest))
    remaining = np.mean(outs, axis=0)
    gaps = np.concatenate([e[0] for e in errors])
    weights = np.concatenate([e[1] for e in errors])
    low, high = np.quantile(gaps, [0.1, 0.9], weights=weights, method="inverted_cdf")
    pred = np.log1p(remaining)
    return score(d["rem"][test], d["lives"][t], pred, pred + low, pred + high), pred


def run_cpu(d, jobs, part):
    for kind in HEALTH if part == "li" else ():
        results = Parallel(n_jobs=jobs)(delayed(li_fold)(d, kind, t) for t in range(len(d["names"])))
        finish(d, f"Li et al. RVM + similarity, {kind}", results)
        results = Parallel(n_jobs=jobs)(delayed(li_fold)(d, kind, t, False) for t in range(len(d["names"])))
        finish(d, f"Li et al. similarity alone, {kind}", results)
    for use_load in (False, True) if part == "hbm" else ():
        for kind in HEALTH:
            results = Parallel(n_jobs=jobs)(delayed(hbm_fold)(d, kind, use_load, t) for t in range(len(d["names"])))
            finish(d, f"Hierarchical Bayes (Jia et al.){' with load' if use_load else ''}, {kind}", results)


def finish(d, name, results):
    preds = np.empty(len(d["rem"]))
    for t, r in enumerate(results):
        preds[d["rope"] == t] = r[1]
    report(name, [r[0] for r in results], d, preds)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("psr", "li", "hbm", "merge"))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=11)
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    d = load_data()
    RESULTS.mkdir(parents=True, exist_ok=True)
    slug = lambda name: name.replace(" ", "_").replace(",", "")
    if args.part in ("li", "hbm"):
        run_cpu(d, args.jobs, args.part)
    elif args.part == "merge":
        for name in PSR:
            files = [RESULTS / f"{slug(name)}__rope{t}.json" for t in range(len(d["names"]))]
            rows = [json.loads(f.read_text()) for f in files if f.exists()]
            summarize(f"{name} ({len(rows)}/11)", rows)
            print("  per rope % life: " + " ".join(f"{r['pct_life']:.0f}" for r in rows))
    else:
        for name in PSR:
            for t in range(len(d["names"])):
                target = RESULTS / f"{slug(name)}__rope{t}.json"
                if t % 2 != args.shard or target.exists():
                    continue
                row, pred = psr_fold(d, name, t, "cuda:0")
                target.write_text(json.dumps({k: float(v) for k, v in row.items()} | {"pred": pred.tolist()}))
                print(f"{name} {d['names'][t]}: {row['mae']:.0f} cycles, {row['pct_life']:.0f}% of life, cover {row['cover80']:.0f}%", flush=True)


if __name__ == "__main__":
    main()
