"""Stop-level inputs built only from a rope's current and earlier stops.

Each rope's baseline is the mean of its stops 1 to 5, per slot. Stop 0 is left out because it
can be a single blurred photo. Before stop 1 exists, change from baseline is zero.
"""

import json
import warnings

import h5py
import numpy as np

from measurements import MEASURES, N_SLOTS, OUT as MEASURED
from stops import CYCLES_PER_STOP, FEATURES, LOAD_KN, stop_count

BASELINE_STOPS = 5
RATE_STOPS = 20


def causal_baseline(values: np.ndarray) -> np.ndarray:
    """values: stops x slots x k. Baseline at each stop uses stops 1..min(s, 5) only."""
    baseline = np.full_like(values, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for s in range(1, len(values)):
            baseline[s] = np.nanmean(values[1 : min(s, BASELINE_STOPS) + 1], axis=0)
    return baseline


def stats(a: np.ndarray, how=("mean", "std", "min", "max")) -> np.ndarray:
    """Pool across slots, ignoring missing photos. a: stops x slots x k."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        funcs = {"mean": np.nanmean, "std": np.nanstd, "min": np.nanmin, "max": np.nanmax}
        return np.concatenate([funcs[h](a, axis=1) for h in how], axis=1)


def forward_fill(a: np.ndarray) -> np.ndarray:
    a = a.copy()
    for s in range(1, len(a)):
        missing = ~np.isfinite(a[s])
        a[s][missing] = a[s - 1][missing]
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)


def build() -> dict:
    with h5py.File(FEATURES, "r") as f:
        ropes = json.loads(f.attrs["ropes"])
        vit = f["tiles_mean"][:].astype(np.float32).mean(axis=1)
    m = np.load(MEASURED)
    values, slots, shifts, rope, stop = m["values"], m["slot"], m["shift"], m["rope"], m["stop"]
    vit /= np.linalg.norm(vit, axis=1, keepdims=True)
    names = [meta["rope_id"] for meta in ropes]

    blocks = {k: [] for k in ("measures", "change", "rate", "novelty", "drift")}
    rope_out, stop_out, elapsed = [], [], []
    for r, meta in enumerate(ropes):
        n = stop_count(meta)
        cycles = CYCLES_PER_STOP.get(meta["rope_id"], 10)
        chosen = np.flatnonzero((rope == r) & (stop < n) & (slots >= 0))
        grid = np.full((n, N_SLOTS, len(MEASURES)), np.nan, dtype=np.float32)
        grid[stop[chosen], slots[chosen]] = values[chosen]
        shift = np.full((n, N_SLOTS), np.nan, dtype=np.float32)
        shift[stop[chosen], slots[chosen]] = shifts[chosen]
        vit_grid = np.full((n, N_SLOTS, vit.shape[1]), np.nan, dtype=np.float32)
        vit_grid[stop[chosen], slots[chosen]] = vit[chosen]

        change = grid - causal_baseline(grid)
        change[0] = 0
        previous = np.vstack([np.zeros_like(change[:RATE_STOPS]), change[:-RATE_STOPS]]) if n > RATE_STOPS else np.zeros_like(change)
        rate = (change - previous) / (RATE_STOPS * cycles) * 100  # per 100 cycles

        base = causal_baseline(vit_grid)
        base /= np.linalg.norm(base, axis=2, keepdims=True) + 1e-9
        novelty = 1 - np.nansum(vit_grid * base, axis=2)
        novelty[~np.isfinite(vit_grid[..., 0])] = np.nan
        novelty[0] = 0
        ordered = np.sort(np.nan_to_num(novelty, nan=0.0), axis=1)
        older = np.vstack([np.zeros_like(ordered[:RATE_STOPS]), ordered[:-RATE_STOPS]]) if n > RATE_STOPS else np.zeros_like(ordered)
        novelty_rate = (ordered - older) / (RATE_STOPS * cycles) * 100
        novelty_block = np.hstack([ordered, ordered.mean(axis=1, keepdims=True), novelty_rate[:, [-1, -2]], novelty_rate.mean(axis=1, keepdims=True)])

        # Drift: running sideways shift of each slot, in cache pixels.
        running = np.nancumsum(np.nan_to_num(shift, nan=0.0), axis=0)
        median_drift = np.median(running, axis=1, keepdims=True)
        drift_older = np.vstack([np.zeros_like(median_drift[:RATE_STOPS]), median_drift[:-RATE_STOPS]]) if n > RATE_STOPS else np.zeros_like(median_drift)
        drift = np.hstack([median_drift, np.abs(median_drift), (median_drift - drift_older) / (RATE_STOPS * cycles) * 100, np.abs(np.nan_to_num(shift, nan=0.0)).mean(axis=1, keepdims=True)])

        blocks["measures"].append(forward_fill(stats(grid)))
        blocks["change"].append(forward_fill(stats(change, ("mean", "min", "max"))))
        blocks["rate"].append(forward_fill(stats(rate, ("mean", "min", "max"))))
        blocks["novelty"].append(forward_fill(novelty_block))
        blocks["drift"].append(forward_fill(drift))
        rope_out.append(np.full(n, r))
        stop_out.append(np.arange(n))
        elapsed.append(np.arange(n) * cycles)

    out = {k: np.vstack(v).astype(np.float32) for k, v in blocks.items()}
    out.update(
        rope=np.concatenate(rope_out), stop=np.concatenate(stop_out), elapsed=np.concatenate(elapsed).astype(np.float32),
        names=names, loads=np.array([LOAD_KN[n] for n in names], dtype=np.float64),
    )
    return out
