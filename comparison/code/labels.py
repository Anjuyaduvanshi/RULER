"""Per-image labels shared by the comparison scripts: rope, inspection, kept images, lives, remaining cycles, loads."""
import json

import h5py
import numpy as np

from stops import CYCLES_PER_STOP, FEATURES, LOAD_KN, kept_images, stop_count


def load_labels() -> dict:
    with h5py.File(FEATURES, "r") as f:
        rope, stop = f["rope"][:], f["stop_id"][:]
        ropes = json.loads(f.attrs["ropes"])
    names = [meta["rope_id"] for meta in ropes]
    last = np.array([stop_count(meta) - 1 for meta in ropes])
    cycles = np.array([CYCLES_PER_STOP.get(name, 10) for name in names])
    return {
        "rope": rope,
        "stop": stop,
        "keep": kept_images(rope, stop, ropes),
        "names": names,
        "lives": last * cycles,
        "rul_norm": (1.0 - stop / last[rope]).astype(np.float32),
        "rem_cycles": ((last[rope] - stop) * cycles[rope]).astype(np.float32),
        "loads": np.array([LOAD_KN[name] for name in names]),
    }


def per_stop(values: np.ndarray, stops: np.ndarray) -> np.ndarray:
    order = np.unique(stops)
    return np.array([values[stops == s].mean() for s in order])
