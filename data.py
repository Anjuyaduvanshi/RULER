"""Labels for every photo, from the photo index made by prepare.py."""
import numpy as np

from config import CYCLES_PER_STOP, EXCLUDED_LAST_STOPS, INDEX, LOAD_KN, ROPES, STAGE_BOUNDARIES


def load_labels() -> dict:
    """One entry per photo, in INDEX order (the order of IMAGES and TOKENS).

    rope, stop, slot: rope number (0-10), stop (inspection) number, position along the rope (0-8)
    keep: False for photos of a stop that does not show the rope (NewRope2's last stop)
    lives: cycles to failure per rope = last kept stop x cycles per stop
    rem_cycles: remaining cycles at the photo's stop; rul_norm: share of life left
    """
    ix = np.load(INDEX)
    rope, stop, slot = ix["rope"], ix["stop"], ix["slot"]
    n_stops = np.array([stop[rope == r].max() + 1 - EXCLUDED_LAST_STOPS.get(name, 0) for r, name in enumerate(ROPES)])
    last = n_stops - 1
    cycles = np.array([CYCLES_PER_STOP.get(name, 10) for name in ROPES])
    return {
        "rope": rope, "stop": stop, "slot": slot,
        "keep": stop < n_stops[rope],
        "names": list(ROPES),
        "lives": last * cycles,
        "cycles": cycles,
        "rul_norm": (1.0 - stop / last[rope]).astype(np.float32),
        "rem_cycles": ((last[rope] - stop) * cycles[rope]).astype(np.float32),
        "loads": np.array([LOAD_KN[name] for name in ROPES]),
    }


def per_stop(values: np.ndarray, stops: np.ndarray) -> np.ndarray:
    """Mean of a per-photo value over each stop's photos, in stop order."""
    return np.array([values[stops == s].mean() for s in np.unique(stops)])


def stage_of(rul_norm: np.ndarray) -> np.ndarray:
    """the earlier configuration's degradation stage: 0 healthy ... 3 critical."""
    return np.sum([np.asarray(rul_norm) <= b for b in STAGE_BOUNDARIES], axis=0)


def truth(labels: dict, r: int) -> tuple[np.ndarray, np.ndarray]:
    """True remaining cycles and cycles run at each kept stop of rope r."""
    m = (labels["rope"] == r) & labels["keep"]
    rem = per_stop(labels["rem_cycles"][m], labels["stop"][m])
    return rem, labels["lives"][r] - rem
