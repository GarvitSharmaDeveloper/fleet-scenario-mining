"""Row-level defects that real telemetry uploads have: jittered timestamps,
retransmitted rows, dropped rows, short and long gaps, and sensor spikes.
The cleaning stage of the pipeline exists to undo these."""

from __future__ import annotations

import numpy as np


def apply_defects(rng: np.random.Generator, cols: dict[str, np.ndarray], ts_us: np.ndarray):
    """Returns (columns, timestamps) with defects applied. Columns keep the
    same keys; the number of rows changes."""
    n = len(ts_us)
    ts_us = ts_us + rng.integers(-4000, 4001, n)  # +-4 ms clock jitter

    def spike(name: str, rate: float, make):
        idx = np.flatnonzero(rng.random(n) < rate)
        if len(idx):
            cols[name] = cols[name].copy()
            cols[name][idx] = make(len(idx))

    spike("speed_mps", 0.0002, lambda k: np.where(rng.random(k) < 0.5, rng.uniform(120, 400, k), -rng.uniform(5, 50, k)))
    spike("accel_mps2", 0.0001, lambda k: rng.choice([-1.0, 1.0], k) * rng.uniform(20, 60, k))
    spike("steering_deg", 0.0001, lambda k: rng.choice([-1.0, 1.0], k) * rng.uniform(900, 3000, k))
    for name in ("speed_mps", "steering_deg", "yaw_rate_dps"):
        spike(name, 0.0003, lambda k: np.full(k, np.nan))

    keep = np.ones(n, dtype=bool)
    starts = np.flatnonzero(rng.random(n) < 0.001)
    for s in starts:  # short dropouts of 1-4 samples
        keep[s:s + int(rng.integers(1, 5))] = False
    if rng.random() < 0.03 and n > 2000:  # an upload that lost several seconds
        s = int(rng.integers(500, n - 500))
        keep[s:s + int(rng.integers(30, 120))] = False
    keep[0] = keep[-1] = True

    order = np.flatnonzero(keep)
    dup_starts = order[rng.random(len(order)) < 0.0008]
    extra = np.concatenate([np.arange(s, min(n, s + int(rng.integers(1, 4)))) for s in dup_starts]) if len(dup_starts) else np.array([], dtype=int)
    extra = extra[keep[extra]] if len(extra) else extra
    order = np.sort(np.concatenate([order, extra]))

    return {k: v[order] for k, v in cols.items()}, ts_us[order]
