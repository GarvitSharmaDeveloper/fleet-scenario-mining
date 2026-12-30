"""Pick a subset of scenarios under a budget so that rare situations are
represented, instead of whatever is most common.

Three strategies are implemented and compared against uniform sampling:

* ``inverse_frequency``: weighted random sampling, weight = 1 / size of the
  scenario's cell (type x weather x time of day x road type).
* ``stratified``: max-min fair allocation of the budget across cells
  (rarest first), then farthest-point selection inside each cell so the
  picks within a cell differ from each other.
* ``k_center``: greedy k-center over the whole feature space, no cells.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

CELL_COLUMNS = ["scenario_type", "weather", "time_of_day", "road_type"]
NUMERIC_COLUMNS = ["speed_start_mps", "min_accel_mps2", "min_headway_s", "min_ttc_s", "max_lat_speed_mps",
                   "duration_s", "severity"]


def cell_keys(df: pd.DataFrame) -> pd.Series:
    return df[CELL_COLUMNS].astype(str).agg("|".join, axis=1)


def feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """One-hot categoricals plus standardised numerics. A missing numeric
    (for example no lead vehicle, so no headway) becomes the column mean."""
    parts = [pd.get_dummies(df[c].astype(str)).to_numpy(dtype=float) for c in CELL_COLUMNS]
    num = df[NUMERIC_COLUMNS].to_numpy(dtype=float)
    num[:, NUMERIC_COLUMNS.index("duration_s")] = np.log1p(num[:, NUMERIC_COLUMNS.index("duration_s")])
    mean = np.nanmean(num, axis=0)
    std = np.nanstd(num, axis=0)
    std[std == 0] = 1.0
    num = np.where(np.isnan(num), 0.0, (num - mean) / std)
    # categoricals carry more weight than numerics: a different cell matters
    # more than a slightly different speed
    return np.hstack([p * 2.0 for p in parts] + [num * 0.5])


def farthest_point(x: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Greedy k-center: start anywhere, then keep adding the point farthest
    from everything already chosen. Returns row positions."""
    n = len(x)
    k = min(k, n)
    if k <= 0:
        return np.array([], dtype=int)
    chosen = np.empty(k, dtype=int)
    chosen[0] = int(rng.integers(n))
    dist = np.linalg.norm(x - x[chosen[0]], axis=1)
    for i in range(1, k):
        chosen[i] = int(np.argmax(dist))
        dist = np.minimum(dist, np.linalg.norm(x - x[chosen[i]], axis=1))
    return chosen


def allocate(counts: dict[str, int], budget: int) -> dict[str, int]:
    """Max-min fair split of the budget across cells. Every cell gets the
    same share unless it is too small to use it; what it cannot use is
    shared among the rest. With a budget smaller than the number of cells,
    the rarest cells are served first."""
    alloc = dict.fromkeys(counts, 0)
    open_cells = set(counts)
    remaining = min(budget, sum(counts.values()))
    while remaining > 0 and open_cells:
        share = max(1, remaining // len(open_cells))
        for cell in sorted(open_cells, key=lambda c: (counts[c], c)):
            give = min(share, counts[cell] - alloc[cell], remaining)
            alloc[cell] += give
            remaining -= give
            if alloc[cell] == counts[cell]:
                open_cells.discard(cell)
            if remaining == 0:
                break
    return alloc


def sample(df: pd.DataFrame, budget: int, strategy: str = "stratified", seed: int = 0) -> np.ndarray:
    """Return the row positions of the selected scenarios."""
    rng = np.random.default_rng(seed)
    n = len(df)
    budget = min(budget, n)
    if strategy == "uniform":
        return rng.choice(n, size=budget, replace=False)

    cells = cell_keys(df).to_numpy()
    if strategy == "inverse_frequency":
        sizes = pd.Series(cells).map(pd.Series(cells).value_counts()).to_numpy(dtype=float)
        weights = 1.0 / sizes
        return rng.choice(n, size=budget, replace=False, p=weights / weights.sum())

    x = feature_matrix(df)
    if strategy == "k_center":
        return farthest_point(x, budget, rng)

    if strategy == "stratified":
        positions_by_cell: dict[str, np.ndarray] = {c: np.flatnonzero(cells == c) for c in np.unique(cells)}
        alloc = allocate({c: len(pos) for c, pos in positions_by_cell.items()}, budget)
        picked = [pos[farthest_point(x[pos], alloc[c], rng)] for c, pos in positions_by_cell.items() if alloc[c]]
        return np.concatenate(picked)

    raise ValueError(f"unknown strategy {strategy!r}")


def trip_split(trip_ids: pd.Series, eval_fraction: float) -> np.ndarray:
    """True where a scenario belongs to the evaluation pool. Whole trips go
    to one side, so near-identical moments of one drive never sit in both
    training and evaluation data. Hash-based, so the split is stable when
    new data arrives."""
    def bucket(trip_id: str) -> float:
        return int(hashlib.sha1(trip_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF

    return trip_ids.map(bucket).to_numpy() < eval_fraction


def train_eval_sample(df: pd.DataFrame, budget: int, eval_fraction: float = 0.2, strategy: str = "stratified",
                      seed: int = 0) -> pd.DataFrame:
    """Select ``budget`` scenarios split into train and eval, trip-disjoint."""
    in_eval = trip_split(df["trip_id"], eval_fraction)
    out = []
    for name, mask, share in [("eval", in_eval, eval_fraction), ("train", ~in_eval, 1.0 - eval_fraction)]:
        pool = df[mask].reset_index(drop=True)
        chosen = sample(pool, int(round(budget * share)), strategy, seed)
        out.append(pool.iloc[chosen].assign(split=name))
    return pd.concat(out, ignore_index=True)
