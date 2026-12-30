import numpy as np
import pandas as pd
import pytest

from fleetmine.sampler import diversity, evaluate


def _population(n=2000, seed=0):
    """A skewed population: one cell holds most scenarios, many cells hold a few."""
    rng = np.random.default_rng(seed)
    types = rng.choice(["cut_in", "hard_braking", "emergency_stop", "stop_and_go"], n, p=[0.6, 0.3, 0.03, 0.07])
    weather = rng.choice(["clear", "rain", "fog", "snow"], n, p=[0.8, 0.15, 0.03, 0.02])
    tod = rng.choice(["day", "night", "dusk", "dawn"], n, p=[0.7, 0.2, 0.07, 0.03])
    road = rng.choice(["highway", "urban"], n, p=[0.7, 0.3])
    return pd.DataFrame({
        "scenario_id": [f"s{i}" for i in range(n)], "trip_id": [f"t{i // 5}" for i in range(n)],
        "scenario_type": types, "weather": weather, "time_of_day": tod, "road_type": road,
        "speed_start_mps": rng.uniform(0, 30, n), "min_accel_mps2": rng.uniform(-8, 0, n),
        "min_headway_s": np.where(rng.random(n) < 0.3, np.nan, rng.uniform(0.2, 3, n)),
        "min_ttc_s": rng.uniform(0.5, 10, n), "max_lat_speed_mps": rng.uniform(0, 3, n),
        "duration_s": rng.integers(1, 200, n), "severity": rng.random(n),
    })


def test_allocate_is_max_min_fair():
    alloc = diversity.allocate({"big": 1000, "mid": 10, "tiny": 2}, 30)
    assert alloc == {"tiny": 2, "mid": 10, "big": 18}
    assert sum(diversity.allocate({"a": 5, "b": 5}, 100).values()) == 10  # cannot take more than exists


def test_allocate_serves_rarest_cells_first_when_budget_is_short():
    alloc = diversity.allocate({"common": 500, "rare": 1, "rarer": 1, "medium": 20}, 2)
    assert alloc["rare"] == 1 and alloc["rarer"] == 1 and alloc["common"] == 0


@pytest.mark.parametrize("strategy", ["uniform", "inverse_frequency", "k_center", "stratified"])
def test_sample_respects_budget_without_repeats(strategy):
    df = _population()
    chosen = diversity.sample(df, 150, strategy, seed=1)
    assert len(chosen) == 150 and len(set(chosen.tolist())) == 150
    assert chosen.min() >= 0 and chosen.max() < len(df)


def test_sample_is_reproducible():
    df = _population()
    a = diversity.sample(df, 100, "stratified", seed=5)
    b = diversity.sample(df, 100, "stratified", seed=5)
    assert sorted(a.tolist()) == sorted(b.tolist())


def test_stratified_covers_every_cell_when_budget_allows():
    df = _population()
    cells = diversity.cell_keys(df)
    chosen = diversity.sample(df, cells.nunique(), "stratified", seed=0)
    assert cells.iloc[chosen].nunique() == cells.nunique()


def test_farthest_point_spreads_out():
    x = np.array([[0.0], [0.1], [0.2], [10.0], [10.1], [20.0]])
    chosen = diversity.farthest_point(x, 3, np.random.default_rng(0))
    assert len({round(float(x[i, 0]) / 10) for i in chosen}) == 3  # one from each cluster


def test_stratified_beats_uniform_on_rare_cell_coverage():
    result = evaluate.compare(_population(), budget_fraction=0.05, rare_share=0.005, seeds=5)
    uniform = result["strategies"]["uniform"]["rare_cell_coverage"]["mean"]
    stratified = result["strategies"]["stratified"]["rare_cell_coverage"]["mean"]
    assert stratified > uniform
    assert result["strategies"]["stratified"]["rare_coverage_ratio_vs_uniform"]["mean"] > 1.0


def test_train_and_eval_never_share_a_trip():
    df = _population()
    picked = diversity.train_eval_sample(df, 300, eval_fraction=0.25, seed=0)
    train_trips = set(picked[picked.split == "train"].trip_id)
    eval_trips = set(picked[picked.split == "eval"].trip_id)
    assert train_trips and eval_trips and not (train_trips & eval_trips)
    assert picked.scenario_id.is_unique
