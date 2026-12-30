import hashlib

import numpy as np
import pyarrow.parquet as pq

from fleetmine.config import Paths
from fleetmine.generator.fleet import generate
from fleetmine.generator.simulate import TripSimulator
from fleetmine.schema import RAW_ARROW_SCHEMA, VALUE_RANGES


def _generate(tmp_path, name, **kw):
    p = Paths(tmp_path / name)
    summary = generate(days=1, vehicles=2, workers=1, seed=5, trips_range=(2, 2), minutes_range=(6.0, 8.0), out=p, **kw)
    return p, summary


def _digest(p: Paths) -> str:
    h = hashlib.sha256()
    for f in sorted(p.raw.rglob("*.parquet")):
        h.update(pq.read_table(f).to_pandas().to_csv().encode())
    return h.hexdigest()


def test_generation_is_deterministic(tmp_path):
    a, sa = _generate(tmp_path, "a")
    b, sb = _generate(tmp_path, "b")
    assert sa["rows"] == sb["rows"] > 0
    assert _digest(a) == _digest(b)


def test_files_follow_the_raw_schema(tmp_path):
    p, _ = _generate(tmp_path, "a")
    files = sorted(p.raw.rglob("*.parquet"))
    assert files and all(f.parent.name == "date=2025-01-01" for f in files)
    table = pq.read_table(files[0])
    assert table.schema.names == RAW_ARROW_SCHEMA.names
    assert table.column("lead_distance_m").null_count > 0  # "no lead vehicle" is a null, not a magic number


def test_logs_contain_the_defects_the_cleaner_handles(tmp_path):
    p = Paths(tmp_path / "big")
    generate(days=1, vehicles=3, workers=1, seed=5, out=p)
    df = pq.read_table(p.raw).to_pandas()
    lo, hi = VALUE_RANGES["speed_mps"]
    assert ((df.speed_mps < lo) | (df.speed_mps > hi)).any()                      # spikes
    one_trip = df[df.trip_id == df.trip_id.iloc[0]]
    steps = np.diff(np.sort(one_trip.ts.values).astype("datetime64[ms]").astype("int64"))
    assert (steps < 20).any()                                                    # retransmitted rows
    assert (steps > 150).any()                                                   # dropped rows


def test_ground_truth_lies_inside_its_trip(tmp_path):
    p, summary = _generate(tmp_path, "a")
    truth = pq.read_table(p.ground_truth).to_pandas()
    raw = pq.read_table(p.raw, columns=["trip_id", "ts"]).to_pandas()
    bounds = raw.groupby("trip_id").ts.agg(["min", "max"])
    merged = truth.join(bounds, on="trip_id")
    assert (merged.start_ts >= merged["min"] - np.timedelta64(1, "s")).all()
    assert (merged.end_ts <= merged["max"] + np.timedelta64(1, "s")).all()
    assert (truth.start_ts <= truth.end_ts).all()
    assert set(truth.kind) <= {"event", "hard_negative"}
    assert summary["ground_truth_events"] == int((truth.kind == "event").sum())


def test_simulated_signals_are_physically_plausible():
    sim = TripSimulator(np.random.default_rng(1), duration_s=900, start_hour=9.0, weather="clear")
    cols = sim.run()
    assert len(cols["speed_mps"]) == 9000
    assert cols["speed_mps"].min() >= 0 and cols["speed_mps"].max() < 45
    assert cols["speed_mps"][-1] < 0.5                                          # trips end parked
    assert np.nanmin(cols["lead_distance_m"]) > 0
    assert np.abs(cols["accel_mps2"]).max() < 12
    assert set(np.unique(cols["lane_id"])) <= {0, 1, 2, 3, 4}


def test_outage_day_has_fewer_vehicles(tmp_path):
    p = Paths(tmp_path / "outage")
    generate(days=2, vehicles=5, workers=1, seed=5, trips_range=(1, 1), minutes_range=(6.0, 7.0), outage_days=(1,), out=p)
    normal = len(list((p.raw / "date=2025-01-01").glob("*.parquet")))
    outage = len(list((p.raw / "date=2025-01-02").glob("*.parquet")))
    assert outage < normal
