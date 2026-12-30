"""Generate a fleet's raw logs as date-partitioned Parquet, plus the
ground-truth event table that the detector scoring reads.

Layout::

    data/raw/date=2026-03-01/part-V001.parquet      one file per vehicle-day
    data/ground_truth/date=2026-03-01/part-V001.parquet
    data/raw_dim/vehicles.parquet

Everything is seeded per (seed, date, vehicle), so a partition can be
regenerated on its own and a run is reproducible whatever the worker count.
"""

from __future__ import annotations

import datetime as dt
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from fleetmine.config import SAMPLE_HZ, Paths, paths
from fleetmine.generator.defects import apply_defects
from fleetmine.generator.simulate import TripSimulator
from fleetmine.schema import RAW_ARROW_SCHEMA, ROAD_TYPES, TIME_OF_DAY, WEATHER

CITIES = {
    "san_jose": (37.3382, -121.8863),
    "san_francisco": (37.7749, -122.4194),
    "phoenix": (33.4484, -112.0740),
    "austin": (30.2672, -97.7431),
}
MODELS = ["sedan", "suv", "van"]
SENSOR_SUITES = ["gen2", "gen3"]
WEATHER_P = [0.62, 0.24, 0.08, 0.06]
# relative chance of a trip starting in each hour; about 30% of driving is at night
HOUR_WEIGHTS = np.array([2, 2, 2, 2, 2, 2, 7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 7, 7, 7, 7, 4.5, 4.5, 4.5, 4.5])

GT_SCHEMA = pa.schema([
    ("event_id", pa.string()), ("vehicle_id", pa.string()), ("trip_id", pa.string()),
    ("event_type", pa.string()), ("kind", pa.string()),
    ("start_ts", pa.timestamp("us", tz="UTC")), ("end_ts", pa.timestamp("us", tz="UTC")), ("attrs", pa.string()),
])


def vehicle_table(n_vehicles: int, seed: int) -> pa.Table:
    rng = np.random.default_rng([seed, 99])
    cities = list(CITIES)
    rows = {
        "vehicle_id": [f"V{i + 1:03d}" for i in range(n_vehicles)],
        "model": [MODELS[int(rng.integers(0, 3))] for _ in range(n_vehicles)],
        "sensor_suite": [SENSOR_SUITES[int(rng.random() < 0.6)] for _ in range(n_vehicles)],
        "home_city": [cities[i % len(cities)] for i in range(n_vehicles)],
        "commissioned": [dt.date(2024, 1, 1) + dt.timedelta(days=int(rng.integers(0, 700))) for _ in range(n_vehicles)],
    }
    return pa.table(rows)


def _driver_style(seed: int, vehicle_index: int) -> float:
    """Some vehicles are driven harder than others, so per-vehicle event
    counts are not uniform."""
    return float(np.random.default_rng([seed, 5, vehicle_index]).uniform(0.6, 1.6))


def _day_weather(seed: int, date: dt.date, city_index: int) -> str:
    rng = np.random.default_rng([seed, 7, date.toordinal(), city_index])
    return str(rng.choice(WEATHER, p=WEATHER_P))


def generate_vehicle_day(args) -> dict:
    out_root, date_str, vehicle_index, seed, trips_range, minutes_range = args
    p = Paths(Path(out_root))
    date = dt.date.fromisoformat(date_str)
    vehicle_id = f"V{vehicle_index + 1:03d}"
    city_index = vehicle_index % len(CITIES)
    lat0, lon0 = list(CITIES.values())[city_index]
    rng = np.random.default_rng([seed, date.toordinal(), vehicle_index])
    regime = _day_weather(seed, date, city_index)
    style = _driver_style(seed, vehicle_index)

    n_trips = int(rng.integers(trips_range[0], trips_range[1] + 1))
    starts = np.sort(rng.choice(24, size=n_trips, p=HOUR_WEIGHTS / HOUR_WEIGHTS.sum()) + rng.random(n_trips))
    midnight_us = int(dt.datetime.combine(date, dt.time()).replace(tzinfo=dt.timezone.utc).timestamp() * 1_000_000)

    tables, gt_rows = [], []
    busy_until = -1.0
    for k, start_hour in enumerate(starts):
        duration_s = int(rng.uniform(minutes_range[0], minutes_range[1]) * 60)
        start_hour = max(float(start_hour), busy_until + 0.05)
        if start_hour + duration_s / 3600.0 >= 24.0:
            break  # a trip belongs to one date partition
        busy_until = start_hour + duration_s / 3600.0
        weather = regime if rng.random() < 0.8 else str(rng.choice(WEATHER, p=WEATHER_P))
        change = None
        if rng.random() < 0.1:
            change = (float(rng.uniform(0.3, 0.7)), "clear" if weather != "clear" else "rain")
        sim = TripSimulator(rng, duration_s, start_hour, weather, style, change)
        cols = sim.run()
        trip_id = f"{vehicle_id}-{date:%Y%m%d}-{k:02d}"
        start_us = midnight_us + int(round(start_hour * 3600 * SAMPLE_HZ)) * (1_000_000 // SAMPLE_HZ)
        ts_true = start_us + np.arange(sim.n, dtype=np.int64) * (1_000_000 // SAMPLE_HZ)

        for j, ev in enumerate(sim.events):
            gt_rows.append((f"{trip_id}-{j:03d}", vehicle_id, trip_id, ev.event_type, ev.kind,
                            int(ts_true[ev.start_idx]), int(ts_true[min(ev.end_idx, sim.n - 1)]),
                            json.dumps(ev.attrs, default=float)))

        cols["lat"] = lat0 + cols.pop("y_m") / 111_320.0
        cols["lon"] = lon0 + cols.pop("x_m") / (111_320.0 * np.cos(np.radians(lat0)))
        cols, ts = apply_defects(rng, cols, ts_true)
        m = len(ts)
        arrays = {
            "vehicle_id": pa.DictionaryArray.from_arrays(np.zeros(m, dtype=np.int8), [vehicle_id]),
            "trip_id": pa.DictionaryArray.from_arrays(np.zeros(m, dtype=np.int8), [trip_id]),
            "ts": pa.array(ts, type=pa.timestamp("us", tz="UTC")),
            "weather": pa.DictionaryArray.from_arrays(cols["weather"], WEATHER),
            "time_of_day": pa.DictionaryArray.from_arrays(cols["time_of_day"], TIME_OF_DAY),
            "road_type": pa.DictionaryArray.from_arrays(cols["road_type"], ROAD_TYPES),
        }
        fields = []
        for field in RAW_ARROW_SCHEMA:
            if field.name in arrays:
                arr = arrays[field.name].cast(field.type) if field.name != "ts" else arrays[field.name]
            else:
                values = cols[field.name]
                # NaN means "no reading"; store it as a proper null
                mask = np.isnan(values) if values.dtype.kind == "f" else None
                arr = pa.array(values, type=field.type, mask=mask)
            fields.append(arr)
        tables.append(pa.Table.from_arrays(fields, schema=RAW_ARROW_SCHEMA))

    raw_dir = p.partition(p.raw, date_str)
    gt_dir = p.partition(p.ground_truth, date_str)
    raw_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)
    stats = {"date": date_str, "vehicle_id": vehicle_id, "rows": 0, "bytes": 0, "events": 0, "trips": len(tables)}
    if tables:
        raw_file = raw_dir / f"part-{vehicle_id}.parquet"
        pq.write_table(pa.concat_tables(tables), raw_file, compression="snappy")
        gt = pa.Table.from_arrays([pa.array(c) for c in zip(*gt_rows)] if gt_rows else [pa.array([], type=f.type) for f in GT_SCHEMA],
                                  names=GT_SCHEMA.names).cast(GT_SCHEMA)
        pq.write_table(gt, gt_dir / f"part-{vehicle_id}.parquet")
        stats.update(rows=sum(t.num_rows for t in tables), bytes=raw_file.stat().st_size,
                     events=sum(1 for r in gt_rows if r[4] == "event"))
    return stats


def generate_day(p: Paths, day: int, vehicles: int, start_date: str, seed: int, outage: bool = False,
                 trips_range: tuple[int, int] = (3, 5), minutes_range: tuple[float, float] = (8.0, 30.0),
                 pool: Pool | None = None) -> dict:
    """Write one date partition. On an outage day 60% of the fleet uploads
    nothing, which is what the row-count drift check is there to catch."""
    date_str = (dt.date.fromisoformat(start_date) + dt.timedelta(days=day)).isoformat()
    fleet = list(range(vehicles))
    if outage:
        rng = np.random.default_rng([seed, 11, day])
        fleet = sorted(rng.choice(vehicles, size=max(1, int(vehicles * 0.4)), replace=False).tolist())
    jobs = [(str(p.root), date_str, v, seed, trips_range, minutes_range) for v in fleet]
    results = pool.map(generate_vehicle_day, jobs) if pool else [generate_vehicle_day(j) for j in jobs]
    return {"date": date_str, "rows": sum(r["rows"] for r in results), "bytes": sum(r["bytes"] for r in results),
            "events": sum(r["events"] for r in results)}


def generate(
    size_gb: float | None = None,
    days: int | None = None,
    vehicles: int = 24,
    start_date: str = "2025-01-01",
    seed: int = 42,
    outage_days: tuple[int, ...] = (),
    workers: int = 4,
    trips_range: tuple[int, int] = (3, 5),
    minutes_range: tuple[float, float] = (8.0, 30.0),
    out: Paths | None = None,
) -> dict:
    """Write whole days of fleet logs until ``size_gb`` of Parquet is on disk
    (or exactly ``days`` days). ``outage_days`` are day indexes, from 0.
    """
    if (size_gb is None) == (days is None):
        raise ValueError("give exactly one of size_gb or days")
    p = out or paths()
    p.vehicles.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(vehicle_table(vehicles, seed), p.vehicles)

    target = None if size_gb is None else size_gb * 1e9
    total_rows = total_bytes = total_events = 0
    t0 = time.perf_counter()
    day = 0
    pool = Pool(workers) if workers > 1 else None
    try:
        while (days is not None and day < days) or (target is not None and total_bytes < target):
            stats = generate_day(p, day, vehicles, start_date, seed, day in outage_days, trips_range, minutes_range, pool)
            total_rows += stats["rows"]
            total_bytes += stats["bytes"]
            total_events += stats["events"]
            day += 1
    finally:
        if pool:
            pool.close()
            pool.join()
    elapsed = time.perf_counter() - t0
    summary = {
        "days": day, "vehicles": vehicles, "start_date": start_date, "seed": seed,
        "outage_days": list(outage_days), "rows": total_rows, "bytes": total_bytes,
        "gb": round(total_bytes / 1e9, 4), "ground_truth_events": total_events,
        "driving_hours": round(total_rows / SAMPLE_HZ / 3600.0, 1),
        "seconds": round(elapsed, 2), "gb_per_minute": round(total_bytes / 1e9 / (elapsed / 60.0), 3),
        "workers": workers,
    }
    p.meta.mkdir(parents=True, exist_ok=True)
    (p.meta / "generator.json").write_text(json.dumps(summary, indent=2))
    return summary
