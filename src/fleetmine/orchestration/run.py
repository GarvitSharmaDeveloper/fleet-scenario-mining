"""Run the asset graph for a set of date partitions from Python or the CLI.

Incremental: a partition is skipped when its raw files have not changed since
the last successful run (same names, sizes and modification times).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time

from dagster import DagsterInstance, materialize

from fleetmine import config
from fleetmine.orchestration.assets import ALL_ASSETS, SparkResource

STAGES = ["raw_logs", "clean_logs", "feature_windows", "scenario_candidates", "scenarios", "trip_summaries", "scenario_warehouse"]


def raw_fingerprint(p: config.Paths, date: str) -> str:
    h = hashlib.sha1()
    for f in sorted(p.partition(p.raw, date).glob("*.parquet")):
        st = f.stat()
        h.update(f"{f.name}:{st.st_size}:{st.st_mtime_ns};".encode())
    return h.hexdigest()


def _state_file(p: config.Paths, date: str):
    return p.meta / "state" / f"date={date}.json"


def is_up_to_date(p: config.Paths, date: str) -> bool:
    f = _state_file(p, date)
    return f.exists() and json.loads(f.read_text()).get("fingerprint") == raw_fingerprint(p, date)


def prune_clean(p: config.Paths, keep: int) -> list[str]:
    """Delete all but the newest ``keep`` partitions of the 10 Hz clean copy.
    It is as large as the raw input and only the feature stage reads it."""
    parts = sorted(d for d in p.clean.glob("date=*") if d.is_dir())
    removed = parts[:-keep] if keep > 0 else parts
    for d in removed:
        shutil.rmtree(d)
    return [d.name for d in removed]


def run_partitions(dates: list[str] | None = None, force: bool = False, keep_clean: int | None = None,
                   on_partition=None) -> list[dict]:
    p = config.paths()
    dates = dates or config.raw_partitions(p)
    report = []
    with DagsterInstance.ephemeral() as instance:
        for date in dates:
            if not force and is_up_to_date(p, date):
                report.append({"date": date, "status": "skipped"})
                continue
            t0 = time.perf_counter()
            result = materialize(ALL_ASSETS, partition_key=date, resources={"spark": SparkResource()},
                                 instance=instance, raise_on_error=False)
            seconds = time.perf_counter() - t0
            checks = result.get_asset_check_evaluations()
            entry = {
                "date": date,
                "status": "ok" if result.success else "failed",
                "seconds": round(seconds, 2),
                "checks": len(checks),
                "failed_checks": [f"{c.asset_key.to_user_string()}.{c.check_name}" for c in checks if not c.passed],
            }
            if result.success:
                _state_file(p, date).parent.mkdir(parents=True, exist_ok=True)
                _state_file(p, date).write_text(json.dumps({"fingerprint": raw_fingerprint(p, date), "seconds": entry["seconds"]}))
                if keep_clean is not None:
                    prune_clean(p, keep_clean)
            report.append(entry)
            if on_partition:
                on_partition(entry)
    return report


def run_rolling(size_gb: float, vehicles: int = 24, start_date: str = "2025-01-01", seed: int = 42,
                workers: int = 4, on_partition=None) -> dict:
    """Process more data than fits on disk: generate one day, run it through
    the pipeline, delete that day's raw, clean and feature files, repeat.
    The scenarios, trips, ground truth and warehouse are kept, so detector
    scoring and search work on the full run."""
    from multiprocessing import Pool

    import pyarrow.parquet as pq

    from fleetmine.generator.fleet import generate_day, vehicle_table

    p = config.paths()
    p.vehicles.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(vehicle_table(vehicles, seed), p.vehicles)
    totals = {"bytes": 0, "rows": 0, "days": 0, "generate_seconds": 0.0, "pipeline_seconds": 0.0, "failed": []}
    day = 0
    with Pool(workers) as pool:
        while totals["bytes"] < size_gb * 1e9:
            t0 = time.perf_counter()
            stats = generate_day(p, day, vehicles, start_date, seed, pool=pool)
            totals["generate_seconds"] += time.perf_counter() - t0
            entry = run_partitions([stats["date"]], force=True, keep_clean=0)[0]
            totals["pipeline_seconds"] += entry.get("seconds", 0.0)
            if entry["status"] != "ok":
                totals["failed"].append(stats["date"])
            # the day's scenarios and trip summary are written; nothing reads these again
            for layer in (p.raw, p.features):
                shutil.rmtree(p.partition(layer, stats["date"]), ignore_errors=True)
            totals["bytes"] += stats["bytes"]
            totals["rows"] += stats["rows"]
            totals["days"] += 1
            day += 1
            if on_partition:
                on_partition({**entry, "gb_done": round(totals["bytes"] / 1e9, 3)})
    totals["gb"] = round(totals["bytes"] / 1e9, 3)
    totals["gb_per_minute"] = round(totals["gb"] / (totals["pipeline_seconds"] / 60.0), 4) if totals["pipeline_seconds"] else None
    (p.meta / "rolling.json").write_text(json.dumps(totals, indent=2))
    return totals
