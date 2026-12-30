"""The pipeline stages for one date partition. Each stage reads its input
from disk, writes its output partition, stores a small profile under
``data/meta`` and returns the data quality outcomes for that output.

The Dagster assets in ``fleetmine.orchestration`` are thin wrappers around
these functions; keeping the Spark logic here means it can be called and
tested without an orchestrator.
"""

from __future__ import annotations

import time

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from fleetmine.config import Paths
from fleetmine.pipeline import clean as clean_mod
from fleetmine.pipeline import detectors, features, ingest, quality, scenarios, warehouse
from fleetmine.pipeline.quality import CheckOutcome


class SchemaMismatch(Exception):
    """Raw files do not match the expected schema; nothing downstream may run."""


def _dir_bytes(path) -> int:
    return sum(f.stat().st_size for f in path.glob("*.parquet"))


def ingest_raw(spark: SparkSession, p: Paths, date: str) -> tuple[dict, list[CheckOutcome]]:
    t0 = time.perf_counter()
    part = p.partition(p.raw, date)
    problems = ingest.schema_problems(part)
    if problems:
        outcome = CheckOutcome("raw_logs", "schema", date, False, quality.ERROR, "; ".join(problems[:5]))
        raise SchemaMismatch(outcome.detail, outcome)
    profile = ingest.profile(ingest.read_raw(spark, part))
    profile.update(bytes=_dir_bytes(part), files=len(list(part.glob("*.parquet"))), seconds=round(time.perf_counter() - t0, 2))
    outcomes = [
        CheckOutcome("raw_logs", "schema", date, True, quality.ERROR, f"{profile['files']} files match the expected schema"),
        quality.check_null_rates("raw_logs", date, profile["null_rate"]),
        quality.check_value_ranges("raw_logs", date, profile["out_of_range_rate"]),
        quality.check_drift("raw_logs", "row_count_drift", date, profile["rows"],
                            quality.history(p.meta, "raw_logs", date, "rows"), 0.30, "row count"),
    ]
    quality.write_profile(p.meta, "raw_logs", date, profile)
    return profile, outcomes


def clean_logs(spark: SparkSession, p: Paths, date: str) -> tuple[dict, list[CheckOutcome]]:
    t0 = time.perf_counter()
    out = p.partition(p.clean, date)
    raw = ingest.read_raw(spark, p.partition(p.raw, date))
    clean_mod.clean(raw).write.mode("overwrite").parquet(str(out))
    profile = clean_mod.profile_clean(spark.read.parquet(str(out)))
    profile["seconds"] = round(time.perf_counter() - t0, 2)
    outcomes = [
        quality.check_no_duplicates("clean_logs", date, profile["duplicate_ticks"]),
        quality.check_values_in_range("clean_logs", date, profile["out_of_range"]),
        quality.check_null_rates("clean_logs", date, profile["null_rate"], max_rate=0.002, ignore=set()),
    ]
    quality.write_profile(p.meta, "clean_logs", date, profile)
    return profile, outcomes


def feature_windows(spark: SparkSession, p: Paths, date: str) -> tuple[dict, list[CheckOutcome]]:
    t0 = time.perf_counter()
    out = p.partition(p.features, date)
    clean = spark.read.parquet(str(p.partition(p.clean, date)))
    features.feature_windows(clean).write.mode("overwrite").parquet(str(out))
    rows = spark.read.parquet(str(out)).count()
    profile = {"rows": rows, "seconds": round(time.perf_counter() - t0, 2)}
    quality.write_profile(p.meta, "feature_windows", date, profile)
    return profile, [quality.check_not_empty("feature_windows", date, rows)]


def scenario_candidates(spark: SparkSession, p: Paths, date: str) -> tuple[dict, list[CheckOutcome]]:
    t0 = time.perf_counter()
    out = p.partition(p.candidates, date)
    # 1 Hz windows of one day fit in memory; every detector scans them
    fw = spark.read.parquet(str(p.partition(p.features, date))).cache()
    try:
        events = detectors.merge_compound(detectors.detect_all(fw))
        events.coalesce(1).write.mode("overwrite").parquet(str(out))
    finally:
        fw.unpersist()
    rows = spark.read.parquet(str(out)).count()
    profile = {"rows": rows, "seconds": round(time.perf_counter() - t0, 2)}
    quality.write_profile(p.meta, "scenario_candidates", date, profile)
    return profile, []


def build_scenarios(spark: SparkSession, p: Paths, date: str) -> tuple[dict, list[CheckOutcome]]:
    t0 = time.perf_counter()
    out = p.partition(p.scenarios, date)
    events = spark.read.parquet(str(p.partition(p.candidates, date)))
    fw = spark.read.parquet(str(p.partition(p.features, date)))
    scenarios.build_scenarios(events, fw, date).coalesce(1).write.mode("overwrite").parquet(str(out))

    df = spark.read.parquet(str(out))
    required = ["scenario_id", "vehicle_id", "trip_id", "scenario_type", "start_ts", "end_ts", "road_type", "weather", "time_of_day"]
    row = df.agg(
        F.count(F.lit(1)).alias("rows"),
        F.sum(((F.col("duration_s") <= 0) | (F.col("duration_s") > 6 * 3600)).cast("int")).alias("bad_durations"),
        *[F.sum(F.col(c).isNull().cast("int")).alias(f"null__{c}") for c in required],
    ).first().asDict()
    by_type = {r["scenario_type"]: r["count"] for r in df.groupBy("scenario_type").count().collect()}
    raw_rows = (quality.read_profile(p.meta, "raw_logs", date) or {}).get("rows") or 0
    rows = row["rows"] or 0
    profile = {
        "rows": rows, "types": by_type, "bad_durations": row["bad_durations"] or 0,
        "required_nulls": {k[6:]: v or 0 for k, v in row.items() if k.startswith("null__")},
        "per_100k_rows": round(rows / raw_rows * 1e5, 3) if raw_rows else None,
        "seconds": round(time.perf_counter() - t0, 2),
    }
    outcomes = quality.check_scenario_table("scenarios", date, profile)
    if profile["per_100k_rows"] is not None:
        outcomes.append(quality.check_drift("scenarios", "scenario_rate_drift", date, profile["per_100k_rows"],
                                            quality.history(p.meta, "scenarios", date, "per_100k_rows"), 0.40,
                                            "scenarios per 100k log rows"))
    quality.write_profile(p.meta, "scenarios", date, profile)
    return profile, outcomes


def trip_summaries(spark: SparkSession, p: Paths, date: str) -> tuple[dict, list[CheckOutcome]]:
    t0 = time.perf_counter()
    out = p.partition(p.trips, date)
    fw = spark.read.parquet(str(p.partition(p.features, date)))
    scenarios.trip_summaries(fw, date).coalesce(1).write.mode("overwrite").parquet(str(out))
    rows = spark.read.parquet(str(out)).count()
    profile = {"rows": rows, "seconds": round(time.perf_counter() - t0, 2)}
    quality.write_profile(p.meta, "trip_summaries", date, profile)
    return profile, [quality.check_not_empty("trip_summaries", date, rows)]


def load_warehouse(p: Paths, date: str) -> tuple[dict, list[CheckOutcome]]:
    t0 = time.perf_counter()
    profile = warehouse.load_partition(p, date)
    profile["seconds"] = round(time.perf_counter() - t0, 2)
    quality.write_profile(p.meta, "scenario_warehouse", date, profile)
    return profile, [quality.check_row_count_matches("scenario_warehouse", date, profile["expected"], profile["loaded"])]
