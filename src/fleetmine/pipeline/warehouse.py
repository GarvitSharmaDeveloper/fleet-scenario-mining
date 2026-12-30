"""The DuckDB warehouse: scenarios, trips, vehicles and the data quality log.

Loads are idempotent per date partition (delete the date, insert the date,
in one transaction), so re-running a partition never duplicates rows.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import duckdb

from fleetmine.config import Paths
from fleetmine.pipeline.quality import CheckOutcome

DDL = """
CREATE TABLE IF NOT EXISTS vehicles (
    vehicle_id VARCHAR, model VARCHAR, sensor_suite VARCHAR, home_city VARCHAR, commissioned DATE
);
CREATE TABLE IF NOT EXISTS trips (
    trip_id VARCHAR, vehicle_id VARCHAR, date DATE, start_ts TIMESTAMP, end_ts TIMESTAMP, duration_s INTEGER,
    distance_km DOUBLE, avg_speed_mps DOUBLE, max_speed_mps DOUBLE, weather VARCHAR, time_of_day VARCHAR,
    main_road_type VARCHAR
);
CREATE TABLE IF NOT EXISTS scenarios (
    scenario_id VARCHAR, date DATE, vehicle_id VARCHAR, trip_id VARCHAR, scenario_type VARCHAR,
    start_ts TIMESTAMP, end_ts TIMESTAMP, duration_s INTEGER, road_type VARCHAR, weather VARCHAR,
    time_of_day VARCHAR, speed_start_mps DOUBLE, speed_min_mps DOUBLE, speed_max_mps DOUBLE,
    min_accel_mps2 DOUBLE, min_ttc_s DOUBLE, min_headway_s DOUBLE, min_lead_distance_m DOUBLE,
    max_lat_speed_mps DOUBLE, min_ped_distance_m DOUBLE, min_cyclist_distance_m DOUBLE,
    stopped_seconds INTEGER, signal_used BOOLEAN, max_vehicle_count INTEGER, lat DOUBLE, lon DOUBLE,
    severity DOUBLE, tags VARCHAR[]
);
CREATE TABLE IF NOT EXISTS dq_check_results (
    checked_at TIMESTAMP, asset VARCHAR, check_name VARCHAR, partition_date DATE, passed BOOLEAN,
    severity VARCHAR, detail VARCHAR
);
"""

# Which warehouse tables are built from which pipeline asset. A failing check
# on an asset puts a warning on every table downstream of it.
TABLES_FED_BY = {
    "raw_logs": ["scenarios", "trips"],
    "clean_logs": ["scenarios", "trips"],
    "feature_windows": ["scenarios", "trips"],
    "scenarios": ["scenarios"],
    "trip_summaries": ["trips"],
    "scenario_warehouse": ["scenarios"],
}


def connect(path: Path, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    if not read_only:
        path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path), read_only=read_only)
    con.execute("SET TimeZone = 'UTC'")
    if not read_only:
        con.execute(DDL)
    return con


def load_partition(p: Paths, date: str) -> dict:
    scen = str(p.partition(p.scenarios, date) / "*.parquet")
    trips = str(p.partition(p.trips, date) / "*.parquet")
    con = connect(p.warehouse)
    try:
        con.execute("BEGIN")
        con.execute("DELETE FROM scenarios WHERE date = ?", [date])
        con.execute(
            "INSERT INTO scenarios BY NAME SELECT * REPLACE (start_ts::TIMESTAMP AS start_ts, end_ts::TIMESTAMP AS end_ts) "
            "FROM read_parquet(?, hive_partitioning = false)", [scen])
        con.execute("DELETE FROM trips WHERE date = ?", [date])
        con.execute(
            "INSERT INTO trips BY NAME SELECT * REPLACE (start_ts::TIMESTAMP AS start_ts, end_ts::TIMESTAMP AS end_ts) "
            "FROM read_parquet(?, hive_partitioning = false)", [trips])
        if p.vehicles.exists():
            con.execute("DELETE FROM vehicles")
            con.execute("INSERT INTO vehicles BY NAME SELECT * FROM read_parquet(?)", [str(p.vehicles)])
        con.execute("COMMIT")
        expected = con.execute("SELECT count(*) FROM read_parquet(?, hive_partitioning = false)", [scen]).fetchone()[0]
        loaded = con.execute("SELECT count(*) FROM scenarios WHERE date = ?", [date]).fetchone()[0]
        total = con.execute("SELECT count(*) FROM scenarios").fetchone()[0]
    except Exception:
        con.execute("ROLLBACK")
        raise
    finally:
        con.close()
    return {"expected": expected, "loaded": loaded, "total_scenarios": total}


def record_checks(p: Paths, outcomes: list[CheckOutcome]) -> None:
    if not outcomes:
        return
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    con = connect(p.warehouse)
    try:
        con.executemany(
            "INSERT INTO dq_check_results VALUES (?, ?, ?, ?, ?, ?, ?)",
            [(now, o.asset, o.name, o.partition, o.passed, o.severity, o.detail) for o in outcomes],
        )
    finally:
        con.close()


def failing_checks(con: duckdb.DuckDBPyConnection, tables: set[str] | None = None) -> list[dict]:
    """Checks whose most recent run failed, optionally only those that feed
    one of ``tables``."""
    rows = con.execute(
        """
        SELECT asset, check_name, partition_date, severity, detail
        FROM dq_check_results
        QUALIFY row_number() OVER (PARTITION BY asset, check_name, partition_date ORDER BY checked_at DESC) = 1
            AND NOT passed
        ORDER BY partition_date, asset, check_name
        """
    ).fetchall()
    out = []
    for asset, name, part, severity, detail in rows:
        fed = TABLES_FED_BY.get(asset, [])
        if tables is None or tables & set(fed):
            out.append({"asset": asset, "check": name, "partition": str(part), "severity": severity,
                        "detail": detail, "tables": fed})
    return out
