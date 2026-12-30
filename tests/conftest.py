import os
import shutil
from pathlib import Path

import pytest

# Tests work in their own data directory inside the repo (ignored by git),
# wiped at the start of every run. They never touch the real ./data files.
_TMP = Path(__file__).resolve().parents[1] / "data" / "test-run"
shutil.rmtree(_TMP, ignore_errors=True)
_TMP.mkdir(parents=True)
os.environ["FLEETMINE_DATA"] = str(_TMP)
os.environ.setdefault("FLEETMINE_SPARK_MASTER", "local[2]")
os.environ.setdefault("FLEETMINE_SPARK_MEMORY", "1g")
os.environ.setdefault("FLEETMINE_SHUFFLE_PARTITIONS", "2")


@pytest.fixture(scope="session")
def data_root() -> Path:
    return _TMP


@pytest.fixture(scope="session")
def spark():
    from fleetmine.spark import get_spark

    session = get_spark()
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()


@pytest.fixture(scope="session")
def tiny_pipeline(spark, data_root):
    """Three days of a four-vehicle fleet, generated and run through the
    Dagster asset graph once for the whole test session."""
    from fleetmine.config import paths
    from fleetmine.generator.fleet import generate
    from fleetmine.orchestration.run import run_partitions

    summary = generate(days=3, vehicles=4, workers=1, seed=3, trips_range=(2, 3), minutes_range=(6.0, 10.0))
    report = run_partitions()
    return {"paths": paths(), "generated": summary, "report": report}


@pytest.fixture()
def small_db(tmp_path):
    """A hand-filled warehouse for agent and API tests: no Spark needed."""
    from fleetmine.pipeline import warehouse

    db = tmp_path / "fleet.duckdb"
    con = warehouse.connect(db)
    con.execute("""
        INSERT INTO vehicles VALUES
            ('V001', 'sedan', 'gen3', 'san_jose', DATE '2024-05-01'),
            ('V002', 'suv', 'gen2', 'phoenix', DATE '2025-02-01')
    """)
    con.execute("""
        INSERT INTO trips VALUES
            ('V001-1', 'V001', DATE '2025-01-01', TIMESTAMP '2025-01-01 08:00:00', TIMESTAMP '2025-01-01 08:20:00', 1200, 12.5, 10.4, 30.0, 'rain', 'day', 'highway'),
            ('V002-1', 'V002', DATE '2025-01-02', TIMESTAMP '2025-01-02 22:00:00', TIMESTAMP '2025-01-02 22:10:00', 600, 4.0, 6.7, 14.0, 'clear', 'night', 'urban')
    """)
    rows = [
        ("s1", "2025-01-01", "V001", "V001-1", "hard_braking", "08:05:00", 2, "highway", "rain", "day", -5.1, 0.32, ["adverse_weather", "high_speed"]),
        ("s2", "2025-01-01", "V001", "V001-1", "cut_in", "08:10:00", 3, "highway", "rain", "day", -1.2, 0.5, ["adverse_weather"]),
        ("s3", "2025-01-02", "V002", "V002-1", "pedestrian_near_miss", "22:03:00", 1, "urban", "clear", "night", -2.0, 0.8, ["night", "vru", "severe"]),
        ("s4", "2025-01-02", "V002", "V002-1", "hard_braking", "22:06:00", 2, "urban", "clear", "night", -4.0, 0.1, ["night"]),
    ]
    for sid, date, vehicle, trip, kind, clock, dur, road, weather, tod, accel, sev, tags in rows:
        con.execute(
            """INSERT INTO scenarios (scenario_id, date, vehicle_id, trip_id, scenario_type, start_ts, end_ts, duration_s,
                   road_type, weather, time_of_day, min_accel_mps2, severity, tags, signal_used)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, false)""",
            [sid, date, vehicle, trip, kind, f"{date} {clock}", f"{date} {clock}", dur, road, weather, tod, accel, sev, tags],
        )
    con.close()
    return db


class ScriptedProvider:
    """Stands in for the language model: returns canned replies in order."""

    name = "scripted"
    model = "scripted"

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def complete(self, system, prompt, max_tokens=256, temperature=0.0):
        self.prompts.append(prompt)
        return self.replies.pop(0)


@pytest.fixture()
def scripted():
    return ScriptedProvider

