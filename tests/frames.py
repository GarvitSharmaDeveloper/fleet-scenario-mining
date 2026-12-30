"""Build small 10 Hz frames by hand for the Spark tests.

``trip`` returns rows in the cleaned-log layout. Every signal has a calm
default (cruising at 15 m/s on a clear day, nothing around); a test
overrides only the signals it is about, as a constant or as a function of
the sample index.
"""

from __future__ import annotations

import datetime as dt

from pyspark.sql import types as T

from fleetmine.schema import spark_raw_schema

BASE_TICK = int(dt.datetime(2025, 1, 1, 12, tzinfo=dt.timezone.utc).timestamp()) * 10

DEFAULTS = {
    "speed_mps": 15.0, "accel_mps2": 0.0, "steering_deg": 0.0, "yaw_rate_dps": 0.0, "brake_pct": 0.0,
    "throttle_pct": 10.0, "lead_distance_m": None, "lead_rel_speed_mps": None, "lane_id": 1, "lane_offset_m": 0.0,
    "turn_signal": 0, "lat": 37.3, "lon": -121.9, "weather": "clear", "time_of_day": "day", "road_type": "highway",
    "vehicle_count": 3, "ped_count": 0, "nearest_ped_m": None, "cyclist_count": 0, "nearest_cyclist_m": None,
}

FLOAT_SIGNALS = {name for name, default in DEFAULTS.items() if default is None or isinstance(default, float)}

CLEAN_SCHEMA = T.StructType(spark_raw_schema().fields + [T.StructField("tick", T.LongType()), T.StructField("interpolated", T.BooleanType())])


def trip(trip_id: str, seconds: int, base_tick: int = BASE_TICK, **signals) -> list[dict]:
    rows = []
    for i in range(seconds * 10):
        row = {"vehicle_id": "V001", "trip_id": trip_id, "tick": base_tick + i, "interpolated": False,
               "ts": dt.datetime.fromtimestamp((base_tick + i) / 10, tz=dt.timezone.utc)}
        for name, default in DEFAULTS.items():
            value = signals.get(name, default)
            value = value(i) if callable(value) else value
            row[name] = float(value) if name in FLOAT_SIGNALS and value is not None else value
        rows.append(row)
    return rows


def clean_frame(spark, rows: list[dict]):
    return spark.createDataFrame([tuple(r.get(f.name) for f in CLEAN_SCHEMA.fields) for r in rows], CLEAN_SCHEMA)


def raw_frame(spark, rows: list[dict]):
    schema = spark_raw_schema()
    return spark.createDataFrame([tuple(r.get(f.name) for f in schema.fields) for r in rows], schema)


def between(a: float, b: float, inside, outside):
    """Signal that takes ``inside`` for a <= t < b seconds and ``outside`` otherwise."""
    return lambda i: inside if a * 10 <= i < b * 10 else outside
