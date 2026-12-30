"""Schema of the raw 10 Hz log and the physical range each signal may take.

The same definitions drive the generator (pyarrow), the Spark reader and the
data quality checks, so a schema change is made in one place."""

from __future__ import annotations

import pyarrow as pa

# name, arrow type, nullable by design (a null carries meaning, e.g. "no lead vehicle")
RAW_COLUMNS: list[tuple[str, pa.DataType, bool]] = [
    ("vehicle_id", pa.string(), False),
    ("trip_id", pa.string(), False),
    ("ts", pa.timestamp("us", tz="UTC"), False),
    ("speed_mps", pa.float32(), False),
    ("accel_mps2", pa.float32(), False),
    ("steering_deg", pa.float32(), False),
    ("yaw_rate_dps", pa.float32(), False),
    ("brake_pct", pa.float32(), False),
    ("throttle_pct", pa.float32(), False),
    ("lead_distance_m", pa.float32(), True),
    ("lead_rel_speed_mps", pa.float32(), True),
    ("lane_id", pa.int8(), False),
    ("lane_offset_m", pa.float32(), False),
    ("turn_signal", pa.int8(), False),
    ("lat", pa.float64(), False),
    ("lon", pa.float64(), False),
    ("weather", pa.string(), False),
    ("time_of_day", pa.string(), False),
    ("road_type", pa.string(), False),
    ("vehicle_count", pa.int16(), False),
    ("ped_count", pa.int16(), False),
    ("nearest_ped_m", pa.float32(), True),
    ("cyclist_count", pa.int16(), False),
    ("nearest_cyclist_m", pa.float32(), True),
]

RAW_ARROW_SCHEMA = pa.schema([pa.field(n, t, nullable=True) for n, t, _ in RAW_COLUMNS])
NULLABLE_BY_DESIGN = {n for n, _, nullable in RAW_COLUMNS if nullable}

# Physical limits. A value outside them is a sensor fault, not driving.
VALUE_RANGES: dict[str, tuple[float, float]] = {
    "speed_mps": (0.0, 70.0),
    "accel_mps2": (-12.0, 8.0),
    "steering_deg": (-720.0, 720.0),
    "yaw_rate_dps": (-90.0, 90.0),
    "brake_pct": (0.0, 100.0),
    "throttle_pct": (0.0, 100.0),
    "lead_distance_m": (0.0, 250.0),
    "lead_rel_speed_mps": (-60.0, 60.0),
    "lane_offset_m": (-2.0, 2.0),
    "nearest_ped_m": (0.0, 80.0),
    "nearest_cyclist_m": (0.0, 80.0),
}

# Signals where a short dropout is bridged with the last good sample.
FILLABLE = ["speed_mps", "accel_mps2", "steering_deg", "yaw_rate_dps", "brake_pct", "throttle_pct", "lane_offset_m"]

WEATHER = ["clear", "rain", "fog", "snow"]
TIME_OF_DAY = ["day", "dusk", "night", "dawn"]
ROAD_TYPES = ["highway", "arterial", "urban", "residential"]

SCENARIO_TYPES = [
    "hard_braking",
    "emergency_stop",
    "cut_in",
    "cut_in_hard_brake",
    "close_following",
    "sharp_lane_change",
    "pedestrian_near_miss",
    "cyclist_close_pass",
    "stop_and_go",
    "night_rain_driving",
]


def spark_raw_schema():
    """The raw schema as a Spark StructType. Imported lazily so that the
    generator does not need a JVM."""
    from pyspark.sql import types as T

    mapping = {
        pa.string(): T.StringType(),
        pa.timestamp("us", tz="UTC"): T.TimestampType(),
        pa.float32(): T.FloatType(),
        pa.float64(): T.DoubleType(),
        pa.int8(): T.ByteType(),
        pa.int16(): T.ShortType(),
    }
    return T.StructType([T.StructField(n, mapping[t], True) for n, t, _ in RAW_COLUMNS])
