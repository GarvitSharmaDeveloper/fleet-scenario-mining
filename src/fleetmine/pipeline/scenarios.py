"""Turn detected events into the scenarios table: attributes measured over
the event, a severity score and tags."""

from __future__ import annotations

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from fleetmine.config import THRESHOLDS, DetectorThresholds

c = F.col

SCENARIO_COLUMNS = [
    "scenario_id", "date", "vehicle_id", "trip_id", "scenario_type", "start_ts", "end_ts", "duration_s",
    "road_type", "weather", "time_of_day", "speed_start_mps", "speed_min_mps", "speed_max_mps",
    "min_accel_mps2", "min_ttc_s", "min_headway_s", "min_lead_distance_m", "max_lat_speed_mps",
    "min_ped_distance_m", "min_cyclist_distance_m", "stopped_seconds", "signal_used", "max_vehicle_count",
    "lat", "lon", "severity", "tags",
]


def _clip01(col):
    return F.greatest(F.lit(0.0), F.least(F.lit(1.0), col))


def severity(th: DetectorThresholds = THRESHOLDS):
    """0..1, how far past the detection threshold the event went. Each type
    has its own scale, so severity ranks events within a type."""
    t = c("scenario_type")
    return F.round(
        F.when(t.isin("hard_braking", "emergency_stop", "cut_in_hard_brake"),
               _clip01((-c("min_accel_mps2") + th.hard_brake_mps2) / 5.0))
        .when(t == "cut_in", _clip01((th.cut_in_max_headway_s - c("min_headway_s")) / 0.7))
        .when(t == "close_following", _clip01((th.close_follow_headway_s - c("min_headway_s")) / 0.5))
        .when(t == "sharp_lane_change", _clip01((c("max_lat_speed_mps") - th.sharp_lane_change_lat_speed) / 1.5))
        .when(t == "pedestrian_near_miss", _clip01((th.ped_near_miss_m - c("min_ped_distance_m")) / 2.0))
        .when(t == "cyclist_close_pass", _clip01((th.cyclist_pass_m - c("min_cyclist_distance_m")) / 1.0))
        .when(t == "stop_and_go", _clip01(c("duration_s") / 180.0))
        .otherwise(_clip01(c("duration_s") / 1800.0)),
        3,
    )


def tags():
    t = c("scenario_type")
    candidates = [
        F.when(c("time_of_day") == "night", "night"),
        F.when(c("time_of_day").isin("dusk", "dawn"), "low_light"),
        F.when(c("weather") != "clear", "adverse_weather"),
        F.when((c("time_of_day") == "night") & (c("weather") == "rain"), "night_rain"),
        F.when(c("speed_start_mps") >= 25.0, "high_speed"),
        F.when(c("min_ttc_s") < 2.0, "low_ttc"),
        F.when((t == "sharp_lane_change") & ~c("signal_used"), "no_signal"),
        F.when(t.isin("pedestrian_near_miss", "cyclist_close_pass") | (c("min_ped_distance_m") < 2.5), "vru"),
        F.when(t.isin("hard_braking", "emergency_stop", "cut_in_hard_brake") & (c("speed_min_mps") < 0.5), "to_standstill"),
        F.when((t == "pedestrian_near_miss") & (c("min_accel_mps2") <= -3.5), "with_hard_braking"),
        F.when(c("max_vehicle_count") >= 12, "dense_traffic"),
        F.when(c("severity") >= 0.7, "severe"),
    ]
    return F.filter(F.array(*candidates), lambda x: x.isNotNull())


def build_scenarios(events: DataFrame, fw: DataFrame, date: str, th: DetectorThresholds = THRESHOLDS) -> DataFrame:
    """Join each event back to the feature windows it covers (one second of
    margin on both sides) and aggregate its attributes. Events are few, so
    they are broadcast and the join is a hash join on trip_id."""
    ev = F.broadcast(events).alias("ev")
    f = fw.alias("f")
    joined = f.join(
        ev,
        (c("f.trip_id") == c("ev.trip_id")) & (c("f.sec") >= c("ev.start_sec") - 1) & (c("f.sec") <= c("ev.end_sec") + 1),
    )
    in_event = (c("f.sec") >= c("ev.start_sec")) & (c("f.sec") <= c("ev.end_sec"))

    def first(name):
        return F.min_by(c(f"f.{name}"), c("f.sec"))

    agg = joined.groupBy("ev.vehicle_id", "ev.trip_id", "ev.scenario_type", "ev.start_sec", "ev.end_sec").agg(
        first("road_type").alias("road_type"), first("weather").alias("weather"), first("time_of_day").alias("time_of_day"),
        F.round(first("speed_max").cast("double"), 2).alias("speed_start_mps"),
        F.round(F.min("f.speed_min").cast("double"), 2).alias("speed_min_mps"),
        F.round(F.max("f.speed_max").cast("double"), 2).alias("speed_max_mps"),
        F.round(F.min("f.accel_min").cast("double"), 2).alias("min_accel_mps2"),
        F.round(F.min("f.ttc_min").cast("double"), 2).alias("min_ttc_s"),
        F.round(F.min("f.headway_min").cast("double"), 2).alias("min_headway_s"),
        F.round(F.min("f.lead_min").cast("double"), 2).alias("min_lead_distance_m"),
        F.round(F.max("f.lat_speed_abs_max").cast("double"), 2).alias("max_lat_speed_mps"),
        F.round(F.min("f.ped_min").cast("double"), 2).alias("min_ped_distance_m"),
        F.round(F.min("f.cyclist_min").cast("double"), 2).alias("min_cyclist_distance_m"),
        F.sum((in_event & (c("f.speed_mean") < th.standstill_mps)).cast("int")).cast("int").alias("stopped_seconds"),
        F.coalesce(F.max(c("f.signal_on").cast("int")), F.lit(0)).cast("boolean").alias("signal_used"),
        F.max("f.vehicle_count_max").cast("int").alias("max_vehicle_count"),
        F.round(first("lat").cast("double"), 6).alias("lat"), F.round(first("lon").cast("double"), 6).alias("lon"),
    )
    out = (
        agg.withColumn("date", F.lit(date).cast("date"))
        .withColumn("start_ts", F.timestamp_seconds(c("start_sec")))
        .withColumn("end_ts", F.timestamp_seconds(c("end_sec") + 1))
        .withColumn("duration_s", (c("end_sec") - c("start_sec") + 1).cast("int"))
        .withColumn("scenario_id", F.substring(F.sha1(F.concat_ws("|", "trip_id", "scenario_type", c("start_sec").cast("string"))), 1, 16))
    )
    for name in ["speed_start_mps", "speed_min_mps", "speed_max_mps", "min_accel_mps2", "min_ttc_s", "min_headway_s",
                 "min_lead_distance_m", "max_lat_speed_mps", "min_ped_distance_m", "min_cyclist_distance_m", "lat", "lon"]:
        out = out.withColumn(name, c(name).cast("double"))
    out = out.withColumn("severity", severity(th).cast("double")).withColumn("tags", tags())
    return out.select(*SCENARIO_COLUMNS)


def trip_summaries(fw: DataFrame, date: str) -> DataFrame:
    return (
        fw.groupBy("vehicle_id", "trip_id")
        .agg(
            F.timestamp_seconds(F.min("sec")).alias("start_ts"),
            F.timestamp_seconds(F.max("sec") + 1).alias("end_ts"),
            (F.max("sec") - F.min("sec") + 1).cast("int").alias("duration_s"),
            F.round(F.sum(c("speed_mean") * c("n_samples") / 10.0) / 1000.0, 3).alias("distance_km"),
            F.round(F.avg("speed_mean").cast("double"), 2).alias("avg_speed_mps"),
            F.round(F.max("speed_max").cast("double"), 2).alias("max_speed_mps"),
            F.min_by("weather", "sec").alias("weather"),
            F.min_by("time_of_day", "sec").alias("time_of_day"),
            F.mode("road_type").alias("main_road_type"),
        )
        .withColumn("date", F.lit(date).cast("date"))
        .select("trip_id", "vehicle_id", "date", "start_ts", "end_ts", "duration_s", "distance_km",
                "avg_speed_mps", "max_speed_mps", "weather", "time_of_day", "main_road_type")
    )
