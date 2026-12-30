"""Scenario detectors over the 1 Hz feature windows.

Every detector follows the same shape: flag the seconds where a condition
holds, merge flagged seconds that are close together into one segment
("gaps and islands"), then keep segments that are long or strong enough.
Each returns rows of (vehicle_id, trip_id, scenario_type, start_sec, end_sec).
"""

from __future__ import annotations

from typing import Callable

from pyspark.sql import Column, DataFrame, Window
from pyspark.sql import functions as F

from fleetmine.config import THRESHOLDS, DetectorThresholds

c = F.col
EVENT_COLUMNS = ["vehicle_id", "trip_id", "scenario_type", "start_sec", "end_sec"]


def _by_trip() -> Window:
    return Window.partitionBy("trip_id").orderBy("sec")


def sessionize(flagged: DataFrame, max_gap_s: int, *aggs: Column) -> DataFrame:
    """Merge flagged seconds into segments. Two flagged seconds belong to the
    same segment when at most ``max_gap_s`` unflagged seconds lie between."""
    prev = F.lag("sec").over(_by_trip())
    new_segment = (prev.isNull() | (c("sec") - prev > max_gap_s + 1)).cast("int")
    return (
        flagged.withColumn("segment", F.sum(new_segment).over(_by_trip()))
        .groupBy("vehicle_id", "trip_id", "segment")
        .agg(F.min("sec").alias("start_sec"), F.max("sec").alias("end_sec"), *aggs)
        .drop("segment")
    )


def _events(df: DataFrame, scenario_type: str | Column) -> DataFrame:
    label = F.lit(scenario_type) if isinstance(scenario_type, str) else scenario_type
    return df.withColumn("scenario_type", label).select(*EVENT_COLUMNS)


def detect_braking(fw: DataFrame, th: DetectorThresholds = THRESHOLDS) -> DataFrame:
    """Hard braking, and emergency stops (hard braking from speed down to a
    standstill at a higher deceleration)."""
    w = _by_trip()
    df = fw.withColumn("speed_ahead", F.min("speed_min").over(w.rowsBetween(0, 3))).withColumn(
        "speed_before", F.coalesce(F.lag("speed_max").over(w), c("speed_max"))
    )
    segments = sessionize(
        df.where(c("accel_min") <= th.hard_brake_mps2), 1,
        F.min("accel_min").alias("peak"), F.min("speed_ahead").alias("speed_after"), F.max("speed_before").alias("speed_start"),
    )
    is_emergency = (
        (c("peak") <= th.emergency_brake_mps2)
        & (c("speed_after") <= th.standstill_mps)
        & (c("speed_start") >= th.emergency_min_start_speed)
    )
    return _events(segments, F.when(is_emergency, "emergency_stop").otherwise("hard_braking"))


def detect_cut_in(fw: DataFrame, th: DetectorThresholds = THRESHOLDS) -> DataFrame:
    segments = sessionize(fw.where(c("cut_in_hits") >= 1), 1)
    # the interesting part is the two seconds after the vehicle appears
    return _events(segments.withColumn("end_sec", c("end_sec") + 2), "cut_in")


def detect_close_following(fw: DataFrame, th: DetectorThresholds = THRESHOLDS) -> DataFrame:
    flagged = fw.where((c("headway_mean") < th.close_follow_headway_s) & (c("speed_mean") > th.close_follow_min_speed))
    segments = sessionize(flagged, 1)
    return _events(segments.where(c("end_sec") - c("start_sec") + 1 >= th.close_follow_min_duration_s), "close_following")


def detect_sharp_lane_change(fw: DataFrame, th: DetectorThresholds = THRESHOLDS) -> DataFrame:
    """High lateral speed while the lane id actually changes. The lane-id
    condition rejects lateral jumps that come from the lane camera
    re-locking onto another marking."""
    around = _by_trip().rowsBetween(-1, 1)
    df = fw.withColumn("lane_changed", F.max("lane_max").over(around) != F.min("lane_min").over(around))
    flagged = df.where((c("lat_speed_abs_max") >= th.sharp_lane_change_lat_speed) & c("lane_changed"))
    return _events(sessionize(flagged, 1), "sharp_lane_change")


def detect_pedestrian_near_miss(fw: DataFrame, th: DetectorThresholds = THRESHOLDS) -> DataFrame:
    segments = sessionize(fw.where(c("ped_near_hits") >= 1), 1, F.sum("ped_near_hits").alias("hits"))
    # one sample inside the radius could be noise
    return _events(segments.where(c("hits") >= th.ped_min_hits), "pedestrian_near_miss")


def detect_cyclist_close_pass(fw: DataFrame, th: DetectorThresholds = THRESHOLDS) -> DataFrame:
    segments = sessionize(fw.where(c("cyclist_near_hits") >= 1), 1, F.sum("cyclist_near_hits").alias("hits"))
    return _events(segments.where(c("hits") >= th.cyclist_min_hits), "cyclist_close_pass")


def detect_stop_and_go(fw: DataFrame, th: DetectorThresholds = THRESHOLDS) -> DataFrame:
    """At least three stops inside a minute without ever getting up to speed."""
    w = _by_trip()
    stopped = c("speed_mean") < th.standstill_mps
    df = fw.withColumn("stopped", stopped).withColumn(
        "stop_start", (c("stopped") & (F.lag("stopped").over(w) == F.lit(False))).cast("int")
    )
    lookback = w.rangeBetween(-(th.stop_go_window_s - 1), 0)
    df = df.withColumn("stops", F.sum("stop_start").over(lookback)).withColumn("vmax", F.max("speed_max").over(lookback))
    # On urban and residential streets repeated stops are lights and stop
    # signs. Congestion is repeated stopping on a road whose free-flow speed
    # is far above the cap.
    flagged = df.where((c("stops") >= th.stop_go_min_stops) & (c("vmax") < th.stop_go_max_speed)
                       & c("road_type").isin("highway", "arterial"))
    segments = sessionize(flagged, 20)
    # a flagged second closes a window that began up to a minute earlier
    return _events(segments.withColumn("start_sec", c("start_sec") - (th.stop_go_window_s - 1)), "stop_and_go")


def detect_night_rain(fw: DataFrame, th: DetectorThresholds = THRESHOLDS) -> DataFrame:
    flagged = fw.where((c("time_of_day") == "night") & (c("weather") == "rain"))
    segments = sessionize(flagged, 5)
    return _events(segments.where(c("end_sec") - c("start_sec") + 1 >= th.night_rain_min_duration_s), "night_rain_driving")


DETECTORS: dict[str, Callable[[DataFrame, DetectorThresholds], DataFrame]] = {
    "braking": detect_braking,
    "cut_in": detect_cut_in,
    "close_following": detect_close_following,
    "sharp_lane_change": detect_sharp_lane_change,
    "pedestrian_near_miss": detect_pedestrian_near_miss,
    "cyclist_close_pass": detect_cyclist_close_pass,
    "stop_and_go": detect_stop_and_go,
    "night_rain_driving": detect_night_rain,
}


def detect_all(fw: DataFrame, th: DetectorThresholds = THRESHOLDS) -> DataFrame:
    out = None
    for detector in DETECTORS.values():
        events = detector(fw, th)
        out = events if out is None else out.unionByName(events)
    return out


def merge_compound(events: DataFrame, th: DetectorThresholds = THRESHOLDS) -> DataFrame:
    """A cut-in followed within a few seconds by hard braking is one scenario,
    ``cut_in_hard_brake``, not two. One pass per trip in time order: each
    cut-in looks at the next braking event, each braking event at the
    previous cut-in."""
    is_brake = c("scenario_type").isin("hard_braking", "emergency_stop")
    is_cut = c("scenario_type") == "cut_in"
    w = Window.partitionBy("trip_id").orderBy("start_sec", is_brake.cast("int"))
    after = w.rowsBetween(1, Window.unboundedFollowing)
    before = w.rowsBetween(Window.unboundedPreceding, -1)
    df = (
        events.withColumn("next_brake_start", F.first(F.when(is_brake, c("start_sec")), ignorenulls=True).over(after))
        .withColumn("next_brake_end", F.first(F.when(is_brake, c("end_sec")), ignorenulls=True).over(after))
        .withColumn("prev_cut_start", F.last(F.when(is_cut, c("start_sec")), ignorenulls=True).over(before))
    )
    cut_then_brake = is_cut & (c("next_brake_start") - c("start_sec") <= th.compound_gap_s)
    brake_after_cut = is_brake & (c("start_sec") - c("prev_cut_start") <= th.compound_gap_s)
    return (
        df.where(~F.coalesce(brake_after_cut, F.lit(False)))
        .withColumn("merged", F.coalesce(cut_then_brake, F.lit(False)))
        .withColumn("scenario_type", F.when(c("merged"), "cut_in_hard_brake").otherwise(c("scenario_type")))
        .withColumn("end_sec", F.when(c("merged"), F.greatest(c("end_sec"), c("next_brake_end"))).otherwise(c("end_sec")))
        .select(*EVENT_COLUMNS)
    )
