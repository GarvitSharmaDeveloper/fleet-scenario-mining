"""Feature windows: rolling features on the 10 Hz log, aggregated into one
row per trip-second.

The rolling features need neighbouring samples (smoothed acceleration,
lateral speed, the lead-vehicle gap a moment ago), so they are computed at
10 Hz. Only the 1 Hz aggregate is stored: it is a tenth of the rows and is
all the detectors need.
"""

from __future__ import annotations

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from fleetmine.config import LANE_WIDTH_M, SAMPLE_HZ, THRESHOLDS, DetectorThresholds


def feature_windows(clean: DataFrame, th: DetectorThresholds = THRESHOLDS) -> DataFrame:
    w = Window.partitionBy("trip_id").orderBy("tick")
    c = F.col

    def contiguous(k: int):
        # true when the row k samples back is exactly k ticks back (no gap in between)
        return (c("tick") - F.lag("tick", k).over(w)) == k

    df = clean.withColumn("accel_s", F.avg("accel_mps2").over(w.rowsBetween(-2, 2)))
    df = df.withColumn("lat_pos", c("lane_id") * LANE_WIDTH_M + c("lane_offset_m"))
    df = df.withColumn("lat_speed", F.when(contiguous(5), (c("lat_pos") - F.lag("lat_pos", 5).over(w)) / 0.5))
    df = df.withColumn("headway", F.when(c("speed_mps") > 5.0, c("lead_distance_m") / c("speed_mps")))
    df = df.withColumn("ttc", F.when(c("lead_rel_speed_mps") < -0.5, c("lead_distance_m") / -c("lead_rel_speed_mps")))

    # Cut-in: a lead vehicle appears, or the gap collapses, within one sample.
    # lead_before looks back a full second and skips nulls so that a radar
    # dropout followed by the same vehicle is not a "new" lead. lead_after
    # asks that the new target is still there half a second later, which
    # rejects single-sample ghost returns.
    lead_before = F.last("lead_distance_m", ignorenulls=True).over(w.rowsBetween(-SAMPLE_HZ, -1))
    lead_after = F.first("lead_distance_m", ignorenulls=True).over(w.rowsBetween(4, 8))
    drop = lead_before - c("lead_distance_m")
    df = df.withColumn(
        "cut_in",
        c("lead_distance_m").isNotNull()
        & (c("speed_mps") > th.cut_in_min_speed)
        & (c("headway") < th.cut_in_max_headway_s)
        & contiguous(SAMPLE_HZ)
        & (lead_before.isNull() | (drop > F.greatest(F.lit(th.cut_in_min_drop_m), th.cut_in_min_drop_frac * lead_before)))
        & lead_after.isNotNull()
        & (F.abs(lead_after - c("lead_distance_m")) < 0.4 * c("lead_distance_m") + 2.0),
    )
    df = df.withColumn("ped_near", (c("nearest_ped_m") < th.ped_near_miss_m) & (c("speed_mps") > th.ped_min_speed))
    df = df.withColumn("cyc_near", (c("nearest_cyclist_m") < th.cyclist_pass_m) & (c("speed_mps") > th.cyclist_min_speed))

    def at_start(name: str):
        return F.min_by(name, "tick").alias(name)

    return (
        df.withColumn("sec", F.floor(c("tick") / SAMPLE_HZ).cast("long"))
        .groupBy("vehicle_id", "trip_id", "sec")
        .agg(
            F.count(F.lit(1)).cast("int").alias("n_samples"),
            F.avg("speed_mps").cast("float").alias("speed_mean"),
            F.min("speed_mps").alias("speed_min"),
            F.max("speed_mps").alias("speed_max"),
            F.min("accel_s").cast("float").alias("accel_min"),
            F.max("accel_s").cast("float").alias("accel_max"),
            F.max("brake_pct").alias("brake_max"),
            F.max(F.abs("steering_deg")).alias("steering_abs_max"),
            F.max(F.abs("yaw_rate_dps")).alias("yaw_abs_max"),
            F.max(F.abs("lat_speed")).cast("float").alias("lat_speed_abs_max"),
            F.min("lane_id").alias("lane_min"),
            F.max("lane_id").alias("lane_max"),
            F.max((c("turn_signal") > 0).cast("int")).cast("boolean").alias("signal_on"),
            F.min("headway").cast("float").alias("headway_min"),
            F.avg("headway").cast("float").alias("headway_mean"),
            F.min("ttc").cast("float").alias("ttc_min"),
            F.min("lead_distance_m").alias("lead_min"),
            F.sum(F.coalesce(c("cut_in"), F.lit(False)).cast("int")).cast("int").alias("cut_in_hits"),
            F.min("nearest_ped_m").alias("ped_min"),
            F.sum(F.coalesce(c("ped_near"), F.lit(False)).cast("int")).cast("int").alias("ped_near_hits"),
            F.min("nearest_cyclist_m").alias("cyclist_min"),
            F.sum(F.coalesce(c("cyc_near"), F.lit(False)).cast("int")).cast("int").alias("cyclist_near_hits"),
            F.max("vehicle_count").alias("vehicle_count_max"),
            at_start("weather"), at_start("time_of_day"), at_start("road_type"), at_start("lat"), at_start("lon"),
        )
    )
