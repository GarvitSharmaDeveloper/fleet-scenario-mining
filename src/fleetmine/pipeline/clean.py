"""Clean and resample the raw log onto an exact 10 Hz grid.

Per trip, ordered by time:
  1. snap the jittered timestamp to a 100 ms tick,
  2. null any value outside its physical range (sensor spikes),
  3. drop retransmitted rows (same tick twice),
  4. bridge nulls of up to 0.5 s with the last good sample,
  5. fill gaps of up to 0.5 s by repeating the previous row, flagged as
     interpolated. Longer gaps stay gaps: inventing seconds of driving would
     create or hide events.
"""

from __future__ import annotations

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from fleetmine.config import TICK_MS
from fleetmine.schema import FILLABLE, VALUE_RANGES

MAX_FILL_TICKS = 5


def clean(raw: DataFrame) -> DataFrame:
    df = raw.where(F.col("trip_id").isNotNull() & F.col("vehicle_id").isNotNull() & F.col("ts").isNotNull())
    df = df.withColumn("tick", F.round(F.unix_micros("ts") / (TICK_MS * 1000)).cast("long"))

    for name, (lo, hi) in VALUE_RANGES.items():
        df = df.withColumn(name, F.when((F.col(name) >= lo) & (F.col(name) <= hi), F.col(name)))

    w = Window.partitionBy("trip_id").orderBy("tick")
    df = df.withColumn("next_tick", F.lead("tick").over(w))
    # of several rows on one tick keep the last; its next_tick is the next distinct tick
    df = df.where(F.col("next_tick").isNull() | (F.col("next_tick") != F.col("tick")))

    recent = w.rowsBetween(-MAX_FILL_TICKS, 0)
    for name in FILLABLE:
        df = df.withColumn(name, F.last(name, ignorenulls=True).over(recent))

    gap = F.col("next_tick") - F.col("tick")
    fill_to = F.when((gap >= 2) & (gap <= MAX_FILL_TICKS + 1), F.col("next_tick") - 1).otherwise(F.col("tick"))
    df = df.withColumn("src_tick", F.col("tick")).withColumn("tick", F.explode(F.sequence(F.col("tick"), fill_to)))
    df = df.withColumn("interpolated", F.col("tick") != F.col("src_tick"))
    df = df.withColumn("ts", F.timestamp_micros(F.col("tick") * (TICK_MS * 1000)))
    return df.drop("next_tick", "src_tick")


def profile_clean(df: DataFrame) -> dict:
    aggs = [F.count(F.lit(1)).alias("rows"), F.countDistinct("trip_id", "tick").alias("distinct_ticks"),
            F.sum(F.col("interpolated").cast("long")).alias("interpolated")]
    for name, (lo, hi) in VALUE_RANGES.items():
        aggs.append(F.sum(((F.col(name) < lo) | (F.col(name) > hi)).cast("long")).alias(f"oor__{name}"))
    for name in FILLABLE:
        aggs.append(F.sum(F.col(name).isNull().cast("long")).alias(f"null__{name}"))
    row = df.agg(*aggs).first().asDict()
    rows = row["rows"] or 0
    return {
        "rows": rows,
        "duplicate_ticks": rows - (row["distinct_ticks"] or 0),
        "interpolated_rows": row["interpolated"] or 0,
        "out_of_range": sum(v or 0 for k, v in row.items() if k.startswith("oor__")),
        "null_rate": {k[6:]: (v or 0) / rows if rows else 0.0 for k, v in row.items() if k.startswith("null__")},
    }
