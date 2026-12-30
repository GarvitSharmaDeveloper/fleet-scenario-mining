"""Ingest: check the files of one date partition against the expected schema
and profile them (row count, null rates, out-of-range rates). The profile is
what the data quality checks read, so no check has to scan the data again."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from fleetmine.schema import RAW_ARROW_SCHEMA, VALUE_RANGES, spark_raw_schema


def schema_problems(partition_dir: Path) -> list[str]:
    """Compare every file footer with the expected schema. Reading footers is
    cheap, and a wrong type caught here is clearer than a Spark cast error."""
    problems = []
    for f in sorted(partition_dir.glob("*.parquet")):
        actual = pq.read_schema(f)
        for field in RAW_ARROW_SCHEMA:
            if field.name not in actual.names:
                problems.append(f"{f.name}: missing column {field.name}")
                continue
            got = actual.field(field.name).type
            # strings are dictionary-encoded on disk; that is the same logical type
            got = got.value_type if pa.types.is_dictionary(got) else got
            if got != field.type:
                problems.append(f"{f.name}: {field.name} is {got}, expected {field.type}")
        for extra in set(actual.names) - set(RAW_ARROW_SCHEMA.names):
            problems.append(f"{f.name}: unexpected column {extra}")
    return problems


def read_raw(spark: SparkSession, partition_dir: Path) -> DataFrame:
    return spark.read.schema(spark_raw_schema()).parquet(str(partition_dir))


def profile(df: DataFrame) -> dict:
    """One aggregation pass: counts, nulls per column, out-of-range per signal."""
    aggs = [F.count(F.lit(1)).alias("rows"), F.countDistinct("trip_id").alias("trips"),
            F.countDistinct("vehicle_id").alias("vehicles"),
            F.min("ts").cast("string").alias("min_ts"), F.max("ts").cast("string").alias("max_ts")]
    for name in df.columns:
        aggs.append(F.sum(F.col(name).isNull().cast("long")).alias(f"null__{name}"))
    for name, (lo, hi) in VALUE_RANGES.items():
        if name in df.columns:
            aggs.append(F.sum(((F.col(name) < lo) | (F.col(name) > hi)).cast("long")).alias(f"oor__{name}"))
    row = df.agg(*aggs).first().asDict()
    rows = row["rows"] or 0
    return {
        "rows": rows, "trips": row["trips"], "vehicles": row["vehicles"],
        "min_ts": row["min_ts"], "max_ts": row["max_ts"],
        "null_rate": {k[6:]: (v or 0) / rows if rows else 0.0 for k, v in row.items() if k.startswith("null__")},
        "out_of_range_rate": {k[5:]: (v or 0) / rows if rows else 0.0 for k, v in row.items() if k.startswith("oor__")},
    }
