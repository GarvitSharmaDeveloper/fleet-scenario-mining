"""One local Spark session shared by every stage in a process."""

from __future__ import annotations

import os
import sys

from pyspark.sql import SparkSession

from fleetmine import config

# Python workers must be the interpreter that runs the driver, not whatever
# "python3" happens to be first on PATH.
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)


def get_spark(master: str | None = None, memory: str | None = None) -> SparkSession:
    local_dir = config.data_root() / "tmp" / "spark"
    local_dir.mkdir(parents=True, exist_ok=True)
    return (
        SparkSession.builder.appName("fleetmine")
        .master(master or config.SPARK_MASTER)
        .config("spark.driver.memory", memory or config.SPARK_DRIVER_MEMORY)
        .config("spark.sql.shuffle.partitions", str(config.SPARK_SHUFFLE_PARTITIONS))
        .config("spark.default.parallelism", "4")
        # timestamps in the logs are stored as UTC; never reinterpret them in the laptop's zone
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.parquet.compression.codec", "zstd")
        # write real timestamp columns, not Spark's legacy INT96, so DuckDB reads them as timestamps
        .config("spark.sql.parquet.outputTimestampType", "TIMESTAMP_MICROS")
        .config("spark.ui.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.local.dir", str(local_dir))
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )
