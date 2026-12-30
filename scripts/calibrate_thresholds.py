"""Try detector thresholds on a tuning dataset and print precision / recall.

Thresholds are chosen on data generated with a different seed from the
benchmark data, so the benchmark scores are not tuned on themselves:

    FLEETMINE_DATA=data_tuning fleetmine generate --days 3 --seed 1
    FLEETMINE_DATA=data_tuning fleetmine run
    FLEETMINE_DATA=data_tuning python scripts/calibrate_thresholds.py sharp_lane_change_lat_speed 1.9 2.0 2.1

Thresholds used in the feature stage (cut-in, pedestrian, cyclist) need the
clean partitions on disk, because the feature windows are recomputed.
"""

from __future__ import annotations

import dataclasses
import sys

from fleetmine.config import THRESHOLDS, paths
from fleetmine.pipeline import detectors, features
from fleetmine.scoring import format_scores, score_event_rows
from fleetmine.spark import get_spark

FEATURE_STAGE = {"cut_in_max_headway_s", "cut_in_min_drop_m", "cut_in_min_drop_frac", "cut_in_min_speed",
                 "ped_near_miss_m", "ped_min_speed", "cyclist_pass_m", "cyclist_min_speed"}


def main() -> None:
    name, values = sys.argv[1], [float(v) for v in sys.argv[2:]]
    field_type = type(getattr(THRESHOLDS, name))
    p = paths()
    spark = get_spark()
    spark.sparkContext.setLogLevel("ERROR")
    stored = spark.read.parquet(str(p.features)).cache()
    for value in values:
        th = dataclasses.replace(THRESHOLDS, **{name: field_type(value)})
        fw = features.feature_windows(spark.read.parquet(str(p.clean)), th).cache() if name in FEATURE_STAGE else stored
        events = detectors.merge_compound(detectors.detect_all(fw, th), th)
        rows = [(r.trip_id, r.scenario_type, r.start_sec, r.end_sec) for r in events.collect()]
        print(f"\n{name} = {value}")
        print(format_scores(score_event_rows(rows, p)))


if __name__ == "__main__":
    main()
