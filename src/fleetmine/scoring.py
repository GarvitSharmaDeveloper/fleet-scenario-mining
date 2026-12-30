"""Score detected scenarios against the generator's ground truth.

A detection is correct when a ground-truth event of the same type, in the
same trip, overlaps it in time (with a small tolerance, because detections
are on a one-second grid). Precision counts detections, recall counts
ground-truth events.
"""

from __future__ import annotations

import duckdb

from fleetmine.config import Paths, paths
from fleetmine.schema import SCENARIO_TYPES

TOLERANCE_S = 2

_SCORE_SQL = """
WITH pairs AS (
    SELECT d.det_id, g.event_id
    FROM det d JOIN truth g
      ON d.trip_id = g.trip_id AND d.scenario_type = g.event_type
     AND d.start_ts <= g.end_ts + INTERVAL {tol} SECOND
     AND d.end_ts >= g.start_ts - INTERVAL {tol} SECOND
),
det_stats AS (
    SELECT scenario_type AS t, count(*) AS detected,
           count(*) FILTER (WHERE det_id IN (SELECT det_id FROM pairs)) AS correct
    FROM det GROUP BY 1
),
truth_stats AS (
    SELECT event_type AS t, count(*) AS truth,
           count(*) FILTER (WHERE event_id IN (SELECT event_id FROM pairs)) AS found
    FROM truth GROUP BY 1
)
SELECT coalesce(d.t, g.t), coalesce(truth, 0), coalesce(found, 0), coalesce(detected, 0), coalesce(correct, 0)
FROM det_stats d FULL JOIN truth_stats g ON d.t = g.t
"""


def _connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")  # both sides are UTC; do not shift either by the local zone
    return con


def load_truth(con: duckdb.DuckDBPyConnection, p: Paths, trips_from: str) -> None:
    """Ground-truth events for the trips that went through the pipeline."""
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE truth AS
        SELECT event_id, trip_id, event_type, start_ts::TIMESTAMP AS start_ts, end_ts::TIMESTAMP AS end_ts
        FROM read_parquet('{p.ground_truth}/*/*.parquet', hive_partitioning = false)
        WHERE kind = 'event' AND trip_id IN (SELECT trip_id FROM ({trips_from}))
    """)


def score(con: duckdb.DuckDBPyConnection) -> dict:
    """Expects temp tables ``det(det_id, trip_id, scenario_type, start_ts, end_ts)``
    and ``truth``."""
    rows = con.execute(_SCORE_SQL.format(tol=TOLERANCE_S)).fetchall()
    per_type = {name: _prf(truth, found, detected, correct) for name, truth, found, detected, correct in rows}
    ordered = {t: per_type[t] for t in SCENARIO_TYPES if t in per_type}
    totals = [sum(v[k] for v in ordered.values()) for k in ("truth", "found", "detected", "correct")]
    return {"tolerance_s": TOLERANCE_S, "per_type": ordered, "overall": _prf(*totals)}


def score_detectors(p: Paths | None = None) -> dict:
    """Per-type and overall precision / recall for every partition that has
    been through the pipeline."""
    p = p or paths()
    con = _connect()
    con.execute(f"""
        CREATE TEMP TABLE det AS
        SELECT scenario_id AS det_id, trip_id, scenario_type, start_ts::TIMESTAMP AS start_ts, end_ts::TIMESTAMP AS end_ts
        FROM read_parquet('{p.scenarios}/*/*.parquet', hive_partitioning = false)
    """)
    load_truth(con, p, f"SELECT trip_id FROM read_parquet('{p.trips}/*/*.parquet', hive_partitioning = false)")
    out = score(con)
    con.close()
    return out


def score_event_rows(rows: list[tuple], p: Paths | None = None) -> dict:
    """Score raw detector output: rows of (trip_id, scenario_type, start_sec,
    end_sec). Used when calibrating thresholds, before scenarios are built."""
    p = p or paths()
    con = _connect()
    con.execute("CREATE TEMP TABLE det (det_id BIGINT, trip_id VARCHAR, scenario_type VARCHAR, start_ts TIMESTAMP, end_ts TIMESTAMP)")
    con.executemany("INSERT INTO det VALUES (?, ?, ?, make_timestamp(?::BIGINT * 1000000), make_timestamp((?::BIGINT + 1) * 1000000))",
                    [(i, t, s, a, b) for i, (t, s, a, b) in enumerate(rows)])
    load_truth(con, p, f"SELECT trip_id FROM read_parquet('{p.features}/*/*.parquet', hive_partitioning = false)")
    out = score(con)
    con.close()
    return out


def _prf(truth: int, found: int, detected: int, correct: int) -> dict:
    precision = correct / detected if detected else None
    recall = found / truth if truth else None
    f1 = 2 * precision * recall / (precision + recall) if precision and recall else None
    return {"truth": truth, "found": found, "detected": detected, "correct": correct,
            "precision": _r(precision), "recall": _r(recall), "f1": _r(f1)}


def _r(x):
    return None if x is None else round(x, 4)


def format_scores(scores: dict) -> str:
    def cell(x):
        return "    n/a" if x is None else f"{x:7.3f}"

    lines = [f"{'scenario type':<22}{'truth':>7}{'found':>7}{'detected':>10}{'correct':>9}{'precision':>11}{'recall':>9}{'f1':>9}"]
    for name, s in list(scores["per_type"].items()) + [("ALL", scores["overall"])]:
        lines.append(f"{name:<22}{s['truth']:>7}{s['found']:>7}{s['detected']:>10}{s['correct']:>9}"
                     f"    {cell(s['precision'])}  {cell(s['recall'])}  {cell(s['f1'])}")
    return "\n".join(lines)
