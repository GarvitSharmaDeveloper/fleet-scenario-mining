import duckdb
import pytest

from fleetmine import scoring


def _score(detections, truth):
    con = duckdb.connect()
    con.execute("CREATE TEMP TABLE det (det_id INT, trip_id VARCHAR, scenario_type VARCHAR, start_ts TIMESTAMP, end_ts TIMESTAMP)")
    con.execute("CREATE TEMP TABLE truth (event_id VARCHAR, trip_id VARCHAR, event_type VARCHAR, start_ts TIMESTAMP, end_ts TIMESTAMP)")

    def ts(second):
        return f"2025-01-01 10:{second // 60:02d}:{second % 60:02d}"

    for i, (trip, kind, a, b) in enumerate(detections):
        con.execute("INSERT INTO det VALUES (?, ?, ?, ?, ?)", [i, trip, kind, ts(a), ts(b)])
    for i, (trip, kind, a, b) in enumerate(truth):
        con.execute("INSERT INTO truth VALUES (?, ?, ?, ?, ?)", [f"e{i}", trip, kind, ts(a), ts(b)])
    return scoring.score(con)


def test_overlap_in_the_same_trip_and_type_is_a_match():
    s = _score([("t1", "cut_in", 100, 102)], [("t1", "cut_in", 101, 103)])
    assert s["per_type"]["cut_in"] == {"truth": 1, "found": 1, "detected": 1, "correct": 1,
                                       "precision": 1.0, "recall": 1.0, "f1": 1.0}


def test_tolerance_is_two_seconds():
    near = _score([("t1", "cut_in", 100, 101)], [("t1", "cut_in", 103, 104)])
    far = _score([("t1", "cut_in", 100, 101)], [("t1", "cut_in", 105, 106)])
    assert near["overall"]["correct"] == 1 and far["overall"]["correct"] == 0


def test_wrong_type_or_trip_does_not_match():
    s = _score([("t1", "hard_braking", 100, 102), ("t2", "cut_in", 100, 102)], [("t1", "cut_in", 100, 102)])
    assert s["overall"]["correct"] == 0 and s["overall"]["found"] == 0
    assert s["per_type"]["hard_braking"]["precision"] == 0.0
    assert s["per_type"]["hard_braking"]["recall"] is None  # no ground truth of that type


def test_precision_counts_detections_and_recall_counts_events():
    # one event detected as two fragments, one event missed, one false alarm
    s = _score(
        [("t1", "stop_and_go", 100, 150), ("t1", "stop_and_go", 160, 200), ("t1", "stop_and_go", 900, 950)],
        [("t1", "stop_and_go", 90, 210), ("t1", "stop_and_go", 500, 600)],
    )["per_type"]["stop_and_go"]
    assert (s["detected"], s["correct"], s["truth"], s["found"]) == (3, 2, 2, 1)
    assert s["precision"] == pytest.approx(0.6667, abs=1e-4) and s["recall"] == 0.5


def test_format_scores_handles_missing_values():
    text = scoring.format_scores(_score([("t1", "cut_in", 1, 2)], []))
    assert "cut_in" in text and "n/a" in text
