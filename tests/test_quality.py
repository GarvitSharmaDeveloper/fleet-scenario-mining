from fleetmine.pipeline import quality


def test_null_rate_check_ignores_columns_that_are_null_by_design():
    rates = {"speed_mps": 0.0004, "lead_distance_m": 0.45}
    assert quality.check_null_rates("raw_logs", "2025-01-01", rates).passed
    bad = quality.check_null_rates("raw_logs", "2025-01-01", {"speed_mps": 0.2})
    assert not bad.passed and "speed_mps" in bad.detail


def test_range_check():
    assert quality.check_value_ranges("raw_logs", "d", {"speed_mps": 0.0002}).passed
    assert not quality.check_value_ranges("raw_logs", "d", {"speed_mps": 0.02}).passed


def test_drift_needs_history_then_compares_with_median():
    assert quality.check_drift("raw_logs", "row_count_drift", "d", 100, [], 0.3, "row count").passed
    assert quality.check_drift("raw_logs", "row_count_drift", "d", 100, [1000, 1000], 0.3, "row count").passed
    history = [1000, 1040, 980, 5000]  # one odd day does not move the median much
    assert quality.check_drift("raw_logs", "row_count_drift", "d", 1100, history, 0.3, "row count").passed
    dropped = quality.check_drift("raw_logs", "row_count_drift", "d", 400, history, 0.3, "row count")
    assert not dropped.passed and dropped.severity == quality.WARN and dropped.metrics["change"] < -0.5


def test_clean_checks_are_errors():
    assert quality.check_no_duplicates("clean_logs", "d", 0).passed
    dup = quality.check_no_duplicates("clean_logs", "d", 3)
    assert not dup.passed and dup.severity == quality.ERROR
    assert not quality.check_values_in_range("clean_logs", "d", 1).passed


def test_scenario_table_checks():
    good = {"types": {"hard_braking": 3}, "required_nulls": {"trip_id": 0}, "bad_durations": 0}
    assert all(o.passed for o in quality.check_scenario_table("scenarios", "d", good))
    bad = {"types": {"teleport": 1}, "required_nulls": {"trip_id": 2}, "bad_durations": 1}
    assert [o.passed for o in quality.check_scenario_table("scenarios", "d", bad)] == [False, False, False]


def test_history_reads_only_earlier_partitions(tmp_path):
    for date, rows in [("2025-01-01", 10), ("2025-01-02", 20), ("2025-01-03", 30)]:
        quality.write_profile(tmp_path, "raw_logs", date, {"rows": rows})
    assert quality.history(tmp_path, "raw_logs", "2025-01-03", "rows") == [10.0, 20.0]
    assert quality.history(tmp_path, "raw_logs", "2025-01-01", "rows") == []
