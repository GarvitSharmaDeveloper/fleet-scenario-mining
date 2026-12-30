import datetime as dt

import pytest

from fleetmine.pipeline import clean as clean_mod
from tests.frames import BASE_TICK, raw_frame, trip

pytestmark = pytest.mark.spark


def _raw_rows():
    rows = trip("A", 5)
    for r in rows:  # clocks jitter by a few milliseconds
        r["ts"] = r["ts"] + dt.timedelta(milliseconds=3 if r["tick"] % 2 else -3)
    rows.append(dict(rows[10]))                                   # a retransmitted row
    rows[20]["speed_mps"] = 300.0                                 # speed sensor spike
    rows[25]["accel_mps2"] = -45.0                                # accelerometer spike
    rows = [r for i, r in enumerate(rows) if i not in (30, 31)]   # two samples lost
    gap = [r for i, r in enumerate(trip("B", 20)) if not 50 <= i < 150]  # ten seconds lost
    return rows + gap


@pytest.fixture(scope="module")
def cleaned(spark):
    return {(r.trip_id, r.tick - BASE_TICK): r for r in clean_mod.clean(raw_frame(spark, _raw_rows())).collect()}


def test_duplicates_removed_and_grid_is_exact(cleaned):
    ticks_a = sorted(t for trip_id, t in cleaned if trip_id == "A")
    assert ticks_a == list(range(50))


def test_spikes_replaced_by_last_good_sample(cleaned):
    assert cleaned[("A", 20)].speed_mps == pytest.approx(15.0)
    assert cleaned[("A", 25)].accel_mps2 == pytest.approx(0.0)


def test_short_gap_filled_and_flagged(cleaned):
    assert cleaned[("A", 30)].interpolated and cleaned[("A", 31)].interpolated
    assert not cleaned[("A", 29)].interpolated and not cleaned[("A", 32)].interpolated
    assert cleaned[("A", 30)].speed_mps == pytest.approx(15.0)


def test_long_gap_is_left_alone(cleaned):
    ticks_b = sorted(t for trip_id, t in cleaned if trip_id == "B")
    assert ticks_b == list(range(50)) + list(range(150, 200))


def test_timestamps_snap_to_the_grid(cleaned):
    row = cleaned[("A", 7)]
    assert row.ts.microsecond == 700_000


def test_profile_reports_no_duplicates_or_out_of_range(spark):
    profile = clean_mod.profile_clean(clean_mod.clean(raw_frame(spark, _raw_rows())))
    assert profile["duplicate_ticks"] == 0
    assert profile["out_of_range"] == 0
    assert profile["interpolated_rows"] == 2


def test_uncleaned_spike_would_fake_a_hard_brake(spark):
    """Why cleaning comes before detection: the same detector on the raw
    accelerometer spike reports braking that never happened."""
    from fleetmine.pipeline import detectors, features
    from tests.frames import clean_frame

    rows = trip("spiky", 20)
    for i in range(100, 105):
        rows[i]["accel_mps2"] = -45.0
    fw = features.feature_windows(clean_frame(spark, rows))
    assert [e.scenario_type for e in detectors.detect_braking(fw).collect()] == ["hard_braking"]
