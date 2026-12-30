"""Detectors on hand-built 10 Hz trips: one trip per behaviour, positives
next to the look-alikes that must not fire."""

import math

import pytest

from fleetmine.pipeline import detectors, features
from tests.frames import between, clean_frame, trip

pytestmark = pytest.mark.spark


def _brake_to_stop(i):
    t = i / 10
    if t < 10:
        return 15.0
    return max(0.0, 15.0 - 7.0 * (t - 10))


def _lead_ramp(hold_from, hold_to, ramp_s):
    """Lead gap that drifts from 40 m down to 9 m, holds, and drifts back."""
    def f(i):
        t = i / 10
        if t < hold_from - ramp_s or t >= hold_to + ramp_s:
            return 40.0
        if t < hold_from:
            return 40.0 - 31.0 * (t - (hold_from - ramp_s)) / ramp_s
        if t < hold_to:
            return 9.0
        return 9.0 + 31.0 * (t - hold_to) / ramp_s
    return f


def _lane_change(start_s, duration_s):
    def lateral(i):
        x = min(1.0, max(0.0, (i / 10 - start_s) / duration_s))
        return 3.5 + 3.5 * x * x * (3 - 2 * x)

    def lane_id(i):
        return int(math.floor((lateral(i) + 1.75) / 3.5))

    def offset(i):
        return lateral(i) - 3.5 * lane_id(i)

    return {"lane_id": lane_id, "lane_offset_m": offset}


def _jam(i):
    return 0.0 if (i // 10) % 12 < 4 else 4.0


def _cut_in_gap(i):
    t = i / 10
    return None if t < 20 else min(40.0, 8.0 + 6.0 * (t - 20))


TRIPS = {
    "calm": (trip("calm", 60), set()),
    "hard_brake": (trip("hard_brake", 30, accel_mps2=between(10, 12, -5.0, 0.0),
                        speed_mps=lambda i: 20.0 - 5.0 * min(2.0, max(0.0, i / 10 - 10))), {"hard_braking"}),
    "firm_brake": (trip("firm_brake", 30, accel_mps2=between(10, 12, -2.5, 0.0)), set()),
    "emergency": (trip("emergency", 30, speed_mps=_brake_to_stop, accel_mps2=between(10, 12.1, -7.0, 0.0)), {"emergency_stop"}),
    "cut_in": (trip("cut_in", 40, lead_distance_m=_cut_in_gap, lead_rel_speed_mps=between(20, 40, 1.0, None)), {"cut_in"}),
    # the same close vehicle reappearing after a 0.4 s radar dropout is not a new vehicle
    "radar_dropout": (trip("radar_dropout", 40, lead_distance_m=between(20, 20.4, None, 9.0)), {"close_following"}),
    "ghost_target": (trip("ghost_target", 40, lead_distance_m=lambda i: 5.0 if i == 200 else None), set()),
    "far_merge": (trip("far_merge", 40, lead_distance_m=between(20, 40, 30.0, None)), set()),
    "close_follow": (trip("close_follow", 40, lead_distance_m=_lead_ramp(10, 18, 5)), {"close_following"}),
    "brief_close": (trip("brief_close", 40, lead_distance_m=_lead_ramp(10, 12, 3)), set()),
    "sharp_lane_change": (trip("sharp_lane_change", 30, **_lane_change(10, 1.8)), {"sharp_lane_change"}),
    "slow_lane_change": (trip("slow_lane_change", 30, **_lane_change(10, 5.0)), set()),
    # the lane camera jumps 0.9 m sideways for half a second; the lane id never changes
    "camera_glitch": (trip("camera_glitch", 30, lane_offset_m=between(10, 10.5, 0.9, 0.0)), set()),
    "ped_moving": (trip("ped_moving", 30, speed_mps=8.0, road_type="urban", nearest_ped_m=between(10, 10.6, 1.2, None)),
                   {"pedestrian_near_miss"}),
    "ped_while_stopped": (trip("ped_while_stopped", 30, speed_mps=0.0, road_type="urban", nearest_ped_m=between(10, 12, 1.2, None)), set()),
    "cyclist_close": (trip("cyclist_close", 30, speed_mps=10.0, nearest_cyclist_m=between(10, 10.6, 1.0, None)), {"cyclist_close_pass"}),
    "cyclist_wide": (trip("cyclist_wide", 30, speed_mps=10.0, nearest_cyclist_m=between(10, 12, 2.0, None)), set()),
    "jam_highway": (trip("jam_highway", 130, speed_mps=_jam), {"stop_and_go"}),
    # repeated stops on a residential street are stop signs, not congestion
    "stops_residential": (trip("stops_residential", 130, speed_mps=_jam, road_type="residential"), set()),
    "red_light": (trip("red_light", 80, speed_mps=between(20, 40, 0.0, 12.0)), set()),
    "night_rain": (trip("night_rain", 90, weather="rain", time_of_day="night"), {"night_rain_driving"}),
    "night_rain_brief": (trip("night_rain_brief", 80, weather=between(0, 30, "rain", "clear"), time_of_day="night"), set()),
    "cut_in_then_brake": (trip("cut_in_then_brake", 40, lead_distance_m=_cut_in_gap, accel_mps2=between(21, 23, -5.0, 0.0),
                               speed_mps=lambda i: 15.0 - 5.0 * min(2.0, max(0.0, i / 10 - 21))), {"cut_in_hard_brake"}),
}


@pytest.fixture(scope="module")
def detected(spark):
    rows = [r for rows, _ in TRIPS.values() for r in rows]
    fw = features.feature_windows(clean_frame(spark, rows)).cache()
    events = detectors.merge_compound(detectors.detect_all(fw)).collect()
    found: dict[str, list] = {name: [] for name in TRIPS}
    for e in events:
        found[e.trip_id].append(e)
    return found


@pytest.mark.parametrize("name", list(TRIPS))
def test_trip_yields_expected_scenarios(detected, name):
    expected = TRIPS[name][1]
    assert {e.scenario_type for e in detected[name]} == expected


def test_one_event_per_occurrence(detected):
    for name in ("hard_brake", "emergency", "cut_in", "sharp_lane_change", "ped_moving", "jam_highway"):
        assert len(detected[name]) == 1, name


def test_event_times_are_where_the_event_is(detected):
    from tests.frames import BASE_TICK

    t0 = BASE_TICK // 10
    brake = detected["hard_brake"][0]
    assert t0 + 9 <= brake.start_sec <= t0 + 10 and t0 + 11 <= brake.end_sec <= t0 + 12
    follow = detected["close_follow"][0]
    assert follow.end_sec - follow.start_sec + 1 >= 8
    compound = detected["cut_in_then_brake"][0]
    assert compound.start_sec == t0 + 20 and compound.end_sec >= t0 + 22


def test_sessionize_merges_across_small_gaps(spark):
    rows = [("V1", "A", s) for s in (10, 11, 12, 14, 30, 31)]
    df = spark.createDataFrame(rows, "vehicle_id string, trip_id string, sec long")
    segments = sorted((r.start_sec, r.end_sec) for r in detectors.sessionize(df, 1).collect())
    assert segments == [(10, 14), (30, 31)]
    segments = sorted((r.start_sec, r.end_sec) for r in detectors.sessionize(df, 0).collect())
    assert segments == [(10, 12), (14, 14), (30, 31)]
