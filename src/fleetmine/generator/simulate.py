"""Simulate one trip of a fleet vehicle as a 10 Hz log.

The simulation has three layers:

1. A noise-free "true" state: speed, lateral position, lead-vehicle gap and
   the distance to the nearest pedestrian / cyclist.
2. Injected events (and look-alike hard negatives) that modify the true state
   inside a reserved time slot. Each event is written to the ground-truth
   table using a physical definition evaluated on the true state.
3. Sensor effects on top: measurement noise, radar dropouts and ghost targets,
   lane-camera glitches.

Row-level log defects (duplicates, gaps, spikes) are added in ``defects.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from fleetmine.config import LANE_WIDTH_M, SAMPLE_HZ

DT = 1.0 / SAMPLE_HZ

HIGHWAY, ARTERIAL, URBAN, RESIDENTIAL = 0, 1, 2, 3
CRUISE_MPS = {HIGHWAY: (26.0, 33.0), ARTERIAL: (14.0, 20.0), URBAN: (8.0, 13.0), RESIDENTIAL: (5.0, 9.0)}
# mean seconds between traffic stops; None = free flowing
STOP_EVERY_S = {HIGHWAY: None, ARTERIAL: 150.0, URBAN: 80.0, RESIDENTIAL: 110.0}
ROAD_NEIGHBOURS = {HIGHWAY: [ARTERIAL], ARTERIAL: [HIGHWAY, URBAN], URBAN: [ARTERIAL, RESIDENTIAL], RESIDENTIAL: [URBAN]}

# Events per hour of driving, before the per-vehicle style factor.
EVENT_RATES = {
    "stop_and_go": 0.8,
    "hard_braking": 1.2,
    "emergency_stop": 0.12,
    "cut_in": 2.2,
    "cut_in_hard_brake": 0.15,
    "close_following": 1.8,
    "sharp_lane_change": 0.8,
    "pedestrian_near_miss": 0.9,  # encounters; those passing within 2.5 m become events
    "cyclist_close_pass": 0.6,
}
# Look-alikes that must NOT be detected: firm but ordinary braking, a merge
# at a safe gap, following at a legal distance, a brisk lane change, a
# cyclist passed with room.
HARD_NEGATIVE_RATES = {
    "firm_braking": 2.0,
    "normal_merge": 2.5,
    "loose_following": 1.5,
    "brisk_lane_change": 1.0,
    "cyclist_wide_pass": 0.8,
}
NORMAL_LANE_CHANGES_PER_HOUR = 12.0


@dataclass
class Event:
    event_type: str
    kind: str  # "event" or "hard_negative"
    start_idx: int
    end_idx: int
    attrs: dict = field(default_factory=dict)


def smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def boxcar(x: np.ndarray, width: int) -> np.ndarray:
    if width <= 1:
        return x
    pad = width // 2
    padded = np.concatenate([np.full(pad, x[0]), x, np.full(pad, x[-1])])
    return np.convolve(padded, np.ones(width) / width, mode="valid")[: len(x)]


def smooth_noise(rng: np.random.Generator, n: int, knot_every: int, sigma: float) -> np.ndarray:
    """Slowly varying noise: random knots joined by straight lines."""
    knots = max(2, n // knot_every + 2)
    values = rng.normal(0.0, sigma, knots)
    return np.interp(np.arange(n), np.linspace(0, n - 1, knots), values)


class SlotBook:
    """Keeps injected events from overlapping each other."""

    def __init__(self, n: int):
        self.n = n
        self.taken: list[tuple[int, int]] = []

    def free(self, a: int, b: int) -> bool:
        if a < 50 or b > self.n - 50:
            return False
        return all(b < s or a > e for s, e in self.taken)

    def reserve(self, a: int, b: int) -> None:
        self.taken.append((a, b))


class TripSimulator:
    def __init__(
        self,
        rng: np.random.Generator,
        duration_s: int,
        start_hour: float,
        weather: str,
        style: float = 1.0,
        weather_change: tuple[float, str] | None = None,
    ):
        self.rng = rng
        self.n = int(duration_s * SAMPLE_HZ)
        self.t = np.arange(self.n) * DT
        self.hours = duration_s / 3600.0
        self.style = style
        self.events: list[Event] = []
        self.slots = SlotBook(self.n)

        hour = (start_hour + self.t / 3600.0) % 24.0
        self.tod = np.select(
            [(hour >= 20) | (hour < 6), (hour >= 6) & (hour < 7), (hour >= 18) & (hour < 20)],
            [2, 3, 1],
            default=0,
        ).astype(np.int8)  # index into schema.TIME_OF_DAY
        from fleetmine.schema import WEATHER

        self.weather = np.full(self.n, WEATHER.index(weather), dtype=np.int8)
        if weather_change is not None:
            frac, new_weather = weather_change
            self.weather[int(frac * self.n):] = WEATHER.index(new_weather)
        self.is_rain = self.weather == WEATHER.index("rain")
        self.is_night = self.tod == 2

    # ------------------------------------------------------------------ base

    def _road_plan(self) -> None:
        rng, n = self.rng, self.n
        road = np.empty(n, dtype=np.int8)
        cur = int(rng.choice(4, p=[0.3, 0.3, 0.3, 0.1]))
        i = 0
        while i < n:
            dur = int(rng.integers(150, 600)) * SAMPLE_HZ
            road[i:i + dur] = cur
            i += dur
            cur = int(rng.choice(ROAD_NEIGHBOURS[cur]))
        self.road = road

    def _base_speed(self) -> None:
        """Piecewise-linear speed through (time, speed) knots, then smoothed
        so that acceleration is continuous."""
        rng = self.rng
        end = self.n * DT
        ts, vs = [0.0], [0.0]
        tau, v = 0.0, 0.0
        cruise_of_segment: dict[int, float] = {}
        turn_times: list[float] = []
        road_changes = np.flatnonzero(np.diff(self.road))
        while tau < end:
            idx = min(int(tau * SAMPLE_HZ), self.n - 1)
            road = int(self.road[idx])
            seg_key = int(np.searchsorted(road_changes, idx))
            if seg_key not in cruise_of_segment:
                cruise_of_segment[seg_key] = rng.uniform(*CRUISE_MPS[road])
            target = cruise_of_segment[seg_key] * rng.uniform(0.94, 1.06)
            accel = rng.uniform(0.8, 1.8)
            tau += max(abs(target - v) / accel, 1.0)
            ts.append(tau); vs.append(target); v = target
            hold = rng.uniform(10.0, 35.0)
            tau += hold
            ts.append(tau); vs.append(v)
            stop_every = STOP_EVERY_S[road]
            if stop_every and rng.random() < min(1.0, (hold + 8.0) / stop_every) and tau < end - 60.0:
                tau += v / rng.uniform(1.2, 2.4)
                ts.append(tau); vs.append(0.0)
                tau += rng.uniform(3.0, 35.0)
                ts.append(tau); vs.append(0.0)
                if rng.random() < 0.15:
                    # creep forward once at the light: two stops, not a jam
                    creep = rng.uniform(1.5, 3.0)
                    tau += creep / 1.0
                    ts.append(tau); vs.append(creep)
                    tau += rng.uniform(2.0, 4.0)
                    ts.append(tau); vs.append(creep)
                    tau += creep / 1.2
                    ts.append(tau); vs.append(0.0)
                    tau += rng.uniform(3.0, 10.0)
                    ts.append(tau); vs.append(0.0)
                v = 0.0
                if road in (URBAN, RESIDENTIAL) and rng.random() < 0.35:
                    turn_times.append(tau)
        # every trip ends parked: cut the plan 25 s before the end and brake
        t_cut = end - 25.0
        v_cut = float(np.interp(t_cut, ts, vs))
        keep = [(a, b) for a, b in zip(ts, vs) if a < t_cut]
        keep += [(t_cut, v_cut), (t_cut + v_cut / max(1.5, v_cut / 20.0) + 0.1, 0.0), (end, 0.0)]
        ts, vs = zip(*keep)
        self.speed = np.clip(boxcar(np.interp(self.t, ts, vs), 11), 0.0, None)
        self.turn_times = [tt for tt in turn_times if tt < t_cut - 10.0]

    # ------------------------------------------------------------ slot search

    def _find_slot(self, length: int, pre: int, post: int, ok) -> int | None:
        """Random start index whose padded slot is free and passes ``ok(i0, i1)``."""
        for _ in range(25):
            i0 = int(self.rng.integers(pre + 50, max(pre + 51, self.n - length - post - 50)))
            i1 = i0 + length
            if i1 + post >= self.n - 50:
                continue
            if self.slots.free(i0 - pre, i1 + post) and ok(i0, i1):
                self.slots.reserve(i0 - pre, i1 + post)
                return i0
        return None

    def _count(self, name: str, rate: float, factor: float = 1.0) -> int:
        return int(self.rng.poisson(rate * self.hours * factor))

    # ------------------------------------------------------------ speed events

    def _brake_pulse(self, i0: int, peak: float, hold_s: float, to_stop: bool, recover: float,
                     dwell_s: float = 0.0) -> int:
        """Apply a deceleration pulse starting at i0; returns the index where
        the pulse ends (the vehicle has stopped, or the brake is released)."""
        ramp = 3
        v0 = float(self.speed[i0])
        if to_stop:
            # hold the peak until standstill
            n_hold = int(np.ceil((v0 / peak) * SAMPLE_HZ)) + 2
        else:
            n_hold = max(4, int(hold_s * SAMPLE_HZ))
        a = np.concatenate([np.linspace(0, peak, ramp, endpoint=False), np.full(n_hold, peak),
                            np.linspace(peak, 0, ramp, endpoint=False)])
        v = v0 - np.cumsum(a) * DT
        if to_stop:
            stop_at = int(np.argmax(v <= 0.0)) if np.any(v <= 0.0) else len(v) - 1
            v = np.clip(v[: stop_at + 1], 0.0, None)
            v = np.concatenate([v, np.zeros(int(dwell_s * SAMPLE_HZ))])
            pulse_end = i0 + stop_at
        else:
            v = np.clip(v, 0.0, None)
            pulse_end = i0 + len(v) - 1
        j = min(i0 + len(v), self.n)
        self.speed[i0:j] = np.minimum(self.speed[i0:j], v[: j - i0])
        # climb back to the planned speed at a normal acceleration
        v1 = float(self.speed[j - 1])
        horizon = min(self.n, j + 40 * SAMPLE_HZ)
        climb = v1 + recover * (self.t[j:horizon] - self.t[j - 1])
        self.speed[j:horizon] = np.minimum(self.speed[j:horizon], climb)
        return min(pulse_end, self.n - 1)

    def _inject_stop_and_go(self) -> None:
        rng = self.rng
        for _ in range(self._count("stop_and_go", EVENT_RATES["stop_and_go"])):
            length = int(rng.uniform(70, 180) * SAMPLE_HZ)

            def ok(i0, i1):
                seg = self.road[i0:i1 + 300]
                return bool(np.all(seg <= ARTERIAL)) and self.speed[i0] > 12.0

            i0 = self._find_slot(length, 100, 400, ok)
            if i0 is None:
                continue
            tau, v = 0.0, float(self.speed[i0])
            ts, vs = [0.0], [v]
            tau += v / rng.uniform(1.5, 2.2)
            ts.append(tau); vs.append(0.0)
            stops = []
            budget = length * DT
            while True:
                dwell = rng.uniform(2.0, 8.0)
                stops.append((tau, tau + dwell))
                tau += dwell
                ts.append(tau); vs.append(0.0)
                if tau > budget and len(stops) >= 4:
                    break
                vp = rng.uniform(2.0, 6.5)
                tau += vp / rng.uniform(0.8, 1.5)
                ts.append(tau); vs.append(vp)
                tau += rng.uniform(1.0, 6.0)
                ts.append(tau); vs.append(vp)
                tau += vp / rng.uniform(1.0, 2.0)
                ts.append(tau); vs.append(0.0)
            m = int(tau * SAMPLE_HZ)
            j = min(i0 + m, self.n - 60)
            jam = boxcar(np.interp(np.arange(j - i0) * DT, ts, vs), 7)
            self.speed[i0:j] = np.minimum(self.speed[i0:j], jam)
            horizon = min(self.n, j + 40 * SAMPLE_HZ)
            self.speed[j:horizon] = np.minimum(self.speed[j:horizon], rng.uniform(1.0, 1.8) * (self.t[j:horizon] - self.t[j - 1]))
            self.slots.reserve(i0 - 100, horizon + 50)
            first, last = stops[0][0], stops[-1][1]
            self.events.append(Event("stop_and_go", "event", i0 + int(first * SAMPLE_HZ),
                                     min(i0 + int(last * SAMPLE_HZ), j), {"n_stops": len(stops)}))
            self.lead_overrides.append(("jam", i0, horizon, {}))

    def _inject_braking(self) -> None:
        rng = self.rng
        rain = 1.4 if self.is_rain.mean() > 0.5 else 1.0

        for _ in range(self._count("emergency_stop", EVENT_RATES["emergency_stop"], self.style * rain)):
            i0 = self._find_slot(150, 80, 500, lambda a, b: self.speed[a] >= 8.5 and self.speed[a:b].min() >= 6.0)
            if i0 is None:
                continue
            peak = rng.uniform(5.0, 8.5)
            v0 = float(self.speed[i0])
            end = self._brake_pulse(i0, peak, 0.0, True, rng.uniform(1.2, 2.0), dwell_s=rng.uniform(2.0, 6.0))
            self.events.append(Event("emergency_stop", "event", i0, end, {"peak_decel": peak, "speed_start": v0}))

        for _ in range(self._count("hard_braking", EVENT_RATES["hard_braking"], self.style * rain)):
            i0 = self._find_slot(60, 80, 300, lambda a, b: self.speed[a] >= 9.0 and self.speed[a:b].min() >= 7.0)
            if i0 is None:
                continue
            if rng.random() < 0.12:
                # a hard stop that stays below emergency-level deceleration
                peak, v0 = rng.uniform(3.5, 5.0), float(self.speed[i0])
                end = self._brake_pulse(i0, peak, 0.0, True, rng.uniform(1.0, 1.8), dwell_s=rng.uniform(2.0, 6.0))
            else:
                end, peak, v0 = self._hard_brake_at(i0)
            self.events.append(Event("hard_braking", "event", i0, end, {"peak_decel": peak, "speed_start": v0}))

        for _ in range(self._count("firm_braking", HARD_NEGATIVE_RATES["firm_braking"])):
            i0 = self._find_slot(60, 80, 250, lambda a, b: self.speed[a] >= 8.0 and self.speed[a:b].min() >= 6.0)
            if i0 is None:
                continue
            peak = rng.uniform(2.0, 3.5)
            v0 = float(self.speed[i0])
            hold = min(rng.uniform(0.6, 2.0), max(0.4, 0.6 * v0 / peak - 0.3))
            end = self._brake_pulse(i0, peak, hold, False, rng.uniform(0.8, 1.6))
            self.events.append(Event("firm_braking", "hard_negative", i0, end, {"peak_decel": peak}))

    def _hard_brake_at(self, i0: int) -> tuple[int, float, float]:
        rng = self.rng
        peak = rng.uniform(3.5, 7.5)
        v0 = float(self.speed[i0])
        # never brake to a standstill here: that would be an emergency stop
        hold = min(rng.uniform(0.5, 2.0), max(0.4, 0.6 * v0 / peak - 0.3))
        end = self._brake_pulse(i0, peak, hold, False, rng.uniform(0.8, 1.6))
        return end, peak, v0

    # ------------------------------------------------------------- lead events

    def _plan_lead_events(self) -> None:
        """Reserve slots for events on the lead vehicle. Their braking is
        applied now; the gap itself is written once the final speed is known."""
        rng = self.rng

        def fast(a, b, vmin=8.0):
            return self.speed[a:b].min() >= vmin and bool(np.all(self.road[a:b] != RESIDENTIAL))

        for _ in range(self._count("cut_in", EVENT_RATES["cut_in"], self.style)):
            length = int(rng.uniform(9, 14) * SAMPLE_HZ)
            i0 = self._find_slot(length, 60, 80, fast)
            if i0 is None:
                continue
            brake_at = i0 + int(rng.uniform(0.4, 1.0) * SAMPLE_HZ)
            self._brake_pulse(brake_at, rng.uniform(0.8, 2.6), rng.uniform(0.8, 2.0), False, rng.uniform(0.8, 1.4))
            self.lead_overrides.append(("cut_in", i0, i0 + length, {"headway": rng.uniform(0.3, 1.0)}))

        for _ in range(self._count("cut_in_hard_brake", EVENT_RATES["cut_in_hard_brake"], self.style)):
            length = int(rng.uniform(10, 14) * SAMPLE_HZ)
            i0 = self._find_slot(length, 60, 300, lambda a, b: fast(a, b, 10.0))
            if i0 is None:
                continue
            brake_at = i0 + int(rng.uniform(0.4, 1.2) * SAMPLE_HZ)
            end, peak, _ = self._hard_brake_at(brake_at)
            self.lead_overrides.append(("cut_in", i0, i0 + length,
                                        {"headway": rng.uniform(0.25, 0.55), "compound_end": end, "peak_decel": peak}))

        for _ in range(self._count("normal_merge", HARD_NEGATIVE_RATES["normal_merge"])):
            length = int(rng.uniform(8, 12) * SAMPLE_HZ)
            i0 = self._find_slot(length, 60, 60, fast)
            if i0 is None:
                continue
            self.lead_overrides.append(("normal_merge", i0, i0 + length, {"headway": rng.uniform(1.0, 1.7)}))

        for name, kind, lo, hi, rate in [
            ("close_following", "event", 0.35, 0.8, EVENT_RATES["close_following"] * self.style),
            ("loose_following", "hard_negative", 0.8, 1.3, HARD_NEGATIVE_RATES["loose_following"]),
        ]:
            for _ in range(self._count(name, rate)):
                length = int(rng.uniform(11, 32) * SAMPLE_HZ)
                i0 = self._find_slot(length, 60, 60, lambda a, b: self.speed[a:b].min() >= 12.0 and bool(np.all(self.road[a:b] <= ARTERIAL)))
                if i0 is None:
                    continue
                self.lead_overrides.append((name, i0, i0 + length, {"headway": rng.uniform(lo, hi)}))

    def _build_lead(self) -> None:
        """Time headway to the lead vehicle (NaN = no lead), then distance."""
        rng, n = self.rng, self.n
        hw = np.full(n, np.nan)
        jumps: list[int] = []
        i = int(rng.integers(0, 300))
        present = rng.random() < 0.6
        while i < n:
            if present:
                dur = int(rng.uniform(20, 120) * SAMPLE_HZ)
                hw[i:i + dur] = rng.uniform(1.3, 3.0)
                jumps += [i, i + dur]
                present = rng.random() < 0.55  # often another vehicle takes its place
            else:
                dur = int(rng.uniform(5, 60) * SAMPLE_HZ)
                present = True
            i += dur

        for name, i0, i1, p in self.lead_overrides:
            before = hw[i0 - 1]
            x = np.arange(i1 - i0) * DT
            if name == "jam":
                hw[i0:i1] = 1.2
            elif name in ("cut_in", "normal_merge"):
                settle = self.rng.uniform(1.5, 2.2)
                opening = smoothstep(x / self.rng.uniform(3.0, 6.0))
                hw[i0:i1] = p["headway"] + (settle - p["headway"]) * opening
            else:  # close_following / loose_following: drift in, hold, drift out
                start = before if np.isfinite(before) else self.rng.uniform(1.6, 2.2)
                total = x[-1]
                shape = smoothstep(x / 3.0) * smoothstep((total - x) / 3.0)
                hw[i0:i1] = start + (p["headway"] - start) * shape
            jumps += [i0, i1]

        hw = hw * (1.0 + smooth_noise(rng, n, 30, 0.035))
        # at low speed the gap stops shrinking: nobody queues bumper to bumper
        dist = np.maximum(hw * self.speed, 3.0 + 0.3 * self.speed)
        self.lead = dist
        self.true_headway = np.where(self.speed > 1.0, dist / np.maximum(self.speed, 1.0), np.nan)

        rel = np.gradient(np.nan_to_num(dist, nan=0.0)) / DT
        for j in jumps:  # a new target is not a closing speed
            if j >= n:
                continue
            a, b = max(0, j - 2), min(n, j + 3)
            rel[a:b] = rel[min(n - 1, j + 3)]
        self.lead_rel = np.where(np.isfinite(dist), np.clip(rel, -15.0, 15.0), np.nan)

        for name, i0, i1, p in self.lead_overrides:
            if name == "cut_in":
                # a cut-in is a new vehicle entering below 1 s time headway
                # that was not already the lead at that gap
                true_hw = self.true_headway[i0]
                prev = self.lead[i0 - 1]
                is_event = bool(true_hw < 1.0) and (not np.isfinite(prev) or prev - self.lead[i0] > 0.5)
                if "compound_end" in p:
                    etype, end = ("cut_in_hard_brake", p["compound_end"]) if is_event else ("hard_braking", p["compound_end"])
                    self.events.append(Event(etype, "event", i0, end, {"headway": float(true_hw), "peak_decel": p["peak_decel"]}))
                else:
                    self.events.append(Event("cut_in" if is_event else "normal_merge", "event" if is_event else "hard_negative",
                                             i0, i0 + 20, {"headway": float(true_hw)}))
            elif name == "normal_merge":
                true_hw = self.true_headway[i0]
                prev = self.lead[i0 - 1]
                is_event = bool(true_hw < 1.0) and (not np.isfinite(prev) or prev - self.lead[i0] > 0.5)
                self.events.append(Event("cut_in" if is_event else "normal_merge", "event" if is_event else "hard_negative",
                                         i0, i0 + 20, {"headway": float(true_hw)}))
            elif name in ("close_following", "loose_following"):
                close = np.flatnonzero((self.true_headway[i0:i1] < 0.8) & (self.speed[i0:i1] > 8.0))
                if len(close) >= 4 * SAMPLE_HZ:
                    self.events.append(Event("close_following", "event", i0 + int(close[0]), i0 + int(close[-1]),
                                             {"headway": float(np.nanmin(self.true_headway[i0:i1]))}))
                else:
                    self.events.append(Event("loose_following", "hard_negative", i0, i1,
                                             {"headway": float(np.nanmin(self.true_headway[i0:i1]))}))

    # ---------------------------------------------------------------- lateral

    def _build_lateral(self) -> None:
        rng, n = self.rng, self.n
        y = np.full(n, float(rng.integers(0, 3)) * LANE_WIDTH_M)
        lane_now = int(round(y[0] / LANE_WIDTH_M))
        signal = np.zeros(n, dtype=np.int8)
        lateral_slots = SlotBook(n)
        changes: list[tuple[int, float, str, str]] = []  # idx, duration, name, kind

        def plan(count, t_lo, t_hi, name, kind, min_speed):
            for _ in range(count):
                for _ in range(20):
                    i0 = int(rng.integers(100, n - 200))
                    dur = rng.uniform(t_lo, t_hi)
                    i1 = i0 + int(dur * SAMPLE_HZ)
                    if (lateral_slots.free(i0 - 60, i1 + 60) and self.speed[i0:i1].min() >= min_speed
                            and bool(np.all(self.road[i0:i1] != RESIDENTIAL))):
                        lateral_slots.reserve(i0 - 60, i1 + 60)
                        changes.append((i0, dur, name, kind))
                        break

        plan(self._count("sharp_lane_change", EVENT_RATES["sharp_lane_change"], self.style), 1.6, 2.76,
             "sharp_lane_change", "event", 10.0)
        plan(self._count("brisk_lane_change", HARD_NEGATIVE_RATES["brisk_lane_change"]), 2.76, 3.5,
             "brisk_lane_change", "hard_negative", 8.0)
        plan(self._count("lane_change", NORMAL_LANE_CHANGES_PER_HOUR), 3.6, 7.0, "lane_change", "background", 6.0)

        for i0, dur, name, kind in sorted(changes):
            direction = 1 if lane_now <= 0 else (-1 if lane_now >= 3 else int(rng.choice([-1, 1])))
            lane_now += direction
            m = int(dur * SAMPLE_HZ)
            y[i0:i0 + m] += direction * LANE_WIDTH_M * smoothstep(np.arange(m) / m)
            y[i0 + m:] += direction * LANE_WIDTH_M
            signalled = rng.random() < (0.3 if name == "sharp_lane_change" else 0.9)
            if signalled:
                lead_in = int(rng.uniform(1.0, 3.0) * SAMPLE_HZ) if name != "sharp_lane_change" else 3
                signal[max(0, i0 - lead_in): i0 + m + 5] = 1 if direction > 0 else 2
            if kind != "background":
                # "sharp" is defined by the peak lateral speed of the manoeuvre, not by which list it came from
                peak = 1.5 * LANE_WIDTH_M / (m * DT)
                sharp = peak >= 1.9
                self.events.append(Event("sharp_lane_change" if sharp else "brisk_lane_change", "event" if sharp else "hard_negative",
                                         i0, i0 + m, {"duration_s": m * DT, "peak_lat_speed": peak, "signalled": signalled}))

        self.y_path = y  # lateral position without lane-keeping wander
        wander = np.clip(smooth_noise(rng, n, 40, 0.15), -0.5, 0.5)
        y_total = y + wander
        self.lane_id = np.floor((y_total + LANE_WIDTH_M / 2) / LANE_WIDTH_M).astype(np.int8)
        self.lane_offset = y_total - self.lane_id * LANE_WIDTH_M
        self.signal = signal

    # -------------------------------------------------------- vulnerable users

    def _pass_by(self, tc_idx: int, d_min: float, closing_speed: float, half_window_s: float) -> tuple[int, int, np.ndarray]:
        """Distance to an object passed at lateral offset d_min: a hyperbola in time."""
        m = int(half_window_s * SAMPLE_HZ)
        a, b = max(0, tc_idx - m), min(self.n, tc_idx + m)
        along = closing_speed * (self.t[a:b] - self.t[tc_idx])
        return a, b, np.sqrt(d_min ** 2 + along ** 2)

    def _build_vru(self) -> None:
        rng, n = self.rng, self.n
        ped = np.full(n, np.nan)
        cyc = np.full(n, np.nan)

        def put(arr, a, b, d):
            arr[a:b] = np.fmin(arr[a:b], d)

        # background pedestrians on the pavement, never closer than 3.2 m while moving
        ped_roads = (self.road == URBAN) | (self.road == RESIDENTIAL)
        for i in np.flatnonzero(ped_roads[::100]) * 100:
            if rng.random() < 0.45 and self.speed[i] > 1.5:
                a, b, d = self._pass_by(int(i), rng.uniform(3.2, 12.0), max(float(self.speed[i]), 2.0), rng.uniform(2.0, 5.0))
                put(ped, a, b, np.minimum(d, 60.0))
        # people crossing right in front of a stopped vehicle
        stopped = np.flatnonzero((self.speed[1:] < 0.05) & (self.speed[:-1] >= 0.05) & ped_roads[1:])
        for i in stopped:
            if rng.random() < 0.4:
                a, b, d = self._pass_by(int(i) + 25, rng.uniform(1.0, 2.4), 1.4, 3.0)
                b = min(b, int(i) + 60)
                still = self.speed[a:b] < 0.5
                put(ped, a, b, np.where(still, d[: b - a], np.maximum(d[: b - a], 3.4)))

        night = 1.5 if self.is_night.mean() > 0.5 else 1.0
        for _ in range(self._count("pedestrian_near_miss", EVENT_RATES["pedestrian_near_miss"], night)):
            def ok(a, b):
                tc = (a + b) // 2
                return bool(ped_roads[tc]) and 4.5 <= self.speed[a:b].min() and self.speed[tc] <= 14.0
            i0 = self._find_slot(60, 60, 200, ok)
            if i0 is None:
                continue
            tc = i0 + 30
            d_min = rng.uniform(0.6, 3.4)
            closing = float(self.speed[tc])
            roll = rng.random()
            if roll < 0.15:
                end, peak, v0 = self._hard_brake_at(tc - 2)
                self.events.append(Event("hard_braking", "event", tc - 2, end, {"peak_decel": peak, "speed_start": v0, "cause": "pedestrian"}))
            elif roll < 0.6:
                self._brake_pulse(tc - 2, rng.uniform(1.5, 3.0), rng.uniform(0.5, 1.2), False, rng.uniform(0.8, 1.5))
            a, b, d = self._pass_by(tc, d_min, closing, 3.0)
            put(ped, a, b, d)
            near = np.flatnonzero((ped[a:b] < 2.5) & (self.speed[a:b] > 3.0))
            if len(near) >= 2:
                self.events.append(Event("pedestrian_near_miss", "event", a + int(near[0]), a + int(near[-1]), {"min_distance": d_min}))
            else:
                self.events.append(Event("pedestrian_close", "hard_negative", tc - 5, tc + 5, {"min_distance": d_min}))

        cyc_roads = (self.road == URBAN) | (self.road == ARTERIAL)
        for name, kind, lo, hi, rate in [
            ("cyclist_close_pass", "event", 0.5, 1.5, EVENT_RATES["cyclist_close_pass"]),
            ("cyclist_wide_pass", "hard_negative", 1.5, 4.0, HARD_NEGATIVE_RATES["cyclist_wide_pass"]),
        ]:
            for _ in range(self._count(name, rate)):
                def ok(a, b):
                    tc = (a + b) // 2
                    return bool(cyc_roads[tc]) and self.speed[a:b].min() >= 7.0 and self.speed[tc] <= 17.0
                i0 = self._find_slot(80, 40, 40, ok)
                if i0 is None:
                    continue
                tc = i0 + 40
                d_min = rng.uniform(lo, hi)
                a, b, d = self._pass_by(tc, d_min, max(float(self.speed[tc]) - 5.0, 2.0), 4.0)
                put(cyc, a, b, np.minimum(d, 60.0))
                near = np.flatnonzero((cyc[a:b] < 1.5) & (self.speed[a:b] > 6.0))
                if len(near) >= 2:
                    self.events.append(Event("cyclist_close_pass", "event", a + int(near[0]), a + int(near[-1]), {"min_distance": d_min}))
                else:
                    self.events.append(Event("cyclist_wide_pass", "hard_negative", tc - 5, tc + 5, {"min_distance": d_min}))

        self.ped, self.cyc = ped, cyc

    # ------------------------------------------------------------ context GT

    def _night_rain_truth(self) -> None:
        mask = self.is_night & self.is_rain
        if not mask.any():
            return
        edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
        for a, b in zip(edges[::2], edges[1::2]):
            if (b - a) >= 60 * SAMPLE_HZ:
                self.events.append(Event("night_rain_driving", "event", int(a), int(b) - 1, {}))

    # ---------------------------------------------------------------- derived

    def run(self) -> dict[str, np.ndarray]:
        rng, n = self.rng, self.n
        self.lead_overrides: list[tuple[str, int, int, dict]] = []
        self._road_plan()
        self._base_speed()
        self._inject_stop_and_go()
        self._inject_braking()
        self._plan_lead_events()
        self._build_vru()  # may brake for a pedestrian, so before the lead gap is computed
        self._build_lead()
        self._build_lateral()
        self._night_rain_truth()

        speed = self.speed
        accel = np.gradient(speed) / DT
        # yaw: road curvature + lateral manoeuvres + turns after stops
        curvature = smooth_noise(rng, n, 80, 0.0015)
        lat_acc = np.gradient(np.gradient(self.y_path)) / DT ** 2
        yaw = speed * curvature + np.where(speed > 3.0, lat_acc / np.maximum(speed, 3.0), 0.0)
        for tt in self.turn_times:
            i0 = int(tt * SAMPLE_HZ)
            m = min(60, n - i0)
            if m > 10:
                bump = np.hanning(m)
                yaw[i0:i0 + m] += rng.choice([-1.0, 1.0]) * (np.pi / 2) * bump / (bump.sum() * DT)
        steering = np.degrees(np.arctan(2.8 * yaw / np.maximum(speed, 1.0))) * 15.0
        heading = rng.uniform(0, 2 * np.pi) + np.cumsum(yaw) * DT
        x = np.cumsum(speed * np.cos(heading)) * DT
        y = np.cumsum(speed * np.sin(heading)) * DT

        brake = np.where(accel < -0.3, np.clip(-accel / 8.0 * 100.0, 0, 100), 0.0)
        throttle = np.where(accel >= -0.3, np.clip((accel + 0.02 * speed + 0.3) / 3.5 * 100.0, 0, 100), 0.0)
        throttle = np.where(speed < 0.05, 0.0, throttle)

        lead_present = np.isfinite(self.lead)
        base_traffic = np.array([9, 6, 5, 2])[self.road]
        block = np.repeat(rng.poisson(1.0, n // 50 + 1), 50)[:n]
        vehicle_count = np.clip(base_traffic // 2 + block * base_traffic // 3 + lead_present, 0, 60)
        ped_count = np.where(np.isfinite(self.ped), 1 + (block % 3), 0)
        cyc_count = np.where(np.isfinite(self.cyc), 1, 0)

        # ---- sensor effects
        lead = self.lead + rng.normal(0, 0.25, n)
        lead_rel = self.lead_rel + rng.normal(0, 0.2, n)
        drop = rng.random(n) < 0.0012
        for k in range(1, 4):  # dropouts come in short runs
            drop[k:] |= drop[:-k] & (rng.random(n - k) < 0.5)
        lead[drop] = np.nan
        lead_rel[drop] = np.nan
        ghosts = np.flatnonzero((rng.random(n) < 4.0 / 36000.0) & (speed > 8.0))
        for g in ghosts:  # single-sample ghost target at short range
            lead[g] = rng.uniform(3.0, 0.7 * speed[g])
            lead_rel[g] = rng.uniform(-3.0, 3.0)
        lane_offset = self.lane_offset + rng.normal(0, 0.03, n)
        for g in np.flatnonzero(rng.random(n) < 2.0 / 36000.0):  # camera re-locks on the wrong marking
            m = int(rng.integers(3, 10))
            lane_offset[g:g + m] += rng.choice([-1.0, 1.0]) * rng.uniform(0.6, 1.0)
        lane_offset = np.clip(lane_offset, -1.99, 1.99)

        return {
            "speed_mps": np.clip(speed + rng.normal(0, 0.05, n), 0, None),
            "accel_mps2": accel + rng.normal(0, 0.15, n),
            "steering_deg": steering + rng.normal(0, 0.4, n),
            "yaw_rate_dps": np.degrees(yaw) + rng.normal(0, 0.15, n),
            "brake_pct": np.clip(brake + np.where(brake > 0, rng.normal(0, 0.8, n), 0), 0, 100),
            "throttle_pct": np.clip(throttle + np.where(throttle > 0, rng.normal(0, 0.8, n), 0), 0, 100),
            "lead_distance_m": np.clip(lead, 0.5, 250.0),
            "lead_rel_speed_mps": lead_rel,
            "lane_id": self.lane_id,
            "lane_offset_m": lane_offset,
            "turn_signal": self.signal,
            "x_m": x,
            "y_m": y,
            "weather": self.weather,
            "time_of_day": self.tod,
            "road_type": self.road,
            "vehicle_count": vehicle_count.astype(np.int16),
            "ped_count": ped_count.astype(np.int16),
            "nearest_ped_m": np.clip(self.ped + rng.normal(0, 0.12, n), 0.2, 80.0),
            "cyclist_count": cyc_count.astype(np.int16),
            "nearest_cyclist_m": np.clip(self.cyc + rng.normal(0, 0.1, n), 0.2, 80.0),
        }
