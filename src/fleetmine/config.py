"""Paths and tunables. Everything that a run might want to change lives here
and can be overridden with an environment variable, so the Dagster assets,
the CLI and the tests all agree on where data is."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SAMPLE_HZ = 10
TICK_MS = 1000 // SAMPLE_HZ
LANE_WIDTH_M = 3.5


@dataclass(frozen=True)
class Paths:
    root: Path

    @property
    def raw(self) -> Path:
        return self.root / "raw"

    @property
    def ground_truth(self) -> Path:
        return self.root / "ground_truth"

    @property
    def vehicles(self) -> Path:
        return self.root / "raw_dim" / "vehicles.parquet"

    @property
    def clean(self) -> Path:
        return self.root / "clean"

    @property
    def features(self) -> Path:
        return self.root / "features"

    @property
    def candidates(self) -> Path:
        return self.root / "candidates"

    @property
    def scenarios(self) -> Path:
        return self.root / "scenarios"

    @property
    def trips(self) -> Path:
        return self.root / "trips"

    @property
    def meta(self) -> Path:
        return self.root / "meta"

    @property
    def warehouse(self) -> Path:
        return self.root / "warehouse" / "fleet.duckdb"

    @property
    def alerts(self) -> Path:
        return self.root / "alerts.jsonl"

    def partition(self, base: Path, date: str) -> Path:
        return base / f"date={date}"


def data_root() -> Path:
    return Path(os.environ.get("FLEETMINE_DATA", PROJECT_ROOT / "data")).resolve()


def paths() -> Paths:
    return Paths(data_root())


def raw_partitions(p: Paths | None = None) -> list[str]:
    """Dates that have raw logs on disk, oldest first."""
    p = p or paths()
    if not p.raw.exists():
        return []
    return sorted(d.name.split("=", 1)[1] for d in p.raw.iterdir() if d.name.startswith("date="))


@dataclass(frozen=True)
class DetectorThresholds:
    """Detection thresholds. The generator's ground-truth definitions use the
    same physical definitions (for example "hard braking" means a deceleration
    of 3.5 m/s^2 or more), but the generator works on the true state and the
    detectors only see the noisy, cleaned log."""

    hard_brake_mps2: float = -3.5
    emergency_brake_mps2: float = -5.0
    emergency_min_start_speed: float = 8.0
    standstill_mps: float = 0.5

    cut_in_max_headway_s: float = 1.0
    cut_in_min_drop_m: float = 6.0
    cut_in_min_drop_frac: float = 0.3
    cut_in_min_speed: float = 6.0

    close_follow_headway_s: float = 0.8
    close_follow_min_speed: float = 8.0
    close_follow_min_duration_s: int = 4

    # the physical definition is 1.9 m/s; the detector takes the maximum of a
    # noisy signal, which reads high, so its threshold sits a little above
    sharp_lane_change_lat_speed: float = 2.0

    ped_near_miss_m: float = 2.5
    ped_min_speed: float = 3.0
    ped_min_hits: int = 2
    cyclist_pass_m: float = 1.5
    cyclist_min_speed: float = 6.0
    cyclist_min_hits: int = 3

    stop_go_window_s: int = 60
    stop_go_min_stops: int = 3
    stop_go_max_speed: float = 9.0

    night_rain_min_duration_s: int = 60

    compound_gap_s: int = 5


THRESHOLDS = DetectorThresholds()

SPARK_MASTER = os.environ.get("FLEETMINE_SPARK_MASTER", "local[4]")
SPARK_DRIVER_MEMORY = os.environ.get("FLEETMINE_SPARK_MEMORY", "2g")
SPARK_SHUFFLE_PARTITIONS = int(os.environ.get("FLEETMINE_SHUFFLE_PARTITIONS", "8"))
