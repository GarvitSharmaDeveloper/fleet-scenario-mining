"""Data quality checks. Each check is a plain function over a stage's
profile, so it can be unit-tested without Spark or Dagster. The Dagster
assets wrap the outcomes as asset check results, store them in the
warehouse and raise an alert for every failure."""

from __future__ import annotations

import json
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path

from fleetmine.schema import NULLABLE_BY_DESIGN, SCENARIO_TYPES

WARN, ERROR = "warn", "error"


@dataclass
class CheckOutcome:
    asset: str
    name: str
    partition: str
    passed: bool
    severity: str
    detail: str
    metrics: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def check_null_rates(asset: str, partition: str, null_rate: dict[str, float], max_rate: float = 0.01,
                     ignore: set[str] = NULLABLE_BY_DESIGN) -> CheckOutcome:
    bad = {k: round(v, 5) for k, v in null_rate.items() if k not in ignore and v > max_rate}
    detail = f"null rate above {max_rate:.1%}: {bad}" if bad else f"all required columns below {max_rate:.1%} nulls"
    return CheckOutcome(asset, "null_rates", partition, not bad, WARN, detail, {"worst": max(null_rate.values(), default=0.0)})


def check_value_ranges(asset: str, partition: str, out_of_range_rate: dict[str, float], max_rate: float = 0.005,
                       severity: str = WARN) -> CheckOutcome:
    bad = {k: round(v, 5) for k, v in out_of_range_rate.items() if v > max_rate}
    detail = f"out-of-range rate above {max_rate:.2%}: {bad}" if bad else f"out-of-range values below {max_rate:.2%} in every signal"
    return CheckOutcome(asset, "value_ranges", partition, not bad, severity, detail,
                        {"worst": max(out_of_range_rate.values(), default=0.0)})


def check_drift(asset: str, name: str, partition: str, value: float, history: list[float], tolerance: float,
                what: str, min_history: int = 3) -> CheckOutcome:
    """Compare a partition's figure with the median of recent partitions."""
    if len(history) < min_history:
        return CheckOutcome(asset, name, partition, True, WARN, f"{what} {value:g}; not enough history to compare", {"value": value})
    median = statistics.median(history)
    change = (value - median) / median if median else 0.0
    ok = abs(change) <= tolerance
    detail = f"{what} {value:g} vs median {median:g} of the previous {len(history)} partitions ({change:+.0%})"
    return CheckOutcome(asset, name, partition, ok, WARN, detail, {"value": value, "median": median, "change": round(change, 4)})


def check_no_duplicates(asset: str, partition: str, duplicate_ticks: int) -> CheckOutcome:
    return CheckOutcome(asset, "no_duplicate_ticks", partition, duplicate_ticks == 0, ERROR,
                        f"{duplicate_ticks} duplicate (trip_id, tick) rows", {"duplicates": duplicate_ticks})


def check_values_in_range(asset: str, partition: str, out_of_range: int) -> CheckOutcome:
    return CheckOutcome(asset, "values_in_range", partition, out_of_range == 0, ERROR,
                        f"{out_of_range} values outside their physical range after cleaning", {"out_of_range": out_of_range})


def check_not_empty(asset: str, partition: str, rows: int) -> CheckOutcome:
    return CheckOutcome(asset, "not_empty", partition, rows > 0, WARN, f"{rows} rows", {"rows": rows})


def check_scenario_table(asset: str, partition: str, profile: dict) -> list[CheckOutcome]:
    unknown = sorted(set(profile["types"]) - set(SCENARIO_TYPES))
    nulls = {k: v for k, v in profile["required_nulls"].items() if v}
    return [
        CheckOutcome(asset, "known_scenario_types", partition, not unknown, ERROR,
                     f"unknown scenario types: {unknown}" if unknown else "all scenario types are known"),
        CheckOutcome(asset, "required_not_null", partition, not nulls, ERROR,
                     f"nulls in required columns: {nulls}" if nulls else "no nulls in required columns"),
        CheckOutcome(asset, "valid_durations", partition, profile["bad_durations"] == 0, ERROR,
                     f"{profile['bad_durations']} scenarios with a non-positive or absurd duration"),
    ]


def check_row_count_matches(asset: str, partition: str, expected: int, loaded: int) -> CheckOutcome:
    return CheckOutcome(asset, "row_count_matches", partition, expected == loaded, ERROR,
                        f"{loaded} rows in the warehouse, {expected} in the scenario files", {"expected": expected, "loaded": loaded})


# ----------------------------------------------------------------- stage profiles

def write_profile(meta_dir: Path, asset: str, partition: str, profile: dict) -> None:
    d = meta_dir / asset
    d.mkdir(parents=True, exist_ok=True)
    (d / f"date={partition}.json").write_text(json.dumps(profile, indent=2, default=str))


def read_profile(meta_dir: Path, asset: str, partition: str) -> dict | None:
    f = meta_dir / asset / f"date={partition}.json"
    return json.loads(f.read_text()) if f.exists() else None


def history(meta_dir: Path, asset: str, partition: str, key: str, last: int = 7) -> list[float]:
    """Values of ``key`` from the partitions before this one, most recent last."""
    d = meta_dir / asset
    if not d.exists():
        return []
    values = []
    for f in sorted(d.glob("date=*.json")):
        if f.stem.split("=", 1)[1] < partition:
            v = json.loads(f.read_text()).get(key)
            if v is not None:
                values.append(float(v))
    return values[-last:]
