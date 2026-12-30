"""Parameterised search over the scenarios table, for when you know what
you are looking for and do not need a language model."""

from __future__ import annotations

from pathlib import Path

from fleetmine import config
from fleetmine.agent.agent import open_read_only

FILTERS = {
    "scenario_type": "scenario_type = ?",
    "weather": "weather = ?",
    "time_of_day": "time_of_day = ?",
    "road_type": "road_type = ?",
    "vehicle_id": "vehicle_id = ?",
    "tag": "list_contains(tags, ?)",
    "min_severity": "severity >= ?",
    "date_from": "date >= ?",
    "date_to": "date <= ?",
}
COLUMNS = ("scenario_id, date, vehicle_id, trip_id, scenario_type, start_ts, duration_s, road_type, weather, "
           "time_of_day, speed_start_mps, min_accel_mps2, min_headway_s, severity, tags")


def search_scenarios(db_path: Path | None = None, limit: int = 50, **filters) -> tuple[list[str], list[tuple]]:
    """Filters are AND-ed. Values are always bound as parameters."""
    where, params = [], []
    for key, value in filters.items():
        if value is None:
            continue
        if key not in FILTERS:
            raise ValueError(f"unknown filter {key!r}; choose from {sorted(FILTERS)}")
        where.append(FILTERS[key])
        params.append(value)
    sql = f"SELECT {COLUMNS} FROM scenarios"
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY severity DESC, start_ts LIMIT ?"
    con = open_read_only(db_path or config.paths().warehouse)
    try:
        cur = con.execute(sql, params + [min(int(limit), 1000)])
        return [d[0] for d in cur.description], cur.fetchall()
    finally:
        con.close()
