"""What the agent is allowed to see: three tables, their columns and what
they mean. The same catalog is the guardrail allow-list and the schema text
that goes into the prompt, so the model is never told about a column the
guardrail would reject."""

from __future__ import annotations

from dataclasses import dataclass

from fleetmine.schema import ROAD_TYPES, SCENARIO_TYPES, TIME_OF_DAY, WEATHER


@dataclass(frozen=True)
class Column:
    name: str
    type: str
    description: str
    values: tuple[str, ...] = ()


@dataclass(frozen=True)
class Table:
    name: str
    description: str
    keywords: tuple[str, ...]
    columns: tuple[Column, ...]

    @property
    def column_names(self) -> set[str]:
        return {c.name for c in self.columns}


TAGS = ("night", "low_light", "adverse_weather", "night_rain", "high_speed", "low_ttc", "no_signal", "vru",
        "to_standstill", "with_hard_braking", "dense_traffic", "severe")

SCENARIOS = Table(
    "scenarios",
    "one row per detected driving scenario (an event in a trip)",
    ("scenario", "scenarios", "event", "events", "braking", "cut", "following", "lane", "pedestrian", "cyclist", "stop", "severity", "tag"),
    (
        Column("scenario_id", "VARCHAR", "unique id"),
        Column("date", "DATE", "day the scenario happened"),
        Column("vehicle_id", "VARCHAR", "vehicle, joins vehicles.vehicle_id"),
        Column("trip_id", "VARCHAR", "trip, joins trips.trip_id"),
        Column("scenario_type", "VARCHAR", "kind of scenario", tuple(SCENARIO_TYPES)),
        Column("start_ts", "TIMESTAMP", "when it started"),
        Column("end_ts", "TIMESTAMP", "when it ended"),
        Column("duration_s", "INTEGER", "length in seconds"),
        Column("road_type", "VARCHAR", "road at the start", tuple(ROAD_TYPES)),
        Column("weather", "VARCHAR", "weather at the start", tuple(WEATHER)),
        Column("time_of_day", "VARCHAR", "light condition at the start", tuple(TIME_OF_DAY)),
        Column("speed_start_mps", "DOUBLE", "speed just before the scenario, m/s"),
        Column("speed_min_mps", "DOUBLE", "lowest speed during it, m/s"),
        Column("speed_max_mps", "DOUBLE", "highest speed during it, m/s"),
        Column("min_accel_mps2", "DOUBLE", "strongest deceleration, m/s^2 (negative = braking)"),
        Column("min_ttc_s", "DOUBLE", "lowest time-to-collision with the lead vehicle, s (null if not closing)"),
        Column("min_headway_s", "DOUBLE", "lowest time headway to the lead vehicle, s (null if no lead)"),
        Column("min_lead_distance_m", "DOUBLE", "smallest gap to the lead vehicle, m"),
        Column("max_lat_speed_mps", "DOUBLE", "highest lateral speed, m/s"),
        Column("min_ped_distance_m", "DOUBLE", "closest pedestrian, m (null if none seen)"),
        Column("min_cyclist_distance_m", "DOUBLE", "closest cyclist, m (null if none seen)"),
        Column("stopped_seconds", "INTEGER", "seconds at standstill during the scenario"),
        Column("signal_used", "BOOLEAN", "turn signal was on"),
        Column("max_vehicle_count", "INTEGER", "most vehicles detected around the car"),
        Column("lat", "DOUBLE", "latitude at the start"),
        Column("lon", "DOUBLE", "longitude at the start"),
        Column("severity", "DOUBLE", "0 to 1, higher is more severe"),
        Column("tags", "VARCHAR[]", "list of tags", TAGS),
    ),
)

TRIPS = Table(
    "trips",
    "one row per trip (a continuous drive of one vehicle)",
    ("trip", "trips", "drive", "drives", "distance", "km", "kilometre", "kilometer", "driven", "driving"),
    (
        Column("trip_id", "VARCHAR", "unique id"),
        Column("vehicle_id", "VARCHAR", "vehicle, joins vehicles.vehicle_id"),
        Column("date", "DATE", "day of the trip"),
        Column("start_ts", "TIMESTAMP", "trip start"),
        Column("end_ts", "TIMESTAMP", "trip end"),
        Column("duration_s", "INTEGER", "trip length in seconds"),
        Column("distance_km", "DOUBLE", "distance driven, km"),
        Column("avg_speed_mps", "DOUBLE", "average speed, m/s"),
        Column("max_speed_mps", "DOUBLE", "top speed, m/s"),
        Column("weather", "VARCHAR", "weather at trip start", tuple(WEATHER)),
        Column("time_of_day", "VARCHAR", "light condition at trip start", tuple(TIME_OF_DAY)),
        Column("main_road_type", "VARCHAR", "road type driven most", tuple(ROAD_TYPES)),
    ),
)

VEHICLES = Table(
    "vehicles",
    "one row per fleet vehicle",
    ("vehicle", "vehicles", "model", "sedan", "suv", "van", "sensor", "gen2", "gen3", "city", "fleet", "commissioned"),
    (
        Column("vehicle_id", "VARCHAR", "unique id, like V007"),
        Column("model", "VARCHAR", "vehicle model", ("sedan", "suv", "van")),
        Column("sensor_suite", "VARCHAR", "sensor generation", ("gen2", "gen3")),
        Column("home_city", "VARCHAR", "city the vehicle operates in", ("san_jose", "san_francisco", "phoenix", "austin")),
        Column("commissioned", "DATE", "date the vehicle entered service"),
    ),
)

TABLES: dict[str, Table] = {t.name: t for t in (SCENARIOS, TRIPS, VEHICLES)}
ALLOWED: dict[str, set[str]] = {t.name: t.column_names for t in TABLES.values()}


def render(table: Table, descriptions: bool = True, values: bool = True) -> str:
    """Schema text for the prompt: one line per column."""
    lines = [f"TABLE {table.name}  -- {table.description}"]
    for c in table.columns:
        line = f"  {c.name} {c.type}"
        notes = []
        if descriptions:
            notes.append(c.description)
        if values and c.values:
            notes.append("values: " + ", ".join(c.values))
        if notes:
            line += "  -- " + "; ".join(notes)
        lines.append(line)
    return "\n".join(lines)
