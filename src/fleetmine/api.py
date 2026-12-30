"""HTTP front end: ask a question, search scenarios, read data quality status.

    uvicorn fleetmine.api:app --port 8000
"""

from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from fleetmine import config
from fleetmine.agent.agent import QueryAgent, open_read_only
from fleetmine.agent.providers import get_provider
from fleetmine.pipeline import warehouse
from fleetmine.search import search_scenarios

app = FastAPI(title="Fleet scenario mining", version="0.1.0")


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@lru_cache
def get_agent() -> QueryAgent:
    return QueryAgent(get_provider())


def _rows(columns, rows):
    return [dict(zip(columns, (v if isinstance(v, (int, float, str, bool, list, type(None))) else str(v) for v in r))) for r in rows]


@app.get("/health")
def health() -> dict:
    db = config.paths().warehouse
    if not db.exists():
        raise HTTPException(503, "warehouse not built yet; run the pipeline first")
    con = open_read_only(db)
    try:
        n = con.execute("SELECT count(*) FROM scenarios").fetchone()[0]
    finally:
        con.close()
    return {"status": "ok", "scenarios": n}


@app.post("/query")
def query(q: Question) -> dict:
    """Plain English in; SQL, rows and any warnings out. A refusal is a
    normal 200 response with ``refused: true``."""
    return get_agent().answer(q.question).to_dict()


@app.get("/scenarios")
def scenarios(
    scenario_type: str | None = None, weather: str | None = None, time_of_day: str | None = None,
    road_type: str | None = None, vehicle_id: str | None = None, tag: str | None = None,
    min_severity: float | None = Query(None, ge=0, le=1), date_from: str | None = None, date_to: str | None = None,
    limit: int = Query(50, ge=1, le=1000),
) -> dict:
    columns, rows = search_scenarios(
        limit=limit, scenario_type=scenario_type, weather=weather, time_of_day=time_of_day, road_type=road_type,
        vehicle_id=vehicle_id, tag=tag, min_severity=min_severity, date_from=date_from, date_to=date_to)
    return {"count": len(rows), "scenarios": _rows(columns, rows)}


@app.get("/dq")
def data_quality() -> dict:
    """Checks whose latest run failed."""
    con = open_read_only(config.paths().warehouse)
    try:
        return {"failing": warehouse.failing_checks(con)}
    finally:
        con.close()
