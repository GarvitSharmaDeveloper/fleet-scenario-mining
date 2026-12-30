import pytest
from fastapi.testclient import TestClient

from fleetmine import api
from fleetmine.agent.agent import QueryAgent


@pytest.fixture()
def client(small_db, scripted, monkeypatch):
    monkeypatch.setenv("FLEETMINE_DATA", str(small_db.parent))
    (small_db.parent / "warehouse").mkdir()
    small_db.rename(small_db.parent / "warehouse" / "fleet.duckdb")
    db = small_db.parent / "warehouse" / "fleet.duckdb"
    provider = scripted(["SELECT scenario_type, count(*) AS n FROM scenarios GROUP BY 1 ORDER BY n DESC"])
    monkeypatch.setattr(api, "get_agent", lambda: QueryAgent(provider, db))
    return TestClient(api.app)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "scenarios": 4}


def test_query_returns_sql_rows_and_warnings(client):
    body = client.post("/query", json={"question": "Count scenarios by type"}).json()
    assert body["rows"][0] == ["hard_braking", 2]
    assert body["sql"].endswith("LIMIT 200") and body["refused"] is False


def test_query_refusal_is_a_normal_response(client):
    r = client.post("/query", json={"question": "Drop the scenarios table."})
    assert r.status_code == 200 and r.json()["refused"] is True and r.json()["rows"] == []


def test_query_rejects_empty_question(client):
    assert client.post("/query", json={"question": ""}).status_code == 422


def test_scenario_search_filters(client):
    body = client.get("/scenarios", params={"scenario_type": "hard_braking", "weather": "rain"}).json()
    assert body["count"] == 1 and body["scenarios"][0]["scenario_id"] == "s1"
    assert client.get("/scenarios", params={"tag": "night"}).json()["count"] == 2
    assert client.get("/scenarios", params={"min_severity": 0.7}).json()["count"] == 1


def test_search_values_are_bound_not_interpolated(client):
    body = client.get("/scenarios", params={"weather": "rain' OR '1'='1"}).json()
    assert body["count"] == 0


def test_dq_endpoint(client):
    assert client.get("/dq").json() == {"failing": []}
