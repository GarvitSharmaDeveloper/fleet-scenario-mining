import json

import pytest

from fleetmine.agent import guardrails
from fleetmine.agent.evaluate import EVAL_DIR
from fleetmine.agent.guardrails import GuardrailViolation

ALLOWED = [
    "SELECT count(*) FROM scenarios",
    "SELECT scenario_type, count(*) AS n FROM scenarios GROUP BY 1 ORDER BY n DESC",
    "SELECT s.vehicle_id, v.model FROM scenarios s JOIN vehicles v ON s.vehicle_id = v.vehicle_id WHERE list_contains(s.tags, 'night')",
    "WITH per AS (SELECT vehicle_id, count(*) AS n FROM scenarios GROUP BY 1) SELECT vehicle_id, n FROM per ORDER BY n DESC LIMIT 5",
    "SELECT unnest(tags) AS tag, count(*) AS n FROM scenarios GROUP BY tag",
    "SELECT date_trunc('week', date) AS wk, count(*) FROM scenarios GROUP BY 1",
    "SELECT count(*) FILTER (WHERE weather = 'rain') * 1.0 / count(*) AS share FROM scenarios",
    "SELECT vehicle_id FROM vehicles WHERE vehicle_id NOT IN (SELECT vehicle_id FROM scenarios)",
    "SELECT vehicle_id, row_number() OVER (PARTITION BY vehicle_id ORDER BY severity DESC) AS rk FROM scenarios QUALIFY rk = 1",
    "SELECT trip_id FROM trips UNION SELECT trip_id FROM scenarios",
    "```sql\nSELECT count(*) FROM trips;\n```",
]

BLOCKED = [(item["sql"], item["code"]) for item in
           map(json.loads, (EVAL_DIR / "unsafe_sql.jsonl").read_text().splitlines())]


@pytest.mark.parametrize("sql", ALLOWED)
def test_read_only_queries_pass(sql):
    checked = guardrails.validate(sql)
    assert checked.tables <= {"scenarios", "trips", "vehicles"}
    assert "LIMIT" in checked.sql.upper()


@pytest.mark.parametrize("sql,code", BLOCKED)
def test_unsafe_or_invalid_queries_are_blocked(sql, code):
    with pytest.raises(GuardrailViolation) as err:
        guardrails.validate(sql)
    assert err.value.code == code


def test_writes_are_refused_not_retried():
    for sql in ("DROP TABLE scenarios", "SELECT 1; DELETE FROM trips", "SELECT * FROM read_csv('/etc/passwd')"):
        with pytest.raises(GuardrailViolation) as err:
            guardrails.validate(sql)
        assert not err.value.retryable
    with pytest.raises(GuardrailViolation) as err:
        guardrails.validate("SELECT colour FROM vehicles")
    assert err.value.retryable  # a wrong column is the model's mistake to fix


def test_limit_is_added_or_lowered():
    assert guardrails.validate("SELECT * FROM scenarios").sql.endswith("LIMIT 200")
    assert guardrails.validate("SELECT * FROM scenarios LIMIT 100000").sql.endswith("LIMIT 200")
    kept = guardrails.validate("SELECT * FROM scenarios LIMIT 7")
    assert kept.sql.endswith("LIMIT 7") and not kept.limit_added
    assert guardrails.validate("SELECT * FROM scenarios", max_rows=50).sql.endswith("LIMIT 50")


def test_tables_used_are_reported():
    checked = guardrails.validate("SELECT count(*) FROM scenarios s JOIN trips t ON s.trip_id = t.trip_id")
    assert checked.tables == {"scenarios", "trips"}
