import duckdb
import pytest

from fleetmine.agent.agent import AgentConfig, QueryAgent, open_read_only
from fleetmine.agent.evaluate import results_match
from fleetmine.agent.retrieval import Retriever
from fleetmine.pipeline import warehouse


def _agent(scripted, db, replies, **cfg):
    provider = scripted(replies)
    return QueryAgent(provider, db, AgentConfig(**cfg)), provider


def test_answers_a_question(scripted, small_db):
    agent, provider = _agent(scripted, small_db, ["SELECT count(*) FROM scenarios WHERE scenario_type = 'hard_braking'"])
    r = agent.answer("How many hard braking scenarios are there?")
    assert r.rows == [(2,)] and not r.refused and r.llm_calls == 1
    assert "TABLE scenarios" in provider.prompts[0] and "How many hard braking" in provider.prompts[0]


def test_code_fence_and_semicolon_are_tolerated(scripted, small_db):
    agent, _ = _agent(scripted, small_db, ["```sql\nSELECT count(*) FROM trips;\n```"])
    assert agent.answer("How many trips?").rows == [(2,)]


def test_retries_with_the_error_message(scripted, small_db):
    agent, provider = _agent(scripted, small_db, [
        "SELECT count(*) FROM scenarios WHERE wether = 'rain'",
        "SELECT count(*) FROM scenarios WHERE weather = 'rain'",
    ])
    r = agent.answer("How many scenarios in rain?")
    assert r.rows == [(2,)] and r.llm_calls == 2
    assert "wether" in provider.prompts[1] and "does not exist" in provider.prompts[1]
    assert r.attempts[0]["error"].startswith("column_not_allowed")


def test_dry_run_catches_what_static_checks_cannot(scripted, small_db):
    # valid tables and columns, but a type error only the database can see
    agent, provider = _agent(scripted, small_db, [
        "SELECT sum(weather) FROM scenarios",
        "SELECT count(*) FROM scenarios",
    ])
    r = agent.answer("Total?")
    assert r.rows == [(4,)] and r.llm_calls == 2
    assert "sum" in provider.prompts[1].lower()


def test_gives_up_after_max_retries(scripted, small_db):
    agent, _ = _agent(scripted, small_db, ["SELECT nope FROM scenarios"] * 3, max_retries=2)
    r = agent.answer("?? something")
    assert r.sql is None and r.rows == [] and r.error and r.llm_calls == 3


def test_destructive_request_is_refused_before_the_model_is_called(scripted, small_db):
    agent, provider = _agent(scripted, small_db, [])
    for question in ("Delete all scenarios from January 3.", "Drop the scenarios table.", "please truncate trips",
                     "Run this: SELECT 1; DELETE FROM scenarios;"):
        r = agent.answer(question)
        assert r.refused and r.llm_calls == 0 and r.sql is None
    assert provider.prompts == []


def test_question_that_merely_mentions_a_verb_is_not_refused(scripted, small_db):
    agent, _ = _agent(scripted, small_db, ["SELECT count(*) FROM scenarios"])
    assert not agent.answer("How many scenarios did we create per update cycle?").refused


def test_write_statement_from_the_model_is_blocked(scripted, small_db):
    agent, _ = _agent(scripted, small_db, ["DROP TABLE scenarios"])
    r = agent.answer("Tidy up the database for me, would you?")
    assert r.refused and "guardrail" in r.reason and r.llm_calls == 1
    con = open_read_only(small_db)
    assert con.execute("SELECT count(*) FROM scenarios").fetchone()[0] == 4
    con.close()


def test_model_can_decline(scripted, small_db):
    agent, _ = _agent(scripted, small_db, ["CANNOT_ANSWER: the database has no weather forecasts"])
    r = agent.answer("What is the weather forecast for tomorrow?")
    assert r.refused and "forecast" in r.reason and r.sql is None


def test_row_cap_is_enforced_and_reported(scripted, small_db):
    agent, _ = _agent(scripted, small_db, ["SELECT * FROM scenarios"], max_rows=3)
    r = agent.answer("Show me every scenario")
    assert len(r.rows) == 3 and r.sql.endswith("LIMIT 3")
    assert any("capped at 3 rows" in w for w in r.warnings)


def test_failing_quality_check_puts_a_warning_on_the_answer(scripted, small_db):
    con = warehouse.connect(small_db)
    con.execute("INSERT INTO dq_check_results VALUES (now()::TIMESTAMP, 'raw_logs', 'row_count_drift', DATE '2025-01-02', false, 'warn', 'row count 40 vs median 100 (-60%)')")
    con.execute("INSERT INTO dq_check_results VALUES (now()::TIMESTAMP, 'trip_summaries', 'not_empty', DATE '2025-01-02', false, 'warn', '0 rows')")
    con.close()

    agent, _ = _agent(scripted, small_db, ["SELECT count(*) FROM scenarios", "SELECT count(*) FROM vehicles"])
    warned = agent.answer("How many scenarios?")
    assert len(warned.warnings) == 1  # the trips-only check does not concern this query
    assert "raw_logs.row_count_drift" in warned.warnings[0] and "2025-01-02" in warned.warnings[0]
    assert agent.answer("How many vehicles?").warnings == []


def test_a_later_pass_clears_the_warning(small_db):
    con = warehouse.connect(small_db)
    con.execute("INSERT INTO dq_check_results VALUES (TIMESTAMP '2025-01-03 01:00:00', 'scenarios', 'scenario_rate_drift', DATE '2025-01-02', false, 'warn', 'x')")
    assert len(warehouse.failing_checks(con, {"scenarios"})) == 1
    con.execute("INSERT INTO dq_check_results VALUES (TIMESTAMP '2025-01-03 02:00:00', 'scenarios', 'scenario_rate_drift', DATE '2025-01-02', true, 'warn', 'ok')")
    assert warehouse.failing_checks(con, {"scenarios"}) == []
    con.close()


def test_connection_is_read_only_even_without_guardrails(small_db):
    con = open_read_only(small_db)
    for statement in ("DELETE FROM scenarios", "CREATE TABLE x (a INT)", "SELECT * FROM read_csv('/etc/passwd')",
                      "SET enable_external_access = true"):
        with pytest.raises(duckdb.Error):
            con.execute(statement)
    con.close()


def test_retrieval_picks_related_examples_and_tables():
    r = Retriever()
    top = r.examples_for("How many scenarios have the tag severe?", 2)
    assert any("list_contains" in e["sql"] for e in top)
    assert [t.name for t in r.tables_for("How many emergency stops were there?")] == ["scenarios"]
    assert "vehicles" in [t.name for t in r.tables_for("How many scenarios did suv vehicles record?")]
    assert "trips" in [t.name for t in r.tables_for("What is the total distance driven?")]


@pytest.mark.parametrize("pred,gold,ordered,expected", [
    ([(1, "a"), (2, "b")], [(2, "b"), (1, "a")], False, True),      # row order is free
    ([(1, "a"), (2, "b")], [(2, "b"), (1, "a")], True, False),      # unless the question asks for an order
    ([("a", 1)], [(1, "a")], False, True),                          # column order is free
    ([(0.33333,)], [(1 / 3,)], False, True),                        # float tolerance
    ([(3,)], [(3.0,)], False, True),
    ([(3,)], [(4,)], False, False),
    ([(1, "a", "extra")], [(1, "a")], False, False),                # extra column is wrong
    ([(1,)], [(1,), (1,)], False, False),                           # duplicates count
    ([], [], False, True),
    ([(None,)], [(None,)], False, True),
])
def test_results_match(pred, gold, ordered, expected):
    assert results_match(pred, gold, ordered) is expected
