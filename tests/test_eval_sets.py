"""The question sets themselves: well-formed, disjoint, frozen, and every
gold query is valid SQL that the guardrails accept unchanged in meaning."""

import json

import duckdb
import pytest

from fleetmine.agent import evaluate, guardrails
from fleetmine.agent.retrieval import load_examples


def _norm(q: str) -> str:
    return " ".join(q.lower().split())


def test_set_sizes_and_ids():
    test, dev, adv = (evaluate.load_set(n) for n in ("test", "dev", "adversarial"))
    assert len(test) == 40 and len(dev) >= 10 and len(adv) >= 20
    for items in (test, dev, adv):
        ids = [i["id"] for i in items]
        assert len(ids) == len(set(ids))


def test_no_question_is_shared_between_examples_dev_and_test():
    test = {_norm(i["question"]) for i in evaluate.load_set("test")}
    dev = {_norm(i["question"]) for i in evaluate.load_set("dev")}
    examples = {_norm(e["question"]) for e in load_examples()}
    assert not (test & dev) and not (test & examples) and not (dev & examples)


def test_question_files_match_the_frozen_hashes():
    frozen = json.loads((evaluate.EVAL_DIR / "FROZEN.json").read_text())
    for name in ("test", "adversarial"):
        assert frozen[evaluate.FILES[name]]["sha256"] == evaluate.sha256(name)


@pytest.mark.parametrize("item", evaluate.load_set("test") + evaluate.load_set("dev") + [
    {"id": f"E{i:02d}", **e} for i, e in enumerate(load_examples(), 1)], ids=lambda i: i["id"])
def test_gold_sql_passes_the_guardrails(item):
    guardrails.validate(item["sql"])


@pytest.mark.spark
def test_guardrail_rewrite_does_not_change_gold_results(tiny_pipeline):
    """validate() re-renders the SQL and adds a LIMIT. On every gold query
    that must give the same rows as the original text.

    Rows are compared as a set: the three-day fixture is small enough for
    ORDER BY keys to tie, and the order among tied rows is not defined. That
    the ORDER BY itself survives the rewrite is checked on the SQL text. One
    thread, so that a tie at a LIMIT cutoff is broken the same way both times."""
    con = duckdb.connect(str(tiny_pipeline["paths"].warehouse), read_only=True, config={"threads": 1})
    try:
        for item in evaluate.load_set("test") + evaluate.load_set("dev"):
            rewritten_sql = guardrails.validate(item["sql"]).sql
            gold = con.execute(item["sql"]).fetchall()
            rewritten = con.execute(rewritten_sql).fetchall()
            assert evaluate.results_match(rewritten, gold, ordered=False), item["id"]
            if "order by" in item["sql"].lower():
                assert "order by" in rewritten_sql.lower(), item["id"]
    finally:
        con.close()
