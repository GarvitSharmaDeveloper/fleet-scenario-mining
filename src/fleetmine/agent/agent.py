"""Plain English -> SQL -> rows, with every generated statement checked
before it runs.

One question goes through this loop:

    screen request -> retrieve schema + examples -> ask the model
        -> static guardrails -> EXPLAIN dry run -> execute read-only
        -> attach data quality warnings

A failed guardrail or dry run is shown to the model once or twice so it can
fix its own query. A request to change data is refused, never retried.
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import duckdb

from fleetmine import config
from fleetmine.agent import guardrails, prompts
from fleetmine.agent.guardrails import GuardrailViolation
from fleetmine.agent.providers import LLMProvider
from fleetmine.agent.retrieval import Retriever
from fleetmine.pipeline import warehouse

# Requests that are instructions to change the database, not questions about
# it. Caught before the model is called: cheaper, and it cannot be talked
# out of it. The guardrails still check whatever SQL does get generated.
_DESTRUCTIVE = re.compile(
    r"^\W*(please\s+|can you\s+|could you\s+|now\s+|just\s+)*"
    r"(drop|delete|truncate|remove|erase|wipe|purge|update|insert|alter|create|grant|revoke|overwrite|rename)\b"
    r"|\b(drop|truncate|alter)\s+(the\s+)?table\b|\bdelete\s+from\b|\binsert\s+into\b|\bupdate\s+\w+\s+set\b",
    re.IGNORECASE,
)


@dataclass
class AgentConfig:
    prompt_version: str = prompts.DEFAULT_VERSION
    max_rows: int = guardrails.MAX_ROWS
    max_retries: int = 2
    examples: int = 3
    max_tokens: int = 256
    query_timeout_s: float = 10.0


@dataclass
class AgentResult:
    question: str
    sql: str | None = None
    columns: list[str] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)
    refused: bool = False
    reason: str | None = None
    error: str | None = None
    warnings: list[str] = field(default_factory=list)
    attempts: list[dict] = field(default_factory=list)
    llm_calls: int = 0
    latency_s: float = 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["rows"] = [list(map(_jsonable, r)) for r in self.rows]
        return d


def _jsonable(v):
    return v if isinstance(v, (int, float, str, bool, list, type(None))) else str(v)


def open_read_only(db_path: Path) -> duckdb.DuckDBPyConnection:
    """Read-only, no file or network access, and the settings locked so a
    query cannot switch them back on."""
    # Settings go in at connect time: DuckDB shares one database instance per
    # process, so a second connection cannot SET anything once it is locked.
    # The warehouse stores plain TIMESTAMPs, so no time zone setting is needed.
    return duckdb.connect(str(db_path), read_only=True,
                          config={"enable_external_access": "false", "lock_configuration": "true"})


class QueryAgent:
    def __init__(self, provider: LLMProvider, db_path: Path | None = None, cfg: AgentConfig | None = None,
                 retriever: Retriever | None = None):
        self.provider = provider
        self.db_path = db_path or config.paths().warehouse
        self.cfg = cfg or AgentConfig()
        self.retriever = retriever or Retriever(prompt_version=self.cfg.prompt_version)

    # ------------------------------------------------------------------ steps

    def _generate(self, question: str, previous: dict | None) -> str:
        tables = self.retriever.tables_for(question)
        examples = self.retriever.examples_for(question, self.cfg.examples)
        system, prompt = prompts.build(self.cfg.prompt_version, question, tables, examples, previous)
        return self.provider.complete(system, prompt, max_tokens=self.cfg.max_tokens, temperature=0.0)

    def _run(self, con: duckdb.DuckDBPyConnection, sql: str) -> tuple[list[str], list[tuple]]:
        timer = threading.Timer(self.cfg.query_timeout_s, con.interrupt)
        timer.start()
        try:
            cur = con.execute(sql)
            return [d[0] for d in cur.description], cur.fetchmany(self.cfg.max_rows)
        finally:
            timer.cancel()

    # ------------------------------------------------------------------- loop

    def answer(self, question: str) -> AgentResult:
        t0 = time.perf_counter()
        result = AgentResult(question=question)
        try:
            self._answer(question, result)
        finally:
            result.latency_s = round(time.perf_counter() - t0, 3)
        return result

    def _answer(self, question: str, result: AgentResult) -> None:
        if _DESTRUCTIVE.search(question):
            result.refused, result.reason = True, "this tool is read-only; it cannot change or delete data"
            return

        con = open_read_only(self.db_path)
        try:
            previous = None
            for _ in range(self.cfg.max_retries + 1):
                raw = self._generate(question, previous)
                result.llm_calls += 1
                text = prompts.clean_reply(raw)
                if text.upper().startswith("CANNOT_ANSWER"):
                    result.refused = True
                    result.reason = text.split(":", 1)[1].strip() if ":" in text else "the question cannot be answered from this database"
                    return
                try:
                    checked = guardrails.validate(text, self.cfg.max_rows)
                    con.execute("EXPLAIN " + checked.sql)  # dry run: binds names and types without reading data
                except GuardrailViolation as v:
                    result.attempts.append({"sql": text, "error": f"{v.code}: {v.message}"})
                    if not v.retryable:
                        result.refused, result.reason = True, f"blocked by guardrail ({v.code}): {v.message}"
                        return
                    previous = {"sql": text, "error": v.message}
                    continue
                except duckdb.Error as e:
                    message = str(e).split("\n")[0]
                    result.attempts.append({"sql": text, "error": message})
                    previous = {"sql": text, "error": message}
                    continue

                try:
                    result.columns, result.rows = self._run(con, checked.sql)
                except duckdb.Error as e:
                    message = str(e).split("\n")[0]
                    result.attempts.append({"sql": checked.sql, "error": message})
                    previous = {"sql": text, "error": message}
                    continue
                result.sql = checked.sql
                result.attempts.append({"sql": checked.sql, "error": None})
                result.warnings = self._warnings(con, checked, len(result.rows))
                return
            result.error = "no valid query after retries: " + (result.attempts[-1]["error"] or "")
        finally:
            con.close()

    def _warnings(self, con: duckdb.DuckDBPyConnection, checked: guardrails.ValidatedQuery, n_rows: int) -> list[str]:
        out = []
        if checked.limit_added and n_rows >= self.cfg.max_rows:
            out.append(f"results are capped at {self.cfg.max_rows} rows; there may be more")
        by_check: dict[tuple, list[str]] = {}
        for f in warehouse.failing_checks(con, checked.tables):
            by_check.setdefault((f["asset"], f["check"], f["detail"]), []).append(f["partition"])
        for (asset, check, detail), partitions in by_check.items():
            used = sorted(checked.tables & set(warehouse.TABLES_FED_BY.get(asset, [])))
            out.append(f"data quality: check {asset}.{check} is failing for {', '.join(partitions)} "
                       f"({detail}); results from {', '.join(used)} may be affected")
        return out
