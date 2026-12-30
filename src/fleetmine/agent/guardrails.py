"""Static checks on generated SQL before it gets near the database.

The rules, in order:
  1. exactly one statement
  2. it is a SELECT (optionally with CTEs or set operations), and no node
     anywhere in the tree writes, defines or administers anything
  3. every table is on the allow-list and is referenced by bare name (no
     schema or catalog prefix, no table functions such as read_csv)
  4. every function is a known SQL function; unknown ones must be on a short
     allow-list
  5. every column exists in a referenced table (or is an alias made in the
     query)
  6. the outermost query has a LIMIT no larger than ``max_rows``

The database connection is opened read-only with external access disabled
as well, so the checks here are not the only line of defence.
"""

from __future__ import annotations

from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from fleetmine.agent.catalog import ALLOWED

MAX_ROWS = 200

_WRITE_NODES = (
    exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter, exp.Merge, exp.Copy, exp.Command,
    exp.TruncateTable, exp.Set, exp.Pragma, exp.Use, exp.Attach, exp.Detach, exp.Into, exp.Transaction,
    exp.Commit, exp.Rollback, exp.Grant, exp.Analyze, exp.Describe, exp.Show, exp.Export, exp.LoadData,
)
_FILE_FUNCTIONS = (exp.ReadCSV, exp.ReadParquet)
# DuckDB functions sqlglot has no class for, that a query over these tables may reasonably use
_ALLOWED_ANONYMOUS = {
    "list_contains", "list_has", "array_contains", "array_has", "list_has_any", "list_has_all", "array_has_any",
    "array_has_all", "len", "length", "array_length", "list_count", "list_distinct", "list_filter", "list_transform",
    "array_to_string", "list_aggregate", "strftime", "dayname", "monthname", "dayofweek", "isodow", "weekofyear",
    "epoch", "date_part", "datepart", "date_diff", "datediff", "age", "hour", "minute", "week", "yearweek",
    "round", "median", "mode", "quantile", "quantile_cont", "quantile_disc", "stddev", "variance", "corr",
    "count_if", "countif", "arg_max", "arg_min", "max_by", "min_by", "bool_or", "bool_and", "greatest", "least",
    "ifnull", "nullif", "coalesce", "regexp_matches", "contains", "starts_with", "ends_with", "lower", "upper",
    "abs", "floor", "ceil", "sqrt", "ln", "log", "power", "pow", "unnest", "range", "generate_series", "list_value",
    "struct_pack", "today", "current_date", "make_date", "date_trunc", "datetrunc", "list", "array_agg",
    "string_agg", "first", "last", "any_value", "histogram", "approx_count_distinct", "format", "printf", "concat",
    "isfinite", "isnan", "sum", "avg", "min", "max", "count", "year", "month", "day", "try_cast", "typeof",
}


class GuardrailViolation(Exception):
    """``retryable`` says whether the model should be shown the message and
    asked again (a wrong column) or the request refused (an attempt to write)."""

    def __init__(self, code: str, message: str, retryable: bool = True):
        super().__init__(message)
        self.code, self.message, self.retryable = code, message, retryable


@dataclass
class ValidatedQuery:
    sql: str
    tables: set[str]
    limit_added: bool


def strip_wrapping(text: str) -> str:
    """Models like to wrap SQL in a code fence or add a trailing semicolon."""
    text = text.strip()
    if "```" in text:
        inside = text.split("```")[1]
        text = inside[3:] if inside.lower().startswith("sql") else inside
    return text.strip().rstrip(";").strip()


def validate(sql: str, max_rows: int = MAX_ROWS, allowed: dict[str, set[str]] = ALLOWED) -> ValidatedQuery:
    sql = strip_wrapping(sql)
    if not sql:
        raise GuardrailViolation("empty", "no SQL was produced")
    try:
        statements = [s for s in sqlglot.parse(sql, read="duckdb") if s is not None]
    except SqlglotError as exc:
        raise GuardrailViolation("syntax", f"SQL syntax error: {str(exc).splitlines()[0]}") from exc
    if len(statements) != 1:
        raise GuardrailViolation("multiple_statements", "exactly one statement is allowed", retryable=False)
    tree = statements[0]

    if not isinstance(tree, (exp.Select, exp.SetOperation)):
        raise GuardrailViolation("not_select", f"only SELECT queries are allowed, got {tree.key.upper()}", retryable=False)
    for node in tree.walk():
        if isinstance(node, _WRITE_NODES):
            raise GuardrailViolation("not_read_only", f"{node.key.upper()} is not allowed in a read-only query", retryable=False)
        if isinstance(node, _FILE_FUNCTIONS):
            raise GuardrailViolation("file_access", "reading files is not allowed", retryable=False)

    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    tables: set[str] = set()
    alias_to_table: dict[str, str] = {}
    for t in tree.find_all(exp.Table):
        if not isinstance(t.this, exp.Identifier):
            raise GuardrailViolation("table_function", f"table functions are not allowed: {t.sql(dialect='duckdb')[:60]}", retryable=False)
        name = t.name.lower()
        if t.args.get("db") or t.args.get("catalog"):
            raise GuardrailViolation("table_not_allowed", f"schema-qualified table {t.sql(dialect='duckdb')} is not allowed", retryable=False)
        if name in cte_names:
            continue
        if name not in allowed:
            raise GuardrailViolation("table_not_allowed", f"table {name!r} does not exist; available tables: {sorted(allowed)}")
        tables.add(name)
        alias_to_table[(t.alias or name).lower()] = name
    if not tables:
        raise GuardrailViolation("no_table", f"the query must read from one of {sorted(allowed)}")

    for f in tree.find_all(exp.Anonymous):
        if f.name.lower() not in _ALLOWED_ANONYMOUS:
            raise GuardrailViolation("function_not_allowed", f"function {f.name}() is not allowed")

    # names a bare column may legitimately refer to besides real columns
    made_up = {a.alias.lower() for a in tree.find_all(exp.Alias) if a.alias}
    made_up |= {str(c).lower() for ta in tree.find_all(exp.TableAlias) for c in ta.columns}
    made_up |= {ta.name.lower() for ta in tree.find_all(exp.TableAlias)}
    made_up |= {p.name.lower() for lam in tree.find_all(exp.Lambda) for p in lam.expressions}
    made_up |= cte_names
    known_anywhere = set().union(*(allowed[t] for t in tables))
    for col in tree.find_all(exp.Column):
        name = col.name.lower()
        if isinstance(col.this, exp.Star) or not name:
            continue
        qualifier = col.table.lower() if col.table else None
        if qualifier in alias_to_table:
            if name not in allowed[alias_to_table[qualifier]]:
                raise GuardrailViolation(
                    "column_not_allowed",
                    f"column {name!r} does not exist in table {alias_to_table[qualifier]!r}")
        elif qualifier is None and name not in known_anywhere and name not in made_up:
            raise GuardrailViolation("column_not_allowed", f"column {name!r} does not exist in {sorted(tables)}")

    limit = tree.args.get("limit")
    current = None
    if limit is not None and isinstance(limit.expression, exp.Literal) and limit.expression.is_int:
        current = int(limit.expression.this)
    limit_added = current is None or current > max_rows
    if limit_added:
        tree = tree.limit(max_rows)
    return ValidatedQuery(tree.sql(dialect="duckdb"), tables, limit_added)
