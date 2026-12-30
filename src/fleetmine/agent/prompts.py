"""Prompt templates. Versions are kept side by side so that the evaluation
can report the agent before and after a change on the same test set.

v1  first version: table definitions with types, retrieved examples.
v2  after failure analysis on the development questions: column
    descriptions, allowed values and notes (see README).
"""

from __future__ import annotations

from fleetmine.agent.catalog import Table, render

SYSTEM = """You write DuckDB SQL for questions about a database of driving scenarios mined from vehicle fleet logs.
Rules:
- Reply with exactly one SELECT statement and nothing else: no explanation, no code fence.
- Use only the tables and columns in the schema.
- If the question cannot be answered from this schema, or asks to change or delete data, reply exactly: CANNOT_ANSWER: <short reason>"""

# v1 is kept so the before/after comparison in the benchmark can be reproduced
DEFAULT_VERSION = "v2"


def _examples(examples: list[dict]) -> str:
    return "\n\n".join(f"Q: {e['question']}\nSQL: {e['sql']}" for e in examples)


def _retry(previous: dict | None) -> str:
    if not previous:
        return ""
    return (f"\n\nYour previous query was rejected.\nQuery: {previous['sql']}\nError: {previous['error']}\n"
            "Write a corrected query.")


def build_v1(question: str, tables: list[Table], examples: list[dict], previous: dict | None) -> tuple[str, str]:
    schema = "\n\n".join(render(t, descriptions=False, values=False) for t in tables)
    prompt = f"Schema:\n{schema}\n\nExamples:\n{_examples(examples)}{_retry(previous)}\n\nQ: {question}\nSQL:"
    return SYSTEM, prompt


# Each note answers a failure seen on the development questions with v1.
NOTES_V2 = """Notes:
- Text values are lowercase and must be one of the values listed in the schema. Map everyday words to them: rainy -> 'rain', after dark -> 'night', freeway -> 'highway'.
- Apply every condition in the question and return only the columns it asks for.
- "How many ..." returns one number. To count things that meet a group condition (vehicles with more than N scenarios), count over a subquery that uses GROUP BY and HAVING.
- Fraction, share or percentage of X that are Y: filter X in WHERE, then count(*) FILTER (WHERE Y) * 1.0 / count(*). Multiply by 100 for a percentage.
- Tags are a list: list_contains(tags, 'night'). Weekday name: dayname(date). Hour of day: hour(start_ts)."""


def build_v2(question: str, tables: list[Table], examples: list[dict], previous: dict | None) -> tuple[str, str]:
    """v1 plus: what each column means, the allowed values of categorical
    columns, and a few notes."""
    schema = "\n\n".join(render(t, descriptions=True, values=True) for t in tables)
    prompt = (f"Schema:\n{schema}\n\n{NOTES_V2}\n\nExamples:\n{_examples(examples)}{_retry(previous)}"
              f"\n\nQ: {question}\nSQL:")
    return SYSTEM, prompt


BUILDERS = {"v1": build_v1, "v2": build_v2}


def build(version: str, question: str, tables: list[Table], examples: list[dict], previous: dict | None = None) -> tuple[str, str]:
    return BUILDERS[version](question, tables, examples, previous)


def clean_reply(text: str) -> str:
    """Drop the decorations models add around SQL."""
    text = text.strip()
    if "```" in text:
        inside = text.split("```")[1]
        text = inside[3:] if inside.lower().startswith("sql") else inside
    text = text.strip()
    if text.upper().startswith("SQL:"):
        text = text[4:].strip()
    return text.rstrip(";").strip()
