"""Command line entry point: ``fleetmine <command>``."""

from __future__ import annotations

import argparse
import json
import sys


def _table(columns: list[str], rows: list[tuple], max_rows: int = 30) -> str:
    cells = [[("" if v is None else str(v))[:40] for v in r] for r in rows[:max_rows]]
    widths = [max(len(c), *(len(r[i]) for r in cells)) if cells else len(c) for i, c in enumerate(columns)]
    lines = ["  ".join(c.ljust(w) for c, w in zip(columns, widths)), "  ".join("-" * w for w in widths)]
    lines += ["  ".join(v.ljust(w) for v, w in zip(r, widths)) for r in cells]
    if len(rows) > max_rows:
        lines.append(f"... {len(rows) - max_rows} more rows")
    return "\n".join(lines)


def cmd_generate(a) -> None:
    from fleetmine.generator.fleet import generate

    summary = generate(size_gb=a.size_gb, days=a.days, vehicles=a.vehicles, start_date=a.start_date, seed=a.seed,
                       outage_days=tuple(a.outage_day or ()), workers=a.workers)
    print(json.dumps(summary, indent=2))


def cmd_run(a) -> None:
    from fleetmine.orchestration.run import run_partitions

    report = run_partitions(a.date or None, force=a.force, keep_clean=a.keep_clean, on_partition=lambda e: print(json.dumps(e)))
    ok = sum(r["status"] == "ok" for r in report)
    skipped = sum(r["status"] == "skipped" for r in report)
    failed = [r["date"] for r in report if r["status"] == "failed"]
    print(f"{ok} partitions run, {skipped} up to date, {len(failed)} failed {failed if failed else ''}")
    sys.exit(1 if failed else 0)


def cmd_rolling(a) -> None:
    from fleetmine.orchestration.run import run_rolling

    print(json.dumps(run_rolling(a.size_gb, a.vehicles, a.start_date, a.seed, a.workers,
                                 on_partition=lambda e: print(json.dumps(e))), indent=2))


def cmd_score(a) -> None:
    from fleetmine.scoring import format_scores, score_detectors

    scores = score_detectors()
    print(json.dumps(scores, indent=2) if a.json else format_scores(scores))


def _load_scenarios():
    from fleetmine import config
    from fleetmine.agent.agent import open_read_only

    con = open_read_only(config.paths().warehouse)
    try:
        return con.execute("SELECT * FROM scenarios ORDER BY scenario_id").df()
    finally:
        con.close()


def cmd_sample(a) -> None:
    from fleetmine import config
    from fleetmine.sampler.diversity import train_eval_sample
    from fleetmine.sampler.evaluate import compare

    df = _load_scenarios()
    if a.compare:
        print(json.dumps(compare(df, a.budget_fraction, a.rare_share, a.seeds), indent=2))
        return
    budget = a.budget or int(round(len(df) * a.budget_fraction))
    picked = train_eval_sample(df, budget, a.eval_fraction, a.strategy, a.seed)
    out = config.paths().root / "samples" / f"{a.strategy}_{budget}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    picked.to_parquet(out, index=False)
    print(f"wrote {len(picked)} scenarios to {out}")
    print(picked.groupby(["split", "scenario_type"]).size().unstack(0, fill_value=0).to_string())


def cmd_ask(a) -> None:
    from fleetmine.agent.agent import AgentConfig, QueryAgent
    from fleetmine.agent.providers import get_provider

    agent = QueryAgent(get_provider(a.provider), cfg=AgentConfig(prompt_version=a.prompt_version))
    r = agent.answer(" ".join(a.question))
    if a.json:
        print(json.dumps(r.to_dict(), indent=2))
        return
    if r.refused:
        print(f"Refused: {r.reason}")
    elif r.error:
        print(f"Failed: {r.error}")
    else:
        print(r.sql + "\n")
        print(_table(r.columns, r.rows))
    for w in r.warnings:
        print(f"WARNING: {w}")
    print(f"\n({r.llm_calls} model call(s), {r.latency_s:.1f} s)")


def cmd_search(a) -> None:
    from fleetmine.search import search_scenarios

    columns, rows = search_scenarios(
        limit=a.limit, scenario_type=a.type, weather=a.weather, time_of_day=a.time_of_day, road_type=a.road_type,
        vehicle_id=a.vehicle, tag=a.tag, min_severity=a.min_severity)
    print(_table(columns, rows, a.limit))


def cmd_dq(a) -> None:
    from fleetmine import config
    from fleetmine.agent.agent import open_read_only
    from fleetmine.pipeline import warehouse

    con = open_read_only(config.paths().warehouse)
    try:
        total, passed = con.execute("SELECT count(*), count(*) FILTER (WHERE passed) FROM dq_check_results").fetchone()
        failing = warehouse.failing_checks(con)
    finally:
        con.close()
    print(f"{total} check runs recorded, {passed} passed; {len(failing)} checks currently failing")
    for f in failing:
        print(f"  [{f['severity']}] {f['asset']}.{f['check']} {f['partition']}: {f['detail']}")


def cmd_eval(a) -> None:
    from fleetmine.agent.evaluate import run_eval

    report = run_eval(a.set, a.prompt_version, a.provider, verbose=True, only=set(a.only.split(",")) if a.only else None)
    print(json.dumps({k: v for k, v in report.items() if k != "items"}, indent=2))


def cmd_serve(a) -> None:
    import uvicorn

    uvicorn.run("fleetmine.api:app", host=a.host, port=a.port)


def main(argv: list[str] | None = None) -> None:
    from fleetmine.agent import prompts

    parser = argparse.ArgumentParser(prog="fleetmine", description="Fleet scenario mining")
    sub = parser.add_subparsers(dest="command", required=True)

    def fleet_args(p):
        p.add_argument("--vehicles", type=int, default=24)
        p.add_argument("--start-date", default="2025-01-01")
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--workers", type=int, default=4)

    p = sub.add_parser("generate", help="write synthetic fleet logs")
    size = p.add_mutually_exclusive_group(required=True)
    size.add_argument("--size-gb", type=float)
    size.add_argument("--days", type=int)
    p.add_argument("--outage-day", type=int, action="append", help="day index on which most of the fleet uploads nothing")
    fleet_args(p)
    p.set_defaults(fn=cmd_generate)

    p = sub.add_parser("run", help="run the pipeline for new or changed date partitions")
    p.add_argument("--date", action="append", help="partition to run (default: all with raw logs)")
    p.add_argument("--force", action="store_true", help="re-run partitions that are up to date")
    p.add_argument("--keep-clean", type=int, help="keep only the newest N partitions of the 10 Hz clean copy")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("rolling", help="generate and process day by day, deleting raw logs as it goes")
    p.add_argument("--size-gb", type=float, required=True)
    fleet_args(p)
    p.set_defaults(fn=cmd_rolling)

    p = sub.add_parser("score", help="detector precision / recall against ground truth")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_score)

    p = sub.add_parser("sample", help="select a diverse train/eval subset, or compare strategies")
    p.add_argument("--budget", type=int)
    p.add_argument("--budget-fraction", type=float, default=0.05)
    p.add_argument("--strategy", default="stratified", choices=["uniform", "inverse_frequency", "k_center", "stratified"])
    p.add_argument("--eval-fraction", type=float, default=0.2)
    p.add_argument("--rare-share", type=float, default=0.005)
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--compare", action="store_true", help="measure coverage against uniform sampling")
    p.set_defaults(fn=cmd_sample)

    p = sub.add_parser("ask", help="ask a question in plain English")
    p.add_argument("question", nargs="+")
    p.add_argument("--provider", choices=["ollama", "openai", "gemini"])
    p.add_argument("--prompt-version", default=prompts.DEFAULT_VERSION, choices=sorted(prompts.BUILDERS))
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_ask)

    p = sub.add_parser("search", help="filter scenarios without a language model")
    p.add_argument("--type")
    p.add_argument("--weather")
    p.add_argument("--time-of-day")
    p.add_argument("--road-type")
    p.add_argument("--vehicle")
    p.add_argument("--tag")
    p.add_argument("--min-severity", type=float)
    p.add_argument("--limit", type=int, default=20)
    p.set_defaults(fn=cmd_search)

    p = sub.add_parser("dq", help="data quality status")
    p.set_defaults(fn=cmd_dq)

    p = sub.add_parser("eval-agent", help="score the agent on a question set")
    p.add_argument("--set", default="dev", choices=["dev", "test", "adversarial"])
    p.add_argument("--prompt-version", default=prompts.DEFAULT_VERSION, choices=sorted(prompts.BUILDERS))
    p.add_argument("--provider", choices=["ollama", "openai", "gemini"])
    p.add_argument("--only", help="comma-separated question ids")
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("serve", help="start the HTTP API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(fn=cmd_serve)

    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
