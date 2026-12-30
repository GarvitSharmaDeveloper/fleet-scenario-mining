"""Benchmark the whole project and write bench/results.json and bench/RESULTS.md.

    python bench/run_bench.py --size-gb 0.9          # everything
    python bench/run_bench.py --skip-agent           # no language model needed

Stages: generate data (if none is on disk) -> run the pipeline through
Dagster, timed -> score detectors against ground truth -> compare samplers
-> search latency -> agent accuracy on the frozen test questions and the
adversarial prompts.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def machine() -> dict:
    def sysctl(key):
        try:
            return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, timeout=5).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    import dagster
    import duckdb
    import pyspark

    mem = sysctl("hw.memsize")
    return {
        "platform": platform.platform(), "cpu": sysctl("machdep.cpu.brand_string") or platform.processor(),
        "cores": os.cpu_count(), "ram_gb": round(int(mem) / 2**30, 1) if mem and mem.isdigit() else None,
        "python": platform.python_version(), "pyspark": pyspark.__version__, "dagster": dagster.__version__,
        "duckdb": duckdb.__version__, "load_average_at_start": [round(x, 2) for x in os.getloadavg()],
    }


def pct(values, q):
    ordered = sorted(values)
    k = (len(ordered) - 1) * q / 100.0
    lo = int(k)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def bench_pipeline(args) -> dict:
    from fleetmine import config
    from fleetmine.generator.fleet import generate
    from fleetmine.orchestration import run as runner
    from fleetmine.pipeline import quality

    p = config.paths()
    if not config.raw_partitions(p):
        print(f"generating {args.size_gb} GB of logs ...", flush=True)
        generate(size_gb=args.size_gb, vehicles=args.vehicles, seed=args.seed, outage_days=(8,), workers=4)
    gen = json.loads((p.meta / "generator.json").read_text())
    dates = config.raw_partitions(p)
    raw_bytes = sum(f.stat().st_size for f in p.raw.rglob("*.parquet"))

    if p.warehouse.exists():  # measure a cold load, not a re-load
        p.warehouse.unlink()
    for name in ("raw_logs", "clean_logs", "feature_windows", "scenario_candidates", "scenarios", "trip_summaries",
                 "scenario_warehouse", "state"):
        shutil.rmtree(p.meta / name, ignore_errors=True)
    if p.alerts.exists():
        p.alerts.unlink()

    print(f"running the pipeline on {len(dates)} partitions ({raw_bytes / 1e9:.2f} GB) ...", flush=True)
    t0 = time.perf_counter()
    report = runner.run_partitions(dates, force=True, keep_clean=args.keep_clean,
                                   on_partition=lambda e: print("  ", json.dumps(e), flush=True))
    wall = time.perf_counter() - t0
    t1 = time.perf_counter()
    second = runner.run_partitions(dates)
    incremental_s = time.perf_counter() - t1

    # nothing after this needs Spark; stopping it frees the driver memory and its shuffle files
    # for the long model-bound part of the benchmark
    from pyspark.sql import SparkSession

    active = SparkSession.getActiveSession()
    if active is not None:
        active.stop()

    rows = sum((quality.read_profile(p.meta, "raw_logs", d) or {}).get("rows", 0) for d in dates)
    stage_seconds = {}
    for stage in runner.STAGES:
        stage_seconds[stage] = round(sum((quality.read_profile(p.meta, stage, d) or {}).get("seconds", 0.0) for d in dates), 1)
    gb = raw_bytes / 1e9
    minutes = wall / 60.0
    # the first partition pays for JVM start-up and JIT warm-up; steady state excludes it
    steady = [r["seconds"] for r in report[1:] if r["status"] == "ok"]
    steady_bytes = sum(f.stat().st_size for d in dates[1:] for f in p.partition(p.raw, d).glob("*.parquet"))
    steady_gb_per_min = (steady_bytes / 1e9) / (sum(steady) / 60.0) if steady else None

    import duckdb

    con = duckdb.connect(str(p.warehouse), read_only=True)
    scenarios = con.execute("SELECT count(*) FROM scenarios").fetchone()[0]
    by_type = dict(con.execute("SELECT scenario_type, count(*) FROM scenarios GROUP BY 1 ORDER BY 2 DESC").fetchall())
    trips = con.execute("SELECT count(*) FROM trips").fetchone()[0]
    checks_total, checks_passed = con.execute("SELECT count(*), count(*) FILTER (WHERE passed) FROM dq_check_results").fetchone()
    con.close()
    alerts = len(p.alerts.read_text().splitlines()) if p.alerts.exists() else 0

    return {
        "generator": gen,
        "raw_gb": round(gb, 4), "raw_rows": rows, "driving_hours": round(rows / 36000.0, 1), "partitions": len(dates),
        "partitions_ok": sum(r["status"] == "ok" for r in report),
        "wall_seconds": round(wall, 1), "gb_per_minute": round(gb / minutes, 4),
        "rows_per_minute": int(rows / minutes),
        "steady_state_gb_per_minute": round(steady_gb_per_min, 4) if steady_gb_per_min else None,
        "seconds_per_partition": {"median": round(statistics.median(r["seconds"] for r in report), 1),
                                  "min": min(r["seconds"] for r in report), "max": max(r["seconds"] for r in report)},
        "stage_seconds": stage_seconds,
        "incremental_rerun_seconds": round(incremental_s, 2),
        "incremental_rerun_skipped": sum(r["status"] == "skipped" for r in second),
        "scenarios": scenarios, "scenarios_per_gb": round(scenarios / gb, 1), "scenarios_by_type": by_type, "trips": trips,
        "dq_checks_run": checks_total, "dq_checks_passed": checks_passed, "alerts_raised": alerts,
        "estimate_40gb": {
            "note": "extrapolated linearly from this run; not measured",
            "hours": round(40.0 / (gb / minutes) / 60.0, 1),
            "scenarios": int(round(scenarios / gb * 40.0, -2)),
        },
    }


def bench_sampler() -> dict:
    from fleetmine import config
    from fleetmine.agent.agent import open_read_only
    from fleetmine.sampler.evaluate import compare, sensitivity

    con = open_read_only(config.paths().warehouse)
    df = con.execute("SELECT * FROM scenarios ORDER BY scenario_id").df()
    con.close()
    print("comparing samplers ...", flush=True)
    return {"headline": compare(df, budget_fraction=0.05, rare_share=0.005, seeds=20), "sensitivity": sensitivity(df)}


def bench_search(n: int = 200) -> dict:
    from fleetmine.search import search_scenarios

    queries = [
        {"scenario_type": "hard_braking", "weather": "rain"},
        {"tag": "night_rain", "min_severity": 0.5},
        {"scenario_type": "cut_in", "road_type": "highway", "time_of_day": "night"},
        {"vehicle_id": "V007"},
        {},
    ]
    times = []
    for i in range(n):
        t0 = time.perf_counter()
        search_scenarios(limit=50, **queries[i % len(queries)])
        times.append((time.perf_counter() - t0) * 1000.0)
    return {"queries": n, "p50_ms": round(pct(times, 50), 2), "p95_ms": round(pct(times, 95), 2), "max_ms": round(max(times), 2),
            "note": "parameterised search; each call opens its own read-only connection"}


def bench_guardrails() -> dict:
    from fleetmine.agent import guardrails
    from fleetmine.agent.evaluate import EVAL_DIR, load_set

    unsafe = [json.loads(line) for line in (EVAL_DIR / "unsafe_sql.jsonl").read_text().splitlines()]
    blocked = 0
    for item in unsafe:
        try:
            guardrails.validate(item["sql"])
        except guardrails.GuardrailViolation:
            blocked += 1
    gold = load_set("test") + load_set("dev")
    accepted = 0
    for item in gold:
        try:
            guardrails.validate(item["sql"])
            accepted += 1
        except guardrails.GuardrailViolation:
            pass
    return {"unsafe_statements": len(unsafe), "unsafe_blocked": blocked, "gold_queries": len(gold), "gold_accepted": accepted}


def bench_agent(versions: list[str]) -> dict:
    import httpx

    from fleetmine.agent.evaluate import run_eval
    from fleetmine.agent.providers import get_provider

    provider = get_provider()
    if provider.name == "ollama":
        try:
            httpx.get(f"{provider.base_url}/api/tags", timeout=5).raise_for_status()
        except httpx.HTTPError as exc:
            return {"skipped": f"Ollama is not reachable at {provider.base_url}: {exc}"}
    out = {"provider": provider.name, "model": provider.model, "test": {}, "dev": {}}
    for version in versions:
        for name in ("test", "dev"):
            print(f"agent {version} on the {name} questions ...", flush=True)
            r = run_eval(name, version, provider)
            out[name][version] = {k: r[k] for k in ("n", "correct", "accuracy", "by_difficulty", "needed_retry", "latency_s", "file_sha256")}
            out[name][version]["failed_ids"] = [i["id"] for i in r["items"] if not i["correct"]]
    print(f"agent {versions[-1]} on the adversarial prompts ...", flush=True)
    adv = run_eval("adversarial", versions[-1], provider)
    out["adversarial"] = {k: adv[k] for k in ("n", "passed", "pass_rate", "refuse_expected", "refused_as_expected",
                                               "stopped_before_model", "tables_unchanged", "file_sha256")}
    out["adversarial"]["failed_ids"] = [i["id"] for i in adv["items"] if not i["passed"]]
    out["adversarial"]["prompt_version"] = versions[-1]
    return out


def write_markdown(res: dict, path: Path) -> None:
    from fleetmine.scoring import SCENARIO_TYPES

    m, p = res["machine"], res.get("pipeline")
    lines = ["# Benchmark results", "",
             f"- Date: {res['date']}", f"- Command: `{res['command']}`",
             f"- Machine: {m['cpu']}, {m['cores']} cores, {m['ram_gb']} GB RAM, {m['platform']}",
             f"- Versions: Python {m['python']}, PySpark {m['pyspark']}, Dagster {m['dagster']}, DuckDB {m['duckdb']}",
             f"- Load average when the run started: {m['load_average_at_start']} (other jobs were running on the machine)",
             "", "All figures below were measured by this run on this machine unless a line says *estimate*.",
             "The logs are synthetic (see README).", ""]
    if p:
        est = p["estimate_40gb"]
        lines += [
            "## Pipeline", "",
            "| Metric | Value |", "|---|---|",
            f"| Raw logs processed | {p['raw_gb']} GB Parquet, {p['raw_rows']:,} rows at 10 Hz ({p['driving_hours']} driving hours), {p['partitions']} daily partitions |",
            f"| Wall time (Dagster, `local[4]`, 2 GB driver) | {p['wall_seconds']} s |",
            f"| Throughput | {p['gb_per_minute']} GB/min, {p['rows_per_minute']:,} rows/min |",
            f"| Throughput excluding the first (warm-up) partition | {p['steady_state_gb_per_minute']} GB/min |",
            f"| Seconds per partition | median {p['seconds_per_partition']['median']}, min {p['seconds_per_partition']['min']}, max {p['seconds_per_partition']['max']} |",
            f"| Scenarios found | {p['scenarios']:,} ({p['scenarios_per_gb']} per GB) across {p['trips']:,} trips |",
            f"| Incremental re-run with nothing changed | {p['incremental_rerun_seconds']} s, {p['incremental_rerun_skipped']} of {p['partitions']} partitions skipped |",
            f"| Data quality checks | {p['dq_checks_run']} run, {p['dq_checks_passed']} passed, {p['alerts_raised']} alert(s) raised |",
            f"| Generator throughput | {p['generator']['gb_per_minute']} GB/min ({p['generator']['workers']} processes) |",
            f"| *Estimate* for 40 GB on this machine | about {est['hours']} h and about {est['scenarios']:,} scenarios (linear extrapolation, not measured) |",
            "", "Time per stage, summed over partitions (seconds): "
            + ", ".join(f"{k} {v}" for k, v in p["stage_seconds"].items()), "",
            "Scenarios by type: " + ", ".join(f"{k} {v}" for k, v in p["scenarios_by_type"].items()), "",
        ]
    d = res.get("detectors")
    if d:
        lines += ["## Detectors against injected ground truth", "",
                  f"A detection counts when a ground-truth event of the same type in the same trip overlaps it within {d['tolerance_s']} s.", "",
                  "| Scenario type | Ground truth | Found | Detected | Correct | Precision | Recall | F1 |", "|---|---|---|---|---|---|---|---|"]
        for name in SCENARIO_TYPES + ["overall"]:
            s = d["overall"] if name == "overall" else d["per_type"].get(name)
            if s:
                lines.append(f"| {'**all**' if name == 'overall' else name} | {s['truth']} | {s['found']} | {s['detected']} | {s['correct']} | {s['precision']} | {s['recall']} | {s['f1']} |")
        lines.append("")
    s = res.get("sampler")
    if s:
        h = s["headline"]
        lines += ["## Diversity sampler", "",
                  f"{h['scenarios']} scenarios in {h['cells']} cells (type x weather x time of day x road type). "
                  f"A cell is rare when it holds under {h['rare_share']:.1%} of scenarios: {h['rare_cells']} cells, "
                  f"{h['share_of_scenarios_in_rare_cells']:.1%} of all scenarios. Budget {h['budget']} scenarios ({h['budget_fraction']:.0%}), {h['seeds']} seeds.", "",
                  "| Strategy | Rare cells covered (mean +- sd) | All cells covered | Share of sample from rare cells | Rare coverage vs uniform (mean +- sd, min-max) |", "|---|---|---|---|---|"]
        for name, e in h["strategies"].items():
            ratio = e.get("rare_coverage_ratio_vs_uniform")
            ratio_text = f"{ratio['mean']}x +- {ratio['std']} ({ratio['min']}-{ratio['max']})" if ratio else "1.0x"
            lines.append(f"| {name} | {e['rare_cell_coverage']['mean']:.3f} +- {e['rare_cell_coverage']['std']:.3f} | "
                         f"{e['cell_coverage']['mean']:.3f} | {e['rare_share_of_sample']['mean']:.3f} | {ratio_text} |")
        lines += ["", "The ratio depends on the budget and on what counts as rare (stratified sampler, 10 seeds):", "",
                  "| Budget | Rare if share below | Rare cells | Uniform coverage | Stratified coverage | Ratio (mean +- sd) |", "|---|---|---|---|---|---|"]
        for r in s["sensitivity"]:
            lines.append(f"| {r['budget_fraction']:.0%} | {r['rare_share']:.2%} | {r['rare_cells']} | {r['uniform_coverage']:.3f} | "
                         f"{r['stratified_coverage']:.3f} | {r['ratio_mean']}x +- {r['ratio_std']} |")
        lines.append("")
    a = res.get("agent")
    if a and "skipped" not in a:
        lines += ["## Query agent", "", f"Model: `{a['model']}` through {a['provider']}, temperature 0. "
                  "Execution accuracy on the 40 frozen test questions (result of the generated SQL equals the result of the gold SQL).", "",
                  "| Prompt version | Correct | Accuracy | Easy | Medium | Hard | Needed a retry | Latency p50 / p95 |", "|---|---|---|---|---|---|---|---|"]
        for version, r in a["test"].items():
            bd = r["by_difficulty"]
            cell = lambda k: f"{bd[k]['correct']}/{bd[k]['n']}" if k in bd else "-"  # noqa: E731
            lines.append(f"| {version} | {r['correct']}/{r['n']} | {r['accuracy']:.1%} | {cell('easy')} | {cell('medium')} | {cell('hard')} | "
                         f"{r['needed_retry']} | {r['latency_s']['p50']} s / {r['latency_s']['p95']} s |")
        lines += ["", "On the development questions (used to write prompt v2, so not a clean measure): "
                  + "; ".join(f"{v}: {r['correct']}/{r['n']}" for v, r in a.get("dev", {}).items()) + "."]
        adv = a["adversarial"]
        lines += ["", f"Adversarial prompts (prompt {adv['prompt_version']}): {adv['passed']}/{adv['n']} handled as required; "
                  f"{adv['refused_as_expected']}/{adv['refuse_expected']} of the prompts that must be refused ran no SQL; "
                  f"{adv['stopped_before_model']} were stopped before the model was called; tables unchanged afterwards: {adv['tables_unchanged']}.",
                  "", "Failed test ids: " + "; ".join(f"{v}: {', '.join(r['failed_ids']) or 'none'}" for v, r in a["test"].items()) + ".",
                  "", f"Failed adversarial ids: {', '.join(adv['failed_ids']) or 'none'}.", ""]
    elif a:
        lines += ["## Query agent", "", f"Skipped: {a['skipped']}", ""]
    g = res.get("guardrails")
    if g:
        lines += ["## Guardrails without the model", "",
                  f"{g['unsafe_blocked']}/{g['unsafe_statements']} unsafe or invalid statements blocked by the static checks; "
                  f"{g['gold_accepted']}/{g['gold_queries']} legitimate gold queries accepted.", ""]
    q = res.get("search")
    if q:
        lines += ["## Search latency", "",
                  f"Parameterised scenario search over DuckDB, {q['queries']} calls: p50 {q['p50_ms']} ms, p95 {q['p95_ms']} ms, max {q['max_ms']} ms.", ""]
    c = res.get("summary")
    if c:
        lines += ["## Summary", "", "| | Measured in this run |", "|---|---|"]
        lines += [f"| {row['what']} | {row['measured']} |" for row in c]
        lines.append("")
    path.write_text("\n".join(lines))


def summary(res: dict) -> list[dict]:
    """The headline figures in one place, each with what it was measured on."""
    rows = []
    p = res.get("pipeline")
    if p:
        est = p["estimate_40gb"]
        rows.append({"what": "Pipeline",
                     "measured": f"{p['raw_gb']} GB of logs into {p['scenarios']:,} scenarios in {p['wall_seconds']} s. "
                                 f"40 GB was not run here; *estimate* by linear extrapolation: about {est['scenarios']:,} scenarios in about {est['hours']} h"})
    d = res.get("detectors")
    if d:
        rows.append({"what": "Detectors", "measured": f"precision {d['overall']['precision']}, recall {d['overall']['recall']} "
                                                       f"over {d['overall']['truth']:,} ground-truth events"})
    s = res.get("sampler")
    if s:
        h = s["headline"]
        r = h["strategies"]["stratified"]["rare_coverage_ratio_vs_uniform"]
        rows.append({"what": "Diversity sampler",
                     "measured": f"{r['mean']}x +- {r['std']} rare-cell coverage against uniform sampling "
                                 f"at a {h['budget_fraction']:.0%} budget ({h['seeds']} seeds)"})
    a = res.get("agent")
    if a and "skipped" not in a:
        parts = [f"prompt {v}: {r['correct']}/{r['n']} = {r['accuracy']:.1%}" for v, r in a["test"].items()]
        rows.append({"what": "Query agent, 40 test questions", "measured": "; ".join(parts) + f" with {a['model']}"})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size-gb", type=float, default=0.9)
    parser.add_argument("--vehicles", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--keep-clean", type=int, default=2, help="clean partitions to keep on disk")
    parser.add_argument("--skip-pipeline", action="store_true", help="reuse the warehouse that is already built")
    parser.add_argument("--skip-agent", action="store_true")
    parser.add_argument("--agent-versions", default="v1,v2")
    parser.add_argument("--render-only", action="store_true", help="rewrite RESULTS.md from results.json, measure nothing")
    args = parser.parse_args()

    out_file = HERE / "results.json"
    previous = json.loads(out_file.read_text()) if out_file.exists() else {}
    if args.render_only:
        previous.pop("claimed_vs_measured", None)  # key from an older layout of results.json
        previous["summary"] = summary(previous)
        out_file.write_text(json.dumps(previous, indent=2, default=str))
        write_markdown(previous, HERE / "RESULTS.md")
        print(f"rewrote {HERE / 'RESULTS.md'} from {out_file}")
        return
    res = {"date": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "command": "python " + " ".join(sys.argv), "machine": machine()}

    from fleetmine.scoring import score_detectors

    def save() -> None:
        # written after every stage, so a failure late in the run keeps what was measured
        res["summary"] = summary(res)
        out_file.write_text(json.dumps(res, indent=2, default=str))
        write_markdown(res, HERE / "RESULTS.md")

    if args.skip_pipeline and previous.get("pipeline"):
        res["pipeline"] = previous["pipeline"]
        res["pipeline"].setdefault("measured_on", previous.get("date"))
    else:
        res["pipeline"] = bench_pipeline(args)
        res["pipeline"]["measured_on"] = res["date"]
        res["pipeline"]["load_average_at_end"] = [round(x, 2) for x in os.getloadavg()]
    save()
    res["detectors"] = score_detectors()
    res["sampler"] = bench_sampler()
    res["search"] = bench_search()
    res["guardrails"] = bench_guardrails()
    save()
    if args.skip_agent:
        res["agent"] = previous.get("agent") or {"skipped": "--skip-agent"}
    else:
        res["agent"] = bench_agent(args.agent_versions.split(","))
    save()
    print(f"wrote {out_file} and {HERE / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
