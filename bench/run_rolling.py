"""Measure the pipeline on more data than fits on disk.

    python bench/run_rolling.py --size-gb 40

Generates one day of logs, runs it through the pipeline, deletes that day's
raw, clean and feature files and moves on, until --size-gb has been processed. The
run uses its own data directory so it never mixes with the data the main
benchmark was measured on. Writes bench/rolling_<size>gb.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size-gb", type=float, required=True)
    parser.add_argument("--vehicles", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", default=str(HERE.parent / "data_rolling"))
    args = parser.parse_args()

    data_dir = Path(args.data_dir).resolve()
    if data_dir.exists() and any(data_dir.iterdir()):
        sys.exit(f"{data_dir} is not empty; delete it or pass another --data-dir")
    # must be set before fleetmine is imported: paths are resolved from it
    os.environ["FLEETMINE_DATA"] = str(data_dir)

    import duckdb

    from fleetmine import config
    from fleetmine.orchestration.run import run_rolling
    from fleetmine.scoring import score_detectors
    from run_bench import machine

    res = {"date": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "command": "python " + " ".join(sys.argv), "machine": machine()}
    t0 = time.perf_counter()
    totals = run_rolling(args.size_gb, args.vehicles, seed=args.seed,
                         on_partition=lambda e: print(json.dumps(e), flush=True))
    wall = time.perf_counter() - t0

    con = duckdb.connect(str(config.paths().warehouse), read_only=True)
    scenarios = con.execute("SELECT count(*) FROM scenarios").fetchone()[0]
    trips = con.execute("SELECT count(*) FROM trips").fetchone()[0]
    con.close()

    gb = totals["gb"]
    res["rolling"] = {
        "raw_gb": gb, "raw_rows": totals["rows"], "driving_hours": round(totals["rows"] / 36000.0, 1),
        "partitions": totals["days"], "partitions_failed": totals["failed"],
        "generate_seconds": round(totals["generate_seconds"], 1),
        "pipeline_seconds": round(totals["pipeline_seconds"], 1),
        "wall_seconds_including_generation": round(wall, 1),
        "gb_per_minute": totals["gb_per_minute"],
        "rows_per_minute": int(totals["rows"] / (totals["pipeline_seconds"] / 60.0)) if totals["pipeline_seconds"] else None,
        "scenarios": scenarios, "scenarios_per_gb": round(scenarios / gb, 1) if gb else None, "trips": trips,
        "load_average_at_end": [round(x, 2) for x in os.getloadavg()],
    }
    res["detectors"] = score_detectors()

    out = HERE / f"rolling_{args.size_gb:g}gb.json"
    out.write_text(json.dumps(res, indent=2, default=str))
    o = res["detectors"]["overall"]
    print(f"{gb} GB, {totals['rows']:,} rows -> {scenarios:,} scenarios in {res['rolling']['pipeline_seconds']} s of pipeline time "
          f"({totals['gb_per_minute']} GB/min); detectors P {o['precision']} R {o['recall']}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
