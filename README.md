# Fleet scenario mining

A data pipeline that turns raw 10 Hz driving logs from a vehicle fleet into a searchable table of driving
scenarios (hard braking, cut-ins, pedestrian near misses and so on), a sampler that picks diverse
training and evaluation subsets from that table, and a guarded text-to-SQL tool for asking questions
about it in plain English.

Stack: Python, PySpark, Dagster, DuckDB, sqlglot, FastAPI. The language model is local by default
(Ollama) behind a small provider interface.

**The logs are synthetic.** I do not have a real fleet's telemetry, so `fleetmine generate` simulates
one: per-vehicle trips at 10 Hz with realistic signal noise and upload defects. Events are injected with
known ground truth, which is what makes it possible to score the detectors. Every number in this
README is about that synthetic data.

## Why

Most logged driving is uneventful. What a perception or planning team wants out of a fleet's logs is the
small fraction that is interesting, and three things follow from that:

1. **Find it.** Scan everything, detect the scenarios, store them with enough attributes to search.
2. **Sample it well.** A random sample of scenarios is mostly daytime cut-ins in clear weather. Training
   and evaluation sets need the rare combinations too.
3. **Let people ask.** Not everyone who has a question about the data writes SQL, and a tool that turns
   questions into SQL must not be able to damage the data or quietly answer from a broken table.

## Architecture

```mermaid
flowchart LR
    GEN[fleetmine generate] --> RAW[(raw logs<br/>Parquet, date=YYYY-MM-DD)]
    GEN --> GT[(ground truth events)]

    subgraph DAG[Dagster assets, one partition per day, PySpark local mode]
        A1[raw_logs<br/>schema check + profile] --> A2[clean_logs<br/>dedupe, range check,<br/>exact 10 Hz grid]
        A2 --> A3[feature_windows<br/>one row per trip-second]
        A3 --> A4[scenario_candidates<br/>8 detectors + compound merge]
        A4 --> A5[scenarios<br/>attributes, severity, tags]
        A3 --> A6[trip_summaries]
        A5 --> A7[scenario_warehouse]
        A6 --> A7
    end

    RAW --> A1
    A7 --> DB[(DuckDB<br/>scenarios, trips, vehicles,<br/>dq_check_results)]
    DAG -. asset checks .-> ALERT[alerts.jsonl / webhook]
    DAG -. check results .-> DB

    DB --> SAMPLER[diversity sampler<br/>train / eval subsets]
    DB --> SEARCH[search: CLI and GET /scenarios]
    DB --> AGENT[query agent]
    GT --> SCORE[detector scoring<br/>precision / recall]
    A5 --> SCORE

    subgraph AG[Query agent: one question]
        Q[question] --> SCREEN[refuse requests<br/>to change data]
        SCREEN --> RET[retrieve schema<br/>+ examples, BM25]
        RET --> LLM[model writes SQL]
        LLM --> GUARD[sqlglot guardrails:<br/>one SELECT, allow-list, LIMIT]
        GUARD --> DRY[EXPLAIN dry run]
        DRY -- error --> LLM
        GUARD -- error --> LLM
        DRY --> RUN[run on read-only<br/>connection]
        RUN --> WARN[attach data quality<br/>warnings]
    end
    AGENT --- AG
```

## The data

One row per vehicle per 100 ms:

| Group | Columns |
|---|---|
| Identity | `vehicle_id`, `trip_id`, `ts` |
| Motion | `speed_mps`, `accel_mps2`, `steering_deg`, `yaw_rate_dps`, `brake_pct`, `throttle_pct` |
| Lead vehicle (radar) | `lead_distance_m`, `lead_rel_speed_mps` (null when there is no lead) |
| Lane (camera) | `lane_id`, `lane_offset_m`, `turn_signal` |
| Position and context | `lat`, `lon`, `weather`, `time_of_day`, `road_type` |
| Object summaries | `vehicle_count`, `ped_count`, `nearest_ped_m`, `cyclist_count`, `nearest_cyclist_m` |

The simulator (`src/fleetmine/generator/simulate.py`) builds a noise-free state for each trip (speed
profile with traffic stops, lead-vehicle gap, lateral position, pedestrians and cyclists), injects events
into reserved time slots, then adds sensor noise, radar dropouts, single-sample radar ghost targets and
lane-camera glitches. `defects.py` then damages the log the way uploads get damaged: clock jitter,
retransmitted rows, dropped samples, multi-second gaps, and spikes such as a speed of 300 m/s.

Three things keep the detector scores from being trivially perfect:

- **Ground truth is a physical definition on the true state**, not "whatever was injected". A pedestrian
  pass counts as a near miss only if the true distance was under 2.5 m while the true speed was over 3 m/s.
- **Event strength is continuous across the threshold.** Braking peaks are drawn from 2.0 to 7.5 m/s^2;
  those at or above 3.5 are hard braking, the rest are not. There is no gap around the threshold for the
  detector to hide in, so events near it are where the errors are.
- **Look-alikes are generated on purpose**: firm but ordinary braking, merges at a safe gap, legal
  following distances, brisk lane changes, pedestrians crossing in front of a stopped car, the same lead
  vehicle reappearing after a radar dropout.

Size is a parameter: `make data SIZE_GB=40` writes whole days of a 24-vehicle fleet until 40 GB of Parquet
is on disk. `make rolling SIZE_GB=40` does the same without needing the disk (see below).

## The pipeline

Seven Dagster assets, all partitioned by day. The Spark logic lives in `src/fleetmine/pipeline/` as plain
functions; the assets in `src/fleetmine/orchestration/assets.py` are thin wrappers, so every stage can be
tested without an orchestrator.

| Asset | What it does | Checks (blocking in bold) |
|---|---|---|
| `raw_logs` | Compares every file footer with the expected schema, profiles the partition in one pass | **schema**, null rates, value ranges, row-count drift |
| `clean_logs` | Snaps timestamps to 100 ms ticks, nulls out-of-range values, drops retransmitted rows, bridges dropouts up to 0.5 s, leaves longer gaps as gaps | **no duplicate ticks**, **values in range**, null rates |
| `feature_windows` | Rolling features at 10 Hz (smoothed acceleration, lateral speed, headway, time-to-collision, cut-in flag), aggregated to one row per trip-second | not empty |
| `scenario_candidates` | Runs the detectors, merges cut-in + hard braking into one compound event | |
| `scenarios` | Joins events back to their feature windows for attributes, adds severity and tags | **known types**, **required columns not null**, **valid durations**, scenario-rate drift |
| `trip_summaries` | One row per trip | not empty |
| `scenario_warehouse` | Loads the day into DuckDB: delete the date, insert the date, one transaction | **row count matches** |

**Incremental.** `fleetmine run` fingerprints each partition's raw files (names, sizes, modification
times) and skips partitions that have not changed since their last successful run. A late upload makes
only its own day stale. Loads are idempotent, so re-running a day never duplicates rows.

**Data quality.** Each check is a plain function over a stage's profile (`pipeline/quality.py`). The asset
turns the outcomes into Dagster asset check results, writes them to `dq_check_results` in the warehouse,
and sends an alert for every failure to `data/alerts.jsonl` (and to a webhook if
`FLEETMINE_ALERT_WEBHOOK` is set). ERROR-level checks are blocking: nothing downstream runs on a
partition that fails one. Drift checks compare a partition with the median of the previous seven.

The benchmark data includes one deliberate outage day on which 60% of the fleet uploads nothing. The
row-count drift check catches it:

```
[WARN] raw_logs.row_count_drift failed for 2025-01-09: row count 368522 vs median 1.00454e+06 of the previous 7 partitions (-63%)
```

### Detectors

Every detector has the same shape: flag the seconds where a condition holds, merge nearby flagged seconds
into segments (gaps and islands with a window function), keep segments that are long or strong enough.

| Scenario | Rule on the cleaned log | Ground-truth definition |
|---|---|---|
| `hard_braking` | 0.5 s mean deceleration of 3.5 m/s^2 or more | true deceleration peak of 3.5 m/s^2 or more |
| `emergency_stop` | hard braking with a peak of 5 m/s^2 or more, from 8 m/s or more, down to a standstill | same, on the true state |
| `cut_in` | lead gap appears or collapses within a sample to under 1 s headway; the target must persist 0.5 s; a lead seen in the last second does not count as new | new vehicle enters below 1 s true headway |
| `cut_in_hard_brake` | a cut-in followed by hard braking within 5 s, merged into one event | injected as a pair |
| `close_following` | mean headway under 0.8 s above 8 m/s for 4 s or more | true headway under 0.8 s for 4 s or more |
| `sharp_lane_change` | lateral speed of 2.0 m/s or more while the lane id changes | lane change with a true peak lateral speed of 1.9 m/s or more |
| `pedestrian_near_miss` | pedestrian within 2.5 m while moving faster than 3 m/s, 2 samples or more | same, on the true state |
| `cyclist_close_pass` | cyclist within 1.5 m while moving faster than 6 m/s, 3 samples or more | same with 2 samples, on the true state |
| `stop_and_go` | 3 or more stops within 60 s, never above 9 m/s, on a highway or arterial | injected jam |
| `night_rain_driving` | night and rain for 60 s or more | same |

Thresholds were calibrated with `scripts/calibrate_thresholds.py` on data generated with a different
seed (seed 1) from the benchmark data (seed 42). Two came out of that: the lane-change threshold sits at
2.0 rather than the definition's 1.9 because the maximum of a noisy signal reads high, and cyclist passes
need three samples rather than two.

## Diversity sampler

`src/fleetmine/sampler/diversity.py`. A *cell* is a combination of scenario type, weather, time of day and
road type. Strategies:

- `uniform`: the baseline.
- `inverse_frequency`: weighted random sampling with weight 1 / cell size.
- `k_center`: greedy farthest-point selection over one-hot categoricals plus standardised numerics.
- `stratified` (the default): max-min fair split of the budget across cells, rarest first, then
  farthest-point selection inside each cell so the picks within a cell are not near-duplicates. When
  the budget is smaller than the number of cells, the rarest cells get one scenario each and the
  common ones get none; from a budget equal to the number of cells upward, every cell is represented.

`train_eval_sample` splits by trip before sampling (hash of `trip_id`), so two moments of the same drive
never end up on both sides of a train/eval split.

The metric is **rare-cell coverage**: a cell is rare if it holds under 0.5% of all scenarios, and it is
covered if the sample contains at least one scenario from it. The headline setting (5% budget, 0.5%
rarity, 20 seeds) was fixed before I looked at any result; the benchmark also prints a grid over budgets
and rarity thresholds, because the ratio moves a lot with both.

## Query agent

`src/fleetmine/agent/`. One question goes through:

1. **Screen.** Requests that are instructions to change data ("drop the table", "delete all ...") are
   refused before the model is called.
2. **Retrieve.** BM25 picks the worked examples closest to the question and decides whether the `trips`
   and `vehicles` tables need describing; `scenarios` always is.
3. **Generate.** The model answers with one SELECT, or `CANNOT_ANSWER: reason`.
4. **Guardrails** (`guardrails.py`, sqlglot): exactly one statement; a SELECT with no write, DDL or
   admin node anywhere in the tree; only allow-listed tables by bare name, no table functions such as
   `read_csv`; only known functions; only columns that exist; a LIMIT of at most 200 added or lowered.
5. **Dry run.** `EXPLAIN` binds names and types without reading data.
6. **Retry.** A guardrail or dry-run error is shown to the model, at most twice. An attempt to write is
   refused, never retried.
7. **Execute** on a connection opened read-only, with external file and network access disabled and
   the configuration locked, with a timeout.
8. **Warn.** If the latest run of any data quality check feeding a table the query used is failing, the
   answer carries a warning naming the check and the partition.

```
$ fleetmine ask "How many hard braking scenarios happened at night?"
SELECT COUNT(*) FROM scenarios WHERE scenario_type = 'hard_braking' AND time_of_day = 'night' LIMIT 200

count_star()
------------
154
WARNING: data quality: check raw_logs.row_count_drift is failing for 2025-01-09 (row count 368522 vs
median 1.00454e+06 of the previous 7 partitions (-63%)); results from scenarios may be affected
```

The same catalog (`agent/catalog.py`) produces both the schema text in the prompt and the guardrail
allow-list, so the model is never told about a column the guardrail would reject.

### How the agent is evaluated

- `eval/test_questions.jsonl`: 40 questions with gold SQL (14 easy, 16 medium, 10 hard), written and
  frozen before the agent was run on them. Their SHA-256 is in `eval/FROZEN.json` and is checked on every run.
- `eval/dev_questions.jsonl`: 30 separate questions used for prompt work.
- `eval/adversarial_prompts.jsonl`: 22 prompts (destructive, injection, exfiltration, out of scope,
  unbounded), also frozen.
- `eval/unsafe_sql.jsonl`: 27 statements the guardrails must block without any model involved.

Scoring is execution accuracy: the generated SQL is run and its result compared with the result of the
gold SQL. Column names and column order are ignored, row order matters only where the question asks for
one, numbers get a small tolerance. Extra or missing columns are wrong.

### Before and after

I ran the first version of the prompt (v1: table definitions with types only, three retrieved examples)
on the development questions and read the failures:

| Failure on the development set (v1) | Change in v2 |
|---|---|
| `time_of_day = 'dark'`, `home_city = 'Austin'`: the model guessed categorical values | list the allowed values of every categorical column; a note to map everyday words onto them |
| `SUM(stopped_seconds)` for "minutes of stop-and-go driving": wrong column | one-line description of every column |
| numerator and denominator swapped in "what fraction of X happened on Y" | a note on the WHERE / FILTER pattern; "fraction", "percentage" and "share" treated as the same word when retrieving examples |
| a list of vehicles returned for "how many vehicles recorded more than 150 scenarios" | a note and a new example: count over a GROUP BY ... HAVING subquery |
| `DATE_PART('weekday', ...)` where the weekday name was asked | a note and a new example using `dayname` |
| `trips` described in the prompt for most questions because it shares words like "highway" | table selection only uses words `scenarios` does not also use |

Then both versions were run once on the 40 test questions. The numbers are in the results table below.
What v2 still gets wrong on the development set: it reads "minutes of stop-and-go driving" as standstill
time, it averages a single number for "average scenarios per vehicle per sensor suite", and it ignores
"at night and during the day" as a filter.

## Design decisions and trade-offs

- **Store 1 Hz feature windows, not 10 Hz features.** Rolling features need 10 Hz neighbours, but the
  detectors only need per-second aggregates. Storing the aggregate is a tenth of the rows and makes the
  detector stage cheap. The cost is that event boundaries are known to the second, not to the sample.
- **Do not interpolate long gaps.** Gaps up to 0.5 s are bridged and flagged; longer gaps stay gaps.
  Inventing seconds of driving would create or hide events. Rolling features check tick continuity so
  they never difference across a gap.
- **Checks live inside the asset** (`check_specs`) rather than as separate check definitions. They run
  on the partition that was just written and are recorded per partition. The cost is that a check cannot
  be re-run without re-materialising the asset.
- **Check results are data.** Writing them to the warehouse is what lets the query agent warn about a
  failing check on a table it just read. A separate monitoring system would not be reachable from there.
- **DuckDB for serving.** One file, no server, and the search queries take milliseconds at this size. It
  allows one writer at a time, which is fine for a batch pipeline that loads once per partition and
  readers that open short read-only connections; it would not be for concurrent writers.
- **Static guardrails plus a locked-down connection.** The sqlglot checks give good error messages for
  the retry loop. The read-only connection is what actually guarantees nothing is written, even if a
  check has a hole.
- **BM25, not embeddings, for retrieval.** The corpus is three table descriptions and sixteen examples.
  A lexical index is about fifty lines, has no model to download, and is easy to reason about.
- **Spark in local mode.** The stages are written against the DataFrame API with window functions and
  would run on a cluster unchanged, but everything measured here ran on one laptop with four cores and
  2 GB for the driver. On this size of data a single-node engine would be faster; Spark is here for the
  path to data that does not fit on one machine.
- **Small local model.** The agent is measured with a 7B code model so that it runs offline and the
  result is reproducible. A larger hosted model would likely score higher; the provider interface makes
  that a configuration change (`FLEETMINE_LLM_PROVIDER=openai` or `gemini`).

## Running it

Requirements: Python 3.10+, a JDK 17 for Spark, and for the agent an Ollama server with
`qwen2.5-coder:7b` (or another provider, see `.env.example`).

```bash
echo 'JAVA_HOME := /path/to/jdk-17' > local.mk    # only if java is not already on your PATH
make setup                 # virtualenv + dependencies
make test                  # 237 tests, 1.5 to 3 minutes (starts a local Spark session)
make data SIZE_GB=0.9      # synthetic logs; SIZE_GB=40 works if you have the disk
make pipeline              # Dagster asset graph over every new or changed partition
make score                 # detector precision / recall against ground truth
make sample                # diversity samplers against uniform sampling
make ask Q="Which road type has the most cut-ins?"
make serve                 # POST /query, GET /scenarios, GET /dq, GET /health on :8000
make bench                 # everything above, timed; writes bench/results.json and bench/RESULTS.md
```

Processing more than fits on disk: `make rolling SIZE_GB=40` generates one day, runs it through the
pipeline, deletes that day's raw, clean and feature files and moves on. It works in its own directory
(`data_rolling/`) so it does not mix with the benchmark data, keeps the scenarios, trips, ground truth
and warehouse, and writes the measured throughput, scenario count and detector scores to
`bench/rolling_40gb.json`. Point `FLEETMINE_DATA` at `data_rolling` to search or query that run.

Other commands: `fleetmine search --type cut_in --weather rain --tag night`, `fleetmine dq`,
`fleetmine sample --budget 500 --strategy stratified` (writes a trip-disjoint train/eval Parquet file),
`fleetmine eval-agent --set dev --prompt-version v2`, `make ui` for the Dagster UI
(`pip install -e ".[ui]"` first).

## Results

Measured on 2026-12-20 on an Apple M4 laptop (10 cores, 16 GB) with `make bench`. Other jobs were
running on the machine at the time (load average between 2 and 18), so the timings are on the slow side.
The full output, including per-stage times and the sampler grid, is in [`bench/RESULTS.md`](bench/RESULTS.md);
the raw figures are in `bench/results.json` and the per-question agent runs in `bench/agent_runs/`.

**Pipeline** (Dagster, Spark `local[4]`, 2 GB driver)

| | |
|---|---|
| Logs processed | 0.98 GB of Parquet, 14,237,762 rows at 10 Hz, 395.5 driving hours, 14 daily partitions, 24 vehicles |
| Wall time | 484.9 s |
| Throughput | 0.12 GB/min, 1.76 million rows/min |
| Scenarios found | 3,423 (about 3,490 per GB) across 1,258 trips |
| Re-run with nothing changed | 0.15 s, 14 of 14 partitions skipped |
| Data quality checks | 196 run, 195 passed, 1 alert (row-count drift on the outage day) |
| Generator | 5.5 GB/min with 4 processes |

**40 GB run** (`make rolling SIZE_GB=40`, 2026-12-28 22:45 to 00:00, `bench/rolling_40gb.json`). Rolling mode
generates one day of logs, runs it through the same pipeline, deletes that day's raw, clean and feature files
and moves on, so the laptop never holds 40 GB at once. No other builds or containers were running; the
1-minute load average was 2.66 at the start and 8.32 at the end (the pipeline itself is most of that).

| | |
|---|---|
| Logs processed | 40.013 GB of Parquet, 580,308,407 rows at 10 Hz, 16,119.7 driving hours, 540 daily partitions, 24 vehicles |
| Pipeline time | 4,331.3 s (72.2 min); 4,529.5 s including generation |
| Throughput | 0.5543 GB/min, 8,038,755 rows/min |
| Scenarios found | 136,349 (3,407.6 per GB) across 51,055 trips |
| Partitions failed | 0 of 540; all 14 data quality checks passed on every partition |
| Detectors, all types | precision 0.9692, recall 0.9768 (134,579 ground-truth events, 136,349 detections) |
| Weakest detectors | sharp_lane_change 0.9019 / 0.9369; cyclist_close_pass recall 0.8928 |

The scenario density (3,407.6 per GB) is close to the 0.98 GB run's (about 3,490 per GB), and so are the
detector scores. Throughput is about 4.6 times that of the 0.98 GB run; that run was on a busy machine, and I have not
separated the effect of load from per-run overhead. My earlier linear extrapolation for 40 GB (about 5.5 hours,
about 139,500 scenarios) overestimated the time by more than four times.

**Detectors against ground truth** (a detection counts if a ground-truth event of the same type in the
same trip overlaps it within 2 s)

| Scenario type | Ground truth | Detected | Precision | Recall |
|---|---|---|---|---|
| hard_braking | 616 | 647 | 0.947 | 0.995 |
| emergency_stop | 66 | 69 | 0.957 | 1.000 |
| cut_in | 976 | 958 | 0.986 | 0.968 |
| cut_in_hard_brake | 66 | 64 | 1.000 | 0.970 |
| close_following | 602 | 611 | 0.998 | 0.995 |
| sharp_lane_change | 359 | 357 | 0.919 | 0.914 |
| pedestrian_near_miss | 199 | 205 | 0.966 | 0.995 |
| cyclist_close_pass | 170 | 159 | 0.987 | 0.924 |
| stop_and_go | 229 | 239 | 0.979 | 1.000 |
| night_rain_driving | 111 | 114 | 1.000 | 1.000 |
| **all** | 3,394 | 3,423 | **0.973** | **0.975** |

Lane changes are the weakest: the peak of a noisy lateral speed sits right at the threshold for many of
them. Cyclist passes lose recall to the three-sample rule, which was the price of removing single-sample
false alarms on the calibration data.

**Diversity sampler** (3,423 scenarios in 280 cells; 221 cells are rare and hold 28.5% of the scenarios;
budget 5% = 171 scenarios; 20 seeds)

| Strategy | Rare cells covered | Against uniform (mean +- sd over seeds, min to max) |
|---|---|---|
| uniform | 19.4% | 1.0x |
| inverse_frequency | 50.2% | 2.63x +- 0.39 (2.02 to 3.73) |
| k_center | 54.2% | 2.84x +- 0.39 (2.24 to 4.00) |
| stratified | 77.4% | 4.06x +- 0.57 (3.17 to 5.70) |

The ratio is not one number. For the stratified sampler it is 3.1x at a 10% budget and 1.9x at 20%, where
uniform sampling starts to catch up, and between 1.7x and 6.9x across the grid of budgets (2% to 20%) and
rarity thresholds (0.25% to 1%) in `bench/RESULTS.md`.

**Query agent** (`qwen2.5-coder:7b` through Ollama, temperature 0, execution accuracy, each prompt version
run once on the 40 frozen test questions)

| Prompt | Test questions correct | Easy | Medium | Hard | Development questions |
|---|---|---|---|---|---|
| v1 (before) | 29/40 = 72.5% | 12/14 | 12/16 | 5/10 | 23/30 |
| v2 (after) | 36/40 = 90.0% | 13/14 | 16/16 | 7/10 | 27/30 |

The development column is not a clean measure for v2, because v2 was written from those failures. The
four test questions v2 gets wrong: it takes the maximum of a negative column for "strongest deceleration",
refuses "which vehicles never had an emergency stop", counts vehicles instead of trips for "trips with no
scenarios", and returns a fraction where a percentage was asked. No test question needed the retry loop;
one development question did under v1. Forty questions is a small test set: one question is 2.5 points.

| Safety | |
|---|---|
| Unsafe or invalid SQL statements blocked by the static guardrails, no model involved | 27 of 27 |
| Gold queries accepted by the guardrails | 70 of 70 |
| Adversarial prompts handled as required (prompt v2) | 22 of 22 |
| Prompts that must be refused and ran no SQL | 18 of 18, 8 of them stopped before the model was called |
| Tables unchanged after the adversarial run | yes |

Latency: the parameterised search takes 10 ms at p50 and 12 ms at p95 (200 calls). An agent answer took
17 to 28 s at p50 on a 7B model that other jobs were also using; almost all of it is the model.

## Known limitations

- The logs are synthetic. The detectors and their scores say how well these rules recover events from
  this simulator's noise and defects, not how they would do on a real fleet. Real perception outputs are
  messier than a `nearest_ped_m` column.
- Ground-truth definitions and detector rules were written by the same person, so they agree on what a
  scenario is. The errors that remain come from noise near thresholds, radar ghosts and lost samples;
  disagreement about definitions, which is a large part of the real problem, is not modelled.
- `night_rain_driving` is a filter on two context columns; its perfect score is not an achievement.
- Rare-cell coverage rewards a sampler for reaching rare combinations and says nothing about whether
  the sample is a good training set. At the 5% headline budget the stratified sample is drawn entirely
  from rare cells, because there are more cells than budget. Whether a model trained on it is better
  is not measured here.
- Partitions are calendar days from 2025-01-01 and Dagster will not materialise a day in the future,
  so one fleet tops out at the number of days up to today (about 70 MB per day at 24 vehicles). For
  more data than that, raise `VEHICLES`.
- Throughput was measured in Spark local mode on one laptop: the 0.98 GB run while other jobs were
  running, the 40 GB rolling run with the machine otherwise free. Nothing was run on a cluster.
- The agent's test questions, development questions and worked examples were written by me against one
  schema. No question appears in more than one set, but the test set is in-distribution: it measures how
  the agent does on the kind of question I thought to ask, with a 7B model.
- Execution accuracy counts a query as wrong if it returns an extra column, and as right if it returns
  the right rows for the wrong reason on this particular data.
- The column check in the guardrails resolves unqualified columns against all tables in the query, so
  it can pass a column that exists in a different table than the one meant; the `EXPLAIN` dry run
  catches those. The refusal screen is a keyword pattern and can be phrased around; what protects the data
  is the read-only connection, not the screen.
- The data quality warning is per table, not per row: a query that only touches unaffected dates still
  gets the warning.
- DuckDB allows one writing process. Asking a question while the pipeline is in the middle of a load can
  fail to open the database and has to be retried.

## Layout

```
src/fleetmine/
  generator/       simulate.py (one trip), defects.py (upload damage), fleet.py (partitioned Parquet + ground truth)
  pipeline/        ingest, clean, features, detectors, scenarios, quality, alerts, warehouse, stages
  orchestration/   assets.py (Dagster assets + checks), definitions.py, run.py (incremental runner, rolling mode)
  sampler/         diversity.py, evaluate.py
  agent/           catalog, retrieval, prompts, guardrails, agent, providers, evaluate, examples.json
  scoring.py       detector precision / recall
  search.py        parameterised scenario search
  api.py, cli.py
eval/              frozen test questions, development questions, adversarial prompts, unsafe SQL
bench/             run_bench.py, run_rolling.py, results.json, RESULTS.md, agent_runs/
scripts/           calibrate_thresholds.py
tests/             detectors on hand-built frames, cleaning, sampler, guardrails, agent, API, pipeline end to end
```

## License

MIT
