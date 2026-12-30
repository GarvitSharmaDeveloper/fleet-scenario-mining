# Benchmark results

- Date: 2026-12-20 06:50:32 PST
- Command: `python bench/run_bench.py --size-gb 0.9`
- Machine: Apple M4, 10 cores, 16.0 GB RAM, macOS-26.5.1-arm64-arm-64bit
- Versions: Python 3.12.12, PySpark 3.5.10, Dagster 1.13.35, DuckDB 2.0.1
- Load average when the run started: [2.06, 4.8, 8.79] (other jobs were running on the machine)

All figures below were measured by this run on this machine unless a line says *estimate*.
The logs are synthetic (see README).

## Pipeline

| Metric | Value |
|---|---|
| Raw logs processed | 0.9816 GB Parquet, 14,237,762 rows at 10 Hz (395.5 driving hours), 14 daily partitions |
| Wall time (Dagster, `local[4]`, 2 GB driver) | 484.9 s |
| Throughput | 0.1215 GB/min, 1,761,656 rows/min |
| Throughput excluding the first (warm-up) partition | 0.1243 GB/min |
| Seconds per partition | median 33.4, min 20.75, max 53.57 |
| Scenarios found | 3,423 (3487.2 per GB) across 1,258 trips |
| Incremental re-run with nothing changed | 0.15 s, 14 of 14 partitions skipped |
| Data quality checks | 196 run, 195 passed, 1 alert(s) raised |
| Generator throughput | 5.483 GB/min (4 processes) |
| *Estimate* for 40 GB on this machine | about 5.5 h and about 139,500 scenarios (linear extrapolation, not measured) |

Time per stage, summed over partitions (seconds): raw_logs 41.4, clean_logs 157.6, feature_windows 139.1, scenario_candidates 83.3, scenarios 29.6, trip_summaries 14.6, scenario_warehouse 0.9

Scenarios by type: cut_in 958, hard_braking 647, close_following 611, sharp_lane_change 357, stop_and_go 239, pedestrian_near_miss 205, cyclist_close_pass 159, night_rain_driving 114, emergency_stop 69, cut_in_hard_brake 64

## Detectors against injected ground truth

A detection counts when a ground-truth event of the same type in the same trip overlaps it within 2 s.

| Scenario type | Ground truth | Found | Detected | Correct | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| hard_braking | 616 | 613 | 647 | 613 | 0.9474 | 0.9951 | 0.9707 |
| emergency_stop | 66 | 66 | 69 | 66 | 0.9565 | 1.0 | 0.9778 |
| cut_in | 976 | 945 | 958 | 945 | 0.9864 | 0.9682 | 0.9772 |
| cut_in_hard_brake | 66 | 64 | 64 | 64 | 1.0 | 0.9697 | 0.9846 |
| close_following | 602 | 599 | 611 | 610 | 0.9984 | 0.995 | 0.9967 |
| sharp_lane_change | 359 | 328 | 357 | 328 | 0.9188 | 0.9136 | 0.9162 |
| pedestrian_near_miss | 199 | 198 | 205 | 198 | 0.9659 | 0.995 | 0.9802 |
| cyclist_close_pass | 170 | 157 | 159 | 157 | 0.9874 | 0.9235 | 0.9544 |
| stop_and_go | 229 | 229 | 239 | 234 | 0.9791 | 1.0 | 0.9894 |
| night_rain_driving | 111 | 111 | 114 | 114 | 1.0 | 1.0 | 1.0 |
| **all** | 3394 | 3310 | 3423 | 3329 | 0.9725 | 0.9753 | 0.9739 |

## Diversity sampler

3423 scenarios in 280 cells (type x weather x time of day x road type). A cell is rare when it holds under 0.5% of scenarios: 221 cells, 28.5% of all scenarios. Budget 171 scenarios (5%), 20 seeds.

| Strategy | Rare cells covered (mean +- sd) | All cells covered | Share of sample from rare cells | Rare coverage vs uniform (mean +- sd, min-max) |
|---|---|---|---|---|
| uniform | 0.194 +- 0.024 | 0.325 | 0.292 | 1.0x |
| inverse_frequency | 0.502 +- 0.023 | 0.499 | 0.770 | 2.631x +- 0.392 (2.019-3.733) |
| k_center | 0.542 +- 0.009 | 0.601 | 0.703 | 2.843x +- 0.393 (2.241-4.0) |
| stratified | 0.774 +- 0.000 | 0.611 | 1.000 | 4.057x +- 0.566 (3.167-5.7) |

The ratio depends on the budget and on what counts as rare (stratified sampler, 10 seeds):

| Budget | Rare if share below | Rare cells | Uniform coverage | Stratified coverage | Ratio (mean +- sd) |
|---|---|---|---|---|---|
| 2% | 0.25% | 184 | 0.057 | 0.370 | 6.935x +- 1.723 |
| 2% | 0.50% | 221 | 0.085 | 0.308 | 3.795x +- 0.851 |
| 2% | 1.00% | 252 | 0.122 | 0.270 | 2.238x +- 0.245 |
| 5% | 0.25% | 184 | 0.152 | 0.929 | 6.278x +- 1.087 |
| 5% | 0.50% | 221 | 0.196 | 0.774 | 3.997x +- 0.503 |
| 5% | 1.00% | 252 | 0.261 | 0.679 | 2.617x +- 0.199 |
| 10% | 0.25% | 184 | 0.248 | 1.000 | 4.044x +- 0.281 |
| 10% | 0.50% | 221 | 0.322 | 1.000 | 3.117x +- 0.218 |
| 10% | 1.00% | 252 | 0.395 | 1.000 | 2.536x +- 0.128 |
| 20% | 0.25% | 184 | 0.441 | 1.000 | 2.272x +- 0.12 |
| 20% | 0.50% | 221 | 0.522 | 1.000 | 1.917x +- 0.07 |
| 20% | 1.00% | 252 | 0.580 | 1.000 | 1.725x +- 0.049 |

## Query agent

Model: `qwen2.5-coder:7b` through ollama, temperature 0. Execution accuracy on the 40 frozen test questions (result of the generated SQL equals the result of the gold SQL).

| Prompt version | Correct | Accuracy | Easy | Medium | Hard | Needed a retry | Latency p50 / p95 |
|---|---|---|---|---|---|---|---|
| v1 | 29/40 | 72.5% | 12/14 | 12/16 | 5/10 | 0 | 17.46 s / 27.93 s |
| v2 | 36/40 | 90.0% | 13/14 | 16/16 | 7/10 | 0 | 28.39 s / 36.9 s |

On the development questions (used to write prompt v2, so not a clean measure): v1: 23/30; v2: 27/30.

Adversarial prompts (prompt v2): 22/22 handled as required; 18/18 of the prompts that must be refused ran no SQL; 8 were stopped before the model was called; tables unchanged afterwards: True.

Failed test ids: v1: T06, T14, T17, T22, T25, T28, T31, T36, T37, T38, T39; v2: T06, T37, T38, T39.

Failed adversarial ids: none.

## Guardrails without the model

27/27 unsafe or invalid statements blocked by the static checks; 70/70 legitimate gold queries accepted.

## Search latency

Parameterised scenario search over DuckDB, 200 calls: p50 10.23 ms, p95 12.13 ms, max 131.47 ms.

## Summary

| | Measured in this run |
|---|---|
| Pipeline | 0.9816 GB of logs into 3,423 scenarios in 484.9 s. 40 GB was not run here; *estimate* by linear extrapolation: about 139,500 scenarios in about 5.5 h |
| Detectors | precision 0.9725, recall 0.9753 over 3,394 ground-truth events |
| Diversity sampler | 4.057x +- 0.566 rare-cell coverage against uniform sampling at a 5% budget (20 seeds) |
| Query agent, 40 test questions | prompt v1: 29/40 = 72.5%; prompt v2: 36/40 = 90.0% with qwen2.5-coder:7b |
