"""The whole asset graph on a tiny dataset, through Dagster."""

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fleetmine.agent.agent import open_read_only
from fleetmine.orchestration import run as runner
from fleetmine.pipeline import warehouse
from fleetmine.scoring import score_detectors

pytestmark = pytest.mark.spark


def _count(p, sql):
    con = open_read_only(p.warehouse)
    try:
        return con.execute(sql).fetchone()[0]
    finally:
        con.close()


def test_every_partition_materialises_with_passing_checks(tiny_pipeline):
    report = tiny_pipeline["report"]
    assert [r["status"] for r in report] == ["ok", "ok", "ok"]
    assert all(r["checks"] == 14 and r["failed_checks"] == [] for r in report)


def test_each_stage_wrote_its_partition(tiny_pipeline):
    p = tiny_pipeline["paths"]
    for base in (p.clean, p.features, p.candidates, p.scenarios, p.trips):
        assert sorted(d.name for d in base.glob("date=*")) == ["date=2025-01-01", "date=2025-01-02", "date=2025-01-03"]
    profile = json.loads((p.meta / "clean_logs" / "date=2025-01-01.json").read_text())
    assert profile["duplicate_ticks"] == 0 and profile["out_of_range"] == 0 and profile["interpolated_rows"] > 0


def test_warehouse_is_loaded_and_consistent(tiny_pipeline):
    p = tiny_pipeline["paths"]
    assert _count(p, "SELECT count(*) FROM scenarios") > 0
    assert _count(p, "SELECT count(*) FROM scenarios") == _count(p, "SELECT count(DISTINCT scenario_id) FROM scenarios")
    assert _count(p, "SELECT count(*) FROM vehicles") == 4
    assert _count(p, "SELECT count(*) FROM trips") == _count(p, "SELECT count(DISTINCT trip_id) FROM trips")
    assert _count(p, "SELECT count(*) FROM scenarios s LEFT JOIN trips t USING (trip_id) WHERE t.trip_id IS NULL") == 0
    assert _count(p, "SELECT count(*) FROM scenarios WHERE end_ts < start_ts OR severity < 0 OR severity > 1") == 0
    assert _count(p, "SELECT count(*) FROM dq_check_results WHERE NOT passed") == 0


def test_detectors_find_most_injected_events(tiny_pipeline):
    scores = score_detectors(tiny_pipeline["paths"])
    overall = scores["overall"]
    assert overall["truth"] >= 10
    # a loose floor: this guards against a broken detector, the benchmark reports the real figures
    assert overall["recall"] >= 0.8 and overall["precision"] >= 0.8


def test_second_run_is_incremental_and_forced_rerun_is_idempotent(tiny_pipeline):
    p = tiny_pipeline["paths"]
    before = _count(p, "SELECT count(*) FROM scenarios")
    assert [r["status"] for r in runner.run_partitions()] == ["skipped"] * 3
    report = runner.run_partitions(["2025-01-02"], force=True)
    assert report[0]["status"] == "ok"
    assert _count(p, "SELECT count(*) FROM scenarios") == before


def test_new_raw_file_makes_only_that_partition_stale(tiny_pipeline):
    p = tiny_pipeline["paths"]
    part = p.partition(p.raw, "2025-01-03")
    first = sorted(part.glob("*.parquet"))[0]
    extra = part / "part-late-upload.parquet"
    extra.write_bytes(first.read_bytes())
    try:
        assert not runner.is_up_to_date(p, "2025-01-03")
        assert runner.is_up_to_date(p, "2025-01-01")
    finally:
        extra.unlink()
    assert runner.is_up_to_date(p, "2025-01-03")


def test_schema_mismatch_fails_the_partition_and_raises_an_alert(tiny_pipeline):
    p = tiny_pipeline["paths"]
    before = _count(p, "SELECT count(*) FROM scenarios")
    good = pq.read_table(sorted(p.partition(p.raw, "2025-01-01").glob("*.parquet"))[0])
    # a firmware change that starts sending speed as text
    bad = good.set_column(good.schema.get_field_index("speed_mps"), "speed_mps", good.column("speed_mps").cast(pa.string()))
    part = p.partition(p.raw, "2025-01-04")
    part.mkdir(parents=True)
    pq.write_table(bad, part / "part-V001.parquet")

    report = runner.run_partitions(["2025-01-04"])
    assert report[0]["status"] == "failed"
    assert _count(p, "SELECT count(*) FROM scenarios") == before          # nothing downstream ran
    assert not p.partition(p.clean, "2025-01-04").exists()
    alerts = [json.loads(line) for line in p.alerts.read_text().splitlines()]
    assert any(a["asset"] == "raw_logs" and a["name"] == "schema" and a["partition"] == "2025-01-04" for a in alerts)
    con = open_read_only(p.warehouse)
    failing = warehouse.failing_checks(con, {"scenarios"})
    con.close()
    assert [(f["asset"], f["check"], f["partition"]) for f in failing] == [("raw_logs", "schema", "2025-01-04")]


def test_prune_keeps_newest_clean_partitions(tiny_pipeline):
    p = tiny_pipeline["paths"]
    removed = runner.prune_clean(p, keep=1)
    assert removed == ["date=2025-01-01", "date=2025-01-02"]
    assert [d.name for d in p.clean.glob("date=*")] == ["date=2025-01-03"]


def test_dagster_definitions_load():
    from dagster import Definitions

    from fleetmine.orchestration.definitions import defs

    Definitions.validate_loadable(defs)
    assert len(defs.resolve_asset_graph().get_all_asset_keys()) == 7
