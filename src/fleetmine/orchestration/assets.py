"""Dagster assets: one per pipeline stage, all partitioned by day.

    raw_logs -> clean_logs -> feature_windows -> scenario_candidates -> scenarios -> scenario_warehouse
                                            \\-> trip_summaries ---------------------/

Every asset declares its data quality checks as asset checks. A failed check
is stored in the warehouse (``dq_check_results``) and raises an alert; checks
of severity ERROR are blocking, so nothing downstream runs on bad data.
"""

# No "from __future__ import annotations" here: Dagster inspects the real
# type of the context and resource parameters.
import os

from dagster import (
    AssetCheckResult,
    AssetCheckSeverity,
    AssetCheckSpec,
    AssetExecutionContext,
    ConfigurableResource,
    DailyPartitionsDefinition,
    Failure,
    MaterializeResult,
    asset,
)

from fleetmine import config
from fleetmine.pipeline import alerts, quality, stages, warehouse
from fleetmine.pipeline.quality import CheckOutcome
from fleetmine.spark import get_spark

daily = DailyPartitionsDefinition(
    start_date=os.environ.get("FLEETMINE_START_DATE", "2025-01-01"),
    end_date=os.environ.get("FLEETMINE_END_DATE") or None,
)


class SparkResource(ConfigurableResource):
    master: str = config.SPARK_MASTER
    driver_memory: str = config.SPARK_DRIVER_MEMORY

    def session(self):
        return get_spark(self.master, self.driver_memory)


def _specs(asset_name: str, checks: dict[str, bool]) -> list[AssetCheckSpec]:
    """checks maps check name -> blocking."""
    return [AssetCheckSpec(name, asset=asset_name, blocking=blocking) for name, blocking in checks.items()]


def _result(context: AssetExecutionContext, profile: dict, outcomes: list[CheckOutcome]) -> MaterializeResult:
    """Persist the outcomes, alert on failures and hand them to Dagster."""
    p = config.paths()
    warehouse.record_checks(p, outcomes)
    results = []
    for o in outcomes:
        if not o.passed:
            alerts.send_alert(p, o)
            context.log.warning(f"data quality check {o.asset}.{o.name} failed: {o.detail}")
        results.append(AssetCheckResult(
            check_name=o.name, passed=o.passed, description=o.detail,
            severity=AssetCheckSeverity.ERROR if o.severity == quality.ERROR else AssetCheckSeverity.WARN,
            metadata={k: v for k, v in o.metrics.items() if isinstance(v, (int, float, str))},
        ))
    metadata = {k: v for k, v in profile.items() if isinstance(v, (int, float, str))}
    return MaterializeResult(metadata=metadata, check_results=results)


RAW_CHECKS = {"schema": True, "null_rates": False, "value_ranges": False, "row_count_drift": False}
CLEAN_CHECKS = {"no_duplicate_ticks": True, "values_in_range": True, "null_rates": False}
SCENARIO_CHECKS = {"known_scenario_types": True, "required_not_null": True, "valid_durations": True, "scenario_rate_drift": False}


@asset(partitions_def=daily, group_name="ingest", check_specs=_specs("raw_logs", RAW_CHECKS))
def raw_logs(context: AssetExecutionContext, spark: SparkResource) -> MaterializeResult:
    """Validate the schema of one day of raw 10 Hz logs and profile it."""
    p, date = config.paths(), context.partition_key
    try:
        profile, outcomes = stages.ingest_raw(spark.session(), p, date)
    except stages.SchemaMismatch as exc:
        outcome = exc.args[1]
        warehouse.record_checks(p, [outcome])
        alerts.send_alert(p, outcome)
        raise Failure(description=f"raw logs for {date} do not match the schema: {exc.args[0]}") from exc
    return _result(context, profile, outcomes)


@asset(partitions_def=daily, group_name="transform", deps=[raw_logs], check_specs=_specs("clean_logs", CLEAN_CHECKS))
def clean_logs(context: AssetExecutionContext, spark: SparkResource) -> MaterializeResult:
    """Deduplicate, range-check and resample onto an exact 10 Hz grid."""
    return _result(context, *stages.clean_logs(spark.session(), config.paths(), context.partition_key))


@asset(partitions_def=daily, group_name="transform", deps=[clean_logs],
       check_specs=_specs("feature_windows", {"not_empty": False}))
def feature_windows(context: AssetExecutionContext, spark: SparkResource) -> MaterializeResult:
    """Rolling features at 10 Hz aggregated into one row per trip-second."""
    return _result(context, *stages.feature_windows(spark.session(), config.paths(), context.partition_key))


@asset(partitions_def=daily, group_name="mining", deps=[feature_windows])
def scenario_candidates(context: AssetExecutionContext, spark: SparkResource) -> MaterializeResult:
    """Run every detector and merge compound events."""
    return _result(context, *stages.scenario_candidates(spark.session(), config.paths(), context.partition_key))


@asset(partitions_def=daily, group_name="mining", deps=[scenario_candidates, feature_windows],
       check_specs=_specs("scenarios", SCENARIO_CHECKS))
def scenarios(context: AssetExecutionContext, spark: SparkResource) -> MaterializeResult:
    """Scenario table: attributes, severity and tags for each detected event."""
    return _result(context, *stages.build_scenarios(spark.session(), config.paths(), context.partition_key))


@asset(partitions_def=daily, group_name="mining", deps=[feature_windows],
       check_specs=_specs("trip_summaries", {"not_empty": False}))
def trip_summaries(context: AssetExecutionContext, spark: SparkResource) -> MaterializeResult:
    """One row per trip: duration, distance, conditions."""
    return _result(context, *stages.trip_summaries(spark.session(), config.paths(), context.partition_key))


@asset(partitions_def=daily, group_name="serve", deps=[scenarios, trip_summaries],
       check_specs=_specs("scenario_warehouse", {"row_count_matches": True}))
def scenario_warehouse(context: AssetExecutionContext) -> MaterializeResult:
    """Load the day's scenarios and trips into DuckDB (delete + insert)."""
    return _result(context, *stages.load_warehouse(config.paths(), context.partition_key))


ALL_ASSETS = [raw_logs, clean_logs, feature_windows, scenario_candidates, scenarios, trip_summaries, scenario_warehouse]
