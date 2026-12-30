"""Entry point for ``dagster dev -m fleetmine.orchestration.definitions``."""

from dagster import Definitions, define_asset_job

from fleetmine.orchestration.assets import ALL_ASSETS, SparkResource, daily

daily_job = define_asset_job("scenario_mining_daily", selection="*", partitions_def=daily)

defs = Definitions(assets=ALL_ASSETS, jobs=[daily_job], resources={"spark": SparkResource()})
