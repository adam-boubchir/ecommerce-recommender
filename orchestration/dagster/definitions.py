from dagster import Definitions

from orchestration.dagster.assets.system_checks import (
    source_data_status,
    als_model_status,
    recommendations_status,
    redis_status,
)

from orchestration.dagster.assets.spark_pipeline import (
    retailrocket_spark_silver,
)

from orchestration.dagster.assets.hudi_pipeline import (
    retailrocket_hudi,
)

defs = Definitions(
    assets=[
        source_data_status,
        retailrocket_spark_silver,
        retailrocket_hudi,
        als_model_status,
        recommendations_status,
        redis_status,
    ]
)
