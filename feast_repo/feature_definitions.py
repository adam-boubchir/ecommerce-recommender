from datetime import timedelta

from feast import Entity, FeatureView, Field, FileSource
from feast.types import Int64
from feast.value_type import ValueType

visitor = Entity(
    name="visitor",
    join_keys=["visitor_id"],
    value_type=ValueType.INT64,
    description="Identifiant du visiteur RetailRocket"
)

visitor_source = FileSource(
    name="visitor_features_source",
    path="data/visitor_features_retailrocket.parquet",
    timestamp_field="event_timestamp"
)

visitor_activity = FeatureView(
    name="visitor_activity",
    entities=[visitor],
    ttl=timedelta(days=365),
    schema=[
        Field(name="view_count_30d", dtype=Int64),
        Field(name="unique_items_30d", dtype=Int64),
    ],
    source=visitor_source,
    online=True
)