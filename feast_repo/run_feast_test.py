from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from feast import FeatureStore
from feature_definitions import visitor, visitor_activity

repo_path = Path(__file__).resolve().parent
data_dir = repo_path / "data"
data_dir.mkdir(exist_ok=True)

now = datetime.now(timezone.utc).replace(tzinfo=None)

df = pd.DataFrame([
    {
        "event_timestamp": now,
        "visitor_id": 1001,
        "view_count_30d": 12,
        "unique_items_30d": 8,
    },
    {
        "event_timestamp": now,
        "visitor_id": 1002,
        "view_count_30d": 4,
        "unique_items_30d": 3,
    },
])

df.to_parquet(data_dir / "visitor_features.parquet", index=False)

store = FeatureStore(repo_path=str(repo_path))

store.apply([visitor, visitor_activity])
print("APPLY_OK")

store.materialize(
    start_date=now - timedelta(days=1),
    end_date=now + timedelta(minutes=1),
)
print("MATERIALIZE_OK")

result = store.get_online_features(
    features=[
        "visitor_activity:view_count_30d",
        "visitor_activity:unique_items_30d",
    ],
    entity_rows=[
        {"visitor_id": 1001},
        {"visitor_id": 1002},
    ],
)

print("ONLINE_READ:")
print(result.to_dict())
