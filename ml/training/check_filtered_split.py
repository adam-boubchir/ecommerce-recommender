
from pathlib import Path

from pyspark.sql import SparkSession


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "als_filtered" / "train"
TEST_PATH = PROJECT_ROOT / "data" / "processed" / "als_filtered" / "test"


spark = (
    SparkSession.builder
    .appName("Check-Filtered-Split")
    .master("local[2]")
    .config("spark.driver.memory", "2g")
    .config("spark.sql.shuffle.partitions", "4")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

try:
    train = spark.read.parquet(str(TRAIN_PATH))
    test = spark.read.parquet(str(TEST_PATH))

    train_users = train.select("user_id").distinct()
    test_users = test.select("user_id").distinct()

    train_items = train.select("item_id").distinct()
    test_items = test.select("item_id").distinct()

    unknown_users = (
        test_users.join(train_users, "user_id", "left_anti").count()
    )

    unknown_items = (
        test_items.join(train_items, "item_id", "left_anti").count()
    )

    print("\n===== VERIFICATION TRAIN / TEST =====")

    print("Utilisateurs inconnus dans Train :", unknown_users)
    print("Produits inconnus dans Train :", unknown_items)

finally:
    spark.stop()
