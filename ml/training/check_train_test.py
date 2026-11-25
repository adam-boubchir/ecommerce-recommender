
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "als_data"

spark = (
    SparkSession.builder
    .appName("Check-Train-Test")
    .master("local[2]")
    .config("spark.driver.memory", "2g")
    .config("spark.sql.shuffle.partitions", "4")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

try:
    data = spark.read.parquet(str(INPUT_PATH))

    train, test = data.randomSplit([0.8, 0.2], seed=42)

    train_users = train.select("user_id").distinct()
    test_users = test.select("user_id").distinct()

    train_items = train.select("item_id").distinct()
    test_items = test.select("item_id").distinct()

    users_test_only = test_users.join(
        train_users,
        "user_id",
        "left_anti"
    ).count()

    items_test_only = test_items.join(
        train_items,
        "item_id",
        "left_anti"
    ).count()

    print("Nombre d'utilisateurs dans le test :", test_users.count())
    print("Utilisateurs absents du train :", users_test_only)

    print("\nNombre de produits dans le test :", test_items.count())
    print("Produits absents du train :", items_test_only)

finally:
    spark.stop()
