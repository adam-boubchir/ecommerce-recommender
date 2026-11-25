
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import countDistinct, count, min, max


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "als_filtered" / "train"
TEST_PATH = PROJECT_ROOT / "data" / "processed" / "als_filtered" / "test"


spark = (
    SparkSession.builder
    .appName("Inspect-ALS-Filtered-Data")
    .master("local[2]")
    .config("spark.driver.memory", "2g")
    .config("spark.sql.shuffle.partitions", "4")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

try:
    train = spark.read.parquet(str(TRAIN_PATH))
    test = spark.read.parquet(str(TEST_PATH))

    for name, df in [("TRAIN", train), ("TEST", test)]:

        print(f"\n===== {name} =====")

        stats = df.agg(
            count("*").alias("interactions"),
            countDistinct("user_id").alias("users"),
            countDistinct("item_id").alias("items"),
            min("rating").alias("min_rating"),
            max("rating").alias("max_rating")
        ).first()

        print("Interactions :", stats["interactions"])
        print("Users        :", stats["users"])
        print("Products     :", stats["items"])
        print("Min rating   :", stats["min_rating"])
        print("Max rating   :", stats["max_rating"])

finally:
    spark.stop()
