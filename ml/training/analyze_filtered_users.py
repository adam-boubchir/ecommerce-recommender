
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import count, col, when


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "als_filtered" / "train"

spark = (
    SparkSession.builder
    .appName("Analyze-Filtered-Users")
    .master("local[2]")
    .config("spark.driver.memory", "2g")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

try:
    train = spark.read.parquet(str(TRAIN_PATH))

    activity = (
        train.groupBy("user_id")
        .agg(count("*").alias("interactions"))
    )

    print("\n===== ACTIVITE DES UTILISATEURS =====")

    activity.select(
        when(col("interactions") == 1, "1 interaction")
        .when(col("interactions") <= 5, "2 à 5 interactions")
        .when(col("interactions") <= 10, "6 à 10 interactions")
        .when(col("interactions") <= 20, "11 à 20 interactions")
        .otherwise("Plus de 20 interactions")
        .alias("category")
    ).groupBy("category").count().show()

    print("\n===== STATISTIQUES =====")

    activity.describe("interactions").show()

finally:
    spark.stop()
