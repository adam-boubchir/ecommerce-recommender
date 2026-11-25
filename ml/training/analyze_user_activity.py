
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import count, col, when, avg

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "als_data"

spark = (
    SparkSession.builder
    .appName("Analyze-User-Activity")
    .master("local[2]")
    .config("spark.driver.memory", "2g")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

try:
    data = spark.read.parquet(str(INPUT_PATH))

    user_activity = (
        data.groupBy("user_id")
        .agg(count("*").alias("interaction_count"))
    )

    print("Nombre d'utilisateurs :", user_activity.count())

    print("\nRépartition des utilisateurs :")

    user_activity.select(
        when(col("interaction_count") == 1, "1 interaction")
        .when(col("interaction_count") == 2, "2 interactions")
        .when(col("interaction_count") <= 5, "3 à 5 interactions")
        .when(col("interaction_count") <= 10, "6 à 10 interactions")
        .otherwise("Plus de 10 interactions")
        .alias("category")
    ).groupBy("category").count().orderBy("category").show()

    print("\nMoyenne des interactions par utilisateur :")
    user_activity.select(
        avg("interaction_count").alias("average")
    ).show()

finally:
    spark.stop()
