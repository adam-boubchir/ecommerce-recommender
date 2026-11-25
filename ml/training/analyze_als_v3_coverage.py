
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    count,
    avg,
    max as spark_max,
    min as spark_min
)
from pyspark.ml.recommendation import ALSModel


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "als_filtered" / "train"
MODEL_PATH = PROJECT_ROOT / "models" / "als_model_v3"


spark = (
    SparkSession.builder
    .appName("Analyze-ALS-V3-Coverage")
    .master("local[2]")
    .config("spark.driver.memory", "2g")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

try:

    print("\n===== CHARGEMENT DU MODELE V3 =====")

    model = ALSModel.load(str(MODEL_PATH))

    train = spark.read.parquet(str(TRAIN_PATH))

    print("\n===== POPULARITE DES PRODUITS RECOMMANDES =====")

    users = train.select("user_id").distinct()

    recommendations = model.recommendForUserSubset(users, 10)

    recommended_items = (
        recommendations
        .selectExpr("explode(recommendations) AS recommendation")
        .select(
            col("recommendation.item_id").alias("item_id")
        )
    )

    popularity = (
        train.groupBy("item_id")
        .agg(count("*").alias("train_interactions"))
    )

    analysis = (
        recommended_items
        .join(popularity, "item_id", "inner")
        .groupBy("item_id")
        .agg(
            count("*").alias("recommendation_frequency"),
            avg("train_interactions").alias("train_popularity")
        )
    )

    analysis.orderBy(
        col("recommendation_frequency").desc()
    ).show(20, truncate=False)

    print("\n===== STATISTIQUES =====")

    analysis.agg(
        count("*").alias("recommended_products"),
        spark_min("recommendation_frequency").alias("min_frequency"),
        spark_max("recommendation_frequency").alias("max_frequency"),
        avg("recommendation_frequency").alias("avg_frequency")
    ).show()

finally:
    spark.stop()
