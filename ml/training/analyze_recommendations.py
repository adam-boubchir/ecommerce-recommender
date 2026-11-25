
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    explode,
    count,
    desc
)
from pyspark.ml.recommendation import ALSModel


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "als_filtered" / "train"
MODEL_PATH = PROJECT_ROOT / "models" / "als_model"


def main():

    spark = (
        SparkSession.builder
        .appName("Analyze-ALS-Recommendations")
        .master("local[2]")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    try:

        print("\n===== CHARGEMENT DU MODELE =====")

        model = ALSModel.load(str(MODEL_PATH))
        train = spark.read.parquet(str(TRAIN_PATH))

        users = train.select("user_id").distinct()

        print("Nombre d'utilisateurs :", users.count())

        print("\n===== GENERATION DES RECOMMANDATIONS =====")

        recommendations = model.recommendForUserSubset(users, 10)

        recommendations = recommendations.select(
            "user_id",
            explode("recommendations").alias("recommendation")
        ).select(
            "user_id",
            col("recommendation.item_id").alias("item_id"),
            col("recommendation.rating").alias("predicted_score")
        )

        print("Nombre total de recommandations :",
              recommendations.count())

        print("\n===== PRODUITS LES PLUS RECOMMANDES =====")

        popular_recommendations = (
            recommendations
            .groupBy("item_id")
            .agg(count("*").alias("recommendation_count"))
            .orderBy(desc("recommendation_count"))
        )

        popular_recommendations.show(20, truncate=False)

        print("\n===== DISTRIBUTION DES SCORES =====")

        recommendations.select(
            "predicted_score"
        ).describe().show()

        print("\n===== NOMBRE DE PRODUITS DISTINCTS =====")

        print(
            "Produits recommandés :",
            recommendations.select("item_id").distinct().count()
        )

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
