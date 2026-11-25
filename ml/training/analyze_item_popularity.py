
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    count,
    desc,
    col,
    avg,
    max as spark_max
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "als_filtered" / "train"
MODEL_PATH = PROJECT_ROOT / "models" / "als_model"


def main():

    spark = (
        SparkSession.builder
        .appName("Analyze-Item-Popularity")
        .master("local[2]")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    try:

        print("\n===== ANALYSE DE LA POPULARITE DES PRODUITS =====")

        train = spark.read.parquet(str(TRAIN_PATH))

        item_popularity = (
            train.groupBy("item_id")
            .agg(
                count("*").alias("interaction_count"),
                avg("rating").alias("average_rating")
            )
            .orderBy(desc("interaction_count"))
        )

        print("\n===== TOP 20 DES PRODUITS POPULAIRES =====")

        item_popularity.show(20, truncate=False)

        print("\n===== STATISTIQUES DE POPULARITE =====")

        item_popularity.select(
            "interaction_count"
        ).describe().show()

        print("\n===== NOMBRE DE PRODUITS PAR NIVEAU =====")

        total_items = item_popularity.count()

        print("Nombre total de produits :", total_items)

        print(
            "Produits avec une seule interaction :",
            item_popularity.filter(
                col("interaction_count") == 1
            ).count()
        )

        print(
            "Produits avec plus de 10 interactions :",
            item_popularity.filter(
                col("interaction_count") > 10
            ).count()
        )

        print(
            "Produits avec plus de 100 interactions :",
            item_popularity.filter(
                col("interaction_count") > 100
            ).count()
        )

        print(
            "Nombre maximal d'interactions pour un produit :",
            item_popularity.agg(
                spark_max("interaction_count")
            ).first()[0]
        )

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
