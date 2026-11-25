
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, min, max


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "user_item_scores.csv"


def main():
    spark = (
        SparkSession.builder
        .appName("EcommerceRecommender-DataValidation")
        .master("local[2]")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    print("Chargement des interactions avec Spark...")

    df = (
        spark.read
        .option("header", True)
        .option("inferSchema", True)
        .csv(str(DATA_PATH))
    )

    print("\nSchéma des données :")
    df.printSchema()

    print("\nNombre de lignes :")
    print(f"{df.count():,}")

    print("\nStatistiques des scores :")
    df.select(
        min("score").alias("score_min"),
        max("score").alias("score_max"),
    ).show()

    print("\nNombre de visiteurs uniques :")
    print(df.select("visitorid").distinct().count())

    print("\nNombre de produits uniques :")
    print(df.select("itemid").distinct().count())

    print("\nExemple de données :")
    df.show(10, truncate=False)

    spark.stop()
    print("\nValidation Spark terminée.")


if __name__ == "__main__":
    main()
