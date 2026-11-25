
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import col


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "user_item_scores.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "als_data"


def main():
    spark = (
        SparkSession.builder
        .appName("EcommerceRecommender-ALS-Preparation")
        .master("local[2]")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    print("Chargement des interactions...")

    df = (
        spark.read
        .option("header", True)
        .option("inferSchema", True)
        .csv(str(INPUT_PATH))
    )

    print("Conversion des identifiants...")

    als_data = df.select(
        col("visitorid").cast("integer").alias("user_id"),
        col("itemid").cast("integer").alias("item_id"),
        col("score").cast("float").alias("rating"),
    )

    print("\nSchéma final :")
    als_data.printSchema()

    print("\nExemple de données :")
    als_data.show(10)

    print("\nNombre d'interactions :", als_data.count())

    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

    als_data.write.mode("overwrite").parquet(str(OUTPUT_PATH))

    print(f"\nDonnées préparées : {OUTPUT_PATH}")

    spark.stop()


if __name__ == "__main__":
    main()
