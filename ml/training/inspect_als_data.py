
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import min, max, countDistinct

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "als_data"

spark = (
    SparkSession.builder
    .appName("Inspect-ALS-Data")
    .master("local[2]")
    .config("spark.driver.memory", "2g")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

try:
    print("Chargement des données ALS...")

    df = spark.read.parquet(str(INPUT_PATH))

    print("\nNombre d'interactions :", df.count())

    print("\nNombre d'utilisateurs :",
          df.select("user_id").distinct().count())

    print("Nombre de produits :",
          df.select("item_id").distinct().count())

    print("\nStatistiques des identifiants :")

    df.select(
        min("user_id").alias("min_user"),
        max("user_id").alias("max_user"),
        min("item_id").alias("min_item"),
        max("item_id").alias("max_item"),
    ).show()

    print("\nStatistiques des scores :")

    df.select(
        min("rating").alias("min_rating"),
        max("rating").alias("max_rating"),
    ).show()

finally:
    spark.stop()
