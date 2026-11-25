
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import count, col


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "als_data"


spark = (
    SparkSession.builder
    .appName("Analyze-ALS-Filtering")
    .master("local[2]")
    .config("spark.driver.memory", "2g")
    .config("spark.sql.shuffle.partitions", "4")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

try:
    data = spark.read.parquet(str(INPUT_PATH))

    # Nombre d'interactions par utilisateur
    user_activity = (
        data.groupBy("user_id")
        .agg(count("*").alias("interaction_count"))
    )

    # Utilisateurs ayant au moins 2 interactions
    active_users = user_activity.filter(
        col("interaction_count") >= 2
    )

    # Conserver uniquement leurs interactions
    filtered_data = data.join(
        active_users.select("user_id"),
        on="user_id",
        how="inner"
    )

    print("\n===== COMPARAISON AVANT / APRES =====")

    print("Interactions initiales :", data.count())
    print("Utilisateurs initiaux :", user_activity.count())

    print("\nAprès filtrage :")

    print("Interactions conservées :", filtered_data.count())
    print("Utilisateurs conservés :",
          filtered_data.select("user_id").distinct().count())

    print("\nProduits conservés :",
          filtered_data.select("item_id").distinct().count())

finally:
    spark.stop()
