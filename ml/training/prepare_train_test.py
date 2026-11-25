
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    count,
    rand,
    row_number,
    floor,
    greatest,
    least
)
from pyspark.sql.window import Window


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "als_data"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "als_filtered"


def main():

    spark = (
        SparkSession.builder
        .appName("Prepare-ALS-Train-Test")
        .master("local[2]")
        .config("spark.driver.memory", "3g")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    try:
        data = spark.read.parquet(str(INPUT_PATH))

        # 1. Garder les utilisateurs ayant au moins 2 interactions
        activity = (
            data.groupBy("user_id")
            .agg(count("*").alias("interaction_count"))
        )

        active_users = activity.filter(
            col("interaction_count") >= 2
        )

        filtered = data.join(
            active_users.select("user_id"),
            on="user_id",
            how="inner"
        )

        # 2. Mélanger les interactions de chaque utilisateur
        window = Window.partitionBy("user_id").orderBy(rand(seed=42))

        ranked = (
            filtered
            .withColumn("row_number", row_number().over(window))
            .join(activity, on="user_id", how="inner")
        )

        # 3. Réserver environ 20 % des interactions au test
        ranked = ranked.withColumn(
            "test_size",
            least(
                greatest(floor(col("interaction_count") * 0.2), col("interaction_count") * 0 + 1),
                col("interaction_count") - 1
            )
        )

        # 4. Séparer Train et Test
        train = ranked.filter(
            col("row_number") <= col("interaction_count") - col("test_size")
        ).select("user_id", "item_id", "rating")

        test = ranked.filter(
            col("row_number") > col("interaction_count") - col("test_size")
        ).select("user_id", "item_id", "rating")

        # 5. Vérifier les résultats
        print("\n===== RESULTATS DU SPLIT =====")

        print("Interactions train :", train.count())
        print("Interactions test :", test.count())

        print(
            "Utilisateurs train :",
            train.select("user_id").distinct().count()
        )

        print(
            "Utilisateurs test :",
            test.select("user_id").distinct().count()
        )

        unknown_users = (
            test.select("user_id").distinct()
            .join(
                train.select("user_id").distinct(),
                on="user_id",
                how="left_anti"
            )
            .count()
        )

        unknown_items = (
            test.select("item_id").distinct()
            .join(
                train.select("item_id").distinct(),
                on="item_id",
                how="left_anti"
            )
            .count()
        )

        print("Utilisateurs test absents du train :", unknown_users)
        print("Produits test absents du train :", unknown_items)

        # 6. Sauvegarder les données
        train_path = OUTPUT_PATH / "train"
        test_path = OUTPUT_PATH / "test"

        train.write.mode("overwrite").parquet(str(train_path))
        test.write.mode("overwrite").parquet(str(test_path))

        print("\nTrain et Test sauvegardés avec succès.")

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
