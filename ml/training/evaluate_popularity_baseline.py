
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    count,
    collect_set,
    size,
    array_intersect,
    sum as spark_sum,
    row_number
)
from pyspark.sql.window import Window
from pyspark.storagelevel import StorageLevel


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "als_filtered" / "train"
TEST_PATH = PROJECT_ROOT / "data" / "processed" / "als_filtered" / "test"

K = 10
CANDIDATE_K = 30


def main():

    spark = (
        SparkSession.builder
        .appName("Popularity-Baseline-Fair-Evaluation")
        .master("local[2]")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    try:

        print("\n===== CHARGEMENT DES DONNEES =====")

        train = spark.read.parquet(str(TRAIN_PATH))
        test = spark.read.parquet(str(TEST_PATH))

        # Produits connus du modele
        train_items = train.select("item_id").distinct()

        # Historique des utilisateurs
        seen_pairs = train.select(
            "user_id", "item_id"
        ).dropDuplicates()

        # ====================================================
        # 1. CALCUL DE LA POPULARITE
        # ====================================================

        print("\n===== CALCUL DE LA POPULARITE =====")

        popular_items = (
            train.groupBy("item_id")
            .agg(count("*").alias("popularity"))
            .orderBy(
                col("popularity").desc(),
                col("item_id")
            )
            .limit(CANDIDATE_K)
        )

        popular_items.show(CANDIDATE_K)

        # ====================================================
        # 2. GENERATION DES RECOMMANDATIONS
        # ====================================================

        print("\n===== GENERATION DES RECOMMANDATIONS =====")

        test_users = test.select("user_id").distinct()

        candidates = (
            test_users.crossJoin(popular_items)
        )

        # Exclure les produits deja vus
        unseen_candidates = candidates.join(
            seen_pairs,
            on=["user_id", "item_id"],
            how="left_anti"
        )

        window = Window.partitionBy("user_id").orderBy(
            col("popularity").desc(),
            col("item_id")
        )

        recommendations = (
            unseen_candidates
            .withColumn(
                "position",
                row_number().over(window)
            )
            .filter(col("position") <= K)
            .select("user_id", "item_id")
            .persist(StorageLevel.MEMORY_AND_DISK)
        )

        print(
            "Nombre de recommandations :",
            recommendations.count()
        )

        # ====================================================
        # 3. PREPARATION DU TEST
        # ====================================================

        print("\n===== PREPARATION DU TEST =====")

        relevant_items = (
            test
            .join(train_items, "item_id", "inner")
            .groupBy("user_id")
            .agg(
                collect_set("item_id").alias("relevant_items")
            )
        )

        predicted_items = (
            recommendations
            .groupBy("user_id")
            .agg(
                collect_set("item_id").alias("predicted_items")
            )
        )

        evaluation = relevant_items.join(
            predicted_items,
            on="user_id",
            how="inner"
        )

        evaluation = evaluation.withColumn(
            "hits",
            size(
                array_intersect(
                    col("predicted_items"),
                    col("relevant_items")
                )
            )
        )

        evaluation = evaluation.withColumn(
            "precision",
            col("hits") / K
        )

        evaluation = evaluation.withColumn(
            "recall",
            col("hits") / size(col("relevant_items"))
        )

        # ====================================================
        # 4. CALCUL DES METRIQUES
        # ====================================================

        print("\n===== RESULTATS POPULARITY BASELINE =====")

        metrics = evaluation.agg(
            spark_sum("precision").alias("precision_sum"),
            spark_sum("recall").alias("recall_sum"),
            count("*").alias("evaluated_users")
        ).first()

        users = metrics["evaluated_users"]

        precision = (
            metrics["precision_sum"] / users
            if users > 0 else 0
        )

        recall = (
            metrics["recall_sum"] / users
            if users > 0 else 0
        )

        print(f"Precision@{K} : {precision:.4f}")
        print(f"Recall@{K}    : {recall:.4f}")
        print("Utilisateurs evalues :", users)

        # ====================================================
        # 5. COUVERTURE DU CATALOGUE
        # ====================================================

        print("\n===== CATALOG COVERAGE =====")

        total_items = train_items.count()

        recommended_items = (
            recommendations
            .select("item_id")
            .distinct()
            .count()
        )

        coverage = (
            recommended_items / total_items
            if total_items > 0 else 0
        )

        print("Produits disponibles :", total_items)
        print("Produits recommandes :", recommended_items)
        print(f"Catalog Coverage : {coverage:.2%}")

        recommendations.unpersist()

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
