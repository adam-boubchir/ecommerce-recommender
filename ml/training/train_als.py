
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    collect_set,
    explode,
    size,
    count,
    sum as spark_sum
)
from pyspark.ml.recommendation import ALS


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "als_filtered" / "train"
TEST_PATH = PROJECT_ROOT / "data" / "processed" / "als_filtered" / "test"
MODEL_PATH = PROJECT_ROOT / "models" / "als_model"

K = 10


def main():

    # ========================================================
    # 1. SPARK SESSION
    # ========================================================

    spark = (
        SparkSession.builder
        .appName("EcommerceRecommender-ALS-Training")
        .master("local[2]")
        .config("spark.driver.memory", "3g")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    try:

        # ====================================================
        # 2. LOAD TRAIN AND TEST DATA
        # ====================================================

        print("\n===== CHARGEMENT DES DONNEES =====")

        train = spark.read.parquet(str(TRAIN_PATH))
        test = spark.read.parquet(str(TEST_PATH))

        train_count = train.count()
        test_count = test.count()

        print("Interactions Train :", train_count)
        print("Interactions Test :", test_count)

        # ====================================================
        # 3. INITIALIZE ALS
        # ====================================================

        print("\n===== INITIALISATION ALS =====")

        als = ALS(
            userCol="user_id",
            itemCol="item_id",
            ratingCol="rating",
            rank=20,
            maxIter=10,
            regParam=0.1,
            implicitPrefs=True,
            alpha=1.0,
            coldStartStrategy="drop",
            nonnegative=True,
            seed=42
        )

        # ====================================================
        # 4. TRAIN MODEL
        # ====================================================

        print("\n===== DEBUT DE L'ENTRAINEMENT =====")

        model = als.fit(train)

        print("\nEntrainement termine avec succes !")

        # ====================================================
        # 5. GENERATE TOP-K RECOMMENDATIONS
        # ====================================================

        print(f"\n===== GENERATION DES TOP-{K} RECOMMANDATIONS =====")

        test_users = test.select("user_id").distinct()

        recommendations = model.recommendForUserSubset(
            test_users,
            K
        )

        recommendations = recommendations.select(
            "user_id",
            explode("recommendations").alias("recommendation")
        ).select(
            "user_id",
            col("recommendation.item_id").alias("item_id")
        )

        # ====================================================
        # 6. PREPARE RELEVANT ITEMS
        # ====================================================

        print("\n===== PREPARATION DES ITEMS PERTINENTS =====")

        relevant_items = (
            test.groupBy("user_id")
            .agg(
                collect_set("item_id").alias("relevant_items")
            )
        )

        # ====================================================
        # 7. CALCULATE PRECISION@K AND RECALL@K
        # ====================================================

        print(f"\n===== EVALUATION PRECISION@{K} ET RECALL@{K} =====")

        predicted_items = (
            recommendations.groupBy("user_id")
            .agg(
                collect_set("item_id").alias("predicted_items")
            )
        )

        evaluation = (
            relevant_items
            .join(predicted_items, on="user_id", how="inner")
        )

        evaluation = evaluation.withColumn(
            "hits",
            size(
                # Intersection entre les produits recommandés
                # et les produits réellement présents dans le test
                __import__("pyspark").sql.functions.array_intersect(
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

        metrics = evaluation.agg(
            spark_sum("precision").alias("precision_sum"),
            spark_sum("recall").alias("recall_sum"),
            count("*").alias("evaluated_users")
        ).first()

        evaluated_users = metrics["evaluated_users"]

        if evaluated_users > 0:

            precision_at_k = metrics["precision_sum"] / evaluated_users
            recall_at_k = metrics["recall_sum"] / evaluated_users

            print(f"\nPrecision@{K} : {precision_at_k:.4f}")
            print(f"Recall@{K}    : {recall_at_k:.4f}")

        else:
            print("\nAucun utilisateur n'a pu être évalué.")
            precision_at_k = 0
            recall_at_k = 0

        print("Utilisateurs évalués :", evaluated_users)

        # ====================================================
        # 8. CATALOG COVERAGE
        # ====================================================

        print("\n===== COUVERTURE DU CATALOGUE =====")

        total_train_items = train.select("item_id").distinct().count()

        recommended_items = (
            recommendations.select("item_id").distinct().count()
        )

        coverage = (
            recommended_items / total_train_items
            if total_train_items > 0
            else 0
        )

        print("Produits disponibles dans Train :", total_train_items)
        print("Produits recommandés :", recommended_items)
        print(f"Couverture du catalogue : {coverage:.2%}")

        # ====================================================
        # 9. SAVE MODEL
        # ====================================================

        print("\n===== SAUVEGARDE DU MODELE =====")

        MODEL_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        model.write().overwrite().save(str(MODEL_PATH))

        print("Modèle sauvegardé :", MODEL_PATH)

        # ====================================================
        # 10. FINAL SUMMARY
        # ====================================================

        print("\n========== RESULTATS FINAUX ==========")

        print("Algorithme : ALS")
        print("Rank : 20")
        print("Max iterations : 10")
        print("Regularization : 0.1")
        print("Top-K :", K)

        print(f"Precision@{K} : {precision_at_k:.4f}")
        print(f"Recall@{K}    : {recall_at_k:.4f}")
        print(f"Catalog Coverage : {coverage:.2%}")

        print("\nEntrainement et evaluation termines !")

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
