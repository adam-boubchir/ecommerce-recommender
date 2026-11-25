
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    collect_set,
    explode,
    size,
    array_intersect,
    count,
    sum as spark_sum,
    row_number
)
from pyspark.sql.window import Window
from pyspark.storagelevel import StorageLevel
from pyspark.ml.recommendation import ALS


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "als_filtered" / "train"
TEST_PATH = PROJECT_ROOT / "data" / "processed" / "als_filtered" / "test"

MODEL_PATH = PROJECT_ROOT / "models" / "als_model_v3"

K = 10
CANDIDATE_K = 30


def main():

    spark = (
        SparkSession.builder
        .appName("EcommerceRecommender-ALS-V3")
        .master("local[2]")
        .config("spark.driver.memory", "3g")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    try:

        # ====================================================
        # 1. CHARGEMENT DES DONNEES
        # ====================================================

        print("\n===== CHARGEMENT DES DONNEES =====")

        train = (
            spark.read.parquet(str(TRAIN_PATH))
            .persist(StorageLevel.MEMORY_AND_DISK)
        )

        test = (
            spark.read.parquet(str(TEST_PATH))
            .persist(StorageLevel.MEMORY_AND_DISK)
        )

        print("Interactions Train :", train.count())
        print("Interactions Test :", test.count())

        # ====================================================
        # 2. PREPARATION DU CATALOGUE
        # ====================================================

        print("\n===== PREPARATION DU CATALOGUE =====")

        train_items = train.select("item_id").distinct()

        seen_pairs = train.select(
            "user_id", "item_id"
        ).dropDuplicates()

        print("Produits connus :", train_items.count())

        # ====================================================
        # 3. CONFIGURATION ALS
        # ====================================================

        print("\n===== CONFIGURATION ALS V3 =====")

        als = ALS(
            userCol="user_id",
            itemCol="item_id",
            ratingCol="rating",
            rank=20,
            maxIter=10,
            regParam=0.1,
            implicitPrefs=True,
            alpha=10.0,
            coldStartStrategy="drop",
            nonnegative=True,
            seed=42
        )

        # ====================================================
        # 4. ENTRAINEMENT
        # ====================================================

        print("\n===== DEBUT DE L'ENTRAINEMENT =====")

        model = als.fit(train)

        print("\nEntrainement ALS V3 termine !")

        # ====================================================
        # 5. SAUVEGARDE DU MODELE
        # ====================================================

        print("\n===== SAUVEGARDE DU MODELE =====")

        MODEL_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        model.write().overwrite().save(str(MODEL_PATH))

        print("Modele sauvegarde :", MODEL_PATH)

        # ====================================================
        # 6. GENERATION DES RECOMMANDATIONS
        # ====================================================

        print("\n===== GENERATION DES RECOMMANDATIONS =====")

        test_users = test.select("user_id").distinct()

        raw_recommendations = model.recommendForUserSubset(
            test_users,
            CANDIDATE_K
        )

        candidates = raw_recommendations.select(
            "user_id",
            explode("recommendations").alias("recommendation")
        ).select(
            "user_id",
            col("recommendation.item_id").alias("item_id"),
            col("recommendation.rating").alias("predicted_score")
        )

        # Exclure les produits deja vus par chaque utilisateur
        unseen_candidates = candidates.join(
            seen_pairs,
            on=["user_id", "item_id"],
            how="left_anti"
        )

        # Garder les 10 meilleures recommandations restantes
        window = Window.partitionBy("user_id").orderBy(
            col("predicted_score").desc()
        )

        recommendations = (
            unseen_candidates
            .withColumn("position", row_number().over(window))
            .filter(col("position") <= K)
            .select("user_id", "item_id")
            .persist(StorageLevel.MEMORY_AND_DISK)
        )

        recommendation_count = recommendations.count()

        print("Nombre de recommandations :", recommendation_count)

        # ====================================================
        # 7. PREPARATION DU TEST
        # ====================================================

        print("\n===== PREPARATION DU TEST =====")

        # Ne conserver que les produits connus du modele
        relevant_items = (
            test
            .join(train_items, on="item_id", how="inner")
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
        # 8. CALCUL DES METRIQUES
        # ====================================================

        print("\n===== EVALUATION ALS V3 =====")

        metrics = evaluation.agg(
            spark_sum("precision").alias("precision_sum"),
            spark_sum("recall").alias("recall_sum"),
            count("*").alias("evaluated_users")
        ).first()

        users = metrics["evaluated_users"]

        if users > 0:
            precision = metrics["precision_sum"] / users
            recall = metrics["recall_sum"] / users
        else:
            precision = 0
            recall = 0

        print(f"Precision@{K} : {precision:.4f}")
        print(f"Recall@{K}    : {recall:.4f}")
        print("Utilisateurs evalues :", users)

        # ====================================================
        # 9. COUVERTURE DU CATALOGUE
        # ====================================================

        print("\n===== COUVERTURE DU CATALOGUE =====")

        total_items = train_items.count()

        recommended_items_count = (
            recommendations
            .select("item_id")
            .distinct()
            .count()
        )

        coverage = (
            recommended_items_count / total_items
            if total_items > 0
            else 0
        )

        print("Produits disponibles :", total_items)
        print("Produits recommandes :", recommended_items_count)
        print(f"Catalog Coverage : {coverage:.2%}")

        # ====================================================
        # 10. CONFIGURATION FINALE
        # ====================================================

        print("\n===== CONFIGURATION FINALE ALS V3 =====")

        print("Rank       : 20")
        print("MaxIter    : 10")
        print("RegParam   : 0.1")
        print("Alpha      : 10.0")
        print("K          :", K)

        print("\nALS V3 : ENTRAINEMENT ET EVALUATION TERMINES")

        recommendations.unpersist()
        train.unpersist()
        test.unpersist()

    finally:

        try:
            spark.stop()
        except Exception as stop_error:
            print("Attention : Spark s'est deja arrete :", stop_error)


if __name__ == "__main__":
    main()
