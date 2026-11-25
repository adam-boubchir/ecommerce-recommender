
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    collect_set,
    explode,
    size,
    array_intersect,
    count,
    sum as spark_sum
)
from pyspark.ml.recommendation import ALS


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "als_filtered" / "train"
TEST_PATH = PROJECT_ROOT / "data" / "processed" / "als_filtered" / "test"

MODEL_PATH = PROJECT_ROOT / "models" / "als_model_v2"

K = 10


def main():

    spark = (
        SparkSession.builder
        .appName("EcommerceRecommender-ALS-V2")
        .master("local[2]")
        .config("spark.driver.memory", "3g")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    try:

        print("\n===== CHARGEMENT DES DONNEES =====")

        train = spark.read.parquet(str(TRAIN_PATH))
        test = spark.read.parquet(str(TEST_PATH))

        print("Interactions Train :", train.count())
        print("Interactions Test :", test.count())

        print("\n===== CONFIGURATION ALS V2 =====")

        als = ALS(
            userCol="user_id",
            itemCol="item_id",
            ratingCol="rating",
            rank=40,
            maxIter=15,
            regParam=0.05,
            implicitPrefs=True,
            alpha=10.0,
            coldStartStrategy="drop",
            nonnegative=True,
            seed=42
        )

        print("\n===== DEBUT DE L'ENTRAINEMENT =====")

        model = als.fit(train)

        print("\nEntrainement ALS V2 termine !")

        print("\n===== GENERATION DES RECOMMANDATIONS =====")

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

        print(
            "Nombre de recommandations :",
            recommendations.count()
        )

        print("\n===== PREPARATION DES DONNEES DE TEST =====")

        relevant_items = (
            test.groupBy("user_id")
            .agg(
                collect_set("item_id").alias("relevant_items")
            )
        )

        predicted_items = (
            recommendations.groupBy("user_id")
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

        print("\n===== RESULTATS ALS V2 =====")

        print(f"Precision@{K} : {precision:.4f}")
        print(f"Recall@{K}    : {recall:.4f}")
        print("Utilisateurs évalués :", users)

        print("\n===== COUVERTURE DU CATALOGUE =====")

        total_items = train.select("item_id").distinct().count()

        recommended_items_count = (
            recommendations.select("item_id")
            .distinct()
            .count()
        )

        coverage = (
            recommended_items_count / total_items
            if total_items > 0
            else 0
        )

        print("Produits disponibles :", total_items)
        print("Produits recommandés :", recommended_items_count)
        print(f"Catalog Coverage : {coverage:.2%}")

        print("\n===== SAUVEGARDE DU MODELE V2 =====")

        MODEL_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        model.write().overwrite().save(str(MODEL_PATH))

        print("Modèle sauvegardé :", MODEL_PATH)

        print("\n===== CONFIGURATION FINALE =====")

        print("Rank : 40")
        print("MaxIter : 15")
        print("RegParam : 0.05")
        print("Alpha : 10.0")

        print("\nEntrainement ALS V2 termine avec succes !")

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
