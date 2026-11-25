
from pathlib import Path
from math import ceil
from shutil import rmtree

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    explode,
    row_number,
    collect_set,
    size,
    array_intersect,
    count,
    sum as spark_sum,
    lit,
    pmod,
    xxhash64,
)
from pyspark.sql.window import Window
from pyspark.ml.recommendation import ALSModel
from pyspark import StorageLevel


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "als_filtered" / "train"
TEST_PATH = PROJECT_ROOT / "data" / "processed" / "als_filtered" / "test"

MODEL_PATH = PROJECT_ROOT / "models" / "als_model_v2"

# Nouveau dossier temporaire : on ne touche pas à l'ancien.
TEMP_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "als_v2_eval_temp_safe"
)

K = 10
CANDIDATE_K = 30

# Petits lots pour réduire la charge de chaque calcul Spark.
BATCH_SIZE = 1000


def main():

    spark = (
        SparkSession.builder
        .appName("EcommerceRecommender-Evaluate-ALS-V2-Safe")
        .master("local[2]")
        .config("spark.driver.memory", "2g")
        .config("spark.driver.maxResultSize", "1g")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    test_users = None
    train_items = None
    seen_pairs = None

    try:

        # --------------------------------------------------
        # 1. CHARGEMENT DES DONNEES
        # --------------------------------------------------

        print("\n===== CHARGEMENT DES DONNEES =====", flush=True)

        train = spark.read.parquet(str(TRAIN_PATH))
        test = spark.read.parquet(str(TEST_PATH))

        print("Train :", train.count(), flush=True)
        print("Test  :", test.count(), flush=True)

        # --------------------------------------------------
        # 2. CHARGEMENT DU MODELE EXISTANT
        # --------------------------------------------------

        print("\n===== CHARGEMENT ALS V2 =====", flush=True)

        model = ALSModel.load(str(MODEL_PATH))

        print("Modèle chargé :", MODEL_PATH, flush=True)
        print("Rank :", model.rank, flush=True)

        # --------------------------------------------------
        # 3. PREPARATION DES DONNEES
        # --------------------------------------------------

        print("\n===== PREPARATION DU CATALOGUE =====", flush=True)

        train_items = (
            train.select("item_id")
            .distinct()
            .persist(StorageLevel.MEMORY_AND_DISK)
        )

        total_items = train_items.count()

        seen_pairs = (
            train.select("user_id", "item_id")
            .distinct()
            .persist(StorageLevel.MEMORY_AND_DISK)
        )

        seen_pairs_count = seen_pairs.count()

        test_users = (
            test.select("user_id")
            .distinct()
            .persist(StorageLevel.MEMORY_AND_DISK)
        )

        total_users = test_users.count()

        number_of_batches = ceil(total_users / BATCH_SIZE)

        print("Produits du catalogue :", total_items, flush=True)
        print("Paires déjà vues :", seen_pairs_count, flush=True)
        print("Utilisateurs de test :", total_users, flush=True)
        print("Taille des lots :", BATCH_SIZE, flush=True)
        print("Nombre de lots :", number_of_batches, flush=True)

        # --------------------------------------------------
        # 4. GENERATION PAR LOTS
        # --------------------------------------------------

        print(
            "\n===== GENERATION DES RECOMMANDATIONS =====",
            flush=True
        )

        if TEMP_PATH.exists():
            rmtree(TEMP_PATH)

        TEMP_PATH.mkdir(parents=True, exist_ok=True)

        batch_paths = []

        for batch_id in range(number_of_batches):

            print(
                f"\n===== LOT {batch_id + 1}/{number_of_batches} =====",
                flush=True
            )

            # Répartition par hash, sans tri global des utilisateurs.
            batch_users = (
                test_users
                .filter(
                    pmod(
                        xxhash64(col("user_id")),
                        lit(number_of_batches)
                    ) == batch_id
                )
                .select("user_id")
            )

            # Génération de 30 candidats par utilisateur.
            batch_recommendations = model.recommendForUserSubset(
                batch_users,
                CANDIDATE_K
            )

            # Transformation du tableau de recommandations.
            candidates = (
                batch_recommendations
                .select(
                    "user_id",
                    explode("recommendations").alias("rec")
                )
                .select(
                    "user_id",
                    col("rec.item_id").alias("item_id"),
                    col("rec.rating").alias("predicted_score")
                )
            )

            # Exclusion des produits déjà vus.
            unseen = candidates.join(
                seen_pairs,
                on=["user_id", "item_id"],
                how="left_anti"
            )

            # Sélection des 10 meilleurs produits.
            ranking = Window.partitionBy("user_id").orderBy(
                col("predicted_score").desc(),
                col("item_id").asc()
            )

            top10 = (
                unseen
                .withColumn("position", row_number().over(ranking))
                .filter(col("position") <= K)
                .select("user_id", "item_id")
            )

            # Sauvegarde immédiate du lot.
            batch_path = TEMP_PATH / f"batch_{batch_id}"

            top10.write.mode("overwrite").parquet(str(batch_path))

            batch_paths.append(str(batch_path))

            print(
                f"Lot {batch_id + 1} sauvegardé.",
                flush=True
            )

        # --------------------------------------------------
        # 5. FUSION DES LOTS
        # --------------------------------------------------

        print("\n===== FUSION DES LOTS =====", flush=True)

        recommendations = spark.read.parquet(*batch_paths)

        total_recommendations = recommendations.count()

        print(
            "Nombre total de recommandations :",
            total_recommendations,
            flush=True
        )

        # --------------------------------------------------
        # 6. PREPARATION DES PRODUITS PERTINENTS
        # --------------------------------------------------

        print("\n===== PREPARATION DE L'EVALUATION =====", flush=True)

        relevant_items = (
            test.join(
                train_items,
                on="item_id",
                how="inner"
            )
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

        evaluation = (
            relevant_items
            .join(
                predicted_items,
                on="user_id",
                how="inner"
            )
            .withColumn(
                "hits",
                size(
                    array_intersect(
                        col("predicted_items"),
                        col("relevant_items")
                    )
                )
            )
            .withColumn(
                "precision",
                col("hits") / lit(K)
            )
            .withColumn(
                "recall",
                col("hits") / size(col("relevant_items"))
            )
        )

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

        # --------------------------------------------------
        # 7. CATALOG COVERAGE
        # --------------------------------------------------

        print("\n===== CATALOG COVERAGE =====", flush=True)

        recommended_items_count = (
            recommendations
            .select("item_id")
            .distinct()
            .count()
        )

        coverage = (
            recommended_items_count / total_items
            if total_items > 0 else 0
        )

        # --------------------------------------------------
        # 8. RESULTATS
        # --------------------------------------------------

        print(
            "\n===== RESULTATS ALS V2 REEVALUATED =====",
            flush=True
        )

        print(f"Precision@{K} : {precision:.4f}", flush=True)
        print(f"Recall@{K}    : {recall:.4f}", flush=True)
        print("Utilisateurs évalués :", users, flush=True)

        print("\n===== CATALOG COVERAGE =====", flush=True)

        print("Produits disponibles :", total_items, flush=True)
        print(
            "Produits recommandés :",
            recommended_items_count,
            flush=True
        )
        print(f"Catalog Coverage : {coverage:.2%}", flush=True)

        print("\n===== PARAMETRES ALS V2 =====", flush=True)
        print("Rank : 40")
        print("MaxIter : 15")
        print("RegParam : 0.05")
        print("Alpha : 10.0")

        print(
            "\nRéévaluation ALS V2 terminée avec succès !",
            flush=True
        )

    finally:

        if test_users is not None:
            test_users.unpersist()

        if train_items is not None:
            train_items.unpersist()

        if seen_pairs is not None:
            seen_pairs.unpersist()

        spark.stop()


if __name__ == "__main__":
    main()
