from pathlib import Path
from math import ceil

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    explode,
    row_number,
    pmod,
    xxhash64,
    lit,
    count,
    countDistinct,
)
from pyspark.sql.window import Window
from pyspark.ml.recommendation import ALSModel
from pyspark import StorageLevel


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = PROJECT_ROOT / "data/processed/als_filtered/train"
TEST_PATH = PROJECT_ROOT / "data/processed/als_filtered/test"
MODEL_PATH = PROJECT_ROOT / "models/als_model_v2"

TEMP_PATH = PROJECT_ROOT / "data/processed/als_v2_ranked_temp"
OUTPUT_PATH = PROJECT_ROOT / "data/processed/als_v2_ranked_recommendations"

K = 10
CANDIDATE_K = 30
BATCH_SIZE = 1000


def main():

    # Sécurité : ne jamais écraser les résultats existants.
    if TEMP_PATH.exists():
        raise FileExistsError(f"Le dossier temporaire existe déjà : {TEMP_PATH}")

    if OUTPUT_PATH.exists():
        raise FileExistsError(f"Le dossier de sortie existe déjà : {OUTPUT_PATH}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Modèle introuvable : {MODEL_PATH}")

    spark = (
        SparkSession.builder
        .appName("Generate-ALS-V2-Ranked-Recommendations")
        .master("local[2]")
        .config("spark.driver.memory", "2g")
        .config("spark.driver.maxResultSize", "1g")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    test_users = None
    seen_pairs = None

    try:
        print("\n===== CHARGEMENT =====", flush=True)

        train = spark.read.parquet(str(TRAIN_PATH))
        test = spark.read.parquet(str(TEST_PATH))

        model = ALSModel.load(str(MODEL_PATH))

        print("Modèle chargé :", MODEL_PATH, flush=True)
        print("Rank :", model.rank, flush=True)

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

        print("Utilisateurs :", total_users, flush=True)
        print("Interactions déjà vues :", seen_pairs_count, flush=True)
        print("Nombre de lots :", number_of_batches, flush=True)

        TEMP_PATH.mkdir(parents=True, exist_ok=False)

        batch_paths = []

        print("\n===== GENERATION CLASSEE =====", flush=True)

        for batch_id in range(number_of_batches):

            print(
                f"\nLot {batch_id + 1}/{number_of_batches}",
                flush=True
            )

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

            candidates = (
                model.recommendForUserSubset(batch_users, CANDIDATE_K)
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

            unseen = candidates.join(
                seen_pairs,
                on=["user_id", "item_id"],
                how="left_anti"
            )

            ranking = Window.partitionBy("user_id").orderBy(
                col("predicted_score").desc(),
                col("item_id").asc()
            )

            top10 = (
                unseen
                .withColumn("position", row_number().over(ranking))
                .filter(col("position") <= K)
                .select(
                    "user_id",
                    "item_id",
                    "position",
                    "predicted_score"
                )
            )

            batch_path = TEMP_PATH / f"batch_{batch_id}"

            top10.write.mode("errorifexists").parquet(str(batch_path))
            batch_paths.append(str(batch_path))

            print(f"Lot {batch_id + 1} sauvegardé.", flush=True)

        print("\n===== FUSION DES LOTS =====", flush=True)

        recommendations = spark.read.parquet(*batch_paths)

        total = recommendations.count()
        users = recommendations.select("user_id").distinct().count()
        products = recommendations.select("item_id").distinct().count()

        duplicate_pairs = (
            recommendations
            .groupBy("user_id", "item_id")
            .count()
            .filter(col("count") > 1)
            .limit(1)
            .count()
        )

        if duplicate_pairs:
            raise ValueError("Des recommandations user-item sont dupliquées.")

        print("Nombre de recommandations :", total, flush=True)
        print("Nombre d'utilisateurs :", users, flush=True)
        print("Nombre de produits :", products, flush=True)

        print("\n===== VERIFICATION DU CLASSEMENT =====", flush=True)

        recommendations.orderBy(
            "user_id", "position"
        ).show(10, truncate=False)

        print("\n===== EXPORT FINAL =====", flush=True)

        recommendations.write.mode("errorifexists").parquet(
            str(OUTPUT_PATH)
        )

        print("Export sauvegardé :", OUTPUT_PATH, flush=True)
        print("Colonnes : user_id, item_id, position, predicted_score")
        print("\nGENERATION TERMINEE AVEC SUCCES !", flush=True)

    finally:
        if test_users is not None:
            test_users.unpersist()

        if seen_pairs is not None:
            seen_pairs.unpersist()

        spark.stop()


if __name__ == "__main__":
    main()
