from pathlib import Path
import json

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, collect_list, count, sort_array, struct
)

from serving.redis.client import get_redis_client

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUN_ID = "20261229_103434"

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "recommendations"
    / f"als_run={RUN_ID}"
)

REDIS_KEY = "ecommerce:recommendations:v2"
STAGING_KEY = "ecommerce:recommendations:v2:staging"

EXPECTED_ROWS = 1_370_427
EXPECTED_USERS = 137_043
BATCH_SIZE = 1000

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Parquet introuvable : {DATA_PATH}")

    redis_client = get_redis_client()

    if not redis_client.ping():
        raise RuntimeError("Redis ne répond pas.")

    if redis_client.exists(REDIS_KEY):
        raise RuntimeError(
            f"La clé finale {REDIS_KEY} existe déjà. Import annulé."
        )

    if redis_client.exists(STAGING_KEY):
        raise RuntimeError(
            f"La clé temporaire {STAGING_KEY} existe déjà. "
            "Ne pas la supprimer automatiquement."
        )

    print("Connexion Redis : OK")

    spark = (
        SparkSession.builder
        .appName("Import-ALS-Recommendations-Redis")
        .master("local[2]")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    try:
        df = spark.read.parquet(str(DATA_PATH))

        required = {"user_id", "item_id", "score", "rank"}
        missing = required - set(df.columns)

        if missing:
            raise ValueError(f"Colonnes manquantes : {missing}")

        total_rows = df.count()
        if total_rows != EXPECTED_ROWS:
            raise ValueError(
                f"Nombre de lignes inattendu : {total_rows}"
            )

        nulls = df.filter(
            col("user_id").isNull()
            | col("item_id").isNull()
            | col("score").isNull()
            | col("rank").isNull()
        ).limit(1).count()

        if nulls:
            raise ValueError("Des valeurs nulles ont été détectées.")

        duplicates = (
            df.groupBy("user_id", "item_id")
            .agg(count("*").alias("n"))
            .filter(col("n") > 1)
            .limit(1)
            .count()
        )

        if duplicates:
            raise ValueError(
                "Des doublons user_id/item_id ont été détectés."
            )

        grouped = (
            df.groupBy("user_id")
            .agg(
                sort_array(
                    collect_list(
                        struct(
                            col("rank"),
                            col("item_id"),
                            col("score")
                        )
                    )
                ).alias("recommendations")
            )
        )

        users = grouped.count()

        if users != EXPECTED_USERS:
            raise ValueError(
                f"Nombre d'utilisateurs inattendu : {users}"
            )

        invalid = grouped.filter(
            (col("recommendations").getItem(0).getField("rank") < 1)
            | (col("recommendations").getItem(0).getField("rank") > 10)
        ).limit(1).count()

        invalid_sizes = grouped.filter(
            (count("*") < 0)
        ).limit(1).count()

        if invalid or invalid_sizes:
            raise ValueError("Validation des recommandations échouée.")

        print(f"Lignes Parquet : {total_rows:,}")
        print(f"Utilisateurs : {users:,}")
        print("Validation des données : OK")
        print("Début de l'import Redis...")

        pipeline = redis_client.pipeline(transaction=False)
        batch = 0
        imported = 0

        for row in grouped.toLocalIterator():
            recommendations = []

            for rec in row["recommendations"]:
                recommendations.append({
                    "rank": int(rec["rank"]),
                    "item_id": int(rec["item_id"]),
                    "score": float(rec["score"])
                })

            if not 1 <= len(recommendations) <= 10:
                raise ValueError(
                    f"Nombre de recommandations invalide "
                    f"pour user_id={row['user_id']}"
                )

            payload = json.dumps(
                recommendations,
                separators=(",", ":"),
                allow_nan=False
            )

            pipeline.hset(
                STAGING_KEY,
                str(row["user_id"]),
                payload
            )

            batch += 1
            imported += 1

            if batch >= BATCH_SIZE:
                pipeline.execute()
                batch = 0

                if imported % 10_000 == 0:
                    print(f"Utilisateurs importés : {imported:,}")

        if batch:
            pipeline.execute()

        staged_users = redis_client.hlen(STAGING_KEY)

        if staged_users != EXPECTED_USERS:
            raise RuntimeError(
                f"Import incomplet : {staged_users} utilisateurs."
            )

        # Publier les données seulement après validation complète.
        redis_client.rename(STAGING_KEY, REDIS_KEY)

        final_users = redis_client.hlen(REDIS_KEY)

        if final_users != EXPECTED_USERS:
            raise RuntimeError("Vérification finale Redis échouée.")

        print("\n===== IMPORT REDIS TERMINÉ =====")
        print("Clé :", REDIS_KEY)
        print(f"Utilisateurs : {final_users:,}")
        print(f"Recommandations : {total_rows:,}")
        print("Statut : SUCCESS")

    finally:
        spark.stop()

if __name__ == "__main__":
    main()
