import os
import json
import traceback

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.window import Window
from pyspark.ml.recommendation import ALSModel

RUN_ID = os.environ["RUN_ID"]

MODEL_PATH = "/app/model"
HUDI_PATH = (
    "s3a://retailrocket-data/processed/hudi_stage1/"
    "retailrocket_interactions_20261228_174041"
)

LOCAL_OUTPUT = f"/app/output/als_run={RUN_ID}"
S3_OUTPUT = (
    f"s3a://retailrocket-data/processed/recommendations/"
    f"als_run={RUN_ID}"
)

print("\n=== 1. INITIALISATION SPARK ===")

spark = (
    SparkSession.builder
    .appName("Retailrocket-ALS-Recommendation-Generation")
    .config(
        "spark.sql.extensions",
        "org.apache.spark.sql.hudi.HoodieSparkSessionExtension"
    )
    .config("spark.hadoop.fs.s3a.endpoint", "http://host.docker.internal:9000")
    .config("spark.hadoop.fs.s3a.access.key", os.environ["RUSTFS_ACCESS_KEY"])
    .config("spark.hadoop.fs.s3a.secret.key", os.environ["RUSTFS_SECRET_KEY"])
    .config("spark.hadoop.fs.s3a.path.style.access", "true")
    .config("spark.hadoop.fs.s3a.connection.ssl.enabled", "false")
    .config(
        "spark.hadoop.fs.s3a.aws.credentials.provider",
        "org.apache.hadoop.fs.s3a.SimpleAWSCredentialsProvider"
    )
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

try:
    print("\n=== 2. CHARGEMENT DU MODELE ALS ===")

    model = ALSModel.load(MODEL_PATH)

    model_users = model.userFactors.select(
        F.col("id").cast("int").alias("user_id")
    ).distinct()

    print("Utilisateurs présents dans le modèle :", model_users.count())

    print("\n=== 3. CHARGEMENT DES INTERACTIONS CONNUES ===")

    interactions = (
        spark.read.format("hudi").load(HUDI_PATH)
        .select(
            F.col("user_id").cast("int").alias("user_id"),
            F.col("item_id").cast("int").alias("item_id")
        )
        .filter(
            F.col("user_id").isNotNull()
            & F.col("item_id").isNotNull()
        )
        .distinct()
        .cache()
    )

    print("Interactions connues :", interactions.count())

    print("\n=== 4. GENERATION DES CANDIDATS ===")

    # 30 candidats par utilisateur, puis exclusion des articles déjà consultés.
    candidates = model.recommendForAllUsers(30)

    exploded = (
        candidates
        .select(
            F.col("user_id").cast("int").alias("user_id"),
            F.explode("recommendations").alias("rec")
        )
        .select(
            "user_id",
            F.col("rec.item_id").cast("int").alias("item_id"),
            F.col("rec.rating").cast("double").alias("score")
        )
        .filter(F.col("score").isNotNull())
    )

    print("Candidats générés :", exploded.count())

    print("\n=== 5. EXCLUSION DES ARTICLES DEJA CONSULTES ===")

    unseen = exploded.join(
        interactions,
        on=["user_id", "item_id"],
        how="left_anti"
    )

    window = Window.partitionBy("user_id").orderBy(F.col("score").desc())

    recommendations = (
        unseen
        .withColumn("rank", F.row_number().over(window))
        .filter(F.col("rank") <= 10)
        .select("user_id", "item_id", "score", "rank")
        .cache()
    )

    total_rows = recommendations.count()

    per_user = recommendations.groupBy("user_id").count().cache()
    users_with_recommendations = per_user.count()
    users_with_10 = per_user.filter(F.col("count") == 10).count()

    print("\n=== 6. RESULTATS ===")
    print("Nombre de recommandations :", total_rows)
    print("Utilisateurs avec recommandations :", users_with_recommendations)
    print("Utilisateurs ayant 10 recommandations :", users_with_10)

    print("\nExemples de recommandations :")
    recommendations.orderBy("user_id", "rank").show(20, truncate=False)

    print("\n=== 7. SAUVEGARDE LOCALE ===")

    recommendations.repartition(8).write.mode("overwrite").parquet(
        LOCAL_OUTPUT
    )

    metrics = {
        "run_id": RUN_ID,
        "model": "Spark MLlib ALS",
        "candidate_pool": 30,
        "recommendation_limit": 10,
        "total_recommendations": total_rows,
        "users_with_recommendations": users_with_recommendations,
        "users_with_10_recommendations": users_with_10,
        "local_output": LOCAL_OUTPUT,
        "rustfs_output": S3_OUTPUT
    }

    os.makedirs("/app/output", exist_ok=True)

    with open(
        f"/app/output/recommendations_{RUN_ID}_metrics.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(metrics, f, indent=2)

    print("Sauvegarde locale réussie :", LOCAL_OUTPUT)

    print("\n=== 8. EXPORT VERS RUSTFS ===")

    try:
        recommendations.write.mode("overwrite").parquet(S3_OUTPUT)
        print("Export RustFS réussi :", S3_OUTPUT)
        metrics["rustfs_export"] = "SUCCESS"
    except Exception as exc:
        print("ATTENTION : export RustFS non terminé.")
        print("Les recommandations locales sont sauvegardées.")
        print("Erreur :", str(exc)[:1000])
        metrics["rustfs_export"] = "FAILED"

    with open(
        f"/app/output/recommendations_{RUN_ID}_metrics.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(metrics, f, indent=2)

    print("\n=== FINAL SUMMARY ===")
    print(json.dumps(metrics, indent=2))
    print("\nRECOMMENDATION_GENERATION_SUCCESS")

finally:
    spark.stop()
