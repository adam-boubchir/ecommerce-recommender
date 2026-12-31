import os
import sys
from datetime import datetime, timezone

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

BASE = "s3a://retailrocket-data"

PART1 = f"{BASE}/raw/item_properties_part1/item_properties_part1/"
PART2 = f"{BASE}/raw/item_properties_part2/item_properties_part2/"

RUN_ID = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

OUTPUT = (
    f"{BASE}/processed/spark_stage2/"
    f"item_properties_combined/run_id={RUN_ID}"
)

spark = (
    SparkSession.builder
    .appName("Retailrocket-Full-Properties-Merge")
    .master("local[2]")
    .config("spark.sql.shuffle.partitions", "8")
    .config("spark.hadoop.fs.s3a.endpoint", "http://host.docker.internal:9000")
    .config("spark.hadoop.fs.s3a.endpoint.region", "us-east-1")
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


def normalize(df, source):
    required = {"itemid", "property", "value", "timestamp"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Colonnes manquantes dans {source}: {missing}")

    return (
        df.select(
            F.col("itemid").cast("long").alias("item_id"),
            F.col("property").cast("string").alias("property"),
            F.col("value").cast("string").alias("value"),
            F.col("timestamp").cast("long").alias("timestamp_ms")
        )
        .filter(
            F.col("item_id").isNotNull()
            & F.col("property").isNotNull()
            & F.col("timestamp_ms").isNotNull()
        )
        .withColumn("source_part", F.lit(source))
    )


try:
    print("\n=== LECTURE PART 1 ===")
    p1 = normalize(spark.read.parquet(PART1), "part1")
    count1 = p1.count()
    print(f"Part 1 : {count1:,} lignes")

    print("\n=== LECTURE PART 2 ===")
    p2 = normalize(spark.read.parquet(PART2), "part2")
    count2 = p2.count()
    print(f"Part 2 : {count2:,} lignes")

    print("\n=== FUSION ===")
    combined = p1.unionByName(p2)
    expected = count1 + count2

    print(f"Total attendu : {expected:,} lignes")
    print("\nSchéma final :")
    combined.printSchema()

    print("\n=== ÉCRITURE PARQUET SUR RUSTFS ===")
    combined.write.mode("errorifexists").parquet(OUTPUT)

    print("\n=== VÉRIFICATION ===")
    saved = spark.read.parquet(OUTPUT)
    actual = saved.count()

    print(f"Total attendu : {expected:,}")
    print(f"Total enregistré : {actual:,}")

    if actual != expected:
        raise RuntimeError("Le nombre de lignes enregistré est incorrect.")

    saved.groupBy("source_part").count().show()

    print("\nPROPERTIES_MERGE_SUCCESS")
    print("OUTPUT:", OUTPUT)

except Exception as exc:
    print("\nMERGE_FAILED:", type(exc).__name__)
    print(str(exc)[:2000])
    sys.exit(1)

finally:
    spark.stop()
