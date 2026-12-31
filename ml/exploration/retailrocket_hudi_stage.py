import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from pyspark.sql import SparkSession, functions as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

ACCESS_KEY = os.getenv("RUSTFS_ACCESS_KEY")
SECRET_KEY = os.getenv("RUSTFS_SECRET_KEY")

if not ACCESS_KEY or not SECRET_KEY:
    raise RuntimeError("Identifiants RustFS absents du .env")

RUN_ID = os.getenv("RETAILROCKET_RUN_ID", "20261230_102014")

BASE = "s3a://lakehouse/warehouse/silver/retailrocket"
INPUT_PATH = f"{BASE}/run_id={RUN_ID}/interactions"

OUTPUT_PATH = (
    f"s3a://lakehouse/warehouse/silver/hudi/"
    f"retailrocket_interactions_dagster_retry/run_id={RUN_ID}"
)

TABLE_NAME = "retailrocket_interactions"

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("RetailRocket-Hudi-Spark4")
    .config(
        "spark.jars.packages",
        "org.apache.hadoop:hadoop-aws:3.4.1,"
        "org.apache.hudi:hudi-spark4.0-bundle_2.13:1.2.1"
    )
    .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
    .config("spark.sql.extensions", "org.apache.spark.sql.hudi.HoodieSparkSessionExtension")
    .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.hudi.catalog.HoodieCatalog")
    .config("spark.kryo.registrator", "org.apache.spark.HoodieSparkKryoRegistrar")
    .config("spark.sql.shuffle.partitions", "8")
    .config("spark.hadoop.fs.s3a.endpoint", "http://localhost:9000")
    .config("spark.hadoop.fs.s3a.endpoint.region", "us-east-1")
    .config("spark.hadoop.fs.s3a.access.key", ACCESS_KEY)
    .config("spark.hadoop.fs.s3a.secret.key", SECRET_KEY)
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
    print("\n========== 1. READ SILVER INTERACTIONS ==========")

    interactions = spark.read.parquet(INPUT_PATH)

    interactions = (
        interactions
        .withColumn(
            "interaction_id",
            F.concat(
                F.col("user_id").cast("string"),
                F.lit("_"),
                F.col("item_id").cast("string")
            )
        )
        .repartition(8)
    )

    source_count = interactions.count()
    print("Source interactions:", source_count)
    print("Schema:")
    interactions.printSchema()

    print("\n========== 2. WRITE HUDI TABLE ==========")

    hudi_options = {
        "hoodie.table.name": TABLE_NAME,
        "hoodie.datasource.write.table.name": TABLE_NAME,
        "hoodie.table.type": "COPY_ON_WRITE",
        "hoodie.datasource.write.table.type": "COPY_ON_WRITE",
        "hoodie.datasource.write.operation": "insert",
        "hoodie.datasource.write.recordkey.field": "interaction_id",
        "hoodie.datasource.write.precombine.field": "last_interaction_ms",
        "hoodie.datasource.write.keygenerator.class":
            "org.apache.hudi.keygen.NonpartitionedKeyGenerator",
        "hoodie.insert.shuffle.parallelism": "8",
        "hoodie.upsert.shuffle.parallelism": "8",
    }

    (
        interactions.write
        .format("hudi")
        .options(**hudi_options)
        .mode("errorifexists")
        .save(OUTPUT_PATH)
    )

    print("\n========== 3. READ BACK HUDI TABLE ==========")

    result = spark.read.format("hudi").load(OUTPUT_PATH)

    hudi_count = result.count()
    print("Hudi rows:", hudi_count)

    result.select(
        "user_id",
        "item_id",
        "rating",
        "event_count",
        "last_interaction_ms",
        "interaction_id"
    ).show(5, truncate=False)

    if hudi_count != source_count:
        raise RuntimeError(
            f"Count mismatch: source={source_count}, hudi={hudi_count}"
        )

    print("\nHUDI_RUSTFS_INTEGRATION_SUCCESS")
    print("SOURCE_COUNT:", source_count)
    print("HUDI_COUNT:", hudi_count)
    print("TABLE:", OUTPUT_PATH)

except Exception as exc:
    print("\nHUDI_INTEGRATION_FAILED:", type(exc).__name__)
    print(str(exc)[:4000])
    raise

finally:
    spark.stop()
