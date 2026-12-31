import os
from pathlib import Path
from datetime import datetime, timezone

from dotenv import load_dotenv
from pyspark.sql import SparkSession, functions as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW = PROJECT_ROOT / "data" / "raw"

load_dotenv(PROJECT_ROOT / ".env")

ACCESS_KEY = os.getenv("RUSTFS_ACCESS_KEY")
SECRET_KEY = os.getenv("RUSTFS_SECRET_KEY")

if not ACCESS_KEY or not SECRET_KEY:
    raise RuntimeError("Identifiants RustFS absents du .env")

run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
OUTPUT = f"s3a://lakehouse/warehouse/silver/retailrocket/run_id={run_id}"

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("RetailRocket-Spark-Silver")
    .config("spark.jars.packages", "org.apache.hadoop:hadoop-aws:3.4.1")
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
    print("\n========== 1. EVENTS ==========")

    events_raw = (
        spark.read
        .option("header", True)
        .option("inferSchema", True)
        .csv(str(RAW / "events.csv"))
    )

    events = (
        events_raw
        .select(
            F.col("visitorid").cast("int").alias("user_id"),
            F.col("itemid").cast("int").alias("item_id"),
            F.lower(F.trim(F.col("event"))).alias("event_type"),
            F.col("timestamp").cast("long").alias("timestamp_ms"),
            F.col("transactionid").cast("long").alias("transaction_id")
        )
        .filter(
            F.col("user_id").isNotNull()
            & F.col("item_id").isNotNull()
            & F.col("timestamp_ms").isNotNull()
            & (F.col("timestamp_ms") > 0)
            & F.col("event_type").isin("view", "addtocart", "transaction")
        )
        .dropDuplicates([
            "user_id", "item_id", "event_type",
            "timestamp_ms", "transaction_id"
        ])
        .withColumn(
            "event_weight",
            F.when(F.col("event_type") == "view", 1.0)
            .when(F.col("event_type") == "addtocart", 3.0)
            .when(F.col("event_type") == "transaction", 5.0)
            .otherwise(0.0)
        )
    )

    events_count = events.count()
    print("Clean events:", f"{events_count:,}")
    events.groupBy("event_type").count().orderBy("event_type").show()

    print("\n========== 2. INTERACTIONS ==========")

    interactions = (
        events.groupBy("user_id", "item_id")
        .agg(
            F.sum("event_weight").cast("float").alias("rating"),
            F.count("*").alias("event_count"),
            F.sum(F.when(F.col("event_type") == "view", 1).otherwise(0)).alias("view_count"),
            F.sum(F.when(F.col("event_type") == "addtocart", 1).otherwise(0)).alias("addtocart_count"),
            F.sum(F.when(F.col("event_type") == "transaction", 1).otherwise(0)).alias("transaction_count"),
            F.max("timestamp_ms").alias("last_interaction_ms")
        )
        .filter(F.col("rating") > 0)
    )

    interactions_count = interactions.count()
    print("User-item interactions:", f"{interactions_count:,}")

    print("\n========== 3. CATEGORY TREE ==========")

    categories = (
        spark.read
        .option("header", True)
        .option("inferSchema", True)
        .csv(str(RAW / "category_tree.csv"))
        .select(
            F.col("categoryid").cast("int").alias("category_id"),
            F.col("parentid").cast("int").alias("parent_id")
        )
        .filter(F.col("category_id").isNotNull())
        .dropDuplicates(["category_id"])
    )

    categories_count = categories.count()
    print("Categories:", f"{categories_count:,}")

    print("\n========== 4. ITEM PROPERTIES ==========")

    properties_schema = (
        spark.read
        .option("header", True)
        .option("inferSchema", True)
        .csv(str(RAW / "item_properties_part1.csv"))
    )

    properties_2 = (
        spark.read
        .option("header", True)
        .schema(properties_schema.schema)
        .csv(str(RAW / "item_properties_part2.csv"))
    )

    properties = (
        properties_schema.unionByName(properties_2)
        .select(
            F.col("itemid").cast("int").alias("item_id"),
            F.col("property").cast("string").alias("property"),
            F.col("value").cast("string").alias("value"),
            F.col("timestamp").cast("long").alias("timestamp_ms")
        )
        .filter(
            F.col("item_id").isNotNull()
            & F.col("property").isNotNull()
        )
        .dropDuplicates(["item_id", "property", "value", "timestamp_ms"])
    )

    properties_count = properties.count()
    print("Item properties:", f"{properties_count:,}")

    print("\n========== 5. WRITE TO RUSTFS ==========")
    print("Output:", OUTPUT)

    events.write.mode("errorifexists").parquet(f"{OUTPUT}/events_clean")
    interactions.write.mode("errorifexists").parquet(f"{OUTPUT}/interactions")
    categories.write.mode("errorifexists").parquet(f"{OUTPUT}/category_tree")
    properties.write.mode("errorifexists").parquet(f"{OUTPUT}/item_properties")

    print("\n========== PIPELINE SUMMARY ==========")
    print("RUN_ID:", run_id)
    print("EVENTS:", f"{events_count:,}")
    print("INTERACTIONS:", f"{interactions_count:,}")
    print("CATEGORIES:", f"{categories_count:,}")
    print("ITEM_PROPERTIES:", f"{properties_count:,}")
    print("OUTPUT:", OUTPUT)
    print("\nSPARK_PREPROCESSING_SUCCESS")

finally:
    spark.stop()
