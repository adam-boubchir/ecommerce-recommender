import os
from datetime import datetime, timezone

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


BASE = "s3a://retailrocket-data"
EVENTS_PATH = f"{BASE}/raw/events/events/"
CATEGORY_PATH = f"{BASE}/raw/category_tree/category_tree/"
PROPERTIES_PATH = f"{BASE}/raw/item_properties_part1/item_properties_part1/"

run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
OUTPUT = f"{BASE}/processed/spark_stage1/run_id={run_id}"


spark = (
    SparkSession.builder
    .appName("Retailrocket-Spark-Preprocessing")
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


try:
    print("\n=== 1. EVENTS : CLEANING ===")

    raw_events = spark.read.parquet(EVENTS_PATH)

    events = (
        raw_events
        .select(
            F.col("_airbyte_raw_id").alias("event_id"),
            F.col("visitorid").cast("int").alias("user_id"),
            F.col("itemid").cast("int").alias("item_id"),
            F.lower(F.trim(F.col("event"))).alias("event_type"),
            F.col("timestamp").cast("long").alias("timestamp_ms"),
            F.col("transactionid").cast("long").alias("transaction_id")
        )
        .filter(
            F.col("event_id").isNotNull()
            & F.col("user_id").isNotNull()
            & F.col("item_id").isNotNull()
            & F.col("timestamp_ms").isNotNull()
            & (F.col("timestamp_ms") > 0)
            & F.col("event_type").isin("view", "addtocart", "transaction")
        )
        .dropDuplicates(["event_id"])
        .withColumn(
            "event_weight",
            F.when(F.col("event_type") == "view", 1.0)
            .when(F.col("event_type") == "addtocart", 3.0)
            .when(F.col("event_type") == "transaction", 5.0)
            .otherwise(0.0)
        )
    )

    events = events.cache()
    events_count = events.count()

    print(f"Clean events: {events_count:,}")
    print("\nEvent distribution:")
    events.groupBy("event_type").count().orderBy("event_type").show()

    events.write.mode("errorifexists").parquet(
        f"{OUTPUT}/events_clean"
    )

    print("\n=== 2. USER-ITEM INTERACTIONS ===")

    interactions = (
        events
        .groupBy("user_id", "item_id")
        .agg(
            F.sum("event_weight").cast("float").alias("rating"),
            F.count("*").alias("event_count"),
            F.sum(F.when(F.col("event_type") == "view", 1).otherwise(0))
             .alias("view_count"),
            F.sum(F.when(F.col("event_type") == "addtocart", 1).otherwise(0))
             .alias("addtocart_count"),
            F.sum(F.when(F.col("event_type") == "transaction", 1).otherwise(0))
             .alias("transaction_count"),
            F.max("timestamp_ms").alias("last_interaction_ms")
        )
        .filter(F.col("rating") > 0)
    )

    interactions_count = interactions.count()
    print(f"User-item interactions: {interactions_count:,}")

    interactions.write.mode("errorifexists").parquet(
        f"{OUTPUT}/interactions"
    )

    print("\n=== 3. CATEGORY TREE ===")

    categories = (
        spark.read.parquet(CATEGORY_PATH)
        .select(
            F.col("categoryid").cast("int").alias("category_id"),
            F.col("parentid").cast("int").alias("parent_id")
        )
        .filter(F.col("category_id").isNotNull())
        .dropDuplicates(["category_id"])
    )

    categories_count = categories.count()
    print(f"Categories: {categories_count:,}")

    categories.write.mode("errorifexists").parquet(
        f"{OUTPUT}/category_tree"
    )

    print("\n=== 4. ITEM PROPERTIES ===")

    properties = (
        spark.read.parquet(PROPERTIES_PATH)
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
    )

    properties_count = properties.count()
    print(f"Item properties: {properties_count:,}")

    properties.write.mode("errorifexists").parquet(
        f"{OUTPUT}/item_properties"
    )

    print("\n=== PIPELINE SUMMARY ===")
    print(f"RUN_ID: {run_id}")
    print(f"EVENTS: {events_count:,}")
    print(f"INTERACTIONS: {interactions_count:,}")
    print(f"CATEGORIES: {categories_count:,}")
    print(f"ITEM_PROPERTIES: {properties_count:,}")
    print(f"OUTPUT: {OUTPUT}")
    print("\nSPARK_PREPROCESSING_SUCCESS")

finally:
    spark.stop()
