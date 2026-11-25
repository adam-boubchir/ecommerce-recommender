
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    size,
    expr,
    avg,
    stddev
)
from pyspark.ml.recommendation import ALSModel


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "als_model_v3"

spark = (
    SparkSession.builder
    .appName("Analyze-ALS-Item-Factors")
    .master("local[2]")
    .config("spark.driver.memory", "2g")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

try:

    print("\n===== CHARGEMENT DU MODELE =====")

    model = ALSModel.load(str(MODEL_PATH))

    print("\n===== ANALYSE DES FACTEURS PRODUITS =====")

    item_factors = model.itemFactors

    print("Nombre de produits :", item_factors.count())

    item_factors.select(
        "id",
        size("features").alias("rank")
    ).show(10, truncate=False)

    factor_stats = item_factors.select(
        expr("""
            aggregate(
                features,
                cast(0.0 as double),
                (acc, x) -> acc + x * x
            )
        """).alias("squared_norm")
    )

    factor_stats = factor_stats.select(
        expr("sqrt(squared_norm)").alias("norm")
    )

    print("\n===== NORMES DES FACTEURS =====")

    factor_stats.select(
        avg("norm").alias("average_norm"),
        stddev("norm").alias("std_norm")
    ).show()

    print("\n===== TOP 20 DES PLUS GRANDES NORMES =====")

    item_factors.select(
        "id",
        expr("""
            sqrt(
                aggregate(
                    features,
                    cast(0.0 as double),
                    (acc, x) -> acc + x * x
                )
            )
        """).alias("factor_norm")
    ).orderBy(
        col("factor_norm").desc()
    ).show(20, truncate=False)

finally:
    spark.stop()
