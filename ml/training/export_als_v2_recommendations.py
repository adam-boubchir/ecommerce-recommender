
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import count, countDistinct


PROJECT_ROOT = Path(__file__).resolve().parents[2]

BATCH_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "als_v2_eval_temp_safe"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "als_v2_recommendations"
)


def main():

    spark = (
        SparkSession.builder
        .appName("Export-ALS-V2-Recommendations")
        .master("local[2]")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    try:
        print("\n===== FUSION DES RECOMMANDATIONS ALS V2 =====")

        batch_paths = sorted(
            str(path)
            for path in BATCH_PATH.glob("batch_*")
            if path.is_dir()
        )

        print("Nombre de lots trouvés :", len(batch_paths))

        if len(batch_paths) != 289:
            raise ValueError(
                f"289 lots attendus, {len(batch_paths)} trouvés."
            )

        recommendations = spark.read.parquet(*batch_paths)

        print("\n===== VERIFICATION =====")

        recommendations = recommendations.dropDuplicates(
            ["user_id", "item_id"]
        )

        total = recommendations.count()
        users = recommendations.select("user_id").distinct().count()
        products = recommendations.select("item_id").distinct().count()

        print("Nombre de recommandations :", total)
        print("Nombre d'utilisateurs :", users)
        print("Nombre de produits :", products)

        print("\n===== SAUVEGARDE =====")

        if OUTPUT_PATH.exists():
            raise FileExistsError(
                f"Le dossier existe déjà : {OUTPUT_PATH}. "
                "Ne pas l'écraser."
            )

        recommendations.write.mode("errorifexists").parquet(
            str(OUTPUT_PATH)
        )

        print("Résultat sauvegardé dans :", OUTPUT_PATH)
        print("\nExport ALS V2 terminé avec succès !")

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
