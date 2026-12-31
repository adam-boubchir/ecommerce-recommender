import os
from pathlib import Path

import dagster as dg
import redis
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(PROJECT_ROOT / ".env")

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "als_runs"
    / "retailrocket_als_20261229_103434"
)

RECOMMENDATIONS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "recommendations"
    / "als_run=20261229_103434"
)

REDIS_KEY = "ecommerce:recommendations:v2"


@dg.asset
def source_data_status() -> dict:
    """Vérifie la présence des données sources RetailRocket."""

    events_file = PROJECT_ROOT / "data" / "raw" / "events.csv"

    if not events_file.exists():
        raise FileNotFoundError(f"Fichier introuvable : {events_file}")

    size_mb = round(events_file.stat().st_size / (1024 * 1024), 2)

    return {
        "events_file": str(events_file),
        "size_mb": size_mb,
        "status": "available",
    }


@dg.asset
def als_model_status(source_data_status: dict) -> dict:
    """Vérifie la présence du modèle ALS entraîné."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Modèle introuvable : {MODEL_PATH}")

    required_directories = ["userFactors", "itemFactors", "metadata"]

    missing = [
        name for name in required_directories
        if not (MODEL_PATH / name).is_dir()
    ]

    if missing:
        raise RuntimeError(f"Éléments manquants dans le modèle : {missing}")

    return {
        "model_path": str(MODEL_PATH),
        "status": "available",
    }


@dg.asset
def recommendations_status(als_model_status: dict) -> dict:
    """Vérifie les recommandations Parquet existantes."""

    if not RECOMMENDATIONS_PATH.exists():
        raise FileNotFoundError(
            f"Recommandations introuvables : {RECOMMENDATIONS_PATH}"
        )

    success_file = RECOMMENDATIONS_PATH / "_SUCCESS"

    if not success_file.exists():
        raise RuntimeError("Le fichier _SUCCESS est absent.")

    parquet_files = list(RECOMMENDATIONS_PATH.glob("part-*.parquet"))

    if not parquet_files:
        raise RuntimeError("Aucun fichier Parquet trouvé.")

    return {
        "recommendations_path": str(RECOMMENDATIONS_PATH),
        "parquet_files": len(parquet_files),
        "status": "available",
    }


@dg.asset
def redis_status(recommendations_status: dict) -> dict:
    """Vérifie la connexion Redis et la présence des recommandations."""

    password = os.getenv("REDIS_PASSWORD")

    if not password:
        raise RuntimeError("REDIS_PASSWORD est absent du fichier .env.")

    client = redis.Redis(
        host=os.getenv("REDIS_HOST", "127.0.0.1"),
        port=int(os.getenv("REDIS_PORT", "6379")),
        password=password,
        decode_responses=True,
        socket_connect_timeout=5,
        socket_timeout=5,
    )

    if not client.ping():
        raise RuntimeError("Redis ne répond pas.")

    key_exists = bool(client.exists(REDIS_KEY))
    recommendation_users = client.hlen(REDIS_KEY) if key_exists else 0

    if not key_exists:
        raise RuntimeError(f"La clé Redis {REDIS_KEY} est absente.")

    return {
        "redis_connection": "connected",
        "redis_key": REDIS_KEY,
        "users_with_recommendations": recommendation_users,
        "status": "available",
    }
