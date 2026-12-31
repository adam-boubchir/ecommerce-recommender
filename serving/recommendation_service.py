import json

from serving.redis.client import get_redis_client

REDIS_KEY = "ecommerce:recommendations:v2"

def get_recommendations(user_id: int, limit: int = 10) -> list[dict]:
    if not 1 <= limit <= 10:
        raise ValueError("limit doit être compris entre 1 et 10.")

    redis_client = get_redis_client()

    data = redis_client.hget(REDIS_KEY, str(user_id))

    if data is None:
        return []

    recommendations = json.loads(data)

    return recommendations[:limit]

if __name__ == "__main__":
    user_id = 838436

    results = get_recommendations(user_id)

    print(f"Recommandations pour l'utilisateur {user_id} :")

    for rec in results:
        print(
            f"Rang {rec['rank']} | "
            f"Produit {rec['item_id']} | "
            f"Score {rec['score']:.6f}"
        )
