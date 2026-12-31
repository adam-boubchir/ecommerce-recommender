# E-commerce Recommender

## Présentation

Projet Big Data & Intelligence Artificielle visant à concevoir une plateforme de recommandation personnalisée pour le commerce électronique à partir du dataset RetailRocket.

La solution couvre l'ingestion, le stockage, le traitement distribué, la modélisation des préférences utilisateurs et la restitution des recommandations.

## Architecture

**Pipeline de données :**

Airbyte → RustFS → Apache Spark → Apache Hudi

**Pipeline de recommandation :**

Spark MLlib ALS → Recommandations personnalisées → Redis → Streamlit

**Orchestration et gestion des features :**

- Dagster : orchestration et vérification des composants.
- Feast : gestion et mise à disposition des features utilisateurs.

## Technologies utilisées

| Technologie | Rôle |
|---|---|
| Airbyte | Ingestion et synchronisation des données |
| RustFS | Stockage compatible S3 |
| Apache Spark | Traitement distribué |
| Apache Hudi | Stockage de tables transactionnelles |
| Spark MLlib ALS | Modélisation collaborative |
| Feast | Feature Store |
| Redis | Stockage et service des recommandations |
| Streamlit | Interface utilisateur |
| Dagster | Orchestration et monitoring |
| Docker | Conteneurisation des services |

## Résultats techniques validés

- 2 145 179 interactions dans la couche Silver.
- 298 445 visiteurs représentés dans les features Feast.
- 137 043 utilisateurs disposant de recommandations.
- 1 370 427 recommandations présentes dans Redis.
- Quatre connexions Airbyte avec des synchronisations réussies.
- Matérialisation réussie des six assets Dagster.

## Organisation du projet

- `app/` : interface Streamlit.
- `data/` : données sources et résultats locaux.
- `feast_repo/` : définitions du Feature Store.
- `ml/` : scripts de traitement et de recommandation.
- `models/` : modèles entraînés.
- `orchestration/` : assets et configuration Dagster.
- `serving/` : service de recommandation et intégration Redis.
- `reports/` : rapports et résultats d'analyse.

## Installation

1. Cloner le dépôt.
2. Créer les environnements Python adaptés.
3. Installer les dépendances depuis les fichiers requirements.
4. Configurer les variables d'environnement à partir de `.env.example`.
5. Démarrer les services Docker nécessaires.
6. Configurer Airbyte et RustFS.
7. Lancer Dagster et Streamlit selon les instructions du projet.

## Sécurité

Les identifiants d'accès doivent être fournis par variables d'environnement. Le fichier `.env` réel, les mots de passe et les données sensibles ne doivent jamais être publiés dans Git.

## Équipe

- Adam Boubchir
- Safaa Bouhouch