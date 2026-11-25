
from pathlib import Path
import csv
import matplotlib.pyplot as plt


# =====================================================
# PATHS
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CSV_PATH = PROJECT_ROOT / "ml" / "training" / "experiment_results.csv"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# LOAD EXPERIMENT RESULTS
# =====================================================

models_to_compare = [
    "Popularity_baseline_v2",
    "ALS_V3",
    "ALS_V2_reevaluated"
]

results = {}

with CSV_PATH.open("r", encoding="utf-8", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        if row["model"] in models_to_compare:
            results[row["model"]] = {
                "precision": float(row["precision_at_10"]),
                "recall": float(row["recall_at_10"]),
                "coverage": float(row["catalog_coverage"])
            }


# Check that all models are present
missing_models = [
    model for model in models_to_compare
    if model not in results
]

if missing_models:
    raise ValueError(f"Missing models in CSV: {missing_models}")


# =====================================================
# PREPARE DATA
# =====================================================

models = [
    "Popularity Baseline V2",
    "ALS V3",
    "ALS V2 (Reevaluated)"
]

keys = [
    "Popularity_baseline_v2",
    "ALS_V3",
    "ALS_V2_reevaluated"
]

precision = [results[k]["precision"] for k in keys]
recall = [results[k]["recall"] for k in keys]

# Convert coverage from decimal to percentage
coverage = [results[k]["coverage"] * 100 for k in keys]


# =====================================================
# VISUALIZATION FUNCTION
# =====================================================

def create_comparison_chart(
    values,
    title,
    ylabel,
    filename,
    color,
    value_format="{:.4f}"
):

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(
        models,
        values,
        color=color,
        width=0.55,
        edgecolor="black",
        linewidth=0.7
    )

    # Titles and labels
    ax.set_title(
        title,
        fontsize=15,
        fontweight="bold",
        pad=15
    )

    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_xlabel("Recommendation Models", fontsize=11)

    # Grid
    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.35
    )

    ax.set_axisbelow(True)

    # Values above bars
    ax.bar_label(
        bars,
        labels=[
            value_format.format(value)
            for value in values
        ],
        padding=5,
        fontsize=10,
        fontweight="bold"
    )

    # Remove unnecessary borders
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.xticks(rotation=10, ha="right")

    plt.tight_layout()

    # Save figure
    output_path = OUTPUT_DIR / filename

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"Graphique sauvegardé : {output_path}")

    plt.close(fig)


# =====================================================
# GENERATE PRECISION@10 GRAPH
# =====================================================

create_comparison_chart(
    values=precision,
    title="Precision@10 Comparison",
    ylabel="Precision@10",
    filename="precision_comparison.png",
    color="#2878B5",
    value_format="{:.4f}"
)


# =====================================================
# GENERATE RECALL@10 GRAPH
# =====================================================

create_comparison_chart(
    values=recall,
    title="Recall@10 Comparison",
    ylabel="Recall@10",
    filename="recall_comparison.png",
    color="#2A9D8F",
    value_format="{:.4f}"
)


# =====================================================
# GENERATE CATALOG COVERAGE GRAPH
# =====================================================

create_comparison_chart(
    values=coverage,
    title="Catalog Coverage Comparison",
    ylabel="Catalog Coverage (%)",
    filename="coverage_comparison.png",
    color="#E09F3E",
    value_format="{:.2f}%"
)


# =====================================================
# FINISH
# =====================================================

print("\nAll comparison charts generated successfully!")
print(f"Output directory: {OUTPUT_DIR}")
