"""
visualizer.py

Generates the four figures referenced by reports/model_evaluation.md
and reports/data_quality_report.md, saved as PNGs in reports/figures/:

  - readmission_rate_by_age_group.png — bar chart of 30-day readmission
    rate per age group (from data/cleaned/cleaned_data.csv).
  - feature_importance.png — top-15 XGBoost feature importances.
  - roc_curve.png — ROC curves for both trained models, overlaid.
  - missing_data_heatmap.png — missingness pattern across raw columns
    (a random sample of rows, for readability) from data/raw/diabetic_data.csv.

The feature-importance and ROC-curve charts need a trained model and a
held-out test set; rather than depend on a pickled model file, this
script imports predictor.run_training_pipeline() and retrains directly
(a few seconds on this dataset) so it can be run standalone.
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from sklearn.metrics import roc_curve

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data_loader import load_encounters_dataframe
from src.feature_engineer import CLEANED_DATA_PATH
from src.predictor import get_feature_importance, run_training_pipeline

FIGURES_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "reports", "figures"))

AGE_GROUP_ORDER = ["Young", "Middle-aged", "Senior", "Elderly"]

# Clinical chart styling, matching the web app: white plot area, teal as
# the primary series, light-surface risk colours (moderate/high) for
# secondary series and alerts, ink text and mint-border gridlines.
PALETTE = {
    "primary": "#0F766E",    # scrubs teal
    "secondary": "#B45309",  # risk: moderate
    "alert": "#B91C1C",      # risk: high
    "ink": "#12232E",
    "muted": "#4F6470",
    "grid": "#C5DDD8",
    "background": "#E4F2EF",
}

sns.set_theme(
    style="whitegrid",
    rc={
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": PALETTE["grid"],
        "grid.color": PALETTE["grid"],
        "text.color": PALETTE["ink"],
        "axes.labelcolor": PALETTE["ink"],
        "axes.titlecolor": PALETTE["ink"],
        "xtick.color": PALETTE["muted"],
        "ytick.color": PALETTE["muted"],
        "font.family": "sans-serif",
        "font.sans-serif": ["IBM Plex Sans", "DejaVu Sans"],
        "axes.titleweight": "semibold",
    },
)


def _savefig(fig, filename):
    os.makedirs(FIGURES_DIR, exist_ok=True)
    path = os.path.join(FIGURES_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[visualizer] Saved {path}")
    return path


def plot_readmission_rate_by_age_group(cleaned_df=None):
    if cleaned_df is None:
        cleaned_df = pd.read_csv(CLEANED_DATA_PATH)

    rates = (
        cleaned_df.groupby("age_group")["readmitted_30d"]
        .mean()
        .reindex(AGE_GROUP_ORDER)
        * 100
    )

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(rates.index, rates.values, color=PALETTE["primary"])
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set_ylabel("30-Day Readmission Rate (%)")
    ax.set_xlabel("Age Group")
    ax.set_title("30-Day Readmission Rate by Age Group")
    ax.set_ylim(0, max(rates.values) * 1.25)
    return _savefig(fig, "readmission_rate_by_age_group.png")


def plot_feature_importance(model, feature_columns, top_n=15):
    importances = get_feature_importance(model, feature_columns, top_n=top_n).sort_values()

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(importances.index, importances.values, color=PALETTE["primary"])
    ax.set_xlabel("XGBoost Feature Importance (gain)")
    ax.set_title(f"Top {top_n} Features — 30-Day Readmission Model")
    return _savefig(fig, "feature_importance.png")


def plot_roc_curve(models, y_test):
    fig, ax = plt.subplots(figsize=(6, 6))
    # Distinct line styles as well as colours, so the curves stay
    # distinguishable without relying on colour alone.
    styles = [(PALETTE["primary"], "-"), (PALETTE["secondary"], "--")]

    for (name, result), (color, linestyle) in zip(models.items(), styles):
        probabilities = result["metrics"]["probabilities"]
        fpr, tpr, _ = roc_curve(y_test, probabilities)
        auc = result["metrics"]["auc_roc"]
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})", color=color, linestyle=linestyle, linewidth=2)

    ax.plot([0, 1], [0, 1], linestyle=":", color=PALETTE["muted"], label="Random (AUC = 0.500)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — 30-Day Readmission Prediction")
    ax.legend(loc="lower right")
    return _savefig(fig, "roc_curve.png")


def plot_missing_data_heatmap(raw_df=None, sample_size=500, random_state=42):
    if raw_df is None:
        raw_df = load_encounters_dataframe()

    sample = raw_df.sample(n=min(sample_size, len(raw_df)), random_state=random_state)
    missing_pct = sample.isna().mean().sort_values(ascending=False)
    columns_with_gaps = missing_pct[missing_pct > 0].index.tolist()

    if not columns_with_gaps:
        columns_with_gaps = missing_pct.index.tolist()

    missing_matrix = sample[columns_with_gaps].isna()

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        missing_matrix.T, cbar=False, cmap=[PALETTE["background"], PALETTE["alert"]],
        yticklabels=True, xticklabels=False, ax=ax,
    )
    ax.legend(
        handles=[
            Patch(facecolor=PALETTE["alert"], label="Missing"),
            Patch(facecolor=PALETTE["background"], edgecolor=PALETTE["grid"], label="Present"),
        ],
        loc="upper right", bbox_to_anchor=(1.0, 1.12), ncol=2, frameon=False,
    )
    ax.set_title(f"Missing Data Pattern — columns with any gaps (sample of {len(sample):,} encounters)")
    ax.set_xlabel("Encounters (sampled)")
    ax.set_ylabel("")
    return _savefig(fig, "missing_data_heatmap.png")


def generate_all_figures():
    cleaned_df = pd.read_csv(CLEANED_DATA_PATH)
    plot_readmission_rate_by_age_group(cleaned_df)

    raw_df = load_encounters_dataframe()
    plot_missing_data_heatmap(raw_df)

    pipeline_results = run_training_pipeline()
    xgb_model = pipeline_results["models"]["XGBoost"]["model"]
    plot_feature_importance(xgb_model, pipeline_results["feature_columns"])
    plot_roc_curve(pipeline_results["models"], pipeline_results["y_test"])


if __name__ == "__main__":
    generate_all_figures()
