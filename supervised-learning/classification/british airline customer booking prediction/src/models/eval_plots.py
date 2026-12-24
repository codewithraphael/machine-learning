from math import ceil
from typing import Any, Mapping

import matplotlib.pyplot as plt
import mlflow
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)

from src.configs.config import PLOTS_DIR
from src.mlflow.experimental_tracking import init_tracking


def evaluation_plots(
    trained_models: Mapping[str, Any],
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    """Plot and log confusion matrices for all trained models."""
    init_tracking()

    ncols = 3
    nrows = max(1, ceil(len(trained_models) / ncols))
    with mlflow.start_run(run_name="Confusion matrices"):
        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=(12, 5 * nrows),
            squeeze=False,
        )

        for ax, (name, pipe) in zip(axes.flat, trained_models.items()):
            y_pred = pipe.predict(x_test)
            cm = confusion_matrix(y_test, y_pred)
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="viridis",
                ax=ax,
                cbar=False,
                linewidths=0.5,
            )
            ax.set_title(
                f"{name}\n"
                f"Accuracy: {accuracy_score(y_test, y_pred):.4f}\n"
                f"Precision: {precision_score(y_test, y_pred, zero_division=0):.4f}\n"
                f"Recall: {recall_score(y_test, y_pred, zero_division=0):.4f}\n"
                f"F1: {f1_score(y_test, y_pred, zero_division=0):.4f}"
            )

        for ax in axes.flat[len(trained_models) :]:
            ax.set_visible(False)

        fig.tight_layout()
        artifact_path = PLOTS_DIR / "all_models_confusion_matrices.png"
        fig.savefig(artifact_path)
        mlflow.log_artifact(str(artifact_path))
        plt.close(fig)


def plot_roc_curves(
    trained_models: Mapping[str, Any],
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    """Plot and log ROC curves for all trained models."""
    init_tracking()

    with mlflow.start_run(run_name="ROC curves"):
        fig, ax = plt.subplots(figsize=(10, 8))

        for name, pipe in trained_models.items():
            y_proba = pipe.predict_proba(x_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            roc_auc = auc(fpr, tpr)
            ax.plot(
                fpr,
                tpr,
                label=f"{name} (AUC = {roc_auc:.4f})",
                linewidth=2,
            )

        ax.plot([0, 1], [0, 1], "k--", label="Random Classifier", linewidth=2)
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel("False Positive Rate", fontsize=12)
        ax.set_ylabel("True Positive Rate", fontsize=12)
        ax.set_title("ROC Curves - All Models Comparison", fontsize=14, fontweight="bold")
        ax.legend(loc="lower right", fontsize=10)
        ax.grid(alpha=0.3)

        artifact_path = PLOTS_DIR / "roc_curves_all_models.png"
        fig.savefig(artifact_path, dpi=600, bbox_inches="tight")
        mlflow.log_artifact(str(artifact_path))
        plt.close(fig)
