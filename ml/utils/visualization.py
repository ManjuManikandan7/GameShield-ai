import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np

logger = logging.getLogger("gameshield.ml.visualization")


def save_confusion_matrix(cm, labels, output_path: Path, title: str = "Confusion Matrix"):
    """Save confusion matrix visualization."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        logger.warning("matplotlib/seaborn not installed; skipping confusion matrix plot")
        return

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Confusion matrix saved", extra={"path": str(output_path)})


def save_model_comparison(results: list[dict[str, Any]], output_path: Path):
    """Save model comparison chart."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not installed; skipping model comparison chart")
        return

    model_names = [r["model_name"] for r in results]
    f1_scores = [r["metrics"].get("f1_macro", 0.0) for r in results]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(model_names, f1_scores, color="steelblue")
    ax.set_ylabel("Macro F1")
    ax.set_title("Model Comparison")
    ax.set_ylim(0, 1)
    plt.xticks(rotation=45, ha="right")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Model comparison chart saved", extra={"path": str(output_path)})


def save_per_class_f1(results: list[dict[str, Any]], labels, output_path: Path):
    """Save per-class F1 chart."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        logger.warning("matplotlib not installed; skipping per-class F1 chart")
        return

    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 6))

    for i, result in enumerate(results):
        f1_values = [result["metrics"].get("per_class", {}).get(str(label), {}).get("f1", 0.0) for label in labels]
        offset = width * (i - len(results) / 2 + 0.5)
        ax.bar(x + offset, f1_values, width, label=result["model_name"])

    ax.set_ylabel("F1")
    ax.set_title("Per-Class F1 Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.legend()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Per-class F1 chart saved", extra={"path": str(output_path)})
