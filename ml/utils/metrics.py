import logging
import platform
import sys
from datetime import datetime
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger("gameshield.ml.metrics")


def compute_classification_metrics(y_true, y_pred, y_proba=None, labels=None):
    """Compute classification metrics."""
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }

    if y_proba is not None and len(np.unique(y_true)) > 1:
        try:
            metrics["roc_auc_macro"] = roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro")
        except ValueError:
            metrics["roc_auc_macro"] = None
    else:
        metrics["roc_auc_macro"] = None

    per_class = {}
    for label in labels:
        mask = y_true == label
        if mask.sum() == 0:
            continue
        per_class[str(label)] = {
            "precision": precision_score(y_true, y_pred, average=None, labels=labels, zero_division=0)[list(labels).index(label)],
            "recall": recall_score(y_true, y_pred, average=None, labels=labels, zero_division=0)[list(labels).index(label)],
            "f1": f1_score(y_true, y_pred, average=None, labels=labels, zero_division=0)[list(labels).index(label)],
            "support": int(mask.sum()),
        }
    metrics["per_class"] = per_class

    return metrics


def compute_security_metrics(y_true, y_pred, labels):
    """Compute security-specific metrics for PHISHING and SOCIAL_ENGINEERING."""
    metrics = {}
    for target_label in ["PHISHING", "SOCIAL_ENGINEERING"]:
        if target_label not in labels:
            continue
        idx = list(labels).index(target_label)
        tp = ((y_true == target_label) & (y_pred == target_label)).sum()
        fp = ((y_true != target_label) & (y_pred == target_label)).sum()
        fn = ((y_true == target_label) & (y_pred != target_label)).sum()
        tn = ((y_true != target_label) & (y_pred != target_label)).sum()

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

        metrics[target_label] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "false_positive_rate": float(fpr),
        }
    return metrics
