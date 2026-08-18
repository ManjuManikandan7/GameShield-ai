import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ml.deep_learning.tokenization import SimpleTokenizer
from ml.deep_learning.datasets import SyntheticGameShieldDataset
from ml.deep_learning.utils import TextClassificationDataset, load_synthetic_dataset
from ml.utils.metrics import compute_classification_metrics, compute_security_metrics
from ml.utils.visualization import save_confusion_matrix

logger = logging.getLogger("gameshield.ml.deep_learning")


def evaluate_deep_model(
    model: torch.nn.Module,
    split: str = "test",
    output_dir: Path = None,
    experiment_id: str = "dl_eval",
    device: torch.device = None,
) -> dict[str, Any]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset, tokenizer = load_synthetic_dataset()
    texts = dataset.texts
    labels = [dataset.label_to_id[l] for l in dataset.labels]

    model = model.to(device)
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for text, label in zip(texts, labels):
            input_ids = torch.tensor(tokenizer.encode(text), dtype=torch.long).unsqueeze(0).to(device)
            logits = model(input_ids)
            pred = torch.argmax(logits, dim=1).item()
            all_preds.append(pred)
            all_labels.append(label)

    labels_list = list(dataset.label_to_id.values())
    metrics = compute_classification_metrics(np.array(all_labels), np.array(all_preds), labels=labels_list)
    security_metrics = compute_security_metrics(np.array(all_labels), np.array(all_preds), labels=labels_list)

    result = {
        "experiment_id": experiment_id,
        "data_status": "SYNTHETIC_TEST_ONLY",
        "research_valid": False,
        "split": split,
        "metrics": metrics,
        "security_metrics": security_metrics,
    }

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        save_confusion_matrix(
            metrics["confusion_matrix"],
            list(dataset.label_to_id.keys()),
            output_dir / f"{experiment_id}_confusion_matrix.png",
            title=f"Deep Learning Evaluation - {experiment_id}",
        )

    logger.info("Deep learning evaluation completed", extra={"experiment_id": experiment_id})
    return result
