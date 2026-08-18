import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from ml.utils.metrics import compute_classification_metrics, compute_security_metrics
from ml.utils.visualization import save_confusion_matrix, save_model_comparison, save_per_class_f1

logger = logging.getLogger("gameshield.ml.baseline")


def evaluate_model(
    model,
    preprocessor,
    test_path: Path,
    text_column: str = "message_text",
    label_column: str = "label",
    output_dir: Optional[Path] = None,
    experiment_id: str = "evaluation",
    labels: Optional[list[str]] = None,
) -> dict[str, Any]:
    test_df = pd.read_csv(test_path)
    X_test = preprocessor.transform(test_df[text_column].astype(str).tolist())
    y_test = preprocessor.encode_labels(test_df[label_column].astype(str).tolist())

    y_pred = model.predict(X_test)

    if labels is None:
        labels = preprocessor.label_encoder.classes_

    metrics = compute_classification_metrics(y_test, y_pred, labels=labels)
    security_metrics = compute_security_metrics(y_test, y_pred, labels=labels)

    result = {
        "experiment_id": experiment_id,
        "metrics": metrics,
        "security_metrics": security_metrics,
        "evaluated_at": datetime.utcnow().isoformat(),
    }

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / f"{experiment_id}_metrics.json", "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, default=str)
        save_confusion_matrix(
            metrics["confusion_matrix"],
            labels,
            output_dir / "figures" / f"{experiment_id}_confusion_matrix.png",
            title=f"Evaluation - {experiment_id}",
        )

    logger.info("Evaluation completed", extra={"experiment_id": experiment_id, "f1_macro": metrics.get("f1_macro")})
    return result
