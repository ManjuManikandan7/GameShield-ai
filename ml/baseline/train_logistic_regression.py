import csv
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ml.baseline.preprocessing import TextPreprocessor
from ml.utils.metrics import compute_classification_metrics, compute_security_metrics
from ml.utils.reproducibility import get_environment_info, set_random_seeds
from ml.utils.visualization import save_confusion_matrix

logger = logging.getLogger("gameshield.ml.baseline")


class ExperimentResult:
    def __init__(self, experiment_id: str, config: dict[str, Any]):
        self.experiment_id = experiment_id
        self.config = config
        self.metrics: dict[str, Any] = {}
        self.security_metrics: dict[str, Any] = {}
        self.training_time: float = 0.0
        self.inference_time: float = 0.0
        self.created_at = datetime.utcnow().isoformat()
        self.model_path: Optional[str] = None
        self.error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "model_name": self.config.get("model_name", "unknown"),
            "dataset_version": self.config.get("dataset_version", "unknown"),
            "features": self.config.get("features", []),
            "hyperparameters": self.config.get("hyperparameters", {}),
            "random_seed": self.config.get("random_seed", 42),
            "training_time": self.training_time,
            "inference_time": self.inference_time,
            "metrics": self.metrics,
            "security_metrics": self.security_metrics,
            "created_at": self.created_at,
            "model_path": self.model_path,
            "error": self.error,
        }


def train_logistic_regression(
    config_path: Path,
    train_path: Path,
    validation_path: Path,
    test_path: Path,
    output_dir: Path,
) -> Optional[ExperimentResult]:
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    experiment_id = f"logreg_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"
    result = ExperimentResult(experiment_id, config)

    try:
        set_random_seeds(config.get("random_seed", 42))
        train_df = pd.read_csv(train_path)
        val_df = pd.read_csv(validation_path)
        test_df = pd.read_csv(test_path)

        text_col = config.get("text_column", "message_text")
        label_col = config.get("label_column", "label")

        preprocessor = TextPreprocessor(
            max_features=config["hyperparameters"].get("max_features", 10000),
            min_df=config["hyperparameters"].get("min_df", 2),
            ngram_range=tuple(config["hyperparameters"].get("ngram_range", [1, 2])),
        )

        logger.info("Fitting preprocessor on training data")
        preprocessor.fit(train_df[text_col].astype(str).tolist(), train_df[label_col].astype(str).tolist())

        X_train = preprocessor.transform(train_df[text_col].astype(str).tolist())
        y_train = preprocessor.encode_labels(train_df[label_col].astype(str).tolist())

        clf = LogisticRegression(
            C=config["hyperparameters"].get("C", 1.0),
            class_weight=config["hyperparameters"].get("class_weight", "balanced"),
            max_iter=config["hyperparameters"].get("max_iter", 1000),
            random_state=config.get("random_seed", 42),
            n_jobs=-1,
        )

        logger.info("Training Logistic Regression")
        start = time.time()
        clf.fit(X_train, y_train)
        result.training_time = time.time() - start

        pipeline = Pipeline([
            ("tfidf", preprocessor.vectorizer),
            ("clf", clf),
        ])
        pipeline.label_encoder = preprocessor.label_encoder

        X_val = preprocessor.transform(val_df[text_col].astype(str).tolist())
        y_val = preprocessor.encode_labels(val_df[label_col].astype(str).tolist())

        start = time.time()
        val_pred = pipeline.predict(X_val)
        result.inference_time = time.time() - start

        labels = preprocessor.label_encoder.classes_
        result.metrics = compute_classification_metrics(y_val, val_pred, labels=labels)
        result.security_metrics = compute_security_metrics(y_val, val_pred, labels=labels)

        model_dir = output_dir / "models" / experiment_id
        model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, model_dir / "model.pkl")
        preprocessor.save(model_dir)
        result.model_path = str(model_dir / "model.pkl")

        save_confusion_matrix(
            result.metrics["confusion_matrix"],
            labels,
            output_dir / "reports" / "figures" / f"{experiment_id}_confusion_matrix.png",
            title=f"Logistic Regression - {experiment_id}",
        )

        logger.info("Experiment completed", extra={"experiment_id": experiment_id, "f1_macro": result.metrics.get("f1_macro")})
        return result

    except Exception as exc:
        logger.exception("Experiment failed")
        result.error = str(exc)
        return result
