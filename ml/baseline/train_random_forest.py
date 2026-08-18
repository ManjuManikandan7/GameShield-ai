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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline

from ml.baseline.preprocessing import URLPreprocessor, load_split
from ml.data.feature_extraction import URLFeatureExtractor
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


def train_random_forest(
    config_path: Path,
    train_path: Path,
    validation_path: Path,
    test_path: Path,
    output_dir: Path,
) -> Optional[ExperimentResult]:
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    experiment_id = f"rf_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"
    result = ExperimentResult(experiment_id, config)

    try:
        set_random_seeds(config.get("random_seed", 42))

        train_df = pd.read_csv(train_path)
        val_df = pd.read_csv(validation_path)
        test_df = pd.read_csv(test_path)

        url_col = config.get("url_column", "url")
        label_col = config.get("label_column", "label")

        extractor = URLFeatureExtractor()

        def featurize_urls(urls: list[str]) -> np.ndarray:
            features = []
            for url in urls:
                feats = extractor.extract_features(str(url))
                features.append([feats.get(k, 0) for k in config.get("features", list(feats.keys()))])
            return np.array(features, dtype=float)

        X_train = featurize_urls(train_df[url_col].astype(str).tolist())
        y_train_raw = train_df[label_col].astype(str).tolist()

        preprocessor = URLPreprocessor()
        preprocessor.fit(train_df[url_col].astype(str).tolist(), y_train_raw)
        y_train = preprocessor.encode_labels(y_train_raw)

        clf = RandomForestClassifier(
            n_estimators=config["hyperparameters"].get("n_estimators", 200),
            max_depth=config["hyperparameters"].get("max_depth", None),
            min_samples_split=config["hyperparameters"].get("min_samples_split", 2),
            class_weight=config["hyperparameters"].get("class_weight", "balanced"),
            random_state=config.get("random_seed", 42),
            n_jobs=-1,
        )

        logger.info("Training Random Forest for URL classification")
        start = time.time()
        clf.fit(X_train, y_train)
        result.training_time = time.time() - start

        X_val = featurize_urls(val_df[url_col].astype(str).tolist())
        y_val = preprocessor.encode_labels(val_df[label_col].astype(str).tolist())

        start = time.time()
        val_pred = clf.predict(X_val)
        result.inference_time = time.time() - start

        labels = preprocessor.label_encoder.classes_
        result.metrics = compute_classification_metrics(y_val, val_pred, labels=labels)
        result.security_metrics = compute_security_metrics(y_val, val_pred, labels=labels)

        model_dir = output_dir / "models" / experiment_id
        model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(clf, model_dir / "model.pkl")
        preprocessor.save(model_dir)
        result.model_path = str(model_dir / "model.pkl")

        save_confusion_matrix(
            result.metrics["confusion_matrix"],
            labels,
            output_dir / "reports" / "figures" / f"{experiment_id}_confusion_matrix.png",
            title=f"Random Forest URL - {experiment_id}",
        )

        logger.info("Experiment completed", extra={"experiment_id": experiment_id, "f1_macro": result.metrics.get("f1_macro")})
        return result

    except Exception as exc:
        logger.exception("Experiment failed")
        result.error = str(exc)
        return result
