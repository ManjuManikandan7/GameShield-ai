import csv
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from ml.utils.metrics import compute_classification_metrics, compute_security_metrics
from ml.utils.visualization import save_confusion_matrix

logger = logging.getLogger("gameshield.ml.baseline")


def load_model(model_path: Path) -> Pipeline:
    pipeline = joblib.load(model_path)
    logger.info("Model loaded", extra={"path": str(model_path)})
    return pipeline


def predict_text(model: Pipeline, text: str) -> dict[str, Any]:
    label_encoder = model.label_encoder
    prediction = model.predict([text])[0]
    label = label_encoder.inverse_transform([prediction])[0]
    try:
        proba = model.predict_proba([text])[0]
        confidence = float(max(proba))
    except Exception:
        confidence = None
    return {
        "label": str(label),
        "confidence": confidence,
        "prediction_index": int(prediction),
    }


def predict_url(model, url: str, feature_extractor, config: dict[str, Any]) -> dict[str, Any]:
    features = feature_extractor.extract_features(url)
    feature_vector = [[features.get(k, 0) for k in config.get("features", list(features.keys()))]]
    prediction = model.predict(feature_vector)[0]
    label_encoder = model.label_encoder
    label = label_encoder.inverse_transform([prediction])[0]
    try:
        proba = model.predict_proba(feature_vector)[0]
        confidence = float(max(proba))
    except Exception:
        confidence = None
    return {
        "label": str(label),
        "confidence": confidence,
        "prediction_index": int(prediction),
    }
