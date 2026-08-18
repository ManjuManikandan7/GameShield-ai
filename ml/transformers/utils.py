import logging
from pathlib import Path
from typing import Any, Optional

import joblib
import pandas as pd
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger("gameshield.ml.transformers.utils")


class HuggingFaceDatasetAdapter:
    """Adapter for Hugging Face dataset format compatible with GameShield data."""

    def __init__(self, csv_path: Path, text_column: str = "message_text", label_column: str = "label"):
        self.csv_path = Path(csv_path)
        self.text_column = text_column
        self.label_column = label_column
        self.df: Optional[pd.DataFrame] = None
        self.label_encoder: Optional[LabelEncoder] = None

    def load(self) -> pd.DataFrame:
        self.df = pd.read_csv(self.csv_path)
        logger.info("Dataset loaded", extra={"path": str(self.csv_path), "records": len(self.df)})
        return self.df

    def prepare_labels(self) -> "HuggingFaceDatasetAdapter":
        if self.df is None:
            raise RuntimeError("Dataset not loaded. Call load() first.")
        self.label_encoder = LabelEncoder()
        self.df["label_id"] = self.label_encoder.fit_transform(self.df[self.label_column].astype(str))
        logger.info("Labels prepared", extra={"classes": self.label_encoder.classes_.tolist()})
        return self

    def save_label_encoder(self, directory: Path) -> None:
        if self.label_encoder is None:
            raise RuntimeError("Label encoder not prepared.")
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.label_encoder, directory / "label_encoder.pkl")
        logger.info("Label encoder saved", extra={"directory": str(directory)})

    def load_label_encoder(self, directory: Path) -> None:
        self.label_encoder = joblib.load(directory / "label_encoder.pkl")
        logger.info("Label encoder loaded", extra={"directory": str(directory)})

    def to_dict(self) -> dict[str, Any]:
        if self.df is None:
            raise RuntimeError("Dataset not loaded.")
        return self.df[[self.text_column, "label_id"]].to_dict(orient="records")
