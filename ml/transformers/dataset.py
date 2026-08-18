import json
import logging
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from torch.utils.data import Dataset

logger = logging.getLogger("gameshield.ml.transformers")


class GameShieldTransformerDataset(Dataset):
    """Dataset adapter for Hugging Face transformer models.

    Wraps GameShield CSV data and tokenizes text using a Hugging Face tokenizer.
    """

    def __init__(
        self,
        csv_path: Path,
        tokenizer: Any,
        max_length: int = 128,
        text_column: str = "message_text",
        label_column: str = "label",
        label_to_id: Optional[dict[str, int]] = None,
    ):
        self.csv_path = Path(csv_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.text_column = text_column
        self.label_column = label_column
        self.df: Optional[pd.DataFrame] = None
        self.label_to_id = label_to_id or {}
        self.id_to_label = {v: k for k, v in self.label_to_id.items()}
        self.data_status: str = "REAL_DATA"

    def load(self) -> pd.DataFrame:
        if not self.csv_path.exists():
            raise FileNotFoundError(f"Dataset file not found: {self.csv_path}")
        self.df = pd.read_csv(self.csv_path)
        logger.info("Transformer dataset loaded", extra={"path": str(self.csv_path), "records": len(self.df)})
        return self.df

    def build_label_mapping(self) -> dict[str, int]:
        if self.df is None:
            raise RuntimeError("Dataset not loaded. Call load() first.")
        labels = sorted(self.df[self.label_column].astype(str).str.strip().str.upper().unique())
        self.label_to_id = {label: idx for idx, label in enumerate(labels)}
        self.id_to_label = {idx: label for label, idx in self.label_to_id.items()}
        logger.info("Label mapping built", extra={"labels": labels})
        return dict(self.label_to_id)

    def save_label_mapping(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "label_to_id": self.label_to_id,
                    "id_to_label": {str(k): v for k, v in self.id_to_label.items()},
                    "data_status": self.data_status,
                },
                f,
                indent=2,
            )
        logger.info("Label mapping saved", extra={"path": str(path)})

    def load_label_mapping(self, path: Path) -> None:
        with open(path, "r", encoding="utf-8") as f:
            mapping = json.load(f)
        self.label_to_id = mapping["label_to_id"]
        self.id_to_label = {int(k): v for k, v in mapping["id_to_label"].items()}
        self.data_status = mapping.get("data_status", "UNKNOWN")
        logger.info("Label mapping loaded", extra={"path": str(path), "data_status": self.data_status})

    def __len__(self) -> int:
        if self.df is None:
            self.load()
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if self.df is None:
            self.load()
        row = self.df.iloc[idx]
        text = str(row[self.text_column])
        label = str(row[self.label_column]).strip().upper()
        label_id = self.label_to_id.get(label, 0)

        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": label_id,
        }
