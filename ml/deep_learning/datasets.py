import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import torch
from torch.utils.data import Dataset

logger = logging.getLogger("gameshield.ml.deep_learning")


class BaseTextDataset(Dataset, ABC):
    """Abstract base class for text classification datasets."""

    def __init__(self):
        self.texts: list[str] = []
        self.labels: list[str] = []
        self.label_to_id: dict[str, int] = {}
        self.id_to_label: dict[int, str] = {}
        self.data_status: str = "REAL_DATA"

    @abstractmethod
    def __len__(self) -> int:
        pass

    @abstractmethod
    def __getitem__(self, idx: int) -> dict[str, Any]:
        pass

    def get_label_mapping(self) -> dict[str, int]:
        return dict(self.label_to_id)

    def save_label_mapping(self, path: Path) -> None:
        import json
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
        import json
        with open(path, "r", encoding="utf-8") as f:
            mapping = json.load(f)
        self.label_to_id = mapping["label_to_id"]
        self.id_to_label = {int(k): v for k, v in mapping["id_to_label"].items()}
        self.data_status = mapping.get("data_status", "UNKNOWN")
        logger.info("Label mapping loaded", extra={"path": str(path), "data_status": self.data_status})


class SyntheticGameShieldDataset(BaseTextDataset):
    """Synthetic dataset for smoke testing deep learning pipelines.

    DATA_STATUS = "SYNTHETIC_TEST_ONLY"
    These samples are NOT real research data.
    """

    SYNTHETIC_SAMPLES = [
        {
            "message_text": "SYNTHETIC TEST: You won free diamonds! Click here to claim.",
            "label": "PHISHING",
            "attack_type": "FAKE_REWARD",
            "source_type": "synthetic_test",
            "data_status": "SYNTHETIC_TEST_ONLY",
        },
        {
            "message_text": "SYNTHETIC TEST: Admin team requires your password for verification.",
            "label": "SOCIAL_ENGINEERING",
            "attack_type": "ACCOUNT_VERIFICATION",
            "source_type": "synthetic_test",
            "data_status": "SYNTHETIC_TEST_ONLY",
        },
        {
            "message_text": "SYNTHETIC TEST: Hello friend, want to join my gaming guild?",
            "label": "SAFE",
            "attack_type": "OTHER",
            "source_type": "synthetic_test",
            "data_status": "SYNTHETIC_TEST_ONLY",
        },
        {
            "message_text": "SYNTHETIC TEST: Your account will be banned unless you verify now.",
            "label": "PHISHING",
            "attack_type": "URGENCY_SCAM",
            "source_type": "synthetic_test",
            "data_status": "SYNTHETIC_TEST_ONLY",
        },
        {
            "message_text": "SYNTHETIC TEST: Limited time offer! Free currency for new players.",
            "label": "SUSPICIOUS",
            "attack_type": "FREE_CURRENCY",
            "source_type": "synthetic_test",
            "data_status": "SYNTHETIC_TEST_ONLY",
        },
        {
            "message_text": "SYNTHETIC TEST: Tournament prize waiting. Click link to accept.",
            "label": "PHISHING",
            "attack_type": "TOURNAMENT_SCAM",
            "source_type": "synthetic_test",
            "data_status": "SYNTHETIC_TEST_ONLY",
        },
        {
            "message_text": "SYNTHETIC TEST: Official support here. Please share your login details.",
            "label": "SOCIAL_ENGINEERING",
            "attack_type": "IMPERSONATION",
            "source_type": "synthetic_test",
            "data_status": "SYNTHETIC_TEST_ONLY",
        },
        {
            "message_text": "SYNTHETIC TEST: Match starting soon in 5 minutes.",
            "label": "SAFE",
            "attack_type": "OTHER",
            "source_type": "synthetic_test",
            "data_status": "SYNTHETIC_TEST_ONLY",
        },
        {
            "message_text": "SYNTHETIC TEST: Click http://suspicious-link.xyz to get rare skin.",
            "label": "PHISHING",
            "attack_type": "MALICIOUS_URL",
            "source_type": "synthetic_test",
            "data_status": "SYNTHETIC_TEST_ONLY",
        },
        {
            "message_text": "SYNTHETIC TEST: Your friend sent you a gift. Open now.",
            "label": "SUSPICIOUS",
            "attack_type": "FAKE_REWARD",
            "source_type": "synthetic_test",
            "data_status": "SYNTHETIC_TEST_ONLY",
        },
        {
            "message_text": "SYNTHETIC TEST: Security alert. Update your password immediately.",
            "label": "SOCIAL_ENGINEERING",
            "attack_type": "ACCOUNT_VERIFICATION",
            "source_type": "synthetic_test",
            "data_status": "SYNTHETIC_TEST_ONLY",
        },
        {
            "message_text": "SYNTHETIC TEST: Welcome to the lobby. Good luck!",
            "label": "SAFE",
            "attack_type": "OTHER",
            "source_type": "synthetic_test",
            "data_status": "SYNTHETIC_TEST_ONLY",
        },
    ]

    def __init__(self, samples: Optional[list[dict[str, Any]]] = None):
        super().__init__()
        if samples is None:
            samples = self.SYNTHETIC_SAMPLES
        self._load_samples(samples)
        self.data_status = "SYNTHETIC_TEST_ONLY"

    def _load_samples(self, samples: list[dict[str, Any]]) -> None:
        labels = sorted({s["label"] for s in samples})
        self.label_to_id = {label: idx for idx, label in enumerate(labels)}
        self.id_to_label = {idx: label for label, idx in self.label_to_id.items()}
        self.texts = [str(s["message_text"]) for s in samples]
        self.labels = [s["label"] for s in samples]
        self.metadata = samples

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "text": self.texts[idx],
            "label_id": self.label_to_id[self.labels[idx]],
            "label": self.labels[idx],
            "metadata": self.metadata[idx],
        }
