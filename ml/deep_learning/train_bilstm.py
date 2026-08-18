import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from ml.deep_learning.datasets import SyntheticGameShieldDataset
from ml.deep_learning.tokenization import SimpleTokenizer
from ml.deep_learning.bilstm_model import BiLSTMClassifier
from ml.utils.reproducibility import set_random_seeds

logger = logging.getLogger("gameshield.ml.deep_learning")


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
        self.data_status: str = "SYNTHETIC_TEST_ONLY"
        self.research_valid: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "model_name": self.config.get("model_name", "unknown"),
            "model_type": self.config.get("model_type", "deep_learning"),
            "dataset_version": self.config.get("dataset_version", "synthetic_test"),
            "data_status": self.data_status,
            "research_valid": self.research_valid,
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


def train_bilstm(config_path: Path, output_dir: Path) -> Optional[ExperimentResult]:
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    experiment_id = f"bilstm_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"
    result = ExperimentResult(experiment_id, config)

    try:
        set_random_seeds(config.get("random_seed", 42))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("Using device", extra={"device": str(device)})

        dataset = SyntheticGameShieldDataset()
        texts = dataset.texts
        labels = [dataset.label_to_id[l] for l in dataset.labels]

        tokenizer = SimpleTokenizer(
            max_vocab_size=config["hyperparameters"].get("max_vocab_size", 1000),
            max_seq_len=config["hyperparameters"].get("max_seq_len", 64),
        )
        tokenizer.fit(texts)

        train_dataset = TextClassificationDataset(texts, labels, tokenizer)
        train_loader = DataLoader(train_dataset, batch_size=config["hyperparameters"].get("batch_size", 8), shuffle=True)

        model = BiLSTMClassifier(
            vocab_size=len(tokenizer.vocab),
            num_classes=len(dataset.label_to_id),
            embedding_dim=config["hyperparameters"].get("embedding_dim", 64),
            hidden_size=config["hyperparameters"].get("hidden_size", 64),
            num_layers=config["hyperparameters"].get("num_layers", 2),
            dropout=config["hyperparameters"].get("dropout", 0.5),
            pad_token_id=tokenizer.vocab[tokenizer.pad_token],
        )
        model = model.to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=config["hyperparameters"].get("learning_rate", 0.001))
        criterion = nn.CrossEntropyLoss()

        logger.info("Starting Bi-LSTM training")
        start = time.time()
        model.train()
        for epoch in range(config["hyperparameters"].get("epochs", 2)):
            epoch_loss = 0.0
            for batch in train_loader:
                input_ids = batch["input_ids"].to(device)
                labels_batch = batch["label"].to(device)
                optimizer.zero_grad()
                logits = model(input_ids)
                loss = criterion(logits, labels_batch)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            logger.info("Epoch completed", extra={"epoch": epoch + 1, "loss": epoch_loss / len(train_loader)})
        result.training_time = time.time() - start

        model_dir = output_dir / "models" / experiment_id
        model_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), model_dir / "model.pt")
        tokenizer.save(model_dir)
        dataset.save_label_mapping(model_dir / "label_mapping.json")
        result.model_path = str(model_dir / "model.pt")

        logger.info("Bi-LSTM training completed", extra={"experiment_id": experiment_id})
        return result

    except Exception as exc:
        logger.exception("Bi-LSTM training failed")
        result.error = str(exc)
        return result
