import logging
from typing import Any

import torch
import torch.nn as nn

logger = logging.getLogger("gameshield.ml.deep_learning")


class BiLSTMClassifier(nn.Module):
    """Bi-LSTM text classifier for gaming message classification."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embedding_dim: int = 128,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.5,
        pad_token_id: int = 0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_token_id)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embedding(input_ids)
        lstm_out, (hidden, cell) = self.lstm(x)
        avg_pool = lstm_out.mean(dim=1)
        x = self.dropout(avg_pool)
        logits = self.fc(x)
        return logits
