import logging
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("gameshield.ml.deep_learning")


class TextCNN(nn.Module):
    """Text CNN classifier for gaming message classification."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embedding_dim: int = 128,
        num_filters: int = 100,
        kernel_sizes: list[int] = None,
        dropout: float = 0.5,
        pad_token_id: int = 0,
    ):
        super().__init__()
        if kernel_sizes is None:
            kernel_sizes = [3, 4, 5]
        self.kernel_sizes = kernel_sizes
        self.pad_token_id = pad_token_id

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_token_id)
        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels=embedding_dim, out_channels=num_filters, kernel_size=k)
            for k in kernel_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embedding(input_ids)
        x = x.transpose(1, 2)
        pooled = []
        for conv in self.convs:
            h = F.relu(conv(x))
            h = F.max_pool1d(h, kernel_size=h.size(2)).squeeze(2)
            pooled.append(h)
        x = torch.cat(pooled, dim=1)
        x = self.dropout(x)
        logits = self.fc(x)
        return logits
