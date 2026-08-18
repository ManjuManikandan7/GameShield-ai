import logging
from pathlib import Path
from typing import Any, Optional

import torch
from torch.utils.data import Dataset

from ml.deep_learning.tokenization import SimpleTokenizer
from ml.deep_learning.datasets import SyntheticGameShieldDataset

logger = logging.getLogger("gameshield.ml.deep_learning")


class TextClassificationDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer: SimpleTokenizer):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        input_ids = self.tokenizer.encode(self.texts[idx])
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def load_synthetic_dataset() -> tuple[SyntheticGameShieldDataset, SimpleTokenizer]:
    dataset = SyntheticGameShieldDataset()
    tokenizer = SimpleTokenizer(max_vocab_size=1000, max_seq_len=64)
    tokenizer.fit(dataset.texts)
    return dataset, tokenizer
