import json
import logging
import pickle
from pathlib import Path
from typing import Any

logger = logging.getLogger("gameshield.ml.deep_learning")


class SimpleTokenizer:
    """Simple word-level tokenizer fitted only on training data."""

    def __init__(
        self,
        max_vocab_size: int = 10000,
        max_seq_len: int = 128,
        unk_token: str = "<UNK>",
        pad_token: str = "<PAD>",
    ):
        self.max_vocab_size = max_vocab_size
        self.max_seq_len = max_seq_len
        self.unk_token = unk_token
        self.pad_token = pad_token
        self.vocab: dict[str, int] = {}
        self.id_to_token: dict[int, str] = {}

    def fit(self, texts: list[str]) -> None:
        word_counts: dict[str, int] = {}
        for text in texts:
            for token in text.lower().split():
                word_counts[token] = word_counts.get(token, 0) + 1
        sorted_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)
        vocab = [self.pad_token, self.unk_token] + [w for w, _ in sorted_words]
        vocab = vocab[: self.max_vocab_size]
        self.vocab = {word: idx for idx, word in enumerate(vocab)}
        self.id_to_token = {idx: word for word, idx in self.vocab.items()}
        logger.info("Tokenizer fitted", extra={"vocab_size": len(self.vocab)})

    def encode(self, text: str) -> list[int]:
        tokens = text.lower().split()
        ids = [self.vocab.get(token, self.vocab[self.unk_token]) for token in tokens]
        ids = ids[: self.max_seq_len]
        ids = ids + [self.vocab[self.pad_token]] * (self.max_seq_len - len(ids))
        return ids

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        with open(directory / "tokenizer.pkl", "wb") as f:
            pickle.dump(
                {
                    "vocab": self.vocab,
                    "id_to_token": self.id_to_token,
                    "max_vocab_size": self.max_vocab_size,
                    "max_seq_len": self.max_seq_len,
                    "unk_token": self.unk_token,
                    "pad_token": self.pad_token,
                },
                f,
            )
        logger.info("Tokenizer saved", extra={"directory": str(directory)})

    def load(self, directory: Path) -> None:
        with open(directory / "tokenizer.pkl", "rb") as f:
            data = pickle.load(f)
        self.vocab = data["vocab"]
        self.id_to_token = data["id_to_token"]
        self.max_vocab_size = data["max_vocab_size"]
        self.max_seq_len = data["max_seq_len"]
        self.unk_token = data["unk_token"]
        self.pad_token = data["pad_token"]
        logger.info("Tokenizer loaded", extra={"directory": str(directory)})
