import json
import logging
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import LabelEncoder

from ml.deep_learning.datasets import SyntheticGameShieldDataset
from ml.deep_learning.tokenization import SimpleTokenizer
from ml.deep_learning.cnn_model import TextCNN
from ml.deep_learning.bilstm_model import BiLSTMClassifier
from ml.deep_learning.utils import TextClassificationDataset

logger = logging.getLogger("gameshield.ml.deep_learning.tests")


class TestSyntheticDataset:
    def test_dataset_loads(self):
        dataset = SyntheticGameShieldDataset()
        assert len(dataset) > 0
        assert len(dataset.texts) == len(dataset.labels)

    def test_labels_are_valid(self):
        dataset = SyntheticGameShieldDataset()
        allowed = {"SAFE", "SUSPICIOUS", "PHISHING", "SOCIAL_ENGINEERING"}
        for label in dataset.labels:
            assert label in allowed

    def test_label_mapping_consistent(self):
        dataset = SyntheticGameShieldDataset()
        for text, label in zip(dataset.texts, dataset.labels):
            assert label in dataset.label_to_id
            assert dataset.id_to_label[dataset.label_to_id[label]] == label

    def test_item_structure(self):
        dataset = SyntheticGameShieldDataset()
        item = dataset[0]
        assert "text" in item
        assert "label_id" in item
        assert "label" in item
        assert "metadata" in item
        assert isinstance(item["text"], str)
        assert isinstance(item["label_id"], int)
        assert item["metadata"]["source_type"] == "synthetic_test"
        assert item["metadata"]["data_status"] == "SYNTHETIC_TEST_ONLY"

    def test_save_and_load_label_mapping(self, tmp_path: Path):
        dataset = SyntheticGameShieldDataset()
        mapping_path = tmp_path / "label_mapping.json"
        dataset.save_label_mapping(mapping_path)
        assert mapping_path.exists()
        with open(mapping_path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        assert loaded["data_status"] == "SYNTHETIC_TEST_ONLY"
        assert "label_to_id" in loaded
        assert "id_to_label" in loaded


class TestTokenizer:
    def test_fit_and_encode(self):
        tokenizer = SimpleTokenizer(max_vocab_size=100, max_seq_len=10)
        texts = ["hello world", "hello test", "world test"]
        tokenizer.fit(texts)
        assert len(tokenizer.vocab) > 0
        assert tokenizer.pad_token in tokenizer.vocab
        assert tokenizer.unk_token in tokenizer.vocab
        encoded = tokenizer.encode("hello world")
        assert len(encoded) == 10
        assert all(isinstance(x, int) for x in encoded)

    def test_unknown_token(self):
        tokenizer = SimpleTokenizer(max_vocab_size=10, max_seq_len=5)
        tokenizer.fit(["known"])
        encoded = tokenizer.encode("unknown word")
        assert encoded[0] == tokenizer.vocab[tokenizer.unk_token]

    def test_save_and_load(self, tmp_path: Path):
        tokenizer = SimpleTokenizer(max_vocab_size=100, max_seq_len=20)
        tokenizer.fit(["test sentence one", "test sentence two"])
        tokenizer.save(tmp_path)
        loaded = SimpleTokenizer()
        loaded.load(tmp_path)
        assert loaded.vocab == tokenizer.vocab
        assert loaded.max_seq_len == tokenizer.max_seq_len


class TestTextCNN:
    def test_forward_pass(self):
        tokenizer = SimpleTokenizer(max_vocab_size=50, max_seq_len=10)
        tokenizer.fit(["hello world test"])
        model = TextCNN(vocab_size=len(tokenizer.vocab), num_classes=4, embedding_dim=16, num_filters=8, kernel_sizes=[2, 3], dropout=0.1)
        model.eval()
        input_ids = torch.tensor([tokenizer.encode("hello world")])
        with torch.no_grad():
            logits = model(input_ids)
        assert logits.shape == (1, 4)

    def test_output_shape(self):
        tokenizer = SimpleTokenizer(max_vocab_size=100, max_seq_len=20)
        tokenizer.fit(["sample text for testing cnn model"])
        model = TextCNN(vocab_size=len(tokenizer.vocab), num_classes=4, embedding_dim=32, num_filters=16, kernel_sizes=[2, 3, 4], dropout=0.2)
        model.eval()
        batch = torch.randint(0, len(tokenizer.vocab), (4, 20))
        with torch.no_grad():
            logits = model(batch)
        assert logits.shape == (4, 4)


class TestBiLSTM:
    def test_forward_pass(self):
        tokenizer = SimpleTokenizer(max_vocab_size=50, max_seq_len=10)
        tokenizer.fit(["hello world test"])
        model = BiLSTMClassifier(vocab_size=len(tokenizer.vocab), num_classes=4, embedding_dim=16, hidden_size=16, num_layers=1, dropout=0.1)
        model.eval()
        input_ids = torch.tensor([tokenizer.encode("hello world")])
        with torch.no_grad():
            logits = model(input_ids)
        assert logits.shape == (1, 4)

    def test_output_shape(self):
        tokenizer = SimpleTokenizer(max_vocab_size=100, max_seq_len=20)
        tokenizer.fit(["sample text for testing bilstm model"])
        model = BiLSTMClassifier(vocab_size=len(tokenizer.vocab), num_classes=4, embedding_dim=32, hidden_size=32, num_layers=2, dropout=0.2)
        model.eval()
        batch = torch.randint(0, len(tokenizer.vocab), (4, 20))
        with torch.no_grad():
            logits = model(batch)
        assert logits.shape == (4, 4)


class TestDatasetLoading:
    def test_text_classification_dataset(self):
        dataset = SyntheticGameShieldDataset()
        tokenizer = SimpleTokenizer(max_vocab_size=200, max_seq_len=20)
        tokenizer.fit(dataset.texts)
        labels = [dataset.label_to_id[l] for l in dataset.labels]
        dl_dataset = TextClassificationDataset(dataset.texts, labels, tokenizer)
        assert len(dl_dataset) == len(dataset)
        item = dl_dataset[0]
        assert "input_ids" in item
        assert "label" in item
        assert item["input_ids"].shape == (20,)
        assert item["label"].item() in dataset.label_to_id.values()
