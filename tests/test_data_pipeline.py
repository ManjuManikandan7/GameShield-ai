import csv
import json
import tempfile
from pathlib import Path

import pytest

from ml.data.cleaners import clean_text, normalize_url, extract_urls, is_valid_url
from ml.data.validators import LabelValidator, DataValidator, ValidationResult
from ml.data.split import DataSplitter, SplitResult
from ml.data.pipeline import GamingMessagePipeline, DataQualityReport


class TestTextCleaning:
    def test_clean_text_basic(self):
        assert clean_text("  Hello   World  ") == "Hello World"

    def test_clean_text_unicode(self):
        input_text = "Café résumé naïve"
        output = clean_text(input_text)
        assert "Café" in output or "Cafe" in output

    def test_clean_text_preserves_punctuation(self):
        text = "Click here!!! Win $500 now."
        cleaned = clean_text(text)
        assert "!" in cleaned
        assert "$" in cleaned

    def test_clean_text_removes_control_chars(self):
        text = "Hello\x00\x01World"
        cleaned = clean_text(text)
        assert "\x00" not in cleaned
        assert "Hello" in cleaned

    def test_clean_text_empty(self):
        assert clean_text("") == ""

    def test_extract_urls(self):
        text = "Visit http://example.com and https://test.org/path"
        urls = extract_urls(text)
        assert len(urls) >= 2

    def test_extract_urls_no_urls(self):
        text = "No URLs here just text"
        urls = extract_urls(text)
        assert urls == []


class TestURLCleaning:
    def test_normalize_url_basic(self):
        assert normalize_url("Example.COM") == "http://example.com"

    def test_normalize_url_adds_scheme(self):
        assert normalize_url("example.com/path") == "http://example.com/path"

    def test_normalize_url_https_preserved(self):
        assert normalize_url("https://secure.example.com") == "https://secure.example.com"

    def test_is_valid_url_valid(self):
        assert is_valid_url("http://example.com") is True
        assert is_valid_url("https://example.com/path") is True

    def test_is_valid_url_invalid(self):
        assert is_valid_url("not-a-url") is False
        assert is_valid_url("") is False


class TestLabelValidation:
    def test_valid_labels(self):
        for label in ["SAFE", "SUSPICIOUS", "PHISHING", "SOCIAL_ENGINEERING"]:
            assert LabelValidator.validate_label(label) is True

    def test_invalid_label(self):
        assert LabelValidator.validate_label("INVALID") is False
        assert LabelValidator.validate_label(None) is False

    def test_normalize_label(self):
        assert LabelValidator.normalize_label("safe") == "SAFE"
        assert LabelValidator.normalize_label("Phishing") == "PHISHING"
        assert LabelValidator.normalize_label(None) is None


class TestDuplicateDetection:
    def test_detect_duplicate_urls(self):
        validator = DataValidator()
        records = [
            {"url": "http://example.com", "label": "SAFE"},
            {"url": "http://example.com", "label": "PHISHING"},
            {"url": "http://other.com", "label": "SAFE"},
        ]
        duplicates, count = validator.detect_duplicates(records, "url")
        assert count == 1
        assert len(duplicates) == 1

    def test_detect_duplicate_messages(self):
        validator = DataValidator()
        records = [
            {"message_text": "Hello", "label": "SAFE"},
            {"message_text": "Hello", "label": "PHISHING"},
            {"message_text": "World", "label": "SAFE"},
        ]
        duplicates, count = validator.detect_duplicates(records, "message_text")
        assert count == 1


class TestDataSplitting:
    def test_split_ratios(self):
        splitter = DataSplitter(train_ratio=0.7, validation_ratio=0.15, test_ratio=0.15, seed=42)
        records = [{"id": i, "label": "SAFE"} for i in range(100)]
        result = splitter.split(records)
        assert len(result.train) == 70
        assert len(result.validation) == 15
        assert len(result.test) == 15

    def test_split_stratification(self):
        splitter = DataSplitter(train_ratio=0.8, validation_ratio=0.1, test_ratio=0.1, seed=42, stratify=True)
        records = [{"id": i, "label": "SAFE" if i % 2 == 0 else "PHISHING"} for i in range(20)]
        result = splitter.split(records, label_field="label")
        assert len(result.train) + len(result.validation) + len(result.test) == 20

    def test_split_reproducible(self):
        splitter1 = DataSplitter(seed=42)
        splitter2 = DataSplitter(seed=42)
        records = [{"id": i, "label": "SAFE"} for i in range(50)]
        result1 = splitter1.split(records)
        result2 = splitter2.split(records)
        assert len(result1.train) == len(result2.train)
        assert len(result1.validation) == len(result2.validation)
        assert len(result1.test) == len(result2.test)


class TestLeakageDetection:
    def test_no_leakage(self):
        pipeline = GamingMessagePipeline({
            "split": {"train_ratio": 0.5, "validation_ratio": 0.25, "test_ratio": 0.25, "seed": 42, "stratify": True},
            "validation": {"check_leakage": True},
        })
        train = [{"message_text": "Hello", "url": "http://a.com"}]
        validation = [{"message_text": "World", "url": "http://b.com"}]
        test = [{"message_text": "Test", "url": "http://c.com"}]
        leakage = pipeline.check_leakage(train, validation, test)
        assert leakage["has_leakage"] is False

    def test_url_leakage_detected(self):
        pipeline = GamingMessagePipeline({
            "split": {"train_ratio": 0.5, "validation_ratio": 0.25, "test_ratio": 0.25, "seed": 42, "stratify": True},
            "validation": {"check_leakage": True},
        })
        train = [{"message_text": "Hello", "url": "http://a.com"}]
        validation = [{"message_text": "World", "url": "http://a.com"}]
        test = [{"message_text": "Test", "url": "http://c.com"}]
        leakage = pipeline.check_leakage(train, validation, test)
        assert leakage["has_leakage"] is True


class TestDatasetSchemaValidation:
    def test_gaming_message_schema_headers(self):
        csv_path = Path("data/raw/gaming_messages/gaming_messages.csv")
        assert csv_path.exists()
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames or []
        expected = [
            "message_id",
            "message_text",
            "url",
            "label",
            "attack_type",
            "gaming_context",
            "urgency_indicator",
            "reward_indicator",
            "authority_indicator",
            "threat_indicator",
            "impersonation_indicator",
            "external_contact_indicator",
            "source_type",
        ]
        for field in expected:
            assert field in fieldnames
