import csv
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger("gameshield.ml.data")


@dataclass
class ValidationResult:
    valid: bool
    total_records: int = 0
    valid_records: int = 0
    invalid_records: int = 0
    duplicates: int = 0
    missing_values: dict[str, int] = field(default_factory=dict)
    class_distribution: dict[str, int] = field(default_factory=dict)
    potential_leakage: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class LabelValidator:
    ALLOWED_LABELS = {"SAFE", "SUSPICIOUS", "PHISHING", "SOCIAL_ENGINEERING"}
    ALLOWED_ATTACK_TYPES = {
        "FAKE_REWARD",
        "FAKE_ADMIN",
        "ACCOUNT_VERIFICATION",
        "FREE_CURRENCY",
        "FREE_SKIN",
        "TOURNAMENT_SCAM",
        "IMPERSONATION",
        "MALICIOUS_URL",
        "URGENCY_SCAM",
        "OTHER",
    }

    @classmethod
    def validate_label(cls, label: Optional[str]) -> bool:
        if label is None:
            return False
        return label.strip().upper() in cls.ALLOWED_LABELS

    @classmethod
    def validate_attack_type(cls, attack_type: Optional[str]) -> bool:
        if attack_type is None:
            return True
        return attack_type.strip().upper() in cls.ALLOWED_ATTACK_TYPES

    @classmethod
    def normalize_label(cls, label: Optional[str]) -> Optional[str]:
        if label is None:
            return None
        label = label.strip().upper()
        if label in cls.ALLOWED_LABELS:
            return label
        return None


class DataValidator:
    def __init__(self, allowed_labels: Optional[set[str]] = None):
        self.allowed_labels = allowed_labels or LabelValidator.ALLOWED_LABELS

    def validate_message_record(self, record: dict[str, Any]) -> list[str]:
        errors = []
        if not record.get("message_text") and not record.get("url"):
            errors.append("Record must have at least message_text or url")
        label = record.get("label")
        if label and label not in self.allowed_labels:
            errors.append(f"Invalid label: {label}")
        if record.get("message_text") and len(record["message_text"]) > 10000:
            errors.append("message_text exceeds maximum length")
        if record.get("url") and not is_valid_url(record["url"]):
            errors.append(f"Invalid URL: {record.get('url')}")
        return errors

    def validate_url_record(self, record: dict[str, Any]) -> list[str]:
        errors = []
        if not record.get("url"):
            errors.append("URL is required")
        elif not is_valid_url(record["url"]):
            errors.append(f"Invalid URL: {record.get('url')}")
        label = record.get("label")
        if label and label not in self.allowed_labels:
            errors.append(f"Invalid label: {label}")
        return errors

    def check_class_distribution(self, records: list[dict[str, Any]], label_field: str = "label") -> dict[str, int]:
        distribution: dict[str, int] = {}
        for record in records:
            label = record.get(label_field, "UNKNOWN")
            distribution[label] = distribution.get(label, 0) + 1
        return distribution

    def detect_duplicates(self, records: list[dict[str, Any]], field: str) -> tuple[list[dict[str, Any]], int]:
        seen = set()
        duplicates = []
        for record in records:
            value = record.get(field, "")
            if value in seen:
                duplicates.append(record)
            else:
                seen.add(value)
        return duplicates, len(duplicates)

    def validate_dataset(self, records: list[dict[str, Any]], data_type: str = "message") -> ValidationResult:
        result = ValidationResult(valid=True, total_records=len(records))
        valid_records = []
        seen_urls = set()
        seen_messages = set()
        missing_values: dict[str, int] = {}
        class_distribution: dict[str, int] = {}
        errors: list[str] = []

        for record in records:
            for key, value in record.items():
                if value is None or (isinstance(value, str) and value.strip() == ""):
                    missing_values[key] = missing_values.get(key, 0) + 1

            if data_type == "message":
                record_errors = self.validate_message_record(record)
            else:
                record_errors = self.validate_url_record(record)

            if record_errors:
                result.invalid_records += 1
                errors.extend(record_errors)
            else:
                valid_records.append(record)

            label = record.get("label", "UNKNOWN")
            class_distribution[label] = class_distribution.get(label, 0) + 1

            if record.get("url"):
                url = record["url"].strip().lower()
                if url in seen_urls:
                    result.invalid_records += 1
                    errors.append(f"Duplicate URL detected: {url}")
                else:
                    seen_urls.add(url)

            if record.get("message_text"):
                msg = record["message_text"].strip()
                if msg in seen_messages:
                    result.invalid_records += 1
                    errors.append("Duplicate message detected")
                else:
                    seen_messages.add(msg)

        result.valid_records = len(valid_records)
        result.missing_values = missing_values
        result.class_distribution = class_distribution
        result.errors = errors
        result.duplicates = len(records) - len(valid_records)

        if result.invalid_records > 0:
            result.valid = False

        return result
