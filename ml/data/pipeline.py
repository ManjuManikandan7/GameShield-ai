import csv
import datetime
import json
import logging
from pathlib import Path
from typing import Any, Optional

from ml.data.cleaners import clean_text, normalize_url, extract_urls, is_valid_url
from ml.data.validators import DataValidator, LabelValidator, ValidationResult
from ml.data.split import DataSplitter, SplitResult
from ml.data.feature_extraction import URLFeatureExtractor, TextFeatureExtractor

logger = logging.getLogger("gameshield.ml.pipeline")


class DataQualityReport:
    def __init__(
        self,
        total_records: int = 0,
        valid_records: int = 0,
        invalid_records: int = 0,
        duplicates: int = 0,
        missing_values: dict[str, int] = None,
        class_distribution: dict[str, int] = None,
        potential_leakage: dict[str, Any] = None,
        validation_timestamp: str = "",
        errors: list[str] = None,
    ):
        self.total_records = total_records
        self.valid_records = valid_records
        self.invalid_records = invalid_records
        self.duplicates = duplicates
        self.missing_values = missing_values or {}
        self.class_distribution = class_distribution or {}
        self.potential_leakage = potential_leakage or {}
        self.validation_timestamp = validation_timestamp
        self.errors = errors or []


class GamingMessagePipeline:
    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.validator = DataValidator()
        self.splitter = DataSplitter(
            train_ratio=config["split"]["train_ratio"],
            validation_ratio=config["split"]["validation_ratio"],
            test_ratio=config["split"]["test_ratio"],
            seed=config["split"]["seed"],
            stratify=config["split"].get("stratify", True),
        )
        self.text_cleaner = clean_text
        self.url_cleaner = normalize_url

    def load_raw(self, raw_path: Path) -> list[dict[str, Any]]:
        records = []
        if not raw_path.exists():
            logger.warning("Raw data path does not exist", extra={"path": str(raw_path)})
            return records

        for file_path in raw_path.glob("*.csv"):
            with open(file_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    records.append(dict(row))
        for file_path in raw_path.glob("*.jsonl"):
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        return records

    def clean_records(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        cleaned = []
        seen = set()
        for record in records:
            text = record.get("message_text", "")
            if text:
                record["message_text"] = clean_text(text, preserve_emoji=self.config["cleaning"]["preserve_emoji"])
                if len(record["message_text"]) > self.config["cleaning"]["max_message_length"]:
                    record["message_text"] = record["message_text"][: self.config["cleaning"]["max_message_length"]]
                if len(record["message_text"]) < self.config["cleaning"]["min_message_length"]:
                    continue

            url = record.get("url", "")
            if url:
                record["url"] = normalize_url(url)
                if not is_valid_url(record["url"]):
                    logger.warning("Invalid URL removed", extra={"url": url})
                    record["url"] = ""

            label = record.get("label", "")
            if label:
                record["label"] = LabelValidator.normalize_label(label) or label

            dedup_key = json.dumps(record, sort_keys=True, default=str)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            cleaned.append(record)
        return cleaned

    def validate(self, records: list[dict[str, Any]]) -> ValidationResult:
        return self.validator.validate_dataset(records, data_type="message")

    def check_leakage(self, train: list[dict], validation: list[dict], test: list[dict]) -> dict[str, Any]:
        leakage_info: dict[str, Any] = {"has_leakage": False, "details": []}

        train_urls = {r.get("url", "").strip().lower() for r in train if r.get("url")}
        train_texts = {r.get("message_text", "").strip().lower() for r in train if r.get("message_text")}

        for dataset_name, dataset in [("validation", validation), ("test", test)]:
            for record in dataset:
                url = record.get("url", "").strip().lower()
                text = record.get("message_text", "").strip().lower()
                if url and url in train_urls:
                    leakage_info["details"].append(f"URL leakage detected in {dataset_name}: {url}")
                    leakage_info["has_leakage"] = True
                if text and text in train_texts:
                    leakage_info["details"].append(f"Text leakage detected in {dataset_name}")
                    leakage_info["has_leakage"] = True

        return leakage_info

    def run(self) -> tuple[Optional[SplitResult], DataQualityReport]:
        raw_path = Path(self.config["raw"]["gaming_messages_dir"])
        logger.info("Loading raw gaming messages", extra={"path": str(raw_path)})
        records = self.load_raw(raw_path)

        logger.info("Cleaning records", extra={"count": len(records)})
        records = self.clean_records(records)

        logger.info("Validating records", extra={"count": len(records)})
        validation_result = self.validate(records)

        report = DataQualityReport(
            total_records=validation_result.total_records,
            valid_records=validation_result.valid_records,
            invalid_records=validation_result.invalid_records,
            duplicates=validation_result.duplicates,
            missing_values=validation_result.missing_values,
            class_distribution=validation_result.class_distribution,
            validation_timestamp=datetime.datetime.utcnow().isoformat(),
            errors=validation_result.errors,
        )

        if not validation_result.valid:
            logger.error("Validation failed", extra={"errors": validation_result.errors})
            return None, report

        logger.info("Splitting dataset", extra={"valid_records": len(records)})
        split_result = self.splitter.split(records, label_field="label")

        if self.config.get("validation", {}).get("check_leakage", True):
            leakage = self.check_leakage(split_result.train, split_result.validation, split_result.test)
            report.potential_leakage = leakage
            if leakage["has_leakage"]:
                logger.warning("Data leakage detected", extra={"details": leakage["details"]})

        output_dir = Path(self.config["splits_dir"])
        self.splitter.save_splits(split_result, output_dir)

        return split_result, report


if __name__ == "__main__":
    import yaml
    import sys

    config_path = Path(__file__).parent.parent.parent / "configs" / "dataset_config.yaml"
    if not config_path.exists():
        print(f"Config file not found: {config_path}")
        sys.exit(1)

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    pipeline = GamingMessagePipeline(config)
    split_result, report = pipeline.run()

    print("=== Dataset Pipeline Report ===")
    print(f"Total records: {report.total_records}")
    print(f"Valid records: {report.valid_records}")
    print(f"Invalid records: {report.invalid_records}")
    print(f"Duplicates: {report.duplicates}")
    print(f"Class distribution: {report.class_distribution}")
    print(f"Missing values: {report.missing_values}")
    print(f"Validation timestamp: {report.validation_timestamp}")
    if report.potential_leakage:
        print(f"Potential leakage: {report.potential_leakage}")
    if report.errors:
        print(f"Errors: {report.errors}")
    if split_result:
        print(f"Train: {len(split_result.train)}")
        print(f"Validation: {len(split_result.validation)}")
        print(f"Test: {len(split_result.test)}")
