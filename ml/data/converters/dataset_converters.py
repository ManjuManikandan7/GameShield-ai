import csv
import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger("gameshield.ml.data.converters")


class PhishTankConverter:
    """Convert PhishTank JSON to GameShield URL schema.

    Output columns: url, label, source
    """

    def __init__(self, input_path: Path, output_path: Path):
        self.input_path = Path(input_path)
        self.output_path = Path(output_path)

    def convert(self) -> None:
        records = []
        with open(self.input_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                    if entry.get("verified") is True and entry.get("online") is True:
                        url = entry.get("url", "").strip()
                        if url:
                            records.append({
                                "url": url,
                                "label": "PHISHING",
                                "source": "phishtank",
                            })
                except json.JSONDecodeError:
                    logger.warning("Skipping invalid JSON line", extra={"file": str(self.input_path)})
                    continue

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.output_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["url", "label", "source"])
            writer.writeheader()
            writer.writerows(records)
        logger.info("PhishTank conversion completed", extra={"records": len(records), "output": str(self.output_path)})


class OpenPhishConverter:
    """Convert OpenPhish CSV to GameShield URL schema.

    Output columns: url, label, source
    """

    def __init__(self, input_path: Path, output_path: Path):
        self.input_path = Path(input_path)
        self.output_path = Path(output_path)

    def convert(self) -> None:
        records = []
        with open(self.input_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                url = row.get("url", "").strip()
                if url:
                    records.append({
                        "url": url,
                        "label": "PHISHING",
                        "source": "openphish",
                    })

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.output_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["url", "label", "source"])
            writer.writeheader()
            writer.writerows(records)
        logger.info("OpenPhish conversion completed", extra={"records": len(records), "output": str(self.output_path)})


class URLhausConverter:
    """Convert URLhaus CSV to GameShield URL schema.

    Output columns: url, label, source
    """

    def __init__(self, input_path: Path, output_path: Path):
        self.input_path = Path(input_path)
        self.output_path = Path(output_path)

    def convert(self) -> None:
        records = []
        with open(self.input_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("threat", "").strip().lower() == "phishing":
                    url = row.get("url", "").strip()
                    if url:
                        records.append({
                            "url": url,
                            "label": "PHISHING",
                            "source": "urlhaus",
                        })

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.output_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["url", "label", "source"])
            writer.writeheader()
            writer.writerows(records)
        logger.info("URLhaus conversion completed", extra={"records": len(records), "output": str(self.output_path)})


class MajesticMillionConverter:
    """Convert Majestic Million CSV to GameShield legitimate URL schema.

    Output columns: url, label, source
    """

    def __init__(self, input_path: Path, output_path: Path, sample_size: int = 10000):
        self.input_path = Path(input_path)
        self.output_path = Path(output_path)
        self.sample_size = sample_size

    def convert(self) -> None:
        records = []
        with open(self.input_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                if i >= self.sample_size:
                    break
                domain = row.get("domain", "").strip()
                if domain:
                    url = f"https://{domain}"
                    records.append({
                        "url": url,
                        "label": "SAFE",
                        "source": "majestic_million",
                    })

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.output_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["url", "label", "source"])
            writer.writeheader()
            writer.writerows(records)
        logger.info("Majestic Million conversion completed", extra={"records": len(records), "output": str(self.output_path)})


class SMSDatasetConverter:
    """Convert SMS spam/ham dataset to GameShield message schema.

    Output columns: message_text, label, source
    """

    def __init__(self, input_path: Path, output_path: Path):
        self.input_path = Path(input_path)
        self.output_path = Path(output_path)

    def convert(self) -> None:
        records = []
        with open(self.input_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                text = row.get("message_text", row.get("text", "")).strip()
                raw_label = row.get("label", row.get("v1", "")).strip().lower()
                if raw_label in ("ham", "legitimate", "safe"):
                    label = "SAFE"
                elif raw_label in ("spam", "phishing", "smishing"):
                    label = "PHISHING"
                else:
                    label = "SUSPICIOUS"
                if text:
                    records.append({
                        "message_text": text,
                        "label": label,
                        "source": "sms_dataset",
                    })

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.output_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["message_text", "label", "source"])
            writer.writeheader()
            writer.writerows(records)
        logger.info("SMS dataset conversion completed", extra={"records": len(records), "output": str(self.output_path)})


class GameShieldGamingConverter:
    """Convert custom gaming messages CSV to GameShield schema.

    Ensures all required fields are present and labels are valid.
    """

    REQUIRED_FIELDS = ["message_text", "label"]
    ALLOWED_LABELS = {"SAFE", "SUSPICIOUS", "PHISHING", "SOCIAL_ENGINEERING"}

    def __init__(self, input_path: Path, output_path: Path):
        self.input_path = Path(input_path)
        self.output_path = Path(output_path)

    def convert(self) -> None:
        records = []
        invalid = 0
        with open(self.input_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                label = row.get("label", "").strip().upper()
                if label not in self.ALLOWED_LABELS:
                    invalid += 1
                    continue
                record = {
                    "message_text": row.get("message_text", "").strip(),
                    "label": label,
                    "url": row.get("url", "").strip() or None,
                    "attack_type": row.get("attack_type", "").strip() or None,
                    "gaming_context": row.get("gaming_context", "").strip() or None,
                    "urgency_indicator": row.get("urgency_indicator", "").strip() or None,
                    "reward_indicator": row.get("reward_indicator", "").strip() or None,
                    "authority_indicator": row.get("authority_indicator", "").strip() or None,
                    "threat_indicator": row.get("threat_indicator", "").strip() or None,
                    "impersonation_indicator": row.get("impersonation_indicator", "").strip() or None,
                    "external_contact_indicator": row.get("external_contact_indicator", "").strip() or None,
                    "source_type": row.get("source_type", "unknown").strip(),
                    "source": "gaming_custom",
                }
                records.append(record)

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.output_path, "w", encoding="utf-8", newline="") as f:
            fieldnames = [
                "message_text",
                "label",
                "url",
                "attack_type",
                "gaming_context",
                "urgency_indicator",
                "reward_indicator",
                "authority_indicator",
                "threat_indicator",
                "impersonation_indicator",
                "external_contact_indicator",
                "source_type",
                "source",
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)
        logger.info("Gaming dataset conversion completed", extra={"records": len(records), "invalid": invalid, "output": str(self.output_path)})
