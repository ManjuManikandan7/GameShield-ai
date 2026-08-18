import csv
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

logger = logging.getLogger("gameshield.ml.data")


@dataclass
class DatasetMetadata:
    dataset_name: str
    source: str
    source_url: str
    publication_reference: str
    license: str
    downloaded_date: str
    original_file: str
    number_of_records: int
    columns: list[str]
    label_definition: dict[str, str]
    preprocessing_steps: list[str]
    checksum: str = ""


class ExternalDatasetCatalog:
    def __init__(self, catalog_path: Path):
        self.catalog_path = Path(catalog_path)
        self.entries: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if self.catalog_path.exists():
            with open(self.catalog_path, "r", encoding="utf-8") as f:
                self.entries = json.load(f)

    def save(self) -> None:
        self.catalog_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.catalog_path, "w", encoding="utf-8") as f:
            json.dump(self.entries, f, indent=2)

    def add_entry(self, metadata: DatasetMetadata) -> None:
        entry = {
            "dataset_name": metadata.dataset_name,
            "source": metadata.source,
            "source_url": metadata.source_url,
            "publication_reference": metadata.publication_reference,
            "license": metadata.license,
            "downloaded_date": metadata.downloaded_date,
            "original_file": metadata.original_file,
            "number_of_records": metadata.number_of_records,
            "columns": metadata.columns,
            "label_definition": metadata.label_definition,
            "preprocessing_steps": metadata.preprocessing_steps,
            "checksum": metadata.checksum,
        }
        self.entries.append(entry)
        self.save()
        logger.info("Dataset catalog entry added", extra={"dataset_name": metadata.dataset_name})


class DataLoader:
    def __init__(self, raw_dir: Path):
        self.raw_dir = Path(raw_dir)

    def iter_csv(self, filename: str, delimiter: str = ",") -> Iterator[dict[str, str]]:
        path = self.raw_dir / filename
        if not path.exists():
            logger.warning("File not found", extra={"path": str(path)})
            return
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter=delimiter)
            for row in reader:
                yield row

    def iter_jsonl(self, filename: str) -> Iterator[dict[str, Any]]:
        path = self.raw_dir / filename
        if not path.exists():
            logger.warning("File not found", extra={"path": str(path)})
            return
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    logger.warning("Invalid JSON line skipped", extra={"file": filename})
                    continue

    def load_csv(self, filename: str) -> list[dict[str, str]]:
        return list(self.iter_csv(filename))

    def load_jsonl(self, filename: str) -> list[dict[str, Any]]:
        return list(self.iter_jsonl(filename))
