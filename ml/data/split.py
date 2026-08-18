import csv
import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from ml.data.validators import DataValidator, LabelValidator

logger = logging.getLogger("gameshield.ml.data")


@dataclass
class SplitResult:
    train: list[dict[str, Any]]
    validation: list[dict[str, Any]]
    test: list[dict[str, Any]]


class DataSplitter:
    def __init__(
        self,
        train_ratio: float = 0.70,
        validation_ratio: float = 0.15,
        test_ratio: float = 0.15,
        seed: int = 42,
        stratify: bool = True,
    ):
        self.train_ratio = train_ratio
        self.validation_ratio = validation_ratio
        self.test_ratio = test_ratio
        self.seed = seed
        self.stratify = stratify

    def split(self, records: list[dict[str, Any]], label_field: str = "label") -> SplitResult:
        if abs(self.train_ratio + self.validation_ratio + self.test_ratio - 1.0) > 1e-6:
            raise ValueError("Split ratios must sum to 1.0")

        rng = random.Random(self.seed)

        if self.stratify:
            groups: dict[str, list[dict[str, Any]]] = {}
            for record in records:
                key = record.get(label_field, "UNKNOWN")
                groups.setdefault(key, []).append(record)

            train: list[dict[str, Any]] = []
            validation: list[dict[str, Any]] = []
            test: list[dict[str, Any]] = []

            for group_items in groups.values():
                rng.shuffle(group_items)
                n = len(group_items)
                train_end = int(n * self.train_ratio)
                val_end = train_end + int(n * self.validation_ratio)
                train.extend(group_items[:train_end])
                validation.extend(group_items[train_end:val_end])
                test.extend(group_items[val_end:])
        else:
            rng.shuffle(records)
            n = len(records)
            train_end = int(n * self.train_ratio)
            val_end = train_end + int(n * self.validation_ratio)
            train = records[:train_end]
            validation = records[train_end:val_end]
            test = records[val_end:]

        logger.info(
            "Dataset split completed",
            extra={
                "train": len(train),
                "validation": len(validation),
                "test": len(test),
                "seed": self.seed,
            },
        )
        return SplitResult(train=train, validation=validation, test=test)

    def save_splits(self, result: SplitResult, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        self._save_csv(result.train, output_dir / "train.csv")
        self._save_csv(result.validation, output_dir / "validation.csv")
        self._save_csv(result.test, output_dir / "test.csv")

    def _save_csv(self, records: list[dict[str, Any]], path: Path) -> None:
        if not records:
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write("")
            return
        fieldnames = list(records[0].keys())
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for record in records:
                writer.writerow(record)
        logger.info("Split saved", extra={"path": str(path), "records": len(records)})
