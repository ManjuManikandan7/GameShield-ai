import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger("gameshield.ml.experiments")


class ExperimentTracker:
    def __init__(self, results_dir: Path, reports_dir: Path, models_dir: Path):
        self.results_dir = Path(results_dir)
        self.reports_dir = Path(reports_dir)
        self.models_dir = Path(models_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def save_result(self, result: dict[str, Any], filename: str) -> Path:
        path = self.results_dir / filename
        with open(path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, default=str)
        logger.info("Result saved", extra={"path": str(path)})
        return path

    def append_comparison(self, result: dict[str, Any], csv_path: Path) -> None:
        import csv
        csv_path = Path(csv_path)
        file_exists = csv_path.exists()
        with open(csv_path, "a", encoding="utf-8", newline="") as f:
            fieldnames = [
                "model",
                "model_type",
                "dataset_version",
                "accuracy",
                "precision_macro",
                "recall_macro",
                "f1_macro",
                "f1_weighted",
                "phishing_precision",
                "phishing_recall",
                "phishing_f1",
                "social_engineering_precision",
                "social_engineering_recall",
                "social_engineering_f1",
                "training_time",
                "inference_time",
                "model_size",
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            row = {
                "model": result.get("model_name", "unknown"),
                "model_type": result.get("model_type", "unknown"),
                "dataset_version": result.get("dataset_version", "unknown"),
                "accuracy": result.get("metrics", {}).get("accuracy", ""),
                "precision_macro": result.get("metrics", {}).get("precision_macro", ""),
                "recall_macro": result.get("metrics", {}).get("recall_macro", ""),
                "f1_macro": result.get("metrics", get="f1_macro", ""),
                "f1_weighted": result.get("metrics", {}).get("f1_weighted", ""),
                "phishing_precision": result.get("security_metrics", {}).get("PHISHING", {}).get("precision", ""),
                "phishing_recall": result.get("security_metrics", {}).get("PHISHING", {}).get("recall", ""),
                "phishing_f1": result.get("security_metrics", {}).get("PHISHING", {}).get("f1", ""),
                "social_engineering_precision": result.get("security_metrics", {}).get("SOCIAL_ENGINEERING", {}).get("precision", ""),
                "social_engineering_recall": result.get("security_metrics", {}).get("SOCIAL_ENGINEERING", {}).get("recall", ""),
                "social_engineering_f1": result.get("security_metrics", {}).get("SOCIAL_ENGINEERING", {}).get("f1", ""),
                "training_time": result.get("training_time", ""),
                "inference_time": result.get("inference_time", ""),
                "model_size": result.get("model_size", ""),
            }
            writer.writerow(row)
