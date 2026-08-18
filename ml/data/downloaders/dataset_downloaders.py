import logging
import subprocess
import sys
from pathlib import Path
from typing import Optional

logger = logging.getLogger("gameshield.ml.data.downloaders")


def download_phishtank(output_dir: Path) -> Optional[Path]:
    """Download PhishTank dataset.

    Requires manual account setup at https://www.phishtank.com/
    This script does NOT automate login or scraping.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.warning("PhishTank requires manual download. Please visit https://www.phishtank.com/developer_info.php")
    logger.info("After download, place the JSON file in: %s", output_dir)
    return None


def download_openphish(output_dir: Path) -> Optional[Path]:
    """Download OpenPhish dataset.

    Requires manual access to https://openphish.com/
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.warning("OpenPhish requires manual access. Please visit https://openphish.com/")
    logger.info("After download, place the CSV file in: %s", output_dir)
    return None


def download_urlhaus(output_dir: Path) -> Optional[Path]:
    """Download URLhaus phishing dataset.

    URL: https://urlhaus.abuse.ch/browse.php?list=1
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "urlhaus_phishing.csv"
    try:
        import requests
        url = "https://urlhaus.abuse.ch/downloads/csv_online/"
        logger.info("Downloading URLhaus data", extra={"url": url})
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(response.text)
        logger.info("URLhaus downloaded successfully", extra={"path": str(output_file)})
        return output_file
    except ImportError:
        logger.warning("requests library not installed. Install with: pip install requests")
        return None
    except Exception as exc:
        logger.exception("Failed to download URLhaus", extra={"error": str(exc)})
        return None


def download_majestic_million(output_dir: Path) -> Optional[Path]:
    """Download Majestic Million dataset.

    URL: https://majestic.com/reports/majestic-million
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.warning("Majestic Million requires manual download. Please visit https://majestic.com/reports/majestic-million")
    logger.info("After download, place the CSV file in: %s", output_dir)
    return None


def download_sms_dataset(output_dir: Path) -> Optional[Path]:
    """Download SMS spam dataset.

    URL: https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.warning("SMS dataset requires manual download from Kaggle. Please visit https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset")
    logger.info("After download, place the CSV file in: %s", output_dir)
    return None
