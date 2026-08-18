import csv
import hashlib
import json
import logging
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

logger = logging.getLogger("gameshield.ml.data")


def compute_file_checksum(path: Path) -> str:
    if not path.exists():
        return ""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_unicode(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


def normalize_whitespace(text: str) -> str:
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text


def remove_control_characters(text: str) -> str:
    return "".join(ch for ch in text if not unicodedata.category(ch).startswith("C"))


def clean_text(text: str, preserve_emoji: bool = True) -> str:
    if not isinstance(text, str):
        return ""
    text = normalize_unicode(text)
    text = remove_control_characters(text)
    text = normalize_whitespace(text)
    if not preserve_emoji:
        text = re.sub(r"[\U00010000-\U0010ffff]", "", text, flags=re.UNICODE)
    return text


def extract_urls(text: str) -> list[str]:
    pattern = re.compile(
        r"https?://[^\s,;)>\]]+|www\.[^\s,;)>\]]+|[a-zA-Z0-9-]+\.[a-zA-Z]{2,}(?:/[^\s,;)>\]]*)?"
    )
    return pattern.findall(text)


def normalize_url(url: str) -> str:
    url = url.strip().lower()
    if not url.startswith("http://") and not url.startswith("https://"):
        url = "http://" + url
    try:
        parsed = urlparse(url)
        domain = parsed.netloc or parsed.path.split("/")[0]
        domain = domain.split(":")[0]
        normalized = f"{parsed.scheme}://{domain}{parsed.path}"
        if parsed.query:
            normalized += f"?{parsed.query}"
        return normalized
    except Exception:
        return url


def is_valid_url(url: str) -> bool:
    try:
        result = urlparse(url)
        return all([result.scheme in ("http", "https"), result.netloc])
    except Exception:
        return False


def extract_domain(url: str) -> str:
    try:
        parsed = urlparse(url)
        return parsed.netloc.lower()
    except Exception:
        return ""


@dataclass
class CleaningStats:
    original_count: int = 0
    cleaned_count: int = 0
    removed_empty: int = 0
    removed_duplicates: int = 0
    removed_invalid_url: int = 0


class TextCleaner:
    def __init__(self, preserve_emoji: bool = True, max_length: int = 4096):
        self.preserve_emoji = preserve_emoji
        self.max_length = max_length

    def clean(self, text: str) -> tuple[str, list[str]]:
        urls = extract_urls(text)
        text = clean_text(text, preserve_emoji=self.preserve_emoji)
        if len(text) > self.max_length:
            text = text[: self.max_length]
        return text, urls


class URLCleaner:
    def __init__(self):
        pass

    def clean(self, url: str) -> str:
        url = normalize_url(url)
        return url
