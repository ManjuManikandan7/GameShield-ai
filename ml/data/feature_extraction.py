import csv
import json
import logging
import re
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

from ml.data.cleaners import extract_domain, extract_urls, is_valid_url, normalize_url

logger = logging.getLogger("gameshield.ml.data")


class URLFeatureExtractor:
    @staticmethod
    def extract_features(url: str) -> dict[str, Any]:
        url = normalize_url(url)
        parsed = urlparse(url)
        domain = extract_domain(url)
        features = {
            "url": url,
            "scheme": parsed.scheme,
            "domain": domain,
            "tld": domain.split(".")[-1] if "." in domain else "",
            "subdomain_count": len(domain.split(".")) - 2 if domain.count(".") > 1 else 0,
            "path_length": len(parsed.path),
            "query_length": len(parsed.query),
            "has_ip": bool(re.match(r"^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$", domain)),
            "has_port": bool(parsed.port),
            "special_chars": len(re.findall(r"[^a-zA-Z0-9\-\.\/\:]", url)),
            "digits_ratio": len(re.findall(r"\d", url)) / max(len(url), 1),
            "hyphens_in_domain": domain.count("-"),
            "is_https": parsed.scheme == "https",
            "is_shortened": any(
                short in domain for short in ["bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd"]
            ),
        }
        return features


class TextFeatureExtractor:
    @staticmethod
    def extract_features(text: str) -> dict[str, Any]:
        features = {
            "char_count": len(text),
            "word_count": len(text.split()),
            "url_count": len(extract_urls(text)),
            "uppercase_ratio": sum(1 for c in text if c.isupper()) / max(len(text), 1),
            "digit_ratio": sum(1 for c in text if c.isdigit()) / max(len(text), 1),
            "special_char_count": len(re.findall(r"[^a-zA-Z0-9\s]", text)),
            "exclamation_count": text.count("!"),
            "question_count": text.count("?"),
            "has_urgency_words": any(w in text.lower() for w in ["urgent", "immediately", "act now", "limited time", "expire"]),
            "has_reward_words": any(w in text.lower() for w in ["free", "win", "prize", "reward", "bonus", "claim"]),
            "has_authority_words": any(w in text.lower() for w in ["admin", "official", "support", "verify", "account"]),
        }
        return features
