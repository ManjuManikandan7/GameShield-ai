import logging
from pathlib import Path
from typing import Any, Optional, Tuple

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger("gameshield.ml.baseline")


class TextPreprocessor:
    def __init__(self, max_features: int = 10000, min_df: int = 2, ngram_range: tuple[int, int] = (1, 2)):
        self.max_features = max_features
        self.min_df = min_df
        self.ngram_range = ngram_range
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.label_encoder: Optional[LabelEncoder] = None

    def fit(self, texts: list[str], labels: list[str]) -> None:
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            min_df=self.min_df,
            ngram_range=self.ngram_range,
            stop_words="english",
        )
        self.vectorizer.fit(texts)
        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(labels)
        logger.info("Text preprocessor fitted", extra={"vocab_size": len(self.vectorizer.vocabulary_)})

    def transform(self, texts: list[str]) -> Any:
        if self.vectorizer is None:
            raise RuntimeError("Preprocessor has not been fitted")
        return self.vectorizer.transform(texts)

    def encode_labels(self, labels: list[str]) -> Any:
        if self.label_encoder is None:
            raise RuntimeError("Preprocessor has not been fitted")
        return self.label_encoder.transform(labels)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.vectorizer, directory / "tfidf_vectorizer.pkl")
        joblib.dump(self.label_encoder, directory / "label_encoder.pkl")
        logger.info("Text preprocessor saved", extra={"directory": str(directory)})

    def load(self, directory: Path) -> None:
        self.vectorizer = joblib.load(directory / "tfidf_vectorizer.pkl")
        self.label_encoder = joblib.load(directory / "label_encoder.pkl")
        logger.info("Text preprocessor loaded", extra={"directory": str(directory)})


class URLPreprocessor:
    def __init__(self):
        self.label_encoder: Optional[LabelEncoder] = None

    def fit(self, urls: list[str], labels: list[str]) -> None:
        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(labels)
        logger.info("URL preprocessor fitted")

    def encode_labels(self, labels: list[str]) -> Any:
        if self.label_encoder is None:
            raise RuntimeError("Preprocessor has not been fitted")
        return self.label_encoder.transform(labels)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.label_encoder, directory / "url_label_encoder.pkl")
        logger.info("URL preprocessor saved", extra={"directory": str(directory)})

    def load(self, directory: Path) -> None:
        self.label_encoder = joblib.load(directory / "url_label_encoder.pkl")
        logger.info("URL preprocessor loaded", extra={"directory": str(directory)})


def load_split(split_dir: Path, filename: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    path = split_dir / filename
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}")
    df = pd.read_csv(path)
    return df, path
