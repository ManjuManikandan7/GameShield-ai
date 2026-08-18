import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger("gameshield.ml.transformers")


def predict_tinybert(text: str, model_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    raise NotImplementedError(
        "TinyBERT prediction is not yet implemented. "
        "This requires a trained TinyBERT model checkpoint."
    )
