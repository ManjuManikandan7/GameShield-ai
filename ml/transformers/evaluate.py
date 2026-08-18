import logging
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger("gameshield.ml.transformers")


def evaluate_tinybert(model_path: Path, test_data_path: Path, output_dir: Path) -> dict[str, Any]:
    raise NotImplementedError(
        "TinyBERT evaluation is not yet implemented. "
        "This requires a trained TinyBERT model checkpoint and real test data."
    )
