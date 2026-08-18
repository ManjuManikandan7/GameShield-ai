import logging
from pathlib import Path
from typing import Any

import torch

from ml.deep_learning.tokenization import SimpleTokenizer
from ml.deep_learning.datasets import SyntheticGameShieldDataset

logger = logging.getLogger("gameshield.ml.deep_learning")


def load_model_and_predict(model: torch.nn.Module, text: str, tokenizer: SimpleTokenizer, label_mapping: dict, device: torch.device = None) -> dict[str, Any]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)
    model.eval()

    input_ids = torch.tensor(tokenizer.encode(text), dtype=torch.long).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(input_ids)
        probs = torch.softmax(logits, dim=1)
        pred_id = torch.argmax(probs, dim=1).item()
        confidence = probs[0][pred_id].item()

    label = label_mapping.get(str(pred_id), str(pred_id))
    return {
        "label": label,
        "confidence": float(confidence),
        "prediction_id": int(pred_id),
        "data_status": "SYNTHETIC_TEST_ONLY",
        "research_valid": False,
    }
