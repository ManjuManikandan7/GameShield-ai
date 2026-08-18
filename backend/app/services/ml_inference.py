import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger("gameshield.ml_inference")


class MLInferenceService:
    def __init__(self, text_model_path: str, url_model_path: str):
        self.text_model_path = Path(text_model_path)
        self.url_model_path = Path(url_model_path)
        self.text_model_loaded = False
        self.url_model_loaded = False
        self.text_model_version = "stub"
        self.url_model_version = "stub"

    async def initialize(self) -> None:
        logger.info("Initializing ML inference service")
        self.text_model_loaded = self.text_model_path.exists()
        self.url_model_loaded = self.url_model_path.exists()
        if self.text_model_loaded:
            logger.info("Text model loaded", extra={"path": str(self.text_model_path)})
        else:
            logger.warning("Text model not found; using stub inference", extra={"path": str(self.text_model_path)})
        if self.url_model_loaded:
            logger.info("URL model loaded", extra={"path": str(self.url_model_path)})
        else:
            logger.warning("URL model not found; using stub inference", extra={"path": str(self.url_model_path)})

    async def classify_text(self, text: str) -> dict[str, Any]:
        if not self.text_model_loaded:
            return self._stub_text_result(text)
        raise NotImplementedError("Real text model inference not yet implemented")

    async def classify_url(self, url: str) -> dict[str, Any]:
        if not self.url_model_loaded:
            return self._stub_url_result(url)
        raise NotImplementedError("Real URL model inference not yet implemented")

    def _stub_text_result(self, text: str) -> dict[str, Any]:
        lower = text.lower()
        if any(k in lower for k in ["click", "win", "free", "reward", "diamonds", "claim"]):
            label = "PHISHING"
            confidence = 0.96
            explanation = {
                "factors": [
                    "Fake reward detected",
                    "Urgency detected",
                    "Gaming scam pattern",
                ]
            }
        elif any(k in lower for k in ["password", "login", "verify", "account"]):
            label = "SOCIAL_ENGINEERING"
            confidence = 0.88
            explanation = {
                "factors": [
                    "Credential harvesting pattern",
                    "Social engineering detected",
                ]
            }
        else:
            label = "SAFE"
            confidence = 0.75
            explanation = {"factors": ["No obvious threats detected"]}
        return {
            "label": label,
            "confidence": confidence,
            "explanation": explanation,
            "model_version": self.text_model_version,
        }

    def _stub_url_result(self, url: str) -> dict[str, Any]:
        lower = url.lower()
        if any(k in lower for k in ["bit.ly", "tinyurl", "xyz", "tk", "ga", "cf"]):
            return {
                "label": "PHISHING",
                "confidence": 0.92,
                "explanation": {"factors": ["Suspicious URL", "URL shortener detected"]},
                "model_version": self.url_model_version,
            }
        return {
            "label": "SAFE",
            "confidence": 0.80,
            "explanation": {"factors": ["No URL threats detected"]},
            "model_version": self.url_model_version,
        }
