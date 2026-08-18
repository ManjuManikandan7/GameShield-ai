import logging
import time
from typing import Optional
from app.services.ml_inference import MLInferenceService
from app.services.audit_log import AuditLog

logger = logging.getLogger("gameshield.analysis")


class AnalysisService:
    def __init__(self, ml_service: MLInferenceService, audit: AuditLog):
        self.ml = ml_service
        self.audit = audit

    async def analyze_text(self, text: str) -> dict:
        start = time.time()
        text_result = await self.ml.classify_text(text)
        processing_ms = int((time.time() - start) * 1000)

        record = await self.audit.log_analysis(
            input_type="text",
            input_text=text,
            input_url=None,
            risk_label=text_result["label"],
            confidence=text_result["confidence"],
            text_score=text_result["confidence"],
            url_score=None,
            explanation=text_result.get("explanation"),
            model_version=text_result["model_version"],
            processing_ms=processing_ms,
        )
        return {
            "id": record.id,
            "created_at": record.created_at,
            "risk_label": record.risk_label,
            "confidence": record.confidence,
            "text_score": record.text_score,
            "url_score": record.url_score,
            "explanation": record.explanation,
            "model_version": record.model_version,
            "processing_ms": record.processing_ms,
        }

    async def analyze_url(self, url: str) -> dict:
        start = time.time()
        url_result = await self.ml.classify_url(url)
        processing_ms = int((time.time() - start) * 1000)

        record = await self.audit.log_analysis(
            input_type="url",
            input_text=None,
            input_url=url,
            risk_label=url_result["label"],
            confidence=url_result["confidence"],
            text_score=None,
            url_score=url_result["confidence"],
            explanation=url_result.get("explanation"),
            model_version=url_result["model_version"],
            processing_ms=processing_ms,
        )
        return {
            "id": record.id,
            "created_at": record.created_at,
            "risk_label": record.risk_label,
            "confidence": record.confidence,
            "text_score": record.text_score,
            "url_score": record.url_score,
            "explanation": record.explanation,
            "model_version": record.model_version,
            "processing_ms": record.processing_ms,
        }

    async def analyze_combined(self, text: str, url: str) -> dict:
        start = time.time()
        text_result = await self.ml.classify_text(text)
        url_result = await self.ml.classify_url(url)
        processing_ms = int((time.time() - start) * 1000)

        combined = self._fuse(text_result, url_result)
        record = await self.audit.log_analysis(
            input_type="combined",
            input_text=text,
            input_url=url,
            risk_label=combined["label"],
            confidence=combined["confidence"],
            text_score=text_result["confidence"],
            url_score=url_result["confidence"],
            explanation=combined.get("explanation"),
            model_version=combined["model_version"],
            processing_ms=processing_ms,
        )
        return {
            "id": record.id,
            "created_at": record.created_at,
            "risk_label": record.risk_label,
            "confidence": record.confidence,
            "text_score": record.text_score,
            "url_score": record.url_score,
            "explanation": record.explanation,
            "model_version": record.model_version,
            "processing_ms": record.processing_ms,
        }

    def _fuse(self, text_result: dict, url_result: dict) -> dict:
        priority = ["PHISHING", "SOCIAL_ENGINEERING", "SUSPICIOUS", "SAFE"]
        for label in priority:
            if text_result["label"] == label or url_result["label"] == label:
                confidence = max(text_result["confidence"], url_result["confidence"])
                factors = []
                if text_result.get("explanation", {}).get("factors"):
                    factors.extend(text_result["explanation"]["factors"])
                if url_result.get("explanation", {}).get("factors"):
                    factors.extend(url_result["explanation"]["factors"])
                return {
                    "label": label,
                    "confidence": confidence,
                    "explanation": {"factors": factors},
                    "model_version": text_result["model_version"],
                }
        return {
            "label": "SAFE",
            "confidence": 0.5,
            "explanation": {"factors": ["No threats detected"]},
            "model_version": text_result["model_version"],
        }
