import time
import logging
from typing import Optional
from sqlalchemy.ext.asyncio import AsyncSession
from app.models.analysis import Analysis
from app.repositories.analysis_repo import AnalysisRepository

logger = logging.getLogger("gameshield.audit")


class AuditLog:
    def __init__(self, db: AsyncSession):
        self.repo = AnalysisRepository(db)

    async def log_analysis(
        self,
        *,
        input_type: str,
        input_text: Optional[str],
        input_url: Optional[str],
        risk_label: str,
        confidence: float,
        text_score: Optional[float] = None,
        url_score: Optional[float] = None,
        explanation: Optional[dict] = None,
        model_version: str,
        processing_ms: int,
    ) -> Analysis:
        record = await self.repo.create({
            "input_type": input_type,
            "input_text": input_text,
            "input_url": input_url,
            "risk_label": risk_label,
            "confidence": confidence,
            "text_score": text_score,
            "url_score": url_score,
            "explanation": explanation,
            "model_version": model_version,
            "processing_ms": processing_ms,
        })
        logger.info(
            "analysis_logged",
            extra={
                "analysis_id": record.id,
                "risk_label": risk_label,
                "confidence": confidence,
                "processing_ms": processing_ms,
            },
        )
        return record
