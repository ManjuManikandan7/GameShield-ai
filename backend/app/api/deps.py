from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.dependencies import get_db
from app.services.ml_inference import MLInferenceService
from app.repositories.analysis_repo import AnalysisRepository
from app.services.audit_log import AuditLog
from app.services.analysis_service import AnalysisService

ml_service_instance = MLInferenceService(
    text_model_path="",
    url_model_path="",
)


async def get_analysis_service(db: AsyncSession = Depends(get_db)) -> AnalysisService:
    repo = AnalysisRepository(db)
    audit = AuditLog(db)
    return AnalysisService(ml_service_instance, audit)
