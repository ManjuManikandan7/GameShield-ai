from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.dependencies import get_db
from app.schemas.analysis import (
    TextAnalysisRequest,
    URLAnalysisRequest,
    CombinedAnalysisRequest,
    AnalysisResult,
    AnalysisHistory,
)
from app.services.analysis_service import AnalysisService
from app.services.ml_inference import MLInferenceService
from app.services.audit_log import AuditLog

router = APIRouter()


def get_analysis_service(
    ml_service: MLInferenceService = Depends(),
) -> AnalysisService:
    # In a real app, use proper DI. Here we rely on lifespan to inject db into AuditLog.
    raise NotImplementedError("Use dependency injection from main.py lifespan")


@router.post("/analysis/text", response_model=AnalysisResult)
async def analyze_text(
    request: TextAnalysisRequest,
    service: AnalysisService = Depends(get_analysis_service),
):
    return await service.analyze_text(request.text)


@router.post("/analysis/url", response_model=AnalysisResult)
async def analyze_url(
    request: URLAnalysisRequest,
    service: AnalysisService = Depends(get_analysis_service),
):
    return await service.analyze_url(str(request.url))


@router.post("/analysis/combined", response_model=AnalysisResult)
async def analyze_combined(
    request: CombinedAnalysisRequest,
    service: AnalysisService = Depends(get_analysis_service),
):
    return await service.analyze_combined(request.text, str(request.url))


@router.get("/analysis/history", response_model=AnalysisHistory)
async def get_history(
    page: int = 1,
    page_size: int = 20,
    db: AsyncSession = Depends(get_db),
):
    raise NotImplementedError("History endpoint needs repository integration")


@router.get("/analysis/{analysis_id}", response_model=AnalysisResult)
async def get_analysis(
    analysis_id: int,
    db: AsyncSession = Depends(get_db),
):
    raise NotImplementedError("Single analysis endpoint needs repository integration")
