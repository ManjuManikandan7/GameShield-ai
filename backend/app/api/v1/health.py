import logging
from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.dependencies import get_db
from app.schemas.common import HealthResponse
from app.services.ml_inference import MLInferenceService

router = APIRouter()
logger = logging.getLogger("gameshield.health")


@router.get("/health", response_model=HealthResponse)
async def health_check(ml_service: MLInferenceService):
    return {
        "status": "ok",
        "model_status": {
            "text_loaded": ml_service.text_model_loaded,
            "url_loaded": ml_service.url_model_loaded,
        },
    }
