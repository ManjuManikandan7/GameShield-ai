import logging
from fastapi import APIRouter, status
from fastapi.responses import JSONResponse

from app.config import settings

router = APIRouter()
logger = logging.getLogger("gameshield.health")


@router.get("/health", tags=["health"])
async def health_check():
    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={
            "status": "healthy",
            "service": "GameShield AI API",
            "version": settings.API_VERSION,
        },
    )


@router.get("/api/v1/health", tags=["health"])
async def health_check_v1():
    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={
            "status": "healthy",
            "service": "GameShield AI API",
            "version": settings.API_VERSION,
        },
    )
