from fastapi import APIRouter
from app.api.v1 import health, analysis

api_v1_router = APIRouter()
api_v1_router.include_router(health.router, tags=["health"])
api_v1_router.include_router(analysis.router, prefix="/analysis", tags=["analysis"])
