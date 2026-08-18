from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError
from contextlib import asynccontextmanager
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.database import engine, Base
from app.routers import health, analysis
from app.middleware.error_handler import (
    validation_exception_handler,
    pydantic_validation_exception_handler,
    generic_exception_handler,
)

app = FastAPI(
    title="GameShield AI API",
    description="Lightweight deep learning framework for real-time phishing and social engineering detection in mobile gaming environments.",
    version="0.1.0",
)


@app.on_event("startup")
async def on_startup():
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_exception_handler(RequestValidationError, validation_exception_handler)
app.add_exception_handler(ValidationError, pydantic_validation_exception_handler)
app.add_exception_handler(Exception, generic_exception_handler)

app.include_router(health.router)
app.include_router(analysis.router, prefix="/api/v1")


@app.get("/")
async def root():
    return {"message": "GameShield AI API", "docs": "/docs"}
