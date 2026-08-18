import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, DeclarativeBase
from app.models.analysis import Analysis
from app.database import Base
from app.config import Settings


def test_settings_defaults():
    settings = Settings()
    assert settings.ENVIRONMENT == "development"
    assert settings.API_VERSION == "v1"


def test_analysis_model_columns():
    columns = [col.name for col in Analysis.__table__.columns]
    expected = [
        "id",
        "input_type",
        "message_text",
        "url",
        "prediction",
        "risk_score",
        "model_name",
        "model_version",
        "confidence",
        "created_at",
    ]
    for col in expected:
        assert col in columns
