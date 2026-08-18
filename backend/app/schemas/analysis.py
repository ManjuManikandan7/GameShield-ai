from pydantic import BaseModel, Field, HttpUrl
from datetime import datetime
from typing import Optional, Literal


class AnalysisRequest(BaseModel):
    input_type: Literal["message", "url", "combined"] = Field(
        ..., description="Type of input to analyze"
    )
    message_text: Optional[str] = Field(None, max_length=4096)
    url: Optional[HttpUrl] = None


class AnalysisResponse(BaseModel):
    id: int
    input_type: str
    message_text: Optional[str]
    url: Optional[str]
    prediction: Optional[str]
    risk_score: Optional[float]
    model_name: Optional[str]
    model_version: Optional[str]
    confidence: Optional[float]
    created_at: datetime

    model_config = {"from_attributes": True, "protected_namespaces": ()}


class AnalysisHistoryResponse(BaseModel):
    total: int
    page: int
    page_size: int
    items: list[AnalysisResponse]

    model_config = {"protected_namespaces": ()}
