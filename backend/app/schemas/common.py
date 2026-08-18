from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    model_status: dict
