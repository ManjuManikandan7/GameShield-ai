from sqlalchemy import Column, Integer, String, Float, DateTime, Text
from sqlalchemy.sql import func
from app.database import Base


class Analysis(Base):
    __tablename__ = "analyses"

    id = Column(Integer, primary_key=True, index=True)
    input_type = Column(String(50), nullable=False)
    message_text = Column(Text)
    url = Column(String(2048))
    prediction = Column(String(50))
    risk_score = Column(Float)
    model_name = Column(String(100))
    model_version = Column(String(50))
    confidence = Column(Float)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
