import logging
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.database import get_db
from app.schemas.analysis import AnalysisRequest, AnalysisResponse, AnalysisHistoryResponse
from app.ml.prediction_service import PredictionService, ModelNotAvailableError
from app.repositories.analysis_repository import AnalysisRepository

router = APIRouter()
logger = logging.getLogger("gameshield.analysis")

prediction_service = PredictionService()


@router.post("/analyze/message", response_model=AnalysisResponse, tags=["analysis"])
async def analyze_message(
    request: AnalysisRequest,
    db: AsyncSession = Depends(get_db),
):
    """Analyze a gaming message for phishing or social engineering."""
    logger.info("Analyze message requested", extra={"input_type": request.input_type})
    if not request.message_text:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="message_text is required for message analysis.",
        )
    try:
        repo = AnalysisRepository(db)
        result = await prediction_service.predict(
            input_type=request.input_type,
            message_text=request.message_text,
            url=None,
        )
        analysis = await repo.create({
            "input_type": request.input_type,
            "message_text": request.message_text,
            "url": None,
            "prediction": result.get("prediction"),
            "risk_score": result.get("risk_score"),
            "model_name": result.get("model_name"),
            "model_version": result.get("model_version"),
            "confidence": result.get("confidence"),
        })
        logger.info("Message analysis completed", extra={"analysis_id": analysis.id})
        return AnalysisResponse.model_validate(analysis)
    except ModelNotAvailableError:
        logger.warning("Model not available for message analysis")
        raise
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Database error during message analysis")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred.",
        )


@router.post("/analyze/url", response_model=AnalysisResponse, tags=["analysis"])
async def analyze_url(
    request: AnalysisRequest,
    db: AsyncSession = Depends(get_db),
):
    """Analyze a URL for phishing indicators."""
    logger.info("Analyze URL requested", extra={"input_type": request.input_type})
    if not request.url:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="url is required for URL analysis.",
        )
    try:
        repo = AnalysisRepository(db)
        result = await prediction_service.predict(
            input_type=request.input_type,
            message_text=None,
            url=str(request.url),
        )
        analysis = await repo.create({
            "input_type": request.input_type,
            "message_text": None,
            "url": str(request.url),
            "prediction": result.get("prediction"),
            "risk_score": result.get("risk_score"),
            "model_name": result.get("model_name"),
            "model_version": result.get("model_version"),
            "confidence": result.get("confidence"),
        })
        logger.info("URL analysis completed", extra={"analysis_id": analysis.id})
        return AnalysisResponse.model_validate(analysis)
    except ModelNotAvailableError:
        logger.warning("Model not available for URL analysis")
        raise
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Database error during URL analysis")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred.",
        )


@router.post("/analyze", response_model=AnalysisResponse, tags=["analysis"])
async def analyze_combined(
    request: AnalysisRequest,
    db: AsyncSession = Depends(get_db),
):
    """Analyze both message and URL together."""
    logger.info("Combined analysis requested", extra={"input_type": request.input_type})
    if not request.message_text or not request.url:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Both message_text and url are required for combined analysis.",
        )
    try:
        repo = AnalysisRepository(db)
        result = await prediction_service.predict(
            input_type=request.input_type,
            message_text=request.message_text,
            url=str(request.url),
        )
        analysis = await repo.create({
            "input_type": request.input_type,
            "message_text": request.message_text,
            "url": str(request.url),
            "prediction": result.get("prediction"),
            "risk_score": result.get("risk_score"),
            "model_name": result.get("model_name"),
            "model_version": result.get("model_version"),
            "confidence": result.get("confidence"),
        })
        logger.info("Combined analysis completed", extra={"analysis_id": analysis.id})
        return AnalysisResponse.model_validate(analysis)
    except ModelNotAvailableError:
        logger.warning("Model not available for combined analysis")
        raise
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Database error during combined analysis")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred.",
        )


@router.get("/analysis/history", response_model=AnalysisHistoryResponse, tags=["analysis"])
async def get_analysis_history(
    page: int = 1,
    page_size: int = 20,
    db: AsyncSession = Depends(get_db),
):
    """Retrieve paginated analysis history."""
    repo = AnalysisRepository(db)
    items, total = await repo.list_history(page=page, page_size=page_size)
    return AnalysisHistoryResponse(
        total=total,
        page=page,
        page_size=page_size,
        items=[AnalysisResponse.model_validate(item) for item in items],
    )


@router.get("/analysis/{analysis_id}", response_model=AnalysisResponse, tags=["analysis"])
async def get_analysis(
    analysis_id: int,
    db: AsyncSession = Depends(get_db),
):
    """Retrieve a single analysis by ID."""
    repo = AnalysisRepository(db)
    analysis = await repo.get_by_id(analysis_id)
    if not analysis:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis with id {analysis_id} not found.",
        )
    return AnalysisResponse.model_validate(analysis)
