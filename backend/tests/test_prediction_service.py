import pytest
from app.ml.prediction_service import PredictionService, ModelNotAvailableError


def test_prediction_service_model_not_loaded():
    service = PredictionService()
    assert service.is_model_loaded is False


@pytest.mark.asyncio
async def test_prediction_service_raises_when_unavailable():
    service = PredictionService()
    with pytest.raises(ModelNotAvailableError):
        await service.predict("message", "test", None)
