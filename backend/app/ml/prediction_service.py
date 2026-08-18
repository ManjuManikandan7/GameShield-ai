from fastapi import HTTPException, status


class ModelNotAvailableError(HTTPException):
    def __init__(self):
        super().__init__(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Prediction model is not available. Please train or load a model first.",
            headers={"Retry-After": "3600"},
        )


class PredictionService:
    """Interface for ML prediction operations.

    This service acts as a placeholder until the actual model is implemented.
    """

    def __init__(self, model_path: str | None = None):
        self.model_path = model_path
        self._model_loaded = False

    @property
    def is_model_loaded(self) -> bool:
        return self._model_loaded

    async def predict(self, input_type: str, message_text: str | None, url: str | None) -> dict:
        """Run prediction on the given input.

        Raises:
            ModelNotAvailableError: If no model has been loaded.
        """
        if not self._model_loaded:
            raise ModelNotAvailableError()
        raise NotImplementedError("Prediction logic not yet implemented.")
