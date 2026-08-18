import pytest
from httpx import AsyncClient, ASGITransport
from app.main import app
from app.config import settings

settings.ENVIRONMENT = "test"
settings.CORS_ORIGINS = ["*"]


@pytest.fixture
async def client():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


@pytest.mark.asyncio
async def test_health(client: AsyncClient):
    response = await client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["service"] == "GameShield AI API"


@pytest.mark.asyncio
async def test_health_v1(client: AsyncClient):
    response = await client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"


@pytest.mark.asyncio
async def test_analyze_message_model_unavailable(client: AsyncClient):
    response = await client.post(
        "/api/v1/analyze/message",
        json={"input_type": "message", "message_text": "You won 5000 diamonds!"},
    )
    assert response.status_code == 503
    data = response.json()
    assert "Prediction model is not available" in data["detail"]


@pytest.mark.asyncio
async def test_analyze_url_model_unavailable(client: AsyncClient):
    response = await client.post(
        "/api/v1/analyze/url",
        json={"input_type": "url", "url": "http://example.com"},
    )
    assert response.status_code == 503
    data = response.json()
    assert "Prediction model is not available" in data["detail"]


@pytest.mark.asyncio
async def test_analyze_combined_missing_fields(client: AsyncClient):
    response = await client.post(
        "/api/v1/analyze",
        json={"input_type": "combined", "message_text": "test"},
    )
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_analysis_history_empty(client: AsyncClient):
    response = await client.get("/api/v1/analysis/history")
    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 0
    assert data["items"] == []


@pytest.mark.asyncio
async def test_get_analysis_not_found(client: AsyncClient):
    response = await client.get("/api/v1/analysis/999")
    assert response.status_code == 404
