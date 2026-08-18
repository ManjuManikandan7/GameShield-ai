import pytest
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from httpx import AsyncClient, ASGITransport
from sqlalchemy.orm import declarative_base

from app.main import app
from app.database import Base as AnalysisBase
from app.config import Settings

SQLALCHEMY_DATABASE_URL = "sqlite+aiosqlite:///:memory:"

engine = create_async_engine(SQLALCHEMY_DATABASE_URL, echo=False, future=True)
TestingSessionLocal = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


@pytest.fixture(scope="function", autouse=True)
async def setup_db():
    async with engine.begin() as conn:
        await conn.run_sync(AnalysisBase.metadata.create_all)
    yield
    async with engine.begin() as conn:
        await conn.run_sync(AnalysisBase.metadata.drop_all)
    await engine.dispose()


@pytest.fixture
async def client(setup_db):
    app.dependency_overrides.clear()

    async def override_get_db():
        async with TestingSessionLocal() as session:
            yield session

    from app.database import get_db
    app.dependency_overrides[get_db] = override_get_db

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac

    app.dependency_overrides.clear()
