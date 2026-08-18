from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from app.models.analysis import Analysis
from app.schemas.analysis import AnalysisResponse


class AnalysisRepository:
    def __init__(self, db: AsyncSession):
        self.db = db

    async def create(self, data: dict) -> Analysis:
        obj = Analysis(**data)
        self.db.add(obj)
        await self.db.flush()
        await self.db.refresh(obj)
        return obj

    async def get_by_id(self, analysis_id: int) -> Analysis | None:
        result = await self.db.execute(
            select(Analysis).where(Analysis.id == analysis_id)
        )
        return result.scalar_one_or_none()

    async def list_history(self, page: int = 1, page_size: int = 20) -> tuple[list[Analysis], int]:
        count_result = await self.db.execute(select(func.count()).select_from(Analysis))
        total = count_result.scalar_one()

        result = await self.db.execute(
            select(Analysis)
            .order_by(Analysis.created_at.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        items = result.scalars().all()
        return items, total
