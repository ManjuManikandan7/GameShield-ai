# GameShield AI Backend

FastAPI backend for GameShield AI.

## Setup

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# OR
venv\\Scripts\\activate  # Windows

pip install -r requirements.txt
```

## Configuration

Copy `.env.example` to `.env` and update values:

```bash
cp .env.example .env
```

Ensure PostgreSQL is running and update `DATABASE_URL`.

## Database

```bash
alembic init migrations
alembic revision --autogenerate -m "Initial migration"
alembic upgrade head
```

## Run

```bash
uvicorn app.main:app --reload
```

API docs available at `http://localhost:8000/docs`.

## Tests

```bash
pytest
```

## Endpoints

- `GET /health`
- `GET /api/v1/health`
- `POST /api/v1/analyze/message`
- `POST /api/v1/analyze/url`
- `POST /api/v1/analyze`
- `GET /api/v1/analysis/history`
- `GET /api/v1/analysis/{analysis_id}`
