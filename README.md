# GameShield AI

**GameShield AI: A Lightweight Deep Learning Framework for Real-Time Phishing and Social Engineering Detection in Mobile Gaming Environments**

## Project Structure

```
gameshield-ai/
├── backend/          # FastAPI backend
├── frontend/         # React + Vite + Tailwind frontend
├── ml/               # ML training & inference pipeline
├── docker/           # Docker configurations
└── docs/             # Academic documentation
```

## Quick Start

```bash
# Backend
cd backend
pip install -e .
uvicorn app.main:app --reload

# Frontend
cd frontend
npm install
npm run dev

# ML
cd ml
pip install -e .
```

## Documentation

See `docs/` for architecture, API spec, data schema, and evaluation plan.
