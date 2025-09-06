# AI-Powered Communication Assistant — Dev Project

This is a small demo project built from a sample support email dataset.

## What is included

- `backend/run_dev.py` — FastAPI server that loads `sample_data.csv` and provides endpoints:
  - `GET /emails` — list emails (urgent first)
  - `GET /emails/{id}` — get single email
  - `POST /emails/{id}/draft` — generate a draft reply (local template; no external LLM)
  - `POST /emails/{id}/send` — mark the email as sent
  - `GET /stats` — simple statistics

- `frontend/index.html` — Minimal dashboard that calls the backend.

- `sample_data.csv` — your uploaded CSV (copied).

## How to run

1. Create a virtual environment and install dependencies:
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

2. Start the backend:
```bash
python backend/run_dev.py
# or
uvicorn backend.run_dev:app --reload --port 8000
```

3. Open `frontend/index.html` in your browser (it expects the backend at http://localhost:8000).

## Notes

- This demo uses simple rule-based sentiment and extraction for offline testing.
- Replace the draft generation with an LLM + RAG pipeline when available.