# Indore Complaint Router

A local, end-to-end MLOps learning prototype for routing civic complaint text into four categories: water, roads, garbage, and power.

## Features

- FastAPI endpoints for classification, corrections, retraining, health, and metrics.
- TF-IDF + Logistic Regression text classifier.
- Low-confidence review flag (default threshold: 0.58).
- Human corrections saved as JSONL and included in future training.
- Model artifact versioned by timestamp.
- MLflow experiment tracking for training parameters and holdout accuracy.
- Browser UI for the complete demo loop.

## Run locally

Python 3.10–3.12 recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
uvicorn app:app --reload
```

Open http://127.0.0.1:8000.

## Demo walkthrough

1. Enter a complaint in English or Hindi and select **Classify complaint**.
2. Review the predicted department and confidence score.
3. Change the category if the prediction is wrong, then save the correction.
4. Select **Retrain model**.
5. Submit the same or a rephrased complaint again and compare the result.
6. View MLflow runs locally:

```bash
mlflow ui --backend-store-uri ./mlruns
```

Open http://127.0.0.1:5000.

## API

- `POST /api/classify` — `{"text":"..."}`
- `POST /api/correct` — `{"text":"...","corrected_label":"water|roads|garbage|power"}`
- `POST /api/retrain` — retrain and log an MLflow run
- `GET /api/stats` — correction counts and model version
- `GET /api/health` — service status

## Important limitations

This is a classroom/demo prototype, not an official Indore Municipal Corporation system. It does not submit complaints to government departments, issue real acknowledgements, or provide live complaint status. The seed dataset is intentionally small; real deployment requires a representative, consented, quality-reviewed dataset, privacy controls, authentication, durable database/object storage, monitoring, and formal departmental integration.

The included JSONL feedback store and local MLflow directory are suitable for local demonstration only. They are not durable storage for ephemeral serverless hosting. For production, use a managed database/object store and a remote MLflow tracking server.
