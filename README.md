# Indore Complaint Router

## Run (Python 3.10–3.12)
    python -m venv .venv
    source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    uvicorn app:app --reload

App: http://127.0.0.1:8000 · API docs: /docs
MLflow UI: mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

## Demo
1. Route: "bhai pura mohalla andhere me dooba hai"
2. If it is wrong or held for review, pick the right department. (If correct, try other slang.)
3. Retrain, then route it again. The version number goes up.
4. Try a differently worded sentence to check it learned more than that one line.

## Notes
- Retraining goes live immediately. For real use, add an accuracy gate, rollback and login.
- Seed data is small and made up. Department mapping is illustrative; verify before real use.
