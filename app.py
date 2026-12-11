from pathlib import Path
import json
import re
import uuid
from datetime import datetime, timezone

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

BASE = Path(__file__).parent
DATA_DIR = BASE / "data"
MODEL_DIR = BASE / "models"
DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)
DATA_FILE = DATA_DIR / "corrections.jsonl"
MODEL_FILE = MODEL_DIR / "complaint_model.joblib"
MLFLOW_DIR = BASE / "mlruns"

DEPARTMENTS = {
    "water": "Indore Municipal Corporation · Water Supply",
    "roads": "Indore Municipal Corporation · Roads & Engineering",
    "garbage": "Indore Municipal Corporation · Solid Waste Management",
    "power": "Electricity Distribution · Power Supply",
}
THRESHOLD = 0.58

# Small seed corpus for a reproducible classroom/demo model.
SEED = [
    ("There is no water supply in our lane since morning", "water"),
    ("Dirty water is coming from the tap", "water"),
    ("The public pipeline is leaking near the market", "water"),
    ("Water tanker has not arrived in our colony", "water"),
    ("Low water pressure in the house for three days", "water"),
    ("नल में पानी नहीं आ रहा है", "water"),
    ("सड़क पर बड़ा गड्ढा हो गया है", "roads"),
    ("A pothole has damaged the road near the school", "roads"),
    ("Street road surface is broken and unsafe", "roads"),
    ("Footpath tiles are broken near the crossing", "roads"),
    ("The road is flooded and needs repair", "roads"),
    ("Road construction work is incomplete", "roads"),
    ("Garbage has not been collected from our street", "garbage"),
    ("Overflowing dustbin near the bus stop", "garbage"),
    ("A pile of waste is lying beside the park", "garbage"),
    ("The garbage truck skipped our colony today", "garbage"),
    ("Bad smell is coming from the community waste point", "garbage"),
    ("नाली के पास कचरा जमा है", "garbage"),
    ("There is a power cut in our area", "power"),
    ("Electric pole wire is sparking", "power"),
    ("Street lights are not working at night", "power"),
    ("Transformer is making a loud noise", "power"),
    ("Electricity voltage is fluctuating", "power"),
    ("बिजली बार बार जा रही है", "power"),
]

def load_corrections():
    rows = []
    if DATA_FILE.exists():
        for line in DATA_FILE.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
                rows.append((item["text"], item["label"]))
            except (json.JSONDecodeError, KeyError):
                continue
    return rows

def build_model(rows):
    texts, labels = zip(*rows)
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), strip_accents="unicode",
                                  sublinear_tf=True, min_df=1)),
        ("classifier", LogisticRegression(max_iter=1200, class_weight="balanced"))
    ])
    model.fit(list(texts), list(labels))
    return model

def ensure_model():
    if MODEL_FILE.exists():
        try:
            return joblib.load(MODEL_FILE)
        except Exception:
            pass
    model = build_model(SEED + load_corrections())
    joblib.dump(model, MODEL_FILE)
    return model

model = ensure_model()
app = FastAPI(title="Indore Complaint Router", version="1.0.0",
              description="Demo civic complaint classification and feedback-driven retraining.")
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")

class ComplaintIn(BaseModel):
    text: str = Field(min_length=5, max_length=1000)

class CorrectionIn(BaseModel):
    text: str = Field(min_length=5, max_length=1000)
    corrected_label: str

@app.get("/")
def home():
    return FileResponse(BASE / "static" / "index.html")

@app.get("/api/health")
def health():
    return {"status": "ok", "model_version": model_version(), "mlflow_enabled": True}

def model_version():
    return datetime.fromtimestamp(MODEL_FILE.stat().st_mtime, timezone.utc).strftime("%Y%m%d-%H%M%S") if MODEL_FILE.exists() else "untrained"

@app.post("/api/classify")
def classify(payload: ComplaintIn):
    clean = re.sub(r"\s+", " ", payload.text).strip()
    probs = model.predict_proba([clean])[0]
    classes = model.named_steps["classifier"].classes_
    idx = int(np.argmax(probs))
    category = str(classes[idx])
    confidence = float(probs[idx])
    low = confidence < THRESHOLD
    return {
        "ticket_id": "IMC-" + uuid.uuid4().hex[:8].upper(),
        "text": clean,
        "category": category,
        "department": DEPARTMENTS[category],
        "confidence": round(confidence, 4),
        "confidence_percent": round(confidence * 100, 1),
        "needs_review": low,
        "status": "Needs human review" if low else "Routed (demo)",
        "model_version": model_version(),
        "message": "Low confidence: please correct the category before routing." if low else "Suggested department assigned. This is a demonstration, not an official IMC submission."
    }

@app.post("/api/correct")
def correct(payload: CorrectionIn):
    label = payload.corrected_label.lower().strip()
    if label not in DEPARTMENTS:
        raise HTTPException(400, "Choose water, roads, garbage, or power.")
    text = re.sub(r"\s+", " ", payload.text).strip()
    record = {"text": text, "label": label, "created_at": datetime.now(timezone.utc).isoformat()}
    with DATA_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {"saved": True, "correction_count": len(load_corrections()),
            "message": "Correction added to the feedback dataset. Retrain to create a new model version."}

@app.post("/api/retrain")
def retrain():
    global model
    rows = SEED + load_corrections()
    if len(rows) < 8:
        raise HTTPException(400, "Not enough labelled examples to train.")
    texts, labels = zip(*rows)
    # Keep a holdout split only when every class has enough examples.
    can_split = all(labels.count(c) >= 2 for c in set(labels))
    metrics = {}
    if can_split and len(rows) >= 12:
        x_train, x_test, y_train, y_test = train_test_split(
            list(texts), list(labels), test_size=0.2, random_state=42, stratify=list(labels)
        )
        candidate = build_model(list(zip(x_train, y_train)))
        metrics["holdout_accuracy"] = round(float(accuracy_score(y_test, candidate.predict(x_test))), 4)
    else:
        candidate = build_model(rows)
        metrics["holdout_accuracy"] = None

    mlflow.set_tracking_uri(f"file://{MLFLOW_DIR.resolve()}")
    mlflow.set_experiment("indore-complaint-router")
    with mlflow.start_run(run_name=f"retrain-{datetime.now().strftime('%Y%m%d-%H%M%S')}"):
        mlflow.log_param("training_examples", len(rows))
        mlflow.log_param("correction_examples", len(load_corrections()))
        mlflow.log_param("algorithm", "TF-IDF + LogisticRegression")
        mlflow.log_param("low_confidence_threshold", THRESHOLD)
        if metrics["holdout_accuracy"] is not None:
            mlflow.log_metric("holdout_accuracy", metrics["holdout_accuracy"])
        mlflow.sklearn.log_model(candidate, "model")
    joblib.dump(candidate, MODEL_FILE)
    model = candidate
    return {"trained": True, "model_version": model_version(),
            "training_examples": len(rows), "correction_examples": len(load_corrections()),
            "metrics": metrics, "message": "New model trained and saved. Try your complaint again."}

@app.get("/api/stats")
def stats():
    corrections = load_corrections()
    counts = {k: 0 for k in DEPARTMENTS}
    for _, label in corrections:
        counts[label] += 1
    return {"correction_count": len(corrections), "by_category": counts,
            "model_version": model_version(), "seed_examples": len(SEED)}
