import os, sqlite3, threading
from pathlib import Path
import mlflow, mlflow.sklearn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

BASE = Path(__file__).parent
# Vercel only allows writes to /tmp, and /tmp is temporary
DATA = Path("/tmp") if os.environ.get("VERCEL") else BASE
os.chdir(DATA)  # MLflow creates ./mlruns in the working directory
NAME, THRESHOLD = "indore-complaint-router", 0.55
DEPTS = {
    "water": "IMC Water Supply",
    "roads": "IMC Public Works (Roads)",
    "garbage": "IMC Solid Waste Management",
    "power": "MPPKVVCL (electricity discom)",
}
SEED = {
    "water": ["no water supply in Vijay Nagar since morning", "Narmada water pipeline is leaking", "dirty water coming from tap", "low water pressure in our colony", "drinking water smells bad", "water tanker did not arrive", "pipe burst near Palasia square", "contaminated water supply in Rajwada", "nal me paani nahi aa raha", "ganda paani aa raha hai"],
    "roads": ["big pothole on AB Road", "road is broken near Bhawarkua", "road dug up and not repaired", "speed breaker is damaged", "footpath tiles are broken", "road caved in after rain", "uneven road causing accidents", "need road repair in Sudama Nagar", "sadak par gaddhe hain", "sadak toot gayi hai"],
    "garbage": ["garbage not collected for three days", "dustbin overflowing near Sarafa", "door to door waste van not coming", "dead animal lying on the street", "people dumping trash in empty plot", "street not swept", "bad smell from garbage heap", "waste being burnt in the open", "kachra gaadi nahi aayi", "kachre ka dher pada hai"],
    "power": ["no electricity since last night", "frequent power cuts in Annapurna area", "transformer is sparking", "street pole wire is hanging", "voltage fluctuation damaged appliances", "electricity meter is faulty", "power outage in whole colony", "wrong electricity bill received", "bijli nahi hai", "bijli ka taar toot gaya"],
}
# Fixed test set, never used for training
HOLDOUT = [("tap has been dry for two days", "water"), ("sewage mixed in drinking water", "water"), ("huge crater on the main road", "roads"), ("road surface completely damaged", "roads"), ("trash pile outside school", "garbage"), ("sweeper has not cleaned our lane", "garbage"), ("lights gone in the entire building", "power"), ("electric wire sparking on pole", "power")]

mlflow.set_tracking_uri(f"sqlite:///{DATA / 'mlflow.db'}")
if not mlflow.get_experiment_by_name(NAME):
    mlflow.create_experiment(NAME, artifact_location=(DATA / "mlruns").as_uri())
mlflow.set_experiment(NAME)
lock = threading.Lock()
model, version = None, 0

def db(sql, args=()):
    con = sqlite3.connect(DATA / "tickets.db")
    con.row_factory = sqlite3.Row
    with con:
        cur = con.execute(sql, args)
        out = [dict(r) for r in cur.fetchall()] if cur.description else cur.lastrowid
    con.close()
    return out

db("""CREATE TABLE IF NOT EXISTS tickets(id INTEGER PRIMARY KEY, text TEXT,
      predicted TEXT, confidence REAL, version INTEGER, label TEXT)""")

def train():
    global model, version
    fixes = db("SELECT text, label FROM tickets WHERE label IS NOT NULL")
    X = [t for items in SEED.values() for t in items]
    y = [k for k, items in SEED.items() for _ in items]
    weights = [1] * len(X) + [5] * len(fixes)
    X += [f["text"] for f in fixes]
    y += [f["label"] for f in fixes]
    m = Pipeline([("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)),
                  ("clf", LogisticRegression(C=10, max_iter=1000))])
    m.fit(X, y, clf__sample_weight=weights)
    accuracy = m.score(*zip(*HOLDOUT))
    with mlflow.start_run():
        mlflow.log_params({"C": 10, "ngrams": "2-5", "threshold": THRESHOLD})
        mlflow.log_metrics({"holdout_accuracy": accuracy, "corrections": len(fixes), "train_rows": len(X)})
        info = mlflow.sklearn.log_model(m, "model", registered_model_name=NAME)
    model, version = m, int(info.registered_model_version)
    return {"version": version, "accuracy": accuracy, "corrections": len(fixes)}

def load_or_train():
    global model, version
    found = mlflow.MlflowClient().search_model_versions(f"name='{NAME}'")
    if not found:
        return train()
    version = max(int(v.version) for v in found)
    model = mlflow.sklearn.load_model(f"models:/{NAME}/{version}")

load_or_train()
app = FastAPI(title="Indore Complaint Router")

class Complaint(BaseModel):
    text: str = Field(min_length=3, max_length=500)

class Fix(BaseModel):
    label: str

@app.get("/")
def home():
    return FileResponse(BASE / "index.html")

@app.get("/state")
def state():
    queue = db("SELECT * FROM tickets WHERE label IS NULL AND confidence < ? ORDER BY id DESC", (THRESHOLD,))
    return {"version": version, "departments": DEPTS, "queue": queue}

@app.post("/predict")
def predict(c: Complaint):
    text = c.text.strip()
    with lock:
        m, v = model, version
    probs = m.predict_proba([text])[0]
    i = probs.argmax()
    label, conf = str(m.classes_[i]), float(probs[i])
    tid = db("INSERT INTO tickets(text,predicted,confidence,version) VALUES(?,?,?,?)", (text, label, conf, v))
    return {"id": tid, "label": label, "department": DEPTS[label], "confidence": conf, "needs_review": conf < THRESHOLD, "version": v}

@app.post("/tickets/{tid}/correct")
def correct(tid: int, fix: Fix):
    if fix.label not in DEPTS:
        raise HTTPException(422, "Unknown department")
    if not db("SELECT id FROM tickets WHERE id=?", (tid,)):
        raise HTTPException(404, "Ticket not found")
    db("UPDATE tickets SET label=? WHERE id=?", (fix.label, tid))
    return {"ok": True}

@app.post("/retrain")
def retrain():
    with lock:
        return train()
