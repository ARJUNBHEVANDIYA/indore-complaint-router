import json, os, ssl, threading
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sqlalchemy import Column, Float, Integer, MetaData, String, Table, Text, create_engine, func, insert, select, update
from sqlalchemy.exc import IntegrityError

BASE = Path(__file__).parent
ON_VERCEL = bool(os.environ.get("VERCEL"))
NAME, THRESHOLD = "indore-complaint-router", 0.55
DEPTS = {
    "water": "IMC Water Supply",
    "roads": "IMC Public Works (Roads)",
    "garbage": "IMC Solid Waste Management",
    "power": "MPPKVVCL (electricity discom)",
}
SEED = {
    "water": ["no water supply in Vijay Nagar since morning", "Narmada water pipeline is leaking", "dirty water coming from tap", "low water pressure in our colony", "drinking water smells bad", "water tanker did not arrive", "pipe burst near Palasia square", "contaminated water supply in Rajwada", "nal me paani nahi aa raha", "ganda paani aa raha hai", "hamare yahan paani nahi aa raha hai", "hamare area me pani nahi aa rha", "do din se nal sukha hai", "pani ki pipeline phoot gayi hai", "tanki me pani nahi aaya"],
    "roads": ["big pothole on AB Road", "road is broken near Bhawarkua", "road dug up and not repaired", "speed breaker is damaged", "footpath tiles are broken", "road caved in after rain", "uneven road causing accidents", "need road repair in Sudama Nagar", "sadak par gaddhe hain", "sadak toot gayi hai", "hamari gali ki sadak kharab hai", "road pe bahut gadde ho gaye hain", "sadak khod ke chhod di hai", "rasta toota hua hai"],
    "garbage": ["garbage not collected for three days", "dustbin overflowing near Sarafa", "door to door waste van not coming", "dead animal lying on the street", "people dumping trash in empty plot", "street not swept", "bad smell from garbage heap", "waste being burnt in the open", "kachra gaadi nahi aayi", "kachre ka dher pada hai", "hamare yahan kachra nahi uth raha", "gali me safai nahi hui hai", "dustbin bhar gaya hai", "mohalle me gandagi padi hai"],
    "power": ["no electricity since last night", "frequent power cuts in Annapurna area", "transformer is sparking", "street pole wire is hanging", "voltage fluctuation damaged appliances", "electricity meter is faulty", "power outage in whole colony", "wrong electricity bill received", "bijli nahi hai", "bijli ka taar toot gaya", "hamare yahan light nahi aa rahi hai", "bar bar light ja rahi hai", "poora mohalla andhere me hai", "bijli ka bill galat aaya hai", "khambe se chingari nikal rahi hai"],
}
# Fixed test set, never used for training
HOLDOUT = [("tap has been dry for two days", "water"), ("sewage mixed in drinking water", "water"), ("huge crater on the main road", "roads"), ("road surface completely damaged", "roads"), ("trash pile outside school", "garbage"), ("sweeper has not cleaned our lane", "garbage"), ("lights gone in the entire building", "power"), ("electric wire sparking on pole", "power")]

def database():
    url = os.environ.get("DATABASE_URL") or os.environ.get("POSTGRES_URL")
    if not url:
        # SQLite fallback. On Vercel only /tmp is writable and it is temporary.
        path = Path("/tmp") if ON_VERCEL else BASE
        return create_engine(f"sqlite:///{path / 'tickets.db'}"), False
    url = "postgresql+pg8000://" + url.split("://", 1)[1].split("?")[0]
    return create_engine(url, connect_args={"ssl_context": ssl.create_default_context()}, pool_pre_ping=True), True

engine, PERMANENT = database()
meta = MetaData()
tickets = Table("tickets", meta, Column("id", Integer, primary_key=True), Column("text", Text),
                Column("predicted", String(20)), Column("confidence", Float),
                Column("version", Integer), Column("label", String(20)))
# Each model version stores the corrections it was trained on, so any server can rebuild it
models = Table("models", meta, Column("version", Integer, primary_key=True, autoincrement=False),
               Column("fixes", Text), Column("accuracy", Float))
meta.create_all(engine)
lock = threading.Lock()
cache = {"version": 0, "model": None}

def build(fixes):
    X = [t for items in SEED.values() for t in items]
    y = [k for k, items in SEED.items() for _ in items]
    weights = [1] * len(X) + [5] * len(fixes)
    X += [text for text, _ in fixes]
    y += [label for _, label in fixes]
    m = Pipeline([("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)),
                  ("clf", LogisticRegression(C=10, max_iter=1000))])
    m.fit(X, y, clf__sample_weight=weights)
    return m, m.score(*zip(*HOLDOUT))

def track(model, accuracy, corrections):
    """MLflow history for local runs. Skipped on Vercel, where files do not persist."""
    if ON_VERCEL:
        return
    import mlflow, mlflow.sklearn
    mlflow.set_tracking_uri(f"sqlite:///{BASE / 'mlflow.db'}")
    mlflow.set_experiment(NAME)
    with mlflow.start_run():
        mlflow.log_params({"C": 10, "ngrams": "2-5", "threshold": THRESHOLD})
        mlflow.log_metrics({"holdout_accuracy": accuracy, "corrections": corrections})
        mlflow.sklearn.log_model(model, "model", registered_model_name=NAME)

def latest():
    with engine.connect() as con:
        return con.execute(select(models).order_by(models.c.version.desc()).limit(1)).first()

def current():
    """Return the live (version, model), rebuilding if another server published a newer one."""
    with lock:
        row = latest()
        if row is None:
            _, accuracy = build([])
            try:
                with engine.begin() as con:
                    con.execute(insert(models).values(version=1, fixes="[]", accuracy=accuracy))
            except IntegrityError:
                pass
            row = latest()
        if cache["version"] != row.version:
            cache.update(version=row.version, model=build(json.loads(row.fixes))[0])
        return cache["version"], cache["model"]

current()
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
    version, _ = current()
    pending = (tickets.c.label.is_(None)) & (tickets.c.confidence < THRESHOLD)
    with engine.connect() as con:
        queue = con.execute(select(tickets).where(pending).order_by(tickets.c.id.desc()).limit(50))
        queue = [dict(r._mapping) for r in queue]
        total = con.execute(select(func.count()).select_from(tickets)).scalar()
        corrected = con.execute(select(func.count()).select_from(tickets).where(tickets.c.label.is_not(None))).scalar()
    return {"version": version, "departments": DEPTS, "queue": queue, "total": total,
            "corrected": corrected, "permanent": PERMANENT}

@app.post("/predict")
def predict(c: Complaint):
    text = c.text.strip()
    if len(text) < 3:
        raise HTTPException(422, "Please describe the problem in at least 3 characters.")
    version, model = current()
    probs = model.predict_proba([text])[0]
    i = probs.argmax()
    label, conf = str(model.classes_[i]), float(probs[i])
    with engine.begin() as con:
        tid = con.execute(insert(tickets).values(text=text, predicted=label, confidence=conf,
                                                 version=version)).inserted_primary_key[0]
    return {"id": tid, "label": label, "department": DEPTS[label], "confidence": conf,
            "needs_review": conf < THRESHOLD, "version": version}

@app.post("/tickets/{tid}/correct")
def correct(tid: int, fix: Fix):
    if fix.label not in DEPTS:
        raise HTTPException(422, "Unknown department")
    with engine.begin() as con:
        found = con.execute(update(tickets).where(tickets.c.id == tid).values(label=fix.label)).rowcount
    if not found:
        raise HTTPException(404, "Ticket not found. Please route the complaint again.")
    return {"ok": True}

@app.post("/retrain")
def retrain():
    current()
    live = latest()
    with engine.connect() as con:
        rows = con.execute(select(tickets.c.text, tickets.c.label).where(tickets.c.label.is_not(None))
                           .order_by(tickets.c.id)).all()
    fixes = list({text.lower(): (text, label) for text, label in rows}.values())  # newest correction wins
    if not fixes:
        raise HTTPException(400, "Save at least one correction before retraining.")
    model, accuracy = build(fixes)
    # Accuracy gate: allow at most one extra miss on the fixed test set
    if accuracy < live.accuracy - 1 / len(HOLDOUT) - 1e-9:
        raise HTTPException(409, "New model scored much worse on the test set, so the old one stays live.")
    version = live.version + 1
    try:
        with engine.begin() as con:
            con.execute(insert(models).values(version=version, fixes=json.dumps(fixes), accuracy=accuracy))
    except IntegrityError:
        raise HTTPException(409, "Another retrain just finished. Try again.")
    track(model, accuracy, len(fixes))
    return {"version": version, "accuracy": accuracy, "corrections": len(fixes)}
