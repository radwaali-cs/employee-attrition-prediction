from typing import Any
from fastapi import FastAPI, HTTPException
from src.predict import bundle, predict

app = FastAPI(title="Employee Attrition API")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/example")
def example():
    return bundle["example"]


@app.post("/predict")
def predict_one(record: dict[str, Any]):
    missing = sorted(set(bundle["example"]) - set(record))
    if missing:
        raise HTTPException(422, f"Missing fields: {missing}")
    try:
        return predict(record)
    except (ValueError, TypeError) as e:
        raise HTTPException(422, str(e))
