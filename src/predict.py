import joblib
import pandas as pd
from src.features import engineer

bundle = joblib.load("models/model.joblib")


def predict(record: dict):
    X = engineer(pd.DataFrame([record]))[bundle["columns"]]
    p = float(bundle["model"].predict_proba(X)[0, 1])
    return {"risk_score": round(p, 3), "high_risk": p >= bundle["threshold"]}
