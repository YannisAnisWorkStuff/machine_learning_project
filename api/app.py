
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import create_model
from typing import Optional, Dict, Any

ROOT        = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "reports"
MODEL_PATH  = ROOT / "models" / "final_model.joblib"
SCHEMA_CSV  = ROOT / "data" / "final" / "X_train.csv"

# Load model trained on preprocessed feature space
pipe = joblib.load(MODEL_PATH)

# Threshold
threshold = 0.50
for p in ["selected_threshold_calibrated.json", "selected_threshold.json"]:
    path = REPORTS_DIR / p
    if path.exists():
        try:
            data = json.loads(path.read_text())
            for k in ["threshold","recall_target_threshold","f1_opt_threshold"]:
                if k in data: threshold = float(data[k])
        except Exception:
            pass

# Schema (55 feature names)
X_cols = pd.read_csv(SCHEMA_CSV, nrows=1).columns.tolist()

app = FastAPI(title="ICU Mortality Predictor", version="1.0.0")

fields = {col: (Optional[float], None) for col in X_cols}
PatientRecord = create_model("PatientRecord", **fields)

@app.get("/health")
def health(): return {"status": "ok"}

@app.get("/schema")
def schema(): return {"n_features": len(X_cols), "features": X_cols}

@app.post("/predict")
def predict(item: PatientRecord) -> Dict[str, Any]:
    data = {k: getattr(item, k) for k in X_cols}
    df = pd.DataFrame([data]).replace({None: np.nan})
    try:
        proba = float(pipe.predict_proba(df)[:, 1][0]) if hasattr(pipe, "predict_proba") else float(pipe.decision_function(df)[0])
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Model inference failed: {e}")
    pred = int(proba >= threshold)
    return {"probability": proba, "prediction": pred, "threshold": threshold,
             "explanation": "prediction = 1 if probability >= threshold else 0"}
