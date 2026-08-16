"""
FastAPI backend for the Olist repeat-purchase prediction dashboard.

Serves:
- Real dataset summary stats (class distribution, per-state rates)
- The trained model's actual evaluation results (ROC curve points, AUC,
  confusion matrix, feature importance)
- A live prediction endpoint: given a hypothetical first-order's details,
  return the model's predicted repeat-purchase probability

All numbers served here are computed from the real, already-trained
model and real test data -- nothing here is mocked or hardcoded.
"""

import sys
from pathlib import Path

import pandas as pd
import numpy as np
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix

DATA_DIR = Path(__file__).parent.parent / "data"

app = FastAPI(title="Olist Repeat-Purchase Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

STATE = {}


@app.on_event("startup")
def load_everything():
    model_path = DATA_DIR / "best_model.joblib"
    dataset_path = DATA_DIR / "repeat_purchase_dataset.csv"
    test_path = DATA_DIR / "test_predictions.csv"

    if not model_path.exists():
        print("WARNING: no trained model found. Run src/train_model.py first.")
        return

    STATE["model"] = joblib.load(model_path)
    STATE["dataset"] = pd.read_csv(dataset_path)
    STATE["test_predictions"] = pd.read_csv(test_path)
    print(f"Loaded model, {len(STATE['dataset']):,} row dataset, "
          f"{len(STATE['test_predictions']):,} row test set.")


class PredictionInput(BaseModel):
    delivery_days: float
    delivery_delay_vs_estimate: float
    item_count: int
    total_price: float
    total_freight: float
    payment_installments: int
    payment_value: float
    review_score: float
    customer_state: str
    payment_type: str
    product_category_name_english: str


@app.get("/api/health")
def health():
    return {"status": "ok", "model_loaded": "model" in STATE}


@app.get("/api/summary")
def get_summary():
    if "dataset" not in STATE:
        raise HTTPException(status_code=503, detail="Data not loaded. Run the training pipeline first.")

    df = STATE["dataset"]
    test = STATE["test_predictions"]

    class_counts = df["is_repeat_customer"].value_counts().to_dict()

    fpr, tpr, _ = roc_curve(test["actual"], test["predicted_proba"])
    auc = roc_auc_score(test["actual"], test["predicted_proba"])

    # Downsample ROC points for a lighter payload -- a smooth curve
    # doesn't need every single threshold point.
    step = max(1, len(fpr) // 100)
    roc_points = [{"fpr": float(fpr[i]), "tpr": float(tpr[i])} for i in range(0, len(fpr), step)]

    y_pred = (test["predicted_proba"] >= 0.5).astype(int)
    cm = confusion_matrix(test["actual"], y_pred).tolist()

    state_rates = (
        df.groupby("customer_state")
        .agg(customers=("is_repeat_customer", "count"), repeat_rate=("is_repeat_customer", "mean"))
        .query("customers >= 200")
        .sort_values("customers", ascending=False)
        .head(10)
        .reset_index()
    )

    return {
        "total_customers": int(len(df)),
        "class_counts": {"no_repeat": int(class_counts.get(0, 0)), "repeat": int(class_counts.get(1, 0))},
        "repeat_rate": float(df["is_repeat_customer"].mean()),
        "roc_auc": float(auc),
        "roc_points": roc_points,
        "confusion_matrix": cm,
        "state_rates": state_rates.to_dict(orient="records"),
    }


@app.get("/api/feature-importance")
def get_feature_importance():
    if "model" not in STATE:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    pipeline = STATE["model"]
    rf = pipeline.named_steps["model"]
    preprocessor = pipeline.named_steps["preprocess"]

    feature_names = preprocessor.get_feature_names_out()
    importances = rf.feature_importances_

    df = pd.DataFrame({"feature": feature_names, "importance": importances})
    df["feature"] = df["feature"].str.replace("num__", "").str.replace("cat__", "")
    df = df.sort_values("importance", ascending=False).head(12)

    return {"features": df.to_dict(orient="records")}


@app.post("/api/predict")
def predict(input: PredictionInput):
    if "model" not in STATE:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    row = pd.DataFrame([input.model_dump()])
    pipeline = STATE["model"]

    proba = float(pipeline.predict_proba(row)[0, 1])
    prediction = "repeat" if proba >= 0.5 else "no_repeat"

    return {
        "repeat_probability": proba,
        "prediction": prediction,
    }
