"""
Trains a repeat-purchase (churn-equivalent) prediction model.

With a ~3.2% positive class rate, this is SEVERELY imbalanced. A model
that just predicts "no repeat" for everyone would already be ~97%
"accurate" while being completely useless -- so accuracy is not a
meaningful metric here. This script deliberately evaluates with
precision, recall, F1, and ROC-AUC instead, and uses class_weight to
stop the model from just learning to always predict the majority class.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, roc_auc_score, precision_recall_curve,
    confusion_matrix, roc_curve,
)
import joblib


NUMERIC_FEATURES = [
    "delivery_days", "delivery_delay_vs_estimate", "item_count",
    "total_price", "total_freight", "payment_installments",
    "payment_value", "review_score",
]
CATEGORICAL_FEATURES = ["customer_state", "payment_type", "product_category_name_english"]


def build_pipeline(model):
    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), CATEGORICAL_FEATURES),
    ])
    return Pipeline([("preprocess", preprocessor), ("model", model)])


def evaluate(name, pipeline, X_test, y_test):
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    print(f"\n=== {name} ===")
    print(classification_report(y_test, y_pred, target_names=["no repeat", "repeat"], digits=3))
    auc = roc_auc_score(y_test, y_proba)
    print(f"ROC-AUC: {auc:.3f}")

    cm = confusion_matrix(y_test, y_pred)
    print(f"Confusion matrix:\n{cm}")
    print(f"  (rows=actual [no-repeat, repeat], cols=predicted [no-repeat, repeat])")

    return {"name": name, "auc": auc, "y_proba": y_proba, "pipeline": pipeline}


if __name__ == "__main__":
    df = pd.read_csv("data/repeat_purchase_dataset.csv")

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df["is_repeat_customer"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train):,} rows ({y_train.mean():.2%} repeat)")
    print(f"Test:  {len(X_test):,} rows ({y_test.mean():.2%} repeat)")

    results = []

    # Baseline: Logistic Regression with class_weight='balanced' -- this
    # reweights the loss function so the rare "repeat" class isn't
    # drowned out by the 97% majority class.
    lr_pipeline = build_pipeline(LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42))
    lr_pipeline.fit(X_train, y_train)
    results.append(evaluate("Logistic Regression (class-weighted)", lr_pipeline, X_test, y_test))

    # Random Forest, same class weighting -- a non-linear model that can
    # capture interactions the linear model can't (e.g. "high price AND
    # slow delivery" mattering more together than either alone).
    rf_pipeline = build_pipeline(RandomForestClassifier(
        n_estimators=300, max_depth=8, class_weight="balanced",
        random_state=42, n_jobs=-1,
    ))
    rf_pipeline.fit(X_train, y_train)
    results.append(evaluate("Random Forest (class-weighted)", rf_pipeline, X_test, y_test))

    # Pick the better model by ROC-AUC (a threshold-independent metric --
    # appropriate here since which classification threshold you'd actually
    # use in production depends on business cost trade-offs we don't have
    # numbers for, so we don't bake in a specific threshold's accuracy).
    best = max(results, key=lambda r: r["auc"])
    print(f"\nBest model by ROC-AUC: {best['name']} (AUC={best['auc']:.3f})")

    joblib.dump(best["pipeline"], "data/best_model.joblib")
    print("Saved -> data/best_model.joblib")

    # Save test set + predictions for later analysis/dashboard use.
    test_results = X_test.copy()
    test_results["actual"] = y_test.values
    test_results["predicted_proba"] = best["y_proba"]
    test_results.to_csv("data/test_predictions.csv", index=False)
    print("Saved -> data/test_predictions.csv")
