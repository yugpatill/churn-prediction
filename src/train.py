from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.data import load_raw
from src.preprocessing import prepare, ProcessedData

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


@dataclass
class ModelScore:
    name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float


def evaluate(name: str, y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> ModelScore:
    return ModelScore(
        name=name,
        accuracy=accuracy_score(y_true, y_pred),
        precision=precision_score(y_true, y_pred),
        recall=recall_score(y_true, y_pred),
        f1=f1_score(y_true, y_pred),
        roc_auc=roc_auc_score(y_true, y_prob),
    )


def candidate_models():
    return {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=42),
        "random_forest": RandomForestClassifier(
            n_estimators=300, max_depth=12, random_state=42, n_jobs=-1
        ),
        "xgboost": XGBClassifier(
            n_estimators=400,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
            eval_metric="logloss",
            n_jobs=-1,
        ),
        "svm": SVC(probability=True, kernel="rbf", C=1.0, random_state=42),
    }


def compare_models(data: ProcessedData) -> pd.DataFrame:
    rows = []
    for name, model in candidate_models().items():
        print(f"  fitting {name}...")
        model.fit(data.X_train, data.y_train)
        y_pred = model.predict(data.X_test)
        y_prob = model.predict_proba(data.X_test)[:, 1]
        rows.append(asdict(evaluate(name, data.y_test, y_pred, y_prob)))
    return pd.DataFrame(rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)


def tune_xgboost(data: ProcessedData) -> XGBClassifier:
    param_space = {
        "n_estimators": [200, 300, 400, 500, 700],
        "max_depth": [3, 4, 5, 6, 8],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "min_child_weight": [1, 3, 5],
        "gamma": [0, 0.1, 0.3],
    }
    base = XGBClassifier(
        random_state=42, eval_metric="logloss", n_jobs=-1, tree_method="hist"
    )
    search = RandomizedSearchCV(
        base,
        param_distributions=param_space,
        n_iter=25,
        scoring="roc_auc",
        cv=3,
        random_state=42,
        n_jobs=-1,
        verbose=1,
    )
    search.fit(data.X_train, data.y_train)
    print(f"  best CV ROC-AUC: {search.best_score_:.4f}")
    print(f"  best params: {search.best_params_}")
    return search.best_estimator_


def main() -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    ARTIFACTS_DIR.mkdir(exist_ok=True)

    print("loading data...")
    data = prepare(load_raw())
    print(f"train={data.X_train.shape}  test={data.X_test.shape}")

    print("\ncomparing models...")
    comparison = compare_models(data)
    print(comparison.to_string(index=False))
    comparison.to_csv(ARTIFACTS_DIR / "model_comparison.csv", index=False)

    print("\ntuning XGBoost...")
    best_model = tune_xgboost(data)

    y_pred = best_model.predict(data.X_test)
    y_prob = best_model.predict_proba(data.X_test)[:, 1]
    final = evaluate("xgboost_tuned", data.y_test, y_pred, y_prob)
    print("\ntest set results:")
    for k, v in asdict(final).items():
        print(f"  {k}: {v}" if isinstance(v, str) else f"  {k}: {v:.4f}")

    bundle = {
        "model": best_model,
        "preprocessor": data.preprocessor,
        "feature_names": data.feature_names,
        "metrics": asdict(final),
    }
    joblib.dump(bundle, MODELS_DIR / "churn_model.joblib")

    with open(ARTIFACTS_DIR / "final_metrics.json", "w") as f:
        json.dump(asdict(final), f, indent=2)

    print(f"\nsaved to {MODELS_DIR / 'churn_model.joblib'}")


if __name__ == "__main__":
    main()
