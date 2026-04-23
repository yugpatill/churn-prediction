from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Churn"
ID_COL = "customerID"

BINARY_COLS = ["gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]
MULTI_CAT_COLS = [
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaymentMethod",
    "tenure_group",
]
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges", "avg_monthly_spend"]
PASSTHROUGH_COLS = ["SeniorCitizen"]


@dataclass
class ProcessedData:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    feature_names: List[str]
    preprocessor: ColumnTransformer


def clean_raw(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # TotalCharges is object dtype with blank strings for tenure=0 customers
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    df[TARGET] = (df[TARGET] == "Yes").astype(int)

    if ID_COL in df.columns:
        df = df.drop(columns=[ID_COL])

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=[-1, 6, 12, 24, 48, 72],
        labels=["0-6m", "6-12m", "1-2y", "2-4y", "4y+"],
    ).astype(str)

    df["avg_monthly_spend"] = np.where(
        df["tenure"] > 0,
        df["TotalCharges"] / df["tenure"],
        df["MonthlyCharges"],
    )

    return df


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                BINARY_COLS + MULTI_CAT_COLS,
            ),
            ("num", StandardScaler(), NUMERIC_COLS),
            ("pass", "passthrough", PASSTHROUGH_COLS),
        ],
        remainder="drop",
    )


def prepare(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    use_smote: bool = True,
) -> ProcessedData:
    df = clean_raw(df)
    df = engineer_features(df)

    y = df[TARGET].to_numpy()
    X = df.drop(columns=[TARGET])

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    preprocessor = build_preprocessor()
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)

    feature_names = preprocessor.get_feature_names_out().tolist()

    if use_smote:
        smote = SMOTE(random_state=random_state)
        X_train, y_train = smote.fit_resample(X_train, y_train)

    return ProcessedData(
        X_train=np.asarray(X_train),
        X_test=np.asarray(X_test),
        y_train=np.asarray(y_train),
        y_test=np.asarray(y_test),
        feature_names=feature_names,
        preprocessor=preprocessor,
    )


if __name__ == "__main__":
    from src.data import load_raw

    data = prepare(load_raw())
    print(f"train={data.X_train.shape}  test={data.X_test.shape}")
    print(f"churn rate (train post-SMOTE): {data.y_train.mean():.3f}")
    print(f"churn rate (test): {data.y_test.mean():.3f}")
