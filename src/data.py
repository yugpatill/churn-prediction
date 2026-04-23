from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_FILE = DATA_DIR / "telco_churn.csv"

SOURCE_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)


def download_dataset(force: bool = False) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if DATA_FILE.exists() and not force:
        return DATA_FILE
    resp = requests.get(SOURCE_URL, timeout=30)
    resp.raise_for_status()
    DATA_FILE.write_bytes(resp.content)
    return DATA_FILE


def load_raw() -> pd.DataFrame:
    return pd.read_csv(download_dataset())


if __name__ == "__main__":
    df = load_raw()
    print(df.shape)
    print(df.head())
