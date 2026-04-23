from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap

from src.data import load_raw
from src.preprocessing import prepare

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def _clean_name(feature_name: str) -> str:
    return feature_name.replace("cat__", "").replace("num__", "").replace("pass__", "")


def load_bundle():
    return joblib.load(MODELS_DIR / "churn_model.joblib")


def build_explainer(bundle):
    return shap.TreeExplainer(bundle["model"])


def top_reasons(bundle, x_row: np.ndarray, k: int = 3) -> List[Tuple[str, float]]:
    explainer = build_explainer(bundle)
    shap_values = explainer.shap_values(x_row)
    if shap_values.ndim == 1:
        shap_values = shap_values.reshape(1, -1)

    contribs = shap_values[0]
    names = [_clean_name(n) for n in bundle["feature_names"]]

    reasons: List[Tuple[str, float]] = []
    for i in np.argsort(contribs)[::-1]:
        if contribs[i] <= 0:
            break
        reasons.append((names[i], float(contribs[i])))
        if len(reasons) >= k:
            break
    return reasons


def generate_artifacts() -> None:
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    bundle = load_bundle()
    data = prepare(load_raw(), use_smote=False)
    names = [_clean_name(n) for n in bundle["feature_names"]]

    explainer = build_explainer(bundle)
    rng = np.random.RandomState(42)
    sample_idx = rng.choice(len(data.X_test), size=min(500, len(data.X_test)), replace=False)
    shap_values = explainer.shap_values(data.X_test[sample_idx])

    plt.figure()
    shap.summary_plot(shap_values, data.X_test[sample_idx], feature_names=names, show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "shap_summary.png", dpi=130, bbox_inches="tight")
    plt.close()
    print(f"saved {ARTIFACTS_DIR / 'shap_summary.png'}")

    y_prob = bundle["model"].predict_proba(data.X_test)[:, 1]
    idx = int(np.argmax(y_prob))
    explanation = shap.Explanation(
        values=explainer.shap_values(data.X_test[idx : idx + 1])[0],
        base_values=explainer.expected_value,
        data=data.X_test[idx],
        feature_names=names,
    )
    plt.figure()
    shap.plots.waterfall(explanation, max_display=12, show=False)
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "shap_waterfall.png", dpi=130, bbox_inches="tight")
    plt.close()
    print(f"saved {ARTIFACTS_DIR / 'shap_waterfall.png'}")


if __name__ == "__main__":
    generate_artifacts()
