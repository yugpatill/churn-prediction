# Customer Churn Prediction

Predicts whether a telecom customer will churn and explains each prediction using SHAP values. Built on the IBM Telco dataset (7,043 customers), trained with XGBoost, and served through a FastAPI backend with a Streamlit UI.

![Python](https://img.shields.io/badge/Python-3.11+-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-2.1-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## Screenshots

![Input form](screenshots/ui_form.png)

![Prediction result](screenshots/ui_prediction.png)

---

## How it works

1. Customer details are entered through the Streamlit form
2. The form sends a POST request to the FastAPI `/predict` endpoint
3. The API runs the same preprocessing pipeline used during training, gets a probability from XGBoost, and runs SHAP to explain the result
4. The UI shows the churn probability as a gauge and lists the top 3 features driving the prediction

---

## Model performance

Four models were trained and compared. XGBoost was tuned using `RandomizedSearchCV` (25 iterations, 3-fold CV).

| Model               | ROC-AUC | Recall | F1    |
|---------------------|---------|--------|-------|
| Logistic Regression | 0.843   | 0.797  | 0.621 |
| Random Forest       | 0.838   | 0.650  | 0.604 |
| **XGBoost (tuned)** | **0.832** | **0.594** | **0.593** |
| SVM                 | 0.828   | 0.730  | 0.614 |

Recall is weighted more heavily than accuracy — a missed churner costs more than a false alarm.

Top SHAP features: `Contract_Month-to-month`, `OnlineSecurity_No`, `MonthlyCharges`, `InternetService_Fiber optic`, `tenure`

---

## Tech stack

| Layer | Tools |
|-------|-------|
| Data & EDA | Pandas, NumPy, Seaborn |
| Modeling | Scikit-learn, XGBoost, imbalanced-learn (SMOTE) |
| Explainability | SHAP |
| API | FastAPI, Pydantic, Uvicorn |
| Frontend | Streamlit, Plotly |
| Deployment | Docker, Docker Compose |

---

## Project structure

```
churn-prediction/
├── src/
│   ├── data.py           # downloads the Telco dataset
│   ├── preprocessing.py  # cleaning, feature engineering, SMOTE
│   ├── train.py          # model comparison + hyperparameter tuning
│   └── explain.py        # SHAP summary/waterfall plots
├── api/
│   ├── main.py           # FastAPI app
│   └── schemas.py        # Pydantic request/response schemas
├── app.py                # Streamlit frontend
├── models/               # saved model bundle (joblib)
├── artifacts/            # SHAP plots, metrics CSV
├── screenshots/
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Quickstart

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Train the model**
```bash
python -m src.train
```
Downloads the dataset, compares all 4 models, tunes XGBoost, and saves `models/churn_model.joblib`.

**3. Generate SHAP plots**
```bash
python -m src.explain
```

**4. Start the API**
```bash
uvicorn api.main:app --reload --port 8000
```
Interactive docs at `http://localhost:8000/docs`

**5. Start the UI**
```bash
streamlit run app.py
```
Opens at `http://localhost:8501`

---

## Docker

Run everything with a single command:

```bash
docker compose up --build
```

- API: `http://localhost:8000`
- UI: `http://localhost:8501`

---

## API example

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 79.85, "TotalCharges": 159.70
  }'
```

```json
{
  "churn_probability": 0.7577,
  "prediction": "churn",
  "top_reasons": [
    {"feature": "Contract_Month-to-month", "impact": 0.636},
    {"feature": "OnlineSecurity_No",        "impact": 0.264},
    {"feature": "MonthlyCharges",           "impact": 0.182}
  ]
}
```

---

## Dataset notes

- **Source:** [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d) — 7,043 rows, 21 features, ~26% churn rate
- `TotalCharges` arrives as a string column with blank entries for customers with `tenure=0`. Coerced to numeric and filled with 0.
- Two features were engineered: `tenure_group` (lifecycle bucket) and `avg_monthly_spend` (`TotalCharges / tenure`)
- SMOTE is applied after the train/test split so the test set reflects real-world class proportions

---

## License

[MIT](LICENSE)
