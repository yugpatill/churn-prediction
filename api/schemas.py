from __future__ import annotations

from typing import List, Literal

from pydantic import BaseModel, Field

Yes_No = Literal["Yes", "No"]
Yes_No_NoService = Literal["Yes", "No", "No internet service"]


class CustomerFeatures(BaseModel):
    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1]
    Partner: Yes_No
    Dependents: Yes_No
    tenure: int = Field(..., ge=0, le=100)
    PhoneService: Yes_No
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Yes_No_NoService
    OnlineBackup: Yes_No_NoService
    DeviceProtection: Yes_No_NoService
    TechSupport: Yes_No_NoService
    StreamingTV: Yes_No_NoService
    StreamingMovies: Yes_No_NoService
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Yes_No
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(..., ge=0)
    TotalCharges: float = Field(..., ge=0)

    model_config = {
        "json_schema_extra": {
            "example": {
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 2,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 79.85,
                "TotalCharges": 159.70,
            }
        }
    }


class Reason(BaseModel):
    feature: str
    impact: float


class PredictionResponse(BaseModel):
    churn_probability: float
    prediction: Literal["churn", "stay"]
    top_reasons: List[Reason]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_loaded: bool
    roc_auc: float | None = None
