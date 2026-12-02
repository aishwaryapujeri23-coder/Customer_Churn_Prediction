"""Pydantic request/response schemas."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

YesNo = Literal["Yes", "No"]
AddOn = Literal["Yes", "No", "No internet service"]
ADDON_FIELDS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]


class CustomerFeatures(BaseModel):
    """One customer, using the dataset's own column names."""
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "customerID": "DEMO-0001", "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
        "tenure": 5, "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
        "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
        "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 70.35, "TotalCharges": 351.75}})

    customerID: Optional[str] = Field(default=None, max_length=20)
    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=120, description="Months with the company")
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: AddOn
    OnlineBackup: AddOn
    DeviceProtection: AddOn
    TechSupport: AddOn
    StreamingTV: AddOn
    StreamingMovies: AddOn
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
    MonthlyCharges: float = Field(ge=0, le=1000)
    TotalCharges: Optional[float] = Field(default=None, ge=0, le=100000,
                                          description="Optional: blank is treated like the training data (0 for tenure 0)")

    @model_validator(mode="after")
    def check_consistency(self) -> "CustomerFeatures":
        if self.PhoneService == "No" and self.MultipleLines != "No phone service":
            raise ValueError("MultipleLines must be 'No phone service' when PhoneService is 'No'")
        if self.PhoneService == "Yes" and self.MultipleLines == "No phone service":
            raise ValueError("MultipleLines cannot be 'No phone service' when PhoneService is 'Yes'")
        for f in ADDON_FIELDS:
            value = getattr(self, f)
            if self.InternetService == "No" and value != "No internet service":
                raise ValueError(f"{f} must be 'No internet service' when InternetService is 'No'")
            if self.InternetService != "No" and value == "No internet service":
                raise ValueError(f"{f} cannot be 'No internet service' when the customer has internet service")
        return self


class FactorOut(BaseModel):
    feature: str
    feature_value: float
    shap_value: float


class ContributingFactors(BaseModel):
    increase_risk: list[FactorOut]
    decrease_risk: list[FactorOut]


class PredictionResponse(BaseModel):
    customer_id: Optional[str]
    predicted_churn: Literal["Yes", "No"]
    churn_probability: float = Field(ge=0, le=1)
    retention_probability: float = Field(ge=0, le=1)
    risk_category: Literal["Low", "Medium", "High"]
    model_name: str
    contributing_factors: Optional[ContributingFactors] = None
    explanation_unit: Optional[str] = None
    retention_suggestions: list[str]
    saved: bool = Field(description="True if the prediction was stored in the database")
    prediction_id: Optional[int] = None
    warning: Optional[str] = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    backend: str
    model_loaded: bool
    model_name: Optional[str]
    database: str
    database_detail: str
