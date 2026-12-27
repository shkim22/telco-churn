"""Request and response shapes. Field names match the raw CSV columns."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field

YesNo = Literal["Yes", "No"]
InternetAddon = Literal["Yes", "No", "No internet service"]
NonNegative = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class Customer(BaseModel):
    customerID: Annotated[str, Field(min_length=1)]
    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: Annotated[NonNegative, Field(description="Months as a customer")]
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: InternetAddon
    OnlineBackup: InternetAddon
    DeviceProtection: InternetAddon
    TechSupport: InternetAddon
    StreamingTV: InternetAddon
    StreamingMovies: InternetAddon
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ]
    MonthlyCharges: NonNegative


class PredictionRequest(BaseModel):
    customers: Annotated[list[Customer], Field(min_length=1, max_length=1000)]


class Prediction(BaseModel):
    prediction_id: Annotated[
        str, Field(description="Keep this to match the outcome to the prediction later")
    ]
    customerID: str
    churn_probability: float
    expected_value: Annotated[float, Field(description="Net $ from contacting this customer")]
    contact: Annotated[bool, Field(description="True when expected_value is positive")]


class PredictionResponse(BaseModel):
    model_version: str
    predictions: list[Prediction]


class Health(BaseModel):
    status: Literal["ok"]
    model_version: str
    run_id: str
    git_commit: str
    trained_at: str
    roc_auc: float
    prediction_logging: bool
