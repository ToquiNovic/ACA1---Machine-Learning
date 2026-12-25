"""Pydantic request and response schemas for the Bank Marketing prediction API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


JobType = Literal[
    "admin.",
    "blue-collar",
    "entrepreneur",
    "housemaid",
    "management",
    "retired",
    "self-employed",
    "services",
    "student",
    "technician",
    "unemployed",
    "unknown",
]
MaritalType = Literal["divorced", "married", "single", "unknown"]
EducationType = Literal[
    "basic.4y",
    "basic.6y",
    "basic.9y",
    "high.school",
    "illiterate",
    "professional.course",
    "university.degree",
    "unknown",
]
BinaryUnknownType = Literal["no", "yes", "unknown"]
ContactType = Literal["cellular", "telephone"]
MonthType = Literal[
    "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"
]
DayOfWeekType = Literal["mon", "tue", "wed", "thu", "fri"]
POutcomeType = Literal["failure", "nonexistent", "success"]


class ClientFeaturesRequest(BaseModel):
    """Input features for predicting term deposit subscription before the call."""

    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={
            "example": {
                "age": 42,
                "job": "technician",
                "marital": "married",
                "education": "university.degree",
                "default": "no",
                "housing": "yes",
                "loan": "no",
                "contact": "cellular",
                "month": "may",
                "day_of_week": "thu",
                "campaign": 1,
                "pdays": 999,
                "previous": 0,
                "poutcome": "nonexistent",
                "emp.var.rate": -1.8,
                "cons.price.idx": 92.893,
                "cons.conf.idx": -46.2,
                "euribor3m": 1.299,
                "nr.employed": 5099.1,
            }
        },
    )

    age: int = Field(..., ge=18, le=100, description="Client age in years")
    job: JobType
    marital: MaritalType
    education: EducationType
    default: BinaryUnknownType
    housing: BinaryUnknownType
    loan: BinaryUnknownType
    contact: ContactType
    month: MonthType
    day_of_week: DayOfWeekType
    campaign: int = Field(..., ge=1, description="Number of contacts during this campaign")
    pdays: int = Field(
        ...,
        ge=0,
        description="Days since last contact from a previous campaign (999 if not contacted)",
    )
    previous: int = Field(..., ge=0, description="Contacts performed before this campaign")
    poutcome: POutcomeType
    emp_var_rate: float = Field(..., alias="emp.var.rate", description="Employment variation rate")
    cons_price_idx: float = Field(..., alias="cons.price.idx", description="Consumer price index")
    cons_conf_idx: float = Field(..., alias="cons.conf.idx", description="Consumer confidence index")
    euribor3m: float = Field(..., description="Euribor 3-month rate")
    nr_employed: float = Field(..., alias="nr.employed", description="Number of employees indicator")

    def to_feature_dict(self) -> dict[str, object]:
        """Convert request payload into a dictionary keyed by dataset column names."""
        return self.model_dump(by_alias=True)


class PredictionResponse(BaseModel):
    """Prediction output returned by the TensorFlow serving endpoint."""

    subscribed: bool
    predicted_label: Literal["yes", "no"]
    probability: float = Field(..., ge=0.0, le=1.0)
    threshold_used: float = Field(..., ge=0.0, le=1.0)
    propensity_segment: Literal["low", "medium", "high"]
    model_name: str


class BatchPredictionRequest(BaseModel):
    """Batch request containing multiple client profiles."""

    clients: list[ClientFeaturesRequest] = Field(..., min_length=1, max_length=500)


class BatchPredictionResponse(BaseModel):
    """Batch prediction output."""

    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    """Service readiness and active TensorFlow model metadata."""

    status: Literal["ok"]
    model_loaded: bool
    active_model: str
    threshold: float
    test_metrics: dict[str, object]
