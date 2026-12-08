"""Request / response schemas for the prediction API (Pydantic v2).

Invalid input is rejected with HTTP 422 before it reaches the model: unknown fields,
unknown Brazilian states, negative freight, non-positive price, malformed zip
prefixes, impossible counts, or dates in the wrong order.
"""

from datetime import date, datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from serving.features import BR_STATES


class OrderIn(BaseModel):
    """One order as known at approval time (no delivery outcome, no review)."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    order_id: str | None = Field(default=None, max_length=64)
    purchase_ts: datetime
    approved_ts: datetime | None = None
    estimated_delivery_date: date
    seller_id: str = Field(min_length=1, max_length=64)
    seller_state: str = Field(min_length=2, max_length=2)
    customer_state: str = Field(min_length=2, max_length=2)
    seller_zip_prefix: str = Field(pattern=r"^\d{5}$")
    customer_zip_prefix: str = Field(pattern=r"^\d{5}$")
    category: str = Field(min_length=1, max_length=80)
    price: float = Field(gt=0, description="Order price in BRL")
    freight: float = Field(ge=0, description="Freight in BRL (negative is rejected)")
    n_items: int = Field(ge=1, le=100)
    n_products: int = Field(ge=1, le=100)
    n_sellers: int = Field(ge=1, le=100)
    weight_g: float | None = Field(default=None, ge=0)
    volume_cm3: float | None = Field(default=None, ge=0)

    @field_validator("seller_state", "customer_state")
    @classmethod
    def known_state(cls, value: str) -> str:
        value = value.upper()
        if value not in BR_STATES:
            raise ValueError(f"unknown Brazilian state '{value}'")
        return value

    @model_validator(mode="after")
    def consistent(self) -> "OrderIn":
        if self.approved_ts is not None and self.approved_ts < self.purchase_ts:
            raise ValueError("approved_ts is before purchase_ts")
        if self.estimated_delivery_date < self.purchase_ts.date():
            raise ValueError("estimated_delivery_date is before the purchase date")
        if not self.n_sellers <= self.n_products <= self.n_items:
            raise ValueError("expected n_sellers <= n_products <= n_items")
        return self


class BatchIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    orders: list[OrderIn] = Field(min_length=1, max_length=1000)


class PredictionOut(BaseModel):
    order_id: str | None
    late_probability: float = Field(ge=0, le=1)
    high_risk: bool = Field(description="late_probability >= the model's decision threshold")


class PredictResponse(PredictionOut):
    request_id: str
    model_name: str
    model_version: str
    threshold: float


class BatchResponse(BaseModel):
    request_id: str
    model_name: str
    model_version: str
    threshold: float
    predictions: list[PredictionOut]


class ModelInfo(BaseModel):
    model_name: str
    model_alias: str
    model_version: str
    run_id: str
    threshold: float
    features: list[str]
    loaded_at: datetime
    feature_snapshot_as_of: datetime


class Health(BaseModel):
    status: str
    model_loaded: bool
    model_version: str | None
    feature_snapshot_as_of: datetime | None
