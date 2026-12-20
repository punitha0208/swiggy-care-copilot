"""Part F: Swiggy Care Copilot API.
Start (from the repository root):  uvicorn app:app --host 127.0.0.1 --port 8000
Interactive docs (localhost only): http://127.0.0.1:8000/docs"""
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, Field, field_validator

from src import service


@asynccontextmanager
async def lifespan(app):
    try:
        service.warm_up()
    except Exception as e:                      # the API still starts; endpoints report the problem per request
        print("warm-up skipped:", repr(e))
    yield


app = FastAPI(title="Swiggy Care Copilot", version="1.0", lifespan=lifespan)


class OrderIn(BaseModel):
    """A cleaned order (everything in orders_clean.csv except refund_requested and is_high_value_order)."""
    order_id: str = Field(pattern=r"^ORD\d{6}$")
    customer_id: str = Field(pattern=r"^C\d{4}$")
    order_date: str = Field(description="YYYY-MM-DD")
    order_hour: int = Field(ge=0, le=23)
    city: str = Field(min_length=1)
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: Literal["North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"]
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: Literal["UPI", "Card", "Cash on Delivery", "Wallet"]
    weather: Literal["Clear", "Rain"]
    items_count: int = Field(ge=1, le=50)
    order_value_inr: float = Field(gt=0)
    delivery_distance_km: float = Field(gt=0, le=100)
    promised_eta_min: int = Field(gt=0, le=600)
    actual_delivery_min: int = Field(ge=0, le=1440)
    restaurant_rating: float = Field(ge=0, le=5)
    customer_age: float = Field(ge=13, le=110)
    customer_tenure_days: int = Field(ge=0)
    orders_last_90d: int = Field(ge=0)
    avg_order_value_inr: float = Field(gt=0)

    @field_validator("order_date")
    @classmethod
    def _check_date(cls, v):
        try:
            datetime.strptime(v, "%Y-%m-%d")
        except ValueError:
            raise ValueError("order_date must be a real date in YYYY-MM-DD form")
        return v


class TriageIn(BaseModel):
    text: str = Field(min_length=1, max_length=2000)

    @field_validator("text")
    @classmethod
    def _not_blank(cls, v):
        if not v.strip():
            raise ValueError("text must not be blank")
        return v


class AskIn(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    session_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")

    @field_validator("message")
    @classmethod
    def _not_blank(cls, v):
        if not v.strip():
            raise ValueError("message must not be blank")
        return v


def _guard(fn, *args):
    try:
        return jsonable_encoder(fn(*args))
    except ValueError as e:                     # e.g. unknown customer_id
        raise HTTPException(status_code=422, detail=str(e))
    except FileNotFoundError as e:              # models or data files not built yet
        raise HTTPException(status_code=503, detail=f"required file missing, run the training scripts first: {e}")


@app.get("/health")
def health():
    return service.health()


@app.post("/predict-risk")
def predict_risk(order: OrderIn):
    return _guard(service.risk_response, order.model_dump())


@app.post("/triage")
def triage(body: TriageIn):
    return _guard(service.triage_response, body.text)


@app.post("/ask")
def ask(body: AskIn):
    return _guard(service.ask_response, body.message, body.session_id)
