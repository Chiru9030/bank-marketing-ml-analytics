from __future__ import annotations

import secrets
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Header, Request, Response, status
from pydantic import BaseModel, Field

from app.config import Settings
from app.logger import get_logger
from app.ml_engine import BankPropensityModel
from app.security import SESSION_COOKIE_NAME, issue_session_cookie, require_bank_auth
from app.storage import BankStorage

logger = get_logger("bank_ml.api")


class SessionLoginRequest(BaseModel):
    api_key: str = Field(min_length=8, max_length=256)


class CustomerProfileRequest(BaseModel):
    age: int = Field(default=39, ge=18, le=100)
    job: str = Field(default="management", min_length=2, max_length=32)
    marital: Literal["married", "single", "divorced"] = "married"
    education: Literal["primary", "secondary", "tertiary", "unknown"] = "tertiary"
    balance: float = Field(default=2450.0, ge=-100000.0, le=5000000.0)
    housing: Literal["yes", "no"] = "no"
    loan: Literal["yes", "no"] = "no"
    contact: Literal["cellular", "telephone", "unknown"] = "cellular"
    duration: int = Field(default=420, ge=0, le=7200)
    campaign: int = Field(default=1, ge=1, le=60)
    pdays: int = Field(default=-1, ge=-1, le=999)
    previous: int = Field(default=1, ge=0, le=100)
    poutcome: Literal["success", "failure", "other", "unknown"] = "success"


class PredictionStatusPatch(BaseModel):
    status: Literal["NEW", "CONTACTED", "CONVERTED", "ARCHIVED"]


def build_router(settings: Settings, storage: BankStorage, model: BankPropensityModel) -> APIRouter:
    router = APIRouter()

    def auth_guard(
        request: Request,
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> None:
        require_bank_auth(request, settings, x_api_key)

    @router.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok", "service": settings.app_name, "version": "v1.0.0"}

    @router.get("/readyz")
    def readyz() -> dict[str, object]:
        counts = storage.get_counts()
        return {
            "status": "ready" if model.trained else "initializing",
            "model_trained": model.trained,
            "dataset_rows": model.metrics.get("total_rows", 0),
            "scored_leads": counts["total_scored"],
        }

    @router.post("/api/session")
    def create_session(payload: SessionLoginRequest, response: Response) -> dict[str, str]:
        if not settings.api_key:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="BANK_API_KEY not configured.",
            )
        if not secrets.compare_digest(payload.api_key.strip(), settings.api_key):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key.")
        token = issue_session_cookie(settings)
        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=token,
            httponly=True,
            samesite="strict",
            secure=(settings.app_env == "production"),
            max_age=86400,
        )
        return {"authenticated": "true"}

    @router.get("/api/analytics", dependencies=[Depends(auth_guard)])
    def get_analytics() -> dict[str, object]:
        return {
            "metrics": model.metrics,
            "cohorts": model.cohort_stats,
            "lead_counts": storage.get_counts(),
        }

    @router.post("/api/predict", dependencies=[Depends(auth_guard)])
    def predict_propensity(payload: CustomerProfileRequest) -> dict[str, object]:
        profile_dict = payload.model_dump()
        res = model.predict(profile_dict)
        saved = storage.record_prediction(profile_dict, res)
        logger.info(
            "Scored customer term-deposit propensity",
            extra={"extra_fields": {"id": saved["prediction_id"], "tier": saved["propensity_tier"], "prob": saved["probability"]}},
        )
        return saved

    @router.get("/api/predictions", dependencies=[Depends(auth_guard)])
    def list_predictions(limit: int = 30) -> dict[str, object]:
        return {
            "predictions": storage.list_predictions(limit=limit),
            "lead_counts": storage.get_counts(),
        }

    @router.patch("/api/predictions/{pred_id}", dependencies=[Depends(auth_guard)])
    def update_prediction_status(pred_id: str, payload: PredictionStatusPatch) -> dict[str, object]:
        updated = storage.update_status(pred_id, payload.status)
        if updated is None:
            raise HTTPException(status_code=404, detail="Prediction record not found.")
        return updated

    return router
