from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api import build_router
from app.config import Settings, load_settings
from app.logger import get_logger
from app.ml_engine import BankPropensityModel
from app.security import SlidingWindowRateLimiter
from app.storage import BankStorage

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    settings = custom_settings or load_settings()
    logger = get_logger("bank_ml", settings.log_level)
    storage = BankStorage(settings.db_path)
    model = BankPropensityModel(settings.data_csv_path)
    rate_limiter = SlidingWindowRateLimiter(max_requests=240, window_seconds=60.0)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        model.load_and_train()
        logger.info(
            "Trained Logistic Regression model on bank.csv",
            extra={
                "extra_fields": {
                    "rows": model.metrics.get("total_rows"),
                    "roc_auc": model.metrics.get("roc_auc"),
                }
            },
        )
        yield

    app = FastAPI(title="Bank Marketing ML Analytics v1.0", version="1.0.0", lifespan=lifespan)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH"],
        allow_headers=["Content-Type", "X-API-Key"],
    )

    @app.middleware("http")
    async def security_middleware(request: Request, call_next) -> Response:
        client_ip = request.client.host if request.client else "unknown"
        if request.url.path.startswith("/api/") and not rate_limiter.allow(client_ip):
            return JSONResponse(status_code=429, content={"detail": "Rate limit exceeded."})
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "img-src 'self' data:; object-src 'none'; frame-ancestors 'none'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    app.include_router(build_router(settings, storage, model))
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def root() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/report", include_in_schema=False)
    def report() -> FileResponse:
        return FileResponse(BASE_DIR / "index.html")

    @app.get("/presentation", include_in_schema=False)
    def presentation() -> FileResponse:
        return FileResponse(BASE_DIR / "presentation.html")

    @app.get("/assets/{asset_name}", include_in_schema=False)
    def chart_asset(asset_name: str) -> FileResponse:
        allowed = {"dashboard.png", "model_dashboard.png"}
        if asset_name not in allowed:
            return JSONResponse(status_code=404, content={"detail": "Asset not found."})
        return FileResponse(BASE_DIR / asset_name)

    return app


app = create_app()
