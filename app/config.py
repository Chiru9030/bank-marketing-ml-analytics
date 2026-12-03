from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Settings:
    app_name: str
    app_env: str
    host: str
    port: int
    log_level: str
    data_csv_path: str
    db_path: str
    api_key: str
    session_secret: str
    cors_origins: tuple[str, ...]


@lru_cache(maxsize=4)
def load_settings() -> Settings:
    origins_raw = os.getenv("CORS_ORIGINS", "http://localhost:8080,http://127.0.0.1:8080")
    origins = tuple(item.strip() for item in origins_raw.split(",") if item.strip())
    return Settings(
        app_name=os.getenv("APP_NAME", "bank-marketing-ml-analytics"),
        app_env=os.getenv("APP_ENV", "development"),
        host=os.getenv("HOST", "0.0.0.0"),
        port=max(1, min(65535, int(os.getenv("PORT", "8080")))),
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        data_csv_path=os.getenv("DATA_CSV_PATH", "./bank.csv"),
        db_path=os.getenv("DB_PATH", "./data/bank_predictions.db"),
        api_key=os.getenv("BANK_API_KEY", "").strip(),
        session_secret=os.getenv("SESSION_SECRET", "").strip(),
        cors_origins=origins,
    )
