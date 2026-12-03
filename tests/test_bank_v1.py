from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def _test_settings(tmp_path: Path) -> Settings:
    csv_path = Path(__file__).resolve().parent.parent / "bank.csv"
    return Settings(
        app_name="bank-marketing-ml-analytics",
        app_env="test",
        host="127.0.0.1",
        port=8080,
        log_level="INFO",
        data_csv_path=str(csv_path),
        db_path=str(tmp_path / "bank_test.db"),
        api_key="test-bank-ml-key-2026",
        session_secret="test-bank-hmac-secret-2026",
        cors_origins=("http://localhost:8080",),
    )


def test_real_dataset_training_and_propensity_scoring(tmp_path: Path) -> None:
    app = create_app(_test_settings(tmp_path))
    headers = {"X-API-Key": "test-bank-ml-key-2026"}

    with TestClient(app) as client:
        assert client.get("/healthz").status_code == 200
        ready = client.get("/readyz")
        assert ready.status_code == 200
        assert ready.json()["model_trained"] is True
        assert ready.json()["dataset_rows"] > 1000

        assert client.get("/api/analytics").status_code == 401

        analytics = client.get("/api/analytics", headers=headers)
        assert analytics.status_code == 200
        m = analytics.json()["metrics"]
        assert m["roc_auc"] >= 0.78
        assert m["accuracy"] >= 0.72

        high_lead = client.post(
            "/api/predict",
            headers=headers,
            json={
                "age": 64,
                "job": "retired",
                "balance": 7500,
                "duration": 920,
                "contact": "cellular",
                "poutcome": "success",
                "housing": "no",
                "education": "tertiary",
            },
        )
        assert high_lead.status_code == 200
        high_body = high_lead.json()
        assert high_body["probability"] >= 0.65
        assert high_body["propensity_tier"] == "HIGH_PROPENSITY"
        pred_id = high_body["prediction_id"]

        low_lead = client.post(
            "/api/predict",
            headers=headers,
            json={
                "age": 31,
                "job": "blue-collar",
                "balance": 50,
                "duration": 40,
                "contact": "unknown",
                "poutcome": "failure",
                "housing": "yes",
                "education": "primary",
            },
        )
        assert low_lead.status_code == 200
        assert low_lead.json()["probability"] < 0.35

        patch_res = client.patch(
            f"/api/predictions/{pred_id}",
            headers=headers,
            json={"status": "CONVERTED"},
        )
        assert patch_res.status_code == 200
        assert patch_res.json()["status"] == "CONVERTED"

        ledger = client.get("/api/predictions", headers=headers)
        assert ledger.status_code == 200
        assert ledger.json()["lead_counts"]["converted"] == 1
