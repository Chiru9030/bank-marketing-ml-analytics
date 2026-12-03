from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS campaign_predictions (
    id TEXT PRIMARY KEY,
    customer_profile_json TEXT NOT NULL,
    probability REAL NOT NULL,
    predicted_subscribe INTEGER NOT NULL,
    propensity_tier TEXT NOT NULL,
    status TEXT NOT NULL,
    drivers_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


class BankStorage:
    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self._initialized = False

    def _connect(self) -> sqlite3.Connection:
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        if not self._initialized:
            conn.executescript(SCHEMA_SQL)
            conn.commit()
            self._initialized = True
        return conn

    def record_prediction(self, profile: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
        pred_id = f"lead-{uuid.uuid4().hex[:10]}"
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO campaign_predictions (
                        id, customer_profile_json, probability, predicted_subscribe,
                        propensity_tier, status, drivers_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        pred_id,
                        json.dumps(profile),
                        result["probability"],
                        1 if result["predicted_subscribe"] else 0,
                        result["propensity_tier"],
                        "NEW",
                        json.dumps(result["top_drivers"]),
                        now,
                        now,
                    ),
                )
                conn.commit()
            finally:
                conn.close()
        return {**result, "prediction_id": pred_id, "status": "NEW", "profile": profile, "created_at": now}

    def list_predictions(self, limit: int = 40) -> list[dict[str, Any]]:
        safe_limit = max(1, min(200, int(limit)))
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT id, customer_profile_json, probability, predicted_subscribe,
                           propensity_tier, status, drivers_json, created_at, updated_at
                    FROM campaign_predictions
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (safe_limit,),
                ).fetchall()
            finally:
                conn.close()
        return [
            {
                "prediction_id": r["id"],
                "profile": json.loads(r["customer_profile_json"]),
                "probability": r["probability"],
                "predicted_subscribe": bool(r["predicted_subscribe"]),
                "propensity_tier": r["propensity_tier"],
                "status": r["status"],
                "top_drivers": json.loads(r["drivers_json"]),
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]

    def update_status(self, pred_id: str, new_status: str) -> Optional[dict[str, Any]]:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    "UPDATE campaign_predictions SET status = ?, updated_at = ? WHERE id = ?",
                    (new_status, now, pred_id),
                )
                if cur.rowcount == 0:
                    return None
                conn.commit()
                row = conn.execute("SELECT * FROM campaign_predictions WHERE id = ?", (pred_id,)).fetchone()
            finally:
                conn.close()
        if row is None:
            return None
        return {
            "prediction_id": row["id"],
            "status": row["status"],
            "probability": row["probability"],
            "propensity_tier": row["propensity_tier"],
            "updated_at": row["updated_at"],
        }

    def get_counts(self) -> dict[str, int]:
        with self._lock:
            conn = self._connect()
            try:
                total = conn.execute("SELECT COUNT(*) FROM campaign_predictions").fetchone()[0]
                high = conn.execute(
                    "SELECT COUNT(*) FROM campaign_predictions WHERE propensity_tier = 'HIGH_PROPENSITY'"
                ).fetchone()[0]
                converted = conn.execute(
                    "SELECT COUNT(*) FROM campaign_predictions WHERE status = 'CONVERTED'"
                ).fetchone()[0]
            finally:
                conn.close()
        return {"total_scored": total, "high_propensity": high, "converted": converted}
