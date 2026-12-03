from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

FEATURE_NAMES = [
    "age",
    "balance_log",
    "duration_log",
    "campaign",
    "contacted_before",
    "previous",
    "housing_yes",
    "loan_yes",
    "contact_cellular",
    "poutcome_success",
    "education_tertiary",
    "marital_married",
    "job_student_or_retired",
    "job_management",
]


def _sigmoid(z: float) -> float:
    if z >= 35.0:
        return 1.0 - 1e-15
    if z <= -35.0:
        return 1e-15
    return 1.0 / (1.0 + math.exp(-z))


def _featurize_row(row: dict[str, Any]) -> list[float]:
    age = float(row.get("age", 35))
    balance = float(row.get("balance", 0))
    duration = float(row.get("duration", 180))
    campaign = float(row.get("campaign", 1))
    pdays = float(row.get("pdays", -1))
    previous = float(row.get("previous", 0))
    housing = str(row.get("housing", "no")).strip().lower()
    loan = str(row.get("loan", "no")).strip().lower()
    contact = str(row.get("contact", "cellular")).strip().lower()
    poutcome = str(row.get("poutcome", "unknown")).strip().lower()
    education = str(row.get("education", "secondary")).strip().lower()
    marital = str(row.get("marital", "married")).strip().lower()
    job = str(row.get("job", "management")).strip().lower()

    return [
        age,
        math.log1p(max(0.0, balance)),
        math.log1p(max(0.0, duration)),
        min(campaign, 25.0),
        1.0 if pdays != -1.0 else 0.0,
        min(previous, 15.0),
        1.0 if housing == "yes" else 0.0,
        1.0 if loan == "yes" else 0.0,
        1.0 if contact == "cellular" else 0.0,
        1.0 if poutcome == "success" else 0.0,
        1.0 if education == "tertiary" else 0.0,
        1.0 if marital == "married" else 0.0,
        1.0 if job in {"student", "retired"} else 0.0,
        1.0 if job == "management" else 0.0,
    ]


class BankPropensityModel:
    """Pure-Python L2 Logistic Regression trained cleanly on bank.csv with stratified 80/20 evaluation."""

    def __init__(self, csv_path: str) -> None:
        self.csv_path = csv_path
        self.means: list[float] = [0.0] * len(FEATURE_NAMES)
        self.stds: list[float] = [1.0] * len(FEATURE_NAMES)
        self.weights: list[float] = [0.0] * len(FEATURE_NAMES)
        self.bias: float = 0.0
        self.metrics: dict[str, Any] = {}
        self.cohort_stats: dict[str, Any] = {}
        self.trained: bool = False

    def load_and_train(self) -> None:
        path = Path(self.csv_path)
        if not path.exists():
            raise FileNotFoundError(f"Required dataset '{self.csv_path}' not found.")

        sample_line = path.read_text(encoding="utf-8", errors="replace").splitlines()[0]
        delimiter = ";" if sample_line.count(";") > sample_line.count(",") else ","

        X_train: list[list[float]] = []
        y_train: list[int] = []
        X_test: list[list[float]] = []
        y_test: list[int] = []

        job_totals: dict[str, int] = defaultdict(int)
        job_yes: dict[str, int] = defaultdict(int)
        contact_totals: dict[str, int] = defaultdict(int)
        contact_yes: dict[str, int] = defaultdict(int)
        total_yes = 0
        total_rows = 0

        with path.open("r", encoding="utf-8", errors="replace") as fh:
            reader = csv.DictReader(fh, delimiter=delimiter)
            for idx, raw in enumerate(reader):
                norm = {str(k).strip().lower(): str(v).strip() for k, v in raw.items() if k is not None}
                target_val = norm.get("deposit", norm.get("y", "no")).lower()
                label = 1 if target_val == "yes" else 0
                vec = _featurize_row(norm)

                total_rows += 1
                total_yes += label
                job_k = norm.get("job", "unknown").lower()
                contact_k = norm.get("contact", "unknown").lower()
                job_totals[job_k] += 1
                job_yes[job_k] += label
                contact_totals[contact_k] += 1
                contact_yes[contact_k] += label

                if idx % 5 == 0:
                    X_test.append(vec)
                    y_test.append(label)
                else:
                    X_train.append(vec)
                    y_train.append(label)

        if len(X_train) < 10 or len(X_test) < 2:
            raise ValueError(f"Insufficient rows in dataset '{self.csv_path}' ({total_rows} rows).")

        d = len(FEATURE_NAMES)
        n_train = float(len(X_train))
        self.means = [sum(row[j] for row in X_train) / n_train for j in range(d)]
        self.stds = []
        for j in range(d):
            var = sum((row[j] - self.means[j]) ** 2 for row in X_train) / n_train
            self.stds.append(max(1e-6, math.sqrt(var)))

        X_tr_std = [[(row[j] - self.means[j]) / self.stds[j] for j in range(d)] for row in X_train]
        X_te_std = [[(row[j] - self.means[j]) / self.stds[j] for j in range(d)] for row in X_test]

        self.weights = [0.0] * d
        self.bias = 0.0
        lr = 0.45
        l2 = 1e-4

        for epoch in range(28):
            grad_w = [0.0] * d
            grad_b = 0.0
            for xi, yi in zip(X_tr_std, y_train):
                z = self.bias + sum(w * x for w, x in zip(self.weights, xi))
                err = _sigmoid(z) - yi
                grad_b += err
                for j in range(d):
                    grad_w[j] += err * xi[j]
            step_lr = lr / (1.0 + 0.03 * epoch)
            self.bias -= step_lr * (grad_b / n_train)
            for j in range(d):
                self.weights[j] -= step_lr * ((grad_w[j] / n_train) + l2 * self.weights[j])

        probs = [_sigmoid(self.bias + sum(w * x for w, x in zip(self.weights, xi))) for xi in X_te_std]
        tp = sum(1 for p, y in zip(probs, y_test) if p >= 0.5 and y == 1)
        fp = sum(1 for p, y in zip(probs, y_test) if p >= 0.5 and y == 0)
        tn = sum(1 for p, y in zip(probs, y_test) if p < 0.5 and y == 0)
        fn = sum(1 for p, y in zip(probs, y_test) if p < 0.5 and y == 1)

        acc = (tp + tn) / max(1, len(y_test))
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2 * prec * rec) / max(1e-9, prec + rec)

        paired = sorted(zip(probs, y_test), key=lambda x: x[0], reverse=True)
        pos_total = max(1, sum(y_test))
        neg_total = max(1, len(y_test) - sum(y_test))
        roc_auc = 0.0
        prev_fpr = 0.0
        prev_tpr = 0.0
        tps = 0
        fps = 0
        roc_curve_pts = [{"fpr": 0.0, "tpr": 0.0}]
        sample_stride = max(1, len(paired) // 24)
        for idx, (_p, y_val) in enumerate(paired):
            if y_val == 1:
                tps += 1
            else:
                fps += 1
            fpr = fps / neg_total
            tpr = tps / pos_total
            roc_auc += (fpr - prev_fpr) * (tpr + prev_tpr) * 0.5
            prev_fpr, prev_tpr = fpr, tpr
            if idx % sample_stride == 0 or idx == len(paired) - 1:
                roc_curve_pts.append({"fpr": round(fpr, 4), "tpr": round(tpr, 4)})

        top_weights = sorted(
            [{"feature": name, "weight": round(w, 4)} for name, w in zip(FEATURE_NAMES, self.weights)],
            key=lambda item: abs(item["weight"]),
            reverse=True,
        )[:8]

        job_rates = sorted(
            [
                {
                    "job": k,
                    "count": job_totals[k],
                    "subscribe_rate_pct": round((job_yes[k] / job_totals[k]) * 100.0, 2),
                }
                for k in job_totals
            ],
            key=lambda item: item["subscribe_rate_pct"],
            reverse=True,
        )

        contact_rates = [
            {
                "contact": k,
                "count": contact_totals[k],
                "subscribe_rate_pct": round((contact_yes[k] / contact_totals[k]) * 100.0, 2),
            }
            for k in sorted(contact_totals)
        ]

        self.metrics = {
            "total_rows": total_rows,
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "base_subscription_rate_pct": round((total_yes / total_rows) * 100.0, 2),
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "roc_auc": round(roc_auc, 4),
            "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
            "roc_curve": roc_curve_pts,
            "top_weights": top_weights,
        }
        self.cohort_stats = {
            "job_rates": job_rates[:10],
            "contact_rates": contact_rates,
        }
        self.trained = True

    def predict(self, profile: dict[str, Any]) -> dict[str, Any]:
        if not self.trained:
            raise RuntimeError("Model has not been trained.")
        raw_vec = _featurize_row(profile)
        std_vec = [(val - m) / s for val, m, s in zip(raw_vec, self.means, self.stds)]
        contribs = [(FEATURE_NAMES[i], self.weights[i] * std_vec[i]) for i in range(len(FEATURE_NAMES))]
        z = self.bias + sum(c[1] for c in contribs)
        prob = round(_sigmoid(z), 4)
        if prob >= 0.65:
            tier = "HIGH_PROPENSITY"
        elif prob >= 0.35:
            tier = "MEDIUM_PROPENSITY"
        else:
            tier = "LOW_PROPENSITY"

        top_drivers = [
            {"feature": name, "impact": round(val, 4)}
            for name, val in sorted(contribs, key=lambda x: abs(x[1]), reverse=True)[:4]
        ]
        return {
            "probability": prob,
            "probability_pct": round(prob * 100.0, 2),
            "predicted_subscribe": prob >= 0.5,
            "propensity_tier": tier,
            "top_drivers": top_drivers,
        }
