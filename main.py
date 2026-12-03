from __future__ import annotations

import argparse
import json
import sys

import uvicorn

from app.config import load_settings
from app.ml_engine import BankPropensityModel


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bank Marketing ML Analytics & Propensity Service v1.0")
    sub = parser.add_subparsers(dest="cmd")

    eval_p = sub.add_parser("evaluate", help="Train and evaluate pure-Python model on bank.csv")
    eval_p.add_argument("--csv", default="./bank.csv", help="Path to Bank Marketing CSV dataset")

    sub.add_parser("serve", help="Run FastAPI Propensity Scoring Workbench")
    args = parser.parse_args(argv)

    if args.cmd == "evaluate":
        model = BankPropensityModel(args.csv)
        model.load_and_train()
        sys.stdout.write(json.dumps({"metrics": model.metrics, "cohorts": model.cohort_stats}, indent=2) + "\n")
        return 0

    cfg = load_settings()
    uvicorn.run("app.main:app", host=cfg.host, port=cfg.port, log_level=cfg.log_level.lower())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
