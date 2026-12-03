"""Compare TabPFN-4 training sizes on one fixed S6E12 holdout."""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from tabpfn_client import TabPFNClassifier, estimate_cost, get_api_usage, set_access_token


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Path to Kaggle train.csv")
    parser.add_argument("--output", type=Path, default=Path("benchmark-results.json"))
    parser.add_argument("--execute", action="store_true", help="Run billable API predictions")
    args = parser.parse_args()

    token = os.environ.get("TABPFN_TOKEN", "").strip()
    if not token:
        token_file = Path.home() / ".autofit" / "login_token"
        if token_file.exists():
            token = token_file.read_text().strip()
    if not token:
        raise RuntimeError("Set TABPFN_TOKEN or sign in with `autofit login` first")
    set_access_token(token)

    data = pd.read_csv(args.data)
    expected = {"id", "attrition"}
    if not expected.issubset(data.columns):
        raise ValueError(f"Expected columns missing: {expected - set(data.columns)}")
    fit_pool, holdout = train_test_split(
        data, test_size=10_000, stratify=data["attrition"], random_state=42
    )
    small, _ = train_test_split(
        fit_pool, train_size=100_000, stratify=fit_pool["attrition"], random_state=42
    )
    feature_columns = [column for column in data if column not in expected]
    x_holdout = holdout[feature_columns]
    y_holdout = (holdout["attrition"] == "Yes").astype(int)

    result = {
        "dataset": "Kaggle Playground Series S6E12 train.csv",
        "source": "https://www.kaggle.com/competitions/playground-series-s6e12/data",
        "model": "TabPFN-4 hosted API",
        "n_estimators": 1,
        "split": "10,000-row stratified holdout, random_state=42",
        "sample": "100,000 stratified rows of the fit pool, random_state=42",
        "original_rows": len(data),
        "holdout_rows": len(holdout),
        "features": len(feature_columns),
        "client_hardware": "Apple M5 MacBook Pro, 16 GB unified memory",
        "server_hardware": "Prior Labs hosted API; hardware not disclosed",
        "client_platform": platform.platform(),
        "runs": [],
    }
    result["usage_before"] = get_api_usage()
    print(result["usage_before"], flush=True)
    for label, train in (("100k", small), ("full", fit_pool)):
        x_train = train[feature_columns]
        quote = estimate_cost(
            x_train, x_holdout, model_version="v4", n_estimators=1
        ).estimated_cost
        print(f"{label}: {len(train):,} training rows, quoted {quote:,} tokens", flush=True)
        run = {"size": label, "training_rows": len(train), "quoted_tokens": quote}
        if args.execute:
            model = TabPFNClassifier.create_default_for_version(
                "v4", n_estimators=1, random_state=42
            )
            start = time.perf_counter()
            model.fit(x_train, train["attrition"])
            run["fit_seconds"] = time.perf_counter() - start
            start = time.perf_counter()
            probabilities = model.predict_proba(x_holdout)
            run["predict_seconds"] = time.perf_counter() - start
            yes_index = list(model.classes_).index("Yes")
            run["roc_auc"] = roc_auc_score(y_holdout, probabilities[:, yes_index])
            run["finished_utc"] = datetime.now(timezone.utc).isoformat()
            print(
                f"{label}: AUC {run['roc_auc']:.6f}, "
                f"fit {run['fit_seconds']:.1f}s, "
                f"predict {run['predict_seconds']:.1f}s",
                flush=True,
            )
        result["runs"].append(run)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    if args.execute:
        result["usage_after"] = get_api_usage()
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(result["usage_after"], flush=True)


if __name__ == "__main__":
    main()
