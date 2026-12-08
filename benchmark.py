"""Paired TabPFN-3.5/4 scale benchmark on fixed held-out attrition rows."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from tabpfn_client import TabPFNClassifier, estimate_cost, get_api_usage, set_access_token

VERSIONS = ("v3.5", "v4")
SIZES = ("100k", "full")
DEFAULT_SEEDS = (42, 43, 44)


def data_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def credits_used() -> int | None:
    match = re.search(r"used\s+(\d+)\s+of", str(get_api_usage()))
    return int(match.group(1)) if match else None


def save(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("benchmark-results-local.json"))
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--execute", action="store_true", help="Run API fits and predictions")
    parser.add_argument("--client-hardware", default="not specified",
                        help="Human-readable client hardware for timing context")
    args = parser.parse_args()

    token = os.environ.get("TABPFN_TOKEN", "").strip()
    token_path = Path.home() / ".autofit" / "login_token"
    if not token and token_path.exists():
        token = token_path.read_text().strip()
    if not token:
        raise RuntimeError("Set TABPFN_TOKEN or run `autofit login`")
    set_access_token(token)

    frame = pd.read_csv(args.data)
    if not {"id", "attrition"} <= set(frame.columns):
        raise ValueError("Expected id and attrition columns")
    if frame["id"].duplicated().any() or frame["attrition"].isna().any():
        raise ValueError("IDs must be unique and labels complete")
    if set(frame["attrition"].unique()) != {"No", "Yes"}:
        raise ValueError("Expected No and Yes labels")
    columns = [c for c in frame if c not in ("id", "attrition")]
    sha = data_hash(args.data)
    spec = {
        "source": "https://www.kaggle.com/competitions/playground-series-s6e12/data",
        "source_sha256": sha,
        "rows": len(frame),
        "features": len(columns),
        "holdout_rows": 10000,
        "small_train_rows": 100000,
        "seeds": list(args.seeds),
        "versions": list(VERSIONS),
        "n_estimators": 1,
        "client_hardware": args.client_hardware,
        "client_platform": platform.platform(),
        "server_hardware": "Prior Labs hosted API; hardware not disclosed",
        "timing": "time.perf_counter; fit and predict separately; includes upload, network, queue and server time",
    }
    if args.output.exists() and args.execute:
        result = json.loads(args.output.read_text())
        if result["spec"] != spec:
            raise ValueError("Existing result spec differs; choose another --output")
    else:
        result = {"spec": spec, "runs": []}
    done = {(r["seed"], r["version"], r["size"]) for r in result["runs"]}
    if args.execute and "credits_before" not in result:
        result["credits_before"] = credits_used()
        save(args.output, result)

    for seed in args.seeds:
        pool, holdout = train_test_split(
            frame, test_size=10000, stratify=frame["attrition"], random_state=seed
        )
        small, _ = train_test_split(
            pool, train_size=100000, stratify=pool["attrition"], random_state=seed
        )
        x_holdout = holdout[columns]
        y_holdout = (holdout["attrition"] == "Yes").astype(int)
        for size, train in (("100k", small), ("full", pool)):
            for version in VERSIONS:
                key = (seed, version, size)
                if key in done:
                    print("reuse", *key, flush=True)
                    continue
                quote = estimate_cost(
                    train[columns], x_holdout, model_version=version, n_estimators=1
                ).estimated_cost
                print(f"seed={seed} {version} {size}: quote={quote:,}", flush=True)
                if not args.execute:
                    continue
                model = TabPFNClassifier.create_default_for_version(
                    version, n_estimators=1, random_state=seed
                )
                start = time.perf_counter()
                model.fit(train[columns], train["attrition"])
                fit_seconds = time.perf_counter() - start
                start = time.perf_counter()
                probabilities = model.predict_proba(x_holdout)
                predict_seconds = time.perf_counter() - start
                yes = list(model.classes_).index("Yes")
                row = {
                    "seed": seed, "version": version, "size": size,
                    "training_rows": len(train), "quoted_tokens": quote,
                    "fit_seconds": fit_seconds,
                    "predict_seconds": predict_seconds,
                    "roc_auc": roc_auc_score(y_holdout, probabilities[:, yes]),
                    "finished_utc": datetime.now(timezone.utc).isoformat(),
                }
                result["runs"].append(row)
                done.add(key)
                result["credits_after_last_run"] = credits_used()
                save(args.output, result)
                print(f"AUC={row['roc_auc']:.6f}; total={fit_seconds+predict_seconds:.2f}s", flush=True)
    if args.execute:
        print(f"Saved {len(result['runs'])} runs to {args.output}", flush=True)


if __name__ == "__main__":
    main()
