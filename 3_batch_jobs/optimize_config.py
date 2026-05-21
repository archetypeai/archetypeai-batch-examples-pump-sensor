#!/usr/bin/env python3
"""
Automatically optimize Machine State pipeline config by running iterations
with the quick test dataset (pump_quick_test_200.csv).

Usage:
    python 3_batch_jobs/optimize_config.py

Searches over window_size, n_neighbors, metric, and weights to find the
config that produces the best accuracy against ground truth labels.

Prerequisites:
    - Upload both n-shot files and pump_quick_test_200.csv
    - Generate labels: python 1_prepare_data/generate_labels.py
"""

import csv
import io
import itertools
import json
import os
import sys
import time

import requests

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
ENV_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env")
with open(ENV_PATH) as f:
    for line in f:
        line = line.strip()
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ[k] = v

API_KEY = os.environ["ATAI_API_KEY"]
API_ENDPOINT = os.environ["ATAI_API_ENDPOINT"]
BASE_URL = f"{API_ENDPOINT}/v0.5"
AUTH = {"Authorization": f"Bearer {API_KEY}"}
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")

# ---------------------------------------------------------------------------
# Search grid
# ---------------------------------------------------------------------------
PARAM_GRID = {
    "window_size": [16, 32, 64, 128],
    "n_neighbors": [3, 5, 7, 11],
    "metric": ["euclidean", "cosine", "manhattan"],
    "weights": ["uniform", "distance"],
}

# 49 of 52 sensors (sensor_15, sensor_50, sensor_51 dropped for low coverage)
DATA_COLUMNS = [f"sensor_{i:02d}" for i in range(52) if i not in (15, 50, 51)]

CLASS_NAMES = ["normal", "not_normal"]

# Fixed params
FIXED_PARAMS = {
    "batch_size": 32,
    "flush_every_n_iteration": 150,
    "model_type": "omega_1_4_base",
}

INFERENCE_FILE = "pump_opt_slice.csv"  # class-balanced contiguous slice (see 1_prepare_data/generate_labels.py)
N_SHOT_FILES = [
    {"file_id": "pump_normal.csv", "metadata": {"class": "normal"}},
    {"file_id": "pump_not_normal.csv", "metadata": {"class": "not_normal"}},
]

TERMINAL_STATUSES = {"COMPLETED", "FAILED", "CANCELLED"}


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------
def create_job(name: str, config: dict) -> dict:
    payload = {
        "name": name,
        "pipeline_type": "batch",
        "pipeline_key": "machine-state-classification",
        "inputs": {
            "worker.inference": [{"file_id": INFERENCE_FILE}],
            "worker.n_shots": N_SHOT_FILES,
        },
        "parameters": {
            "worker": {
                "parallelism": 1,
                "config": config,
            }
        },
    }
    resp = requests.post(
        f"{BASE_URL}/batch/jobs",
        headers={**AUTH, "Content-Type": "application/json"},
        json=payload,
    )
    resp.raise_for_status()
    return resp.json()


def wait_for_job(job_id: str, poll_interval: int = 10) -> str:
    while True:
        resp = requests.get(f"{BASE_URL}/batch/jobs/{job_id}", headers=AUTH)
        resp.raise_for_status()
        status = resp.json()["status"]
        if status in TERMINAL_STATUSES:
            return status
        time.sleep(poll_interval)


def get_predictions(job_id: str) -> dict:
    predictions = {}
    offset = 0
    while True:
        resp = requests.get(
            f"{BASE_URL}/batch/jobs/{job_id}/outputs",
            headers=AUTH,
            params={"limit": 50, "offset": offset},
        )
        resp.raise_for_status()
        data = resp.json()
        for out in data["outputs"]:
            r = requests.get(out["data"]["ref"])
            r.raise_for_status()
            reader = csv.DictReader(io.StringIO(r.text))
            for row in reader:
                ts_key = None
                for candidate in ("timestamp", "TimePoint", "line_index"):
                    if candidate in row:
                        ts_key = candidate
                        break
                if ts_key:
                    predictions[int(row[ts_key])] = row["Prediction"]
        if offset + 50 >= data["total"]:
            break
        offset += 50
    return predictions


def load_labels() -> dict:
    labels = {}
    labeled_file = os.path.join(DATA_DIR, "pump_raw_labeled.csv")
    with open(labeled_file) as f:
        reader = csv.DictReader(f)
        for row in reader:
            ts = int(row["timestamp"])
            label = row.get("label", "").strip()
            if label in CLASS_NAMES:
                labels[ts] = label
    return labels


def evaluate(predictions: dict, labels: dict) -> dict:
    correct = 0
    matched = 0
    per_class_tp = {c: 0 for c in CLASS_NAMES}
    per_class_fp = {c: 0 for c in CLASS_NAMES}
    per_class_fn = {c: 0 for c in CLASS_NAMES}

    for ts, pred in predictions.items():
        if ts not in labels:
            continue
        matched += 1
        actual = labels[ts]
        if pred == actual:
            correct += 1
            per_class_tp[pred] = per_class_tp.get(pred, 0) + 1
        else:
            per_class_fp[pred] = per_class_fp.get(pred, 0) + 1
            per_class_fn[actual] = per_class_fn.get(actual, 0) + 1

    accuracy = correct / matched if matched else 0

    # Macro F1
    f1_scores = []
    for c in CLASS_NAMES:
        tp = per_class_tp.get(c, 0)
        fp = per_class_fp.get(c, 0)
        fn = per_class_fn.get(c, 0)
        prec = tp / (tp + fp) if (tp + fp) else 0
        rec = tp / (tp + fn) if (tp + fn) else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
        f1_scores.append(f1)

    macro_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "matched": matched,
        "predictions": len(predictions),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 80)
    print(" Machine State Config Optimizer (Pump Sensor Binary Classification)")
    print("=" * 80)
    print()

    # Load labels once
    print("Loading ground truth labels...")
    labels = load_labels()
    print(f"  {len(labels):,} labels loaded")
    print()

    # Generate all combinations
    keys = list(PARAM_GRID.keys())
    values = list(PARAM_GRID.values())
    combos = list(itertools.product(*values))
    total_combos = len(combos)

    print(f"Search grid: {' x '.join(f'{k}({len(v)})' for k, v in PARAM_GRID.items())}")
    print(f"Total combinations: {total_combos}")
    print()

    # Resume from previous results if available
    results_file = os.path.join(DATA_DIR, "optimization_results.json")
    previous_results = {}
    if os.path.exists(results_file):
        with open(results_file) as f:
            prev = json.load(f)
        for r in prev:
            if r.get("status") == "COMPLETED":
                key = f"w{r['window_size']}-k{r['n_neighbors']}-{r['metric']}-{r['weights']}"
                previous_results[key] = r
        if previous_results:
            print(f"Resuming: found {len(previous_results)} completed results from previous run")
            print()

    results = []
    start_time = time.time()
    skipped = 0
    BATCH_SIZE = 10  # Submit this many jobs in parallel

    # Build list of jobs to run (skip cached)
    jobs_to_run = []
    for i, combo in enumerate(combos):
        params = dict(zip(keys, combo))
        name = f"opt-w{params['window_size']}-k{params['n_neighbors']}-{params['metric'][:3]}-{params['weights'][:3]}"
        resume_key = f"w{params['window_size']}-k{params['n_neighbors']}-{params['metric']}-{params['weights']}"

        if resume_key in previous_results:
            results.append(previous_results[resume_key])
            skipped += 1
            print(f"[{i+1}/{total_combos}] {name}... SKIPPED (cached)")
            continue

        config = {
            **FIXED_PARAMS,
            "reader_config": {
                "data_columns": DATA_COLUMNS,
                "step_size": 1,
                "timestamp_column": "timestamp",
                "window_size": params["window_size"],
            },
            "classifier_config": {
                "n_neighbors": params["n_neighbors"],
                "metric": params["metric"],
                "weights": params["weights"],
                "normalize_embeddings": False,
            },
        }
        jobs_to_run.append({"index": i, "params": params, "config": config, "name": name})

    if skipped:
        print(f"\n  ({skipped} cached, {len(jobs_to_run)} to run in batches of {BATCH_SIZE})")
    print()

    # Process in parallel batches
    for batch_start in range(0, len(jobs_to_run), BATCH_SIZE):
        batch = jobs_to_run[batch_start:batch_start + BATCH_SIZE]
        batch_num = batch_start // BATCH_SIZE + 1
        total_batches = (len(jobs_to_run) + BATCH_SIZE - 1) // BATCH_SIZE
        print(f"--- Batch {batch_num}/{total_batches}: submitting {len(batch)} jobs ---")

        # Submit all jobs in this batch
        pending = []
        for job_info in batch:
            try:
                job = create_job(job_info["name"], job_info["config"])
                pending.append({**job_info, "job_id": job["id"]})
                print(f"  Submitted: {job_info['name']} -> {job['id']}")
            except Exception as e:
                print(f"  FAILED to submit {job_info['name']}: {e}")
                results.append({**job_info["params"], "accuracy": 0, "macro_f1": 0, "status": f"ERROR: {e}"})

        # Wait for all jobs in this batch to complete
        print(f"  Waiting for {len(pending)} jobs...", end=" ", flush=True)
        while pending:
            still_pending = []
            for p in pending:
                try:
                    resp = requests.get(f"{BASE_URL}/batch/jobs/{p['job_id']}", headers=AUTH)
                    resp.raise_for_status()
                    status = resp.json()["status"]
                    if status in TERMINAL_STATUSES:
                        # Evaluate
                        if status == "COMPLETED":
                            predictions = get_predictions(p["job_id"])
                            metrics = evaluate(predictions, labels)
                            print(f"\n  {p['name']}: acc={metrics['accuracy']:.3f}  macro_f1={metrics['macro_f1']:.3f}", end="", flush=True)
                            results.append({**p["params"], **metrics, "status": "COMPLETED", "job_id": p["job_id"]})
                        else:
                            print(f"\n  {p['name']}: {status}", end="", flush=True)
                            results.append({**p["params"], "accuracy": 0, "macro_f1": 0, "status": status, "job_id": p["job_id"]})
                    else:
                        still_pending.append(p)
                except Exception as e:
                    print(f"\n  {p['name']}: ERROR {e}", end="", flush=True)
                    results.append({**p["params"], "accuracy": 0, "macro_f1": 0, "status": f"ERROR: {e}"})
            pending = still_pending
            if pending:
                time.sleep(5)
        print()

        # Save after each batch
        with open(results_file, "w") as f:
            json.dump(results, f, indent=2)

    elapsed = time.time() - start_time

    # Sort by accuracy
    results.sort(key=lambda r: r.get("accuracy", 0), reverse=True)

    # Print results table
    print()
    print("=" * 80)
    print(" Results (sorted by accuracy)")
    print("=" * 80)
    print()
    print(f"{'Rank':<5} {'window':>6} {'k':>3} {'metric':<10} {'weights':<8} "
          f"{'acc':>6} {'macro_f1':>8} {'preds':>6}")
    print("-" * 80)

    for rank, r in enumerate(results, 1):
        if r.get("status") != "COMPLETED":
            print(f"{rank:<5} {r['window_size']:>6} {r['n_neighbors']:>3} {r['metric']:<10} {r['weights']:<8} "
                  f"{'--':>6} {'--':>8} {r['status']}")
        else:
            print(f"{rank:<5} {r['window_size']:>6} {r['n_neighbors']:>3} {r['metric']:<10} {r['weights']:<8} "
                  f"{r['accuracy']:>6.3f} {r['macro_f1']:>8.3f} "
                  f"{r.get('predictions', 0):>6}")

    # Best config
    best = results[0]
    print()
    print("=" * 80)
    print(" Best Config")
    print("=" * 80)
    print(f"  window_size:  {best['window_size']}")
    print(f"  n_neighbors:  {best['n_neighbors']}")
    print(f"  metric:       {best['metric']}")
    print(f"  weights:      {best['weights']}")
    print()
    print(f"  Accuracy:     {best.get('accuracy', 0):.4f}")
    print(f"  Macro F1:     {best.get('macro_f1', 0):.4f}")
    print()
    print(f"  Total time:   {elapsed/60:.1f} min ({total_combos} combinations)")
    print()

    # Save results
    results_file_out = os.path.join(DATA_DIR, "optimization_results.json")
    with open(results_file_out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Results saved to: {results_file_out}")

    # Print best config YAML
    print()
    print("  Recommended config:")
    print("  ```yaml")
    print("  worker:")
    print("    parallelism: 1")
    print("    config:")
    print(f"      model_type: \"{FIXED_PARAMS['model_type']}\"")
    print(f"      batch_size: {FIXED_PARAMS['batch_size']}")
    print("      reader_config:")
    print(f"        data_columns: {json.dumps(DATA_COLUMNS[:5])}... (52 sensors)")
    print(f"        timestamp_column: \"timestamp\"")
    print(f"        window_size: {best['window_size']}")
    print("        step_size: 1")
    print("      classifier_config:")
    print(f"        n_neighbors: {best['n_neighbors']}")
    print(f"        metric: \"{best['metric']}\"")
    print(f"        weights: \"{best['weights']}\"")
    print("        normalize_embeddings: false")
    print(f"      flush_every_n_iteration: {FIXED_PARAMS['flush_every_n_iteration']}")
    print("  ```")


if __name__ == "__main__":
    main()
