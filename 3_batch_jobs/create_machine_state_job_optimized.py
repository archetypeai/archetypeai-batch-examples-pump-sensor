#!/usr/bin/env python3
"""
Same as create_machine_state_job.py but with the macro-F1-winning
configuration from the 96-combo optimize_config.py grid search against
pump_opt_slice.csv (w=64, k=11, manhattan, uniform; macro F1 0.879
on opt_slice).

Use this for full inference with the optimized config; use
create_machine_state_job.py for the default
(w=64, k=5, euclidean, uniform).

Usage:
    python create_machine_state_job_optimized.py
"""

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

# ---------------------------------------------------------------------------
# Job configuration
# ---------------------------------------------------------------------------
# All 52 sensor columns (update if convert_pump_data.py drops any)
# 49 of 52 sensors (sensor_15, sensor_50, sensor_51 dropped for low coverage)
DATA_COLUMNS = [f"sensor_{i:02d}" for i in range(52) if i not in (15, 50, 51)]

N_SHOT_FILES = [
    {"file_id": "pump_normal.csv", "metadata": {"class": "normal"}},
    {"file_id": "pump_not_normal.csv", "metadata": {"class": "not_normal"}},
]

JOB_PAYLOAD = {
    "name": "pump-sensor-classification-optimized",
    "pipeline_type": "batch",
    "pipeline_key": "machine-state-classification",
    "inputs": {
        "worker.inference": [
            {"file_id": "pump_inference.csv"}
        ],
        "worker.n_shots": N_SHOT_FILES,
    },
    "parameters": {
        "worker": {
            "parallelism": 1,
            "config": {
                "batch_size": 32,
                "classifier_config": {
                    "metric": "manhattan",
                    "n_neighbors": 11,
                    "normalize_embeddings": False,
                    "weights": "uniform",
                },
                "flush_every_n_iteration": 150,
                "model_type": "omega_1_4_base",
                "reader_config": {
                    "data_columns": DATA_COLUMNS,
                    "step_size": 1,
                    "timestamp_column": "timestamp",
                    "window_size": 64,
                },
            },
        }
    },
}

TERMINAL_STATUSES = {"COMPLETED", "FAILED", "CANCELLED"}


# ---------------------------------------------------------------------------
# API calls
# ---------------------------------------------------------------------------
def create_job(payload: dict) -> dict:
    resp = requests.post(
        f"{BASE_URL}/batch/jobs",
        headers={**AUTH, "Content-Type": "application/json"},
        json=payload,
    )
    resp.raise_for_status()
    return resp.json()


def get_job(job_id: str) -> dict:
    resp = requests.get(f"{BASE_URL}/batch/jobs/{job_id}", headers=AUTH)
    resp.raise_for_status()
    return resp.json()


def list_jobs(limit: int = 10, offset: int = 0) -> dict:
    resp = requests.get(
        f"{BASE_URL}/batch/jobs",
        headers=AUTH,
        params={"limit": limit, "offset": offset},
    )
    resp.raise_for_status()
    return resp.json()


def get_events(job_id: str, limit: int = 100) -> dict:
    resp = requests.get(
        f"{BASE_URL}/batch/jobs/{job_id}/events",
        headers=AUTH,
        params={"limit": limit},
    )
    resp.raise_for_status()
    return resp.json()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 60)
    print(" Archetype AI Batch Job (Pump Sensor Classification)")
    print("=" * 60)
    print()

    # --- Step 1: Create job ------------------------------------------------
    print("[1/3] Creating batch job...")
    job = create_job(JOB_PAYLOAD)
    job_id = job["id"]

    print(f"      job_id:   {job_id}")
    print(f"      name:     {job['name']}")
    print(f"      pipeline: {job['pipeline_key']} v{job['pipeline_version']}")
    print(f"      status:   {job['status']}")
    print()

    # --- Step 2: Poll status -----------------------------------------------
    print("[2/3] Monitoring job status...")
    poll_interval = 5
    prev_status = None

    while True:
        job = get_job(job_id)
        status = job["status"]

        if status != prev_status:
            elapsed = ""
            if job.get("started_at") and job.get("created_at"):
                print(f"      [{time.strftime('%H:%M:%S')}] {status}")
            prev_status = status

        if status in TERMINAL_STATUSES:
            break

        time.sleep(poll_interval)

    print()

    # --- Step 3: Show events -----------------------------------------------
    print("[3/3] Job events:")
    events = get_events(job_id)

    for event in reversed(events.get("events", [])):
        level = event["level"]
        msg = event["message"]
        ts = event["created_at"][11:19]
        marker = "!!" if level == "ERROR" else "  "
        print(f"  {marker} [{ts}] {level:<5} {msg}")

    print()
    print("=" * 60)
    print(f" Job {job_id}")
    print(f" Status: {job['status']}")
    if job.get("completed_at"):
        print(f" Completed: {job['completed_at']}")
    if job.get("failed_at"):
        print(f" Failed: {job['failed_at']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
