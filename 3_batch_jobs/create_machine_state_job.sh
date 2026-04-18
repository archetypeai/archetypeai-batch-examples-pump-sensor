#!/usr/bin/env bash
#
# Create and monitor a Machine State batch job on the Archetype AI platform.
# Classifies pump sensor windows into binary classes (normal vs not_normal).
#
# Usage:
#   ./create_machine_state_job.sh
#
# Requires: curl, python3 (for JSON parsing)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# Load env
export $(grep -v '^#' "$PROJECT_DIR/.env" | xargs)
BASE_URL="${ATAI_API_ENDPOINT}/v0.5"

echo "============================================================"
echo " Archetype AI Batch Job - Pump Sensor Classification (Shell)"
echo "============================================================"
echo

# --- Step 1: Create job ---------------------------------------------------
echo "[1/3] Creating batch job..."

JOB_RESPONSE=$(/usr/bin/curl -s -X POST "$BASE_URL/batch/jobs" \
  -H "Authorization: Bearer $ATAI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "pump-sensor-classification-sh",
    "pipeline_type": "batch",
    "pipeline_key": "machine-state-job-pipeline",
    "inputs": {
      "worker.inference": [{"file_id": "pump_inference.csv"}],
      "worker.n_shots": [
        {"file_id": "pump_normal.csv", "metadata": {"class": "normal"}},
        {"file_id": "pump_not_normal.csv", "metadata": {"class": "not_normal"}}
      ]
    },
    "parameters": {
      "worker": {
        "parallelism": 1,
        "config": {
          "batch_size": 32,
          "classifier_config": {
            "metric": "euclidean",
            "n_neighbors": 5,
            "normalize_embeddings": false,
            "weights": "uniform"
          },
          "flush_every_n_iteration": 150,
          "model_type": "omega_1_4_base",
          "reader_config": {
            "data_columns": ["sensor_00","sensor_01","sensor_02","sensor_03","sensor_04","sensor_05","sensor_06","sensor_07","sensor_08","sensor_09","sensor_10","sensor_11","sensor_12","sensor_13","sensor_14","sensor_15","sensor_16","sensor_17","sensor_18","sensor_19","sensor_20","sensor_21","sensor_22","sensor_23","sensor_24","sensor_25","sensor_26","sensor_27","sensor_28","sensor_29","sensor_30","sensor_31","sensor_32","sensor_33","sensor_34","sensor_35","sensor_36","sensor_37","sensor_38","sensor_39","sensor_40","sensor_41","sensor_42","sensor_43","sensor_44","sensor_45","sensor_46","sensor_47","sensor_48","sensor_49","sensor_50","sensor_51"],
            "step_size": 1,
            "timestamp_column": "timestamp",
            "window_size": 64
          }
        }
      }
    }
  }')

JOB_ID=$(echo "$JOB_RESPONSE" | python3 -c "import sys,json; print(json.load(sys.stdin)['id'])")
JOB_NAME=$(echo "$JOB_RESPONSE" | python3 -c "import sys,json; print(json.load(sys.stdin)['name'])")
JOB_STATUS=$(echo "$JOB_RESPONSE" | python3 -c "import sys,json; print(json.load(sys.stdin)['status'])")

echo "      job_id: $JOB_ID"
echo "      name:   $JOB_NAME"
echo "      status: $JOB_STATUS"
echo

# --- Step 2: Poll status ---------------------------------------------------
echo "[2/3] Monitoring job status..."

POLL_INTERVAL=5
PREV_STATUS=""

while true; do
    STATUS_RESPONSE=$(/usr/bin/curl -s "$BASE_URL/batch/jobs/$JOB_ID" \
      -H "Authorization: Bearer $ATAI_API_KEY")

    STATUS=$(echo "$STATUS_RESPONSE" | python3 -c "import sys,json; print(json.load(sys.stdin)['status'])")

    if [ "$STATUS" != "$PREV_STATUS" ]; then
        echo "      [$(date +%H:%M:%S)] $STATUS"
        PREV_STATUS="$STATUS"
    fi

    case "$STATUS" in
        COMPLETED|FAILED|CANCELLED) break ;;
    esac

    sleep $POLL_INTERVAL
done

echo

# --- Step 3: Show events ---------------------------------------------------
echo "[3/3] Job events:"

EVENTS=$(/usr/bin/curl -s "$BASE_URL/batch/jobs/$JOB_ID/events" \
  -H "Authorization: Bearer $ATAI_API_KEY")

echo "$EVENTS" | python3 -c "
import sys, json
data = json.load(sys.stdin)
for event in reversed(data.get('events', [])):
    level = event['level']
    msg = event['message']
    ts = event['created_at'][11:19]
    marker = '!!' if level == 'ERROR' else '  '
    print(f'  {marker} [{ts}] {level:<5} {msg}')
"

echo
echo "============================================================"
echo " Job: $JOB_ID"
echo " Status: $STATUS"
echo "============================================================"
