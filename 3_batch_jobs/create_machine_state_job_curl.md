# Create Machine State Job with curl (step-by-step)

Manual curl commands for creating and monitoring Machine State batch jobs for pump sensor binary classification (normal vs not_normal).

## Prerequisites

```bash
export ATAI_API_KEY="your-api-key"
export ATAI_API_ENDPOINT="https://api.dev.u1.archetypeai.app"
export BASE_URL="$ATAI_API_ENDPOINT/v0.5"
```

## Step 1: Create a Batch Job

```bash
curl -s -X POST "$BASE_URL/batch/jobs" \
  -H "Authorization: Bearer $ATAI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "pump-sensor-classification",
    "pipeline_type": "batch",
    "pipeline_key": "machine-state-job-pipeline",
    "inputs": {
      "worker.inference": [
        {"file_id": "pump_inference.csv"}
      ],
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
  }' | python3 -m json.tool
```

Response:
```json
{
  "id": "job_...",
  "name": "pump-sensor-classification",
  "pipeline_type": "batch",
  "pipeline_key": "machine-state-job-pipeline",
  "pipeline_version": "0.1.55",
  "status": "PENDING",
  "created_at": "2026-04-08T21:51:56.283818Z",
  ...
}
```

Save the job ID:
```bash
JOB_ID="job_..."
```

## Step 2: Check Job Status

```bash
curl -s "$BASE_URL/batch/jobs/$JOB_ID" \
  -H "Authorization: Bearer $ATAI_API_KEY" | python3 -m json.tool
```

Status values: `PENDING` -> `RUNNING` -> `COMPLETED` / `FAILED` / `CANCELLED`

## Step 3: View Job Events

```bash
curl -s "$BASE_URL/batch/jobs/$JOB_ID/events" \
  -H "Authorization: Bearer $ATAI_API_KEY" | python3 -m json.tool
```

Response:
```json
{
  "job_id": "job_...",
  "total": 8,
  "events": [
    {"event_type": "info", "level": "INFO", "message": "Using accelerator: cuda"},
    {"event_type": "running_job", "level": "INFO", "message": "Running job"},
    {"event_type": "vectorizing_file", "level": "INFO", "message": "Vectorizing file pump_normal.csv"},
    ...
  ]
}
```

## List All Jobs

```bash
curl -s "$BASE_URL/batch/jobs?limit=10&offset=0" \
  -H "Authorization: Bearer $ATAI_API_KEY" | python3 -m json.tool
```

## API Reference

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/v0.5/batch/jobs` | POST | Create a batch job |
| `/v0.5/batch/jobs` | GET | List all jobs |
| `/v0.5/batch/jobs/{job_id}` | GET | Get job status |
| `/v0.5/batch/jobs/{job_id}/events` | GET | Get job events/logs |
