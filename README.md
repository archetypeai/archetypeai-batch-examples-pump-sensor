# Archetype AI Batch Processing Examples (Pump Sensor Data)

End-to-end examples for batch upload, batch inference, and evaluation on the Archetype AI platform using the [Kaggle Pump Sensor Dataset](https://www.kaggle.com/datasets/nphantawee/pump-sensor-data) (220,320 rows, 52 sensor channels, 1-minute intervals, water pump monitoring).

Uses the `omega_1_4_base` model with the `/v0.5/batch/jobs` endpoint.

**What's included:**

| Step | Script | Description |
|------|--------|-------------|
| Prepare data | `1_prepare_data/` | Convert pump sensor CSV, generate n-shot/inference splits |
| Upload | `2_upload/` | Multipart presigned URL upload for large files (Python, shell, curl) |
| Batch jobs | `3_batch_jobs/` | Machine State classification (binary: normal vs not_normal) |
| Download | `4_download_outputs/` | Paginated output download via presigned S3 URLs |
| Evaluate | `5_evaluate/` | Binary confusion matrix, precision/recall/F1 |
| Optimize | `3_batch_jobs/optimize_config.py` | Grid search over pipeline hyperparameters |

**Pipeline:** Machine State -- classifies sensor windows into 2 classes (normal vs not_normal) using n-shot examples + KNN

**Quick start:** All small data files are pre-built in `data/` (n-shot CSVs, quick test). Skip to [step 4 (Upload)](#4-upload-files) to get started immediately.

## Recent prep change: contiguous shots

The previous prep used `class_df.sample(n=2000, random_state=42)` to build shot files — rows scattered across the 208,785-row timeline, out of temporal order. Preflight FAILed `timestamp_monotonic` on both shot files, and the inference file ended up with 4,000 random per-row "holes" where shot rows had been pulled (the sliding window silently glues across these). See the [`omega-model-performance`](https://github.com/archetypeai/omega-model-performance) cross-repo writeup for the full pattern across the seven sibling repos.

### What changed

| | Before | After |
|---|---|---|
| Shot construction | `class_df.sample(n=2000, random_state=42)` scattered across 208,785 rows | 1,000 consecutive 1-minute rows from a single time-contiguous class run |
| Inference file | Full labeled CSV minus 4,000 random rows (thousands of micro-holes) | Full labeled CSV minus 2 contiguous shot ranges (2,000 rows total / 2 clean holes) |
| Optimizer eval target | 200-row `pump_quick_test_200.csv` (single-class contiguous → no F1 signal once shots are contiguous) | New `pump_opt_slice.csv` — 1,606-row class-balanced slice (1,000 normal + 606 not_normal, both time-contiguous) |
| Preflight | 12 PASS / 0 WARN / 2 FAIL (`timestamp_monotonic` on both shot files) | **9 PASS / 5 WARN / 0 FAIL** |

### Why N_SHOT=1,000 instead of 2,000

The pump dataset has 51 timestamp gaps ranging from 2 minutes to 4.2 days where the recording paused but the label stayed the same. After splitting class runs on label change *and* timestamp delta != 60s (1-min cadence), the longest time-contiguous `not_normal` run is only **1,052 rows**. The previous label-only run-finding would have produced a shot file with a 4-day hidden gap inside it, which the encoder would silently glue across. Capping `N_SHOT` to 1,000 keeps both shots fully within a single clean recording. Equal sizes preserve `class_balance` PASS at 50/50.

The 5 preflight WARNs after this change are all pre-existing data-quality issues, not regressions:
- `feature_scale` (~4.6–12.4-decade gap): 49 sensors at different physical scales; preflight suggests z-scoring or `--metric cosine`. The 96-combo optimizer's cosine variants already test this lever.
- `constant_columns` on `pump_not_normal.csv`: 5 sensors (`sensor_05`, `07`, `08`, `09`, `12`) are stuck in the longest not_normal run — likely broken/saturated during the fault episode. Real data, not prep artifact.
- `nshot_support` "below recommended 2000": the deliberate `N_SHOT=1,000` cap; 937 usable embeddings at `window=64` is still well above the floor.

### Full-run results (206,722 predictions on `pump_inference.csv`)

Both default and optimized configs ran end-to-end on the new contiguous-shot prep, on the staging endpoint (each completed in ~31 minutes).

| Config | Accuracy | Macro F1 | not_normal F1 | not_normal Recall | vs. published random-shot baseline |
|---|---:|---:|---:|---:|---|
| **Default** (w=64, k=5, euclidean, uniform) | **0.9906** | **0.8255** | **0.6558** | 0.6832 | was 29.1% / macro F1 0.233 / not_normal F1 **0.023** → **+69.9pp acc** |
| **Optimized** (w=64, k=11, manhattan, uniform) | **0.9912** | **0.8518** | **0.7081** | **0.8113** | was 76.5% / macro F1 0.464 / not_normal F1 0.063 → **+22.6pp acc** |

**Two structural shifts from prep alone** (same model, same configs):

1. **The 76.5% published "best-known" result is no longer the ceiling.** The new *default* config (no tuning) lands at 99.06% — already beating the old *optimized* winner by +22.6pp accuracy. The old "headline best" was an artifact of random-shot prep masking real performance.
2. **The optimizer's pick flipped from `w=16` to `w=64`.** Random-shot prep made small windows look attractive (each "window" was actually a stitched chimera of physically-distant moments, so smaller chunks scored "better" on that noise). With contiguous shots, `w=64` is the clear winner — all top 8 configs by macro F1 use `w=64, manhattan`.

The minority class (`not_normal`, ~1.3% base rate at full-inference scale) is the meaningful signal here:

| Metric | Old optimized (random shots) | New default | New optimized |
|---|---:|---:|---:|
| not_normal F1 | 0.063 | 0.656 | **0.708** |
| not_normal recall | 0.942 † | 0.683 | **0.811** |
| not_normal precision | 0.032 | 0.631 | **0.628** |

† The old prep's high recall (94%) came at near-zero precision (3%) — the model was over-predicting `not_normal` so aggressively that ~32× more healthy windows were flagged as faulty than actual faults. New prep's optimized lands at 81% recall with 63% precision — useful for actual fault detection.

### Why predictions (206,722) ≠ labels (208,785)

```
Labeled CSV rows ........................ 208,785
  − Shot ranges excluded from inference ........ 2,000   (interior, by design)
  = Inference file rows ........................ 206,785
  − Trailing window (window_size − 1) ............... 63   (tail, mechanical)
  = Predictions ................................ 206,722   ✓
```

- **Interior gap (2,000 rows)** — the two contiguous shot blocks (one normal, one not_normal) are deliberately excluded from inference so the model isn't tested on its training examples. Ground truth keeps them.
- **Trailing gap (`window_size − 1` rows)** — sliding-window inference at `step_size = 1` produces a prediction at the *end* of each window; the last 63 rows (for `w=64`) can't be a window endpoint.

Doesn't bias accuracy/F1 — the evaluator inner-joins on timestamp, so every prediction is checked against ground truth.

## 1. Setup

```bash
# Clone
git clone https://github.com/archetypeai/archetypeai-batch-examples-pump-sensor.git
cd archetypeai-batch-examples-pump-sensor

# Configure credentials
cp .env.example .env
# Edit .env with your ATAI_API_KEY and ATAI_API_ENDPOINT

# Create a virtual environment
python3 -m venv myenv

# Activate it
source myenv/bin/activate

# Install Python dependencies
pip install requests pandas

# Deactivate when done
deactivate
```

## 2. Dataset

These examples use the [Kaggle Pump Sensor Dataset](https://www.kaggle.com/datasets/nphantawee/pump-sensor-data), a public benchmark for predictive maintenance of water pumps. The dataset contains 220,320 rows of sensor readings at 1-minute intervals from April to August 2018, with 52 sensor channels and a machine status label.

### Why Pump Monitoring Matters

Water pumps are critical infrastructure components in municipal water systems, industrial cooling, and agricultural irrigation. Unexpected pump failures can lead to service disruptions, water damage, and costly emergency repairs. Continuous monitoring with automated anomaly detection enables:

1. **Predictive maintenance** -- detect degradation patterns before catastrophic failure
2. **Reduced downtime** -- schedule repairs during planned maintenance windows
3. **Cost savings** -- avoid emergency call-outs and secondary damage from pump failures
4. **Water infrastructure reliability** -- maintain continuous water supply for communities

### Binary Classification: normal vs not_normal

The raw dataset has three machine status values:

| Status | Count | Mapped Label |
|--------|-------|-------------|
| NORMAL | 205,836 | `normal` |
| RECOVERING | 14,477 | `not_normal` |
| BROKEN | 7 | `not_normal` |

We simplify to a binary classification task: detecting whether the pump is operating normally or exhibiting any anomalous behavior (recovering from failure or actively broken).

### Sensor Channels

The dataset has 52 sensor columns (`sensor_00` through `sensor_51`). The converter script checks each sensor for >95% data coverage and selects those with good coverage. Most sensors have full coverage; some (e.g., `sensor_15`) have significant missing values and are dropped.

After dropping rows with NaN in selected sensor columns, the final dataset contains the selected sensor columns, a Unix epoch timestamp, and the binary label.

| Column | Description |
|--------|-------------|
| `timestamp` | Unix epoch (seconds since 1970-01-01) |
| `sensor_00` | Sensor channel 0 |
| `sensor_01` | Sensor channel 1 |
| ... | ... |
| `sensor_51` | Sensor channel 51 |
| `label` | `normal` or `not_normal` |

### Download

The pump sensor dataset is hosted on Kaggle. Download it and place the CSV in the `data/` directory:

1. Go to [kaggle.com/datasets/nphantawee/pump-sensor-data](https://www.kaggle.com/datasets/nphantawee/pump-sensor-data)
2. Download `sensor.csv`
3. Place it at `data/sensor.csv`

```bash
ls data/sensor.csv
# data/sensor.csv (118 MB)
```

## 3. Prepare Data

> **Note:** All data files are included in this repo. Large files (`pump_inference.csv`, `pump_raw_labeled.csv`, `sensor.csv`) are stored via Git LFS. You can skip the data prep steps and go directly to [step 4 (Upload)](#4-upload-files).

> **Requirements:** The data conversion step requires `pandas`. Install with `pip install pandas`.

### Step 1: Convert pump sensor CSV

```bash
python 1_prepare_data/convert_pump_data.py
```

Reads `data/sensor.csv`, selects sensor columns with >95% coverage, converts timestamps to Unix epoch, maps machine status to binary labels, and drops rows with NaN.

Output files:

| File | Description |
|------|-------------|
| `pump_raw_labeled.csv` | All rows with: timestamp, selected sensors, label |

### Step 2: Generate n-shot files and split data

```bash
python 1_prepare_data/generate_labels.py
```

Samples 2,000 rows per class for n-shot examples, puts remaining rows into inference, and draws a 200-row contiguous quick test block.

Output files:

| File | Rows | Description | In Repo? |
|------|------|-------------|----------|
| `pump_normal.csv` | 2,000 | N-shot: normal operation | Yes |
| `pump_not_normal.csv` | 2,000 | N-shot: anomalous operation | Yes |
| `pump_inference.csv` | Remaining | Batch inference (no label) | No (generate locally) |
| `pump_quick_test_200.csv` | 200 | Quick test -- contiguous block (no label) | Yes |

Notes:
- 2,000 n-shot rows per class
- N-shot samples are excluded from inference and quick test files
- Random seed is fixed (42) for reproducibility

> **Important: Contiguous quick test sampling.** The quick test file uses a contiguous block of 200 consecutive rows, NOT randomly sampled individual rows. This is critical because the omega model relies on temporal structure in sliding windows. Random sampling destroys temporal ordering and produces meaningless results. If you create your own quick test data for other use cases, always sample contiguous time-series blocks.

### Workflow

```
1. Upload 2 n-shot example files (pump_normal.csv, pump_not_normal.csv)
2. Upload inference data (pump_inference.csv)
3. Run Machine State batch job to classify into normal / not_normal
4. Download outputs and evaluate predictions
```

## 4. Upload Files

The multipart upload uses a 3-step presigned URL flow:

```
1. POST /v0.5/files/uploads/initiate     -> server returns presigned S3 URLs
2. PUT  each part to presigned URL        -> upload directly to S3, collect ETags
3. POST /v0.5/files/uploads/{id}/complete -> finalize with ETags
```

The server automatically selects `simple` (single PUT) or `multipart` (chunked) strategy based on file size.

Upload all prepared files:

### Python

```bash
# N-shot files (2 classes)
python 2_upload/upload_multipart.py data/pump_normal.csv
python 2_upload/upload_multipart.py data/pump_not_normal.csv

# Inference data
python 2_upload/upload_multipart.py data/pump_inference.csv

# Quick test (200-row sample)
python 2_upload/upload_multipart.py data/pump_quick_test_200.csv
```

### Shell Script

```bash
chmod +x 2_upload/upload_multipart.sh

# N-shot files (2 classes)
for CLASS in normal not_normal; do
  ./2_upload/upload_multipart.sh data/pump_${CLASS}.csv
done

# Inference and quick test
./2_upload/upload_multipart.sh data/pump_inference.csv
./2_upload/upload_multipart.sh data/pump_quick_test_200.csv
```

### curl Commands

Step-by-step curl commands for manual execution. See [2_upload/upload_multipart_curl.md](2_upload/upload_multipart_curl.md).

## 5. Batch Jobs

Create and monitor batch jobs via `POST /v0.5/batch/jobs`.

### Machine State Job Pipeline

Classifies time-series data using n-shot examples. Uses the Newton foundation model to vectorize data windows, then a KNN classifier to predict class.

**Pipeline key:** `machine-state-classification`

**Model type:** `omega_1_4_base` -- general-purpose model that accepts arbitrary column counts.

**Input ports:**
- `worker.inference` -- files to classify
- `worker.n_shots` -- labeled example files with `metadata.class` (2 files for 2 classes)

**Config:**
```yaml
worker:
  parallelism: 1
  config:
    model_type: "omega_1_4_base"
    batch_size: 32
    reader_config:
      data_columns:
        - "sensor_00"
        - "sensor_01"
        - "sensor_02"
        - ... (52 sensor columns)
        - "sensor_51"
      timestamp_column: "timestamp"
      window_size: 64
      step_size: 1
    classifier_config:
      n_neighbors: 5
      metric: "euclidean"
      weights: "uniform"
      normalize_embeddings: false
    flush_every_n_iteration: 150
```

**Prerequisites:** Upload files first (see [step 4](#4-upload-files)). The scripts reference files by name on the platform.

#### Quick test (200-row sample)

Uses `pump_quick_test_200.csv` with the same 2 n-shot files -- fast way to verify the pipeline works:

```bash
curl -s -X POST "$BASE_URL/batch/jobs" \
  -H "Authorization: Bearer $ATAI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "pump-quick-test",
    "pipeline_type": "batch",
    "pipeline_key": "machine-state-classification",
    "inputs": {
      "worker.inference": [{"file_id": "pump_quick_test_200.csv"}],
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
          "classifier_config": {"metric": "euclidean", "n_neighbors": 5, "normalize_embeddings": false, "weights": "uniform"},
          "flush_every_n_iteration": 150,
          "model_type": "omega_1_4_base",
          "reader_config": {
            "data_columns": ["sensor_00","sensor_01","sensor_02","sensor_03","sensor_04","sensor_05","sensor_06","sensor_07","sensor_08","sensor_09","sensor_10","sensor_11","sensor_12","sensor_13","sensor_14","sensor_16","sensor_17","sensor_18","sensor_19","sensor_20","sensor_21","sensor_22","sensor_23","sensor_24","sensor_25","sensor_26","sensor_27","sensor_28","sensor_29","sensor_30","sensor_31","sensor_32","sensor_33","sensor_34","sensor_35","sensor_36","sensor_37","sensor_38","sensor_39","sensor_40","sensor_41","sensor_42","sensor_43","sensor_44","sensor_45","sensor_46","sensor_47","sensor_48","sensor_49"],
            "step_size": 1,
            "timestamp_column": "timestamp",
            "window_size": 64
          }
        }
      }
    }
  }'
```

#### Full run

Uses `pump_inference.csv`:

**Python:**
```bash
python 3_batch_jobs/create_machine_state_job.py
```

**Shell:**
```bash
chmod +x 3_batch_jobs/create_machine_state_job.sh
./3_batch_jobs/create_machine_state_job.sh
```

**curl:**
See [3_batch_jobs/create_machine_state_job_curl.md](3_batch_jobs/create_machine_state_job_curl.md) for the full curl walkthrough.

### Monitoring Jobs

```bash
# Check status (PENDING -> RUNNING -> COMPLETED / FAILED / CANCELLED)
curl -s "$BASE_URL/batch/jobs/$JOB_ID" -H "Authorization: Bearer $ATAI_API_KEY"

# View events/logs
curl -s "$BASE_URL/batch/jobs/$JOB_ID/events" -H "Authorization: Bearer $ATAI_API_KEY"

# List all jobs
curl -s "$BASE_URL/batch/jobs" -H "Authorization: Bearer $ATAI_API_KEY"
```

### Downloading Outputs

Job outputs are available via `GET /v0.5/batch/jobs/{job_id}/outputs` which returns paginated output metadata with presigned S3 download URLs (1-hour expiry, no auth needed).

```bash
python 4_download_outputs/download_outputs.py <job_id> outputs/
# or
./4_download_outputs/download_outputs.sh <job_id> outputs/
```

See also: [4_download_outputs/download_outputs_curl.md](4_download_outputs/download_outputs_curl.md)

## 6. Evaluation

Compare Machine State predictions against ground truth labels with binary metrics.

**Prerequisite:** Generate labels first (see [step 1 of data prep](#step-1-convert-pump-sensor-csv)):
```bash
python 1_prepare_data/convert_pump_data.py
```

```bash
python 5_evaluate/evaluate_results.py <job_id>
```

The evaluation script computes:
- **Overall accuracy**
- **Per-class precision, recall, F1** for normal and not_normal
- **2x2 confusion matrix**
- **Binary metrics** (TP, FP, FN, TN with normal as positive class)
- **Macro and weighted averages**

#### Quick test results (200 contiguous rows)

```
  Accuracy:     22.6%
  Precision:    100% (normal)
  Recall:       22.6% (normal)
  F1:           0.369

  Confusion Matrix:
                   Pred Normal  Pred Not-Normal
  Actual Normal           31              106
  Actual Not-Normal        0                0
```

The contiguous block landed entirely in the `normal` class. The model predicted `not_normal` for most rows — full run results on 204K rows will be more representative.

#### Full run results (206,722 predictions, default config: window=64, k=5, euclidean, uniform)

After the contiguous-shot prep change (PR #2):

```
  Accuracy:    99.06%

  Confusion Matrix:
                      Pred Normal  Pred Not-Normal
  Actual Normal           202,916         1,088
  Actual Not-Normal           861         1,857

  normal:     precision=0.9958, recall=0.9947, F1=0.9952
  not_normal: precision=0.6306, recall=0.6832, F1=0.6558
  Macro F1:   0.8255
```

For reference, the pre-PR baseline (random-shot prep) on the same default config landed at 29.1% accuracy / not_normal F1 0.023. The 70-point jump came from prep alone — see [Recent prep change](#recent-prep-change-contiguous-shots) and the [Full-run results](#full-run-results-206722-predictions-on-pump_inferencecsv) section above.

## 7. Config Optimization

You can improve results by optimizing the Machine State pipeline config. The optimizer script runs a grid search over key hyperparameters using the 200-row quick test dataset:

```bash
python 3_batch_jobs/optimize_config.py
```

This searches over:

| Parameter | Values | Description |
|-----------|--------|-------------|
| `window_size` | 16, 32, 64, 128 | Data points per classification window |
| `n_neighbors` | 3, 5, 7, 11 | KNN neighbors for classification |
| `metric` | euclidean, cosine, manhattan | Distance metric |
| `weights` | uniform, distance | KNN weight function |

**96 combinations** -- jobs run in **parallel batches of 10**, completing in ~30 minutes (vs ~2-3 hours sequential). Supports resume -- re-run after interruption and it skips completed combinations.

### Optimized full run results (206,722 predictions, window=64, k=11, manhattan, uniform)

After the contiguous-shot prep change (PR #2), the optimizer's winner shifted from `w=16` to `w=64` (see [Recent prep change](#recent-prep-change-contiguous-shots) above for the structural explanation). Full-run on the new winner:

```
  Accuracy:    99.12%

  Confusion Matrix:
                      Pred Normal  Pred Not-Normal
  Actual Normal           202,699         1,305
  Actual Not-Normal           513         2,205

  normal:     precision=0.9975, recall=0.9936, F1=0.9955
  not_normal: precision=0.6282, recall=0.8113, F1=0.7081
  Macro F1:   0.8518
```

### Results comparison (random-shot prep vs contiguous-shot prep)

| Config | Accuracy | normal Recall | not_normal Recall | Macro F1 | not_normal F1 |
|---|---:|---:|---:|---:|---:|
| Default (w=64, k=5) on **random-shot prep** | 29.1% | 28.5% | 99.0% | 0.233 | 0.023 |
| Optimized (w=16, k=11, euclidean, distance) on **random-shot prep** | 76.5% | 76.4% | 94.2% † | 0.464 | 0.063 |
| **Default (w=64, k=5) on contiguous-shot prep** | **99.06%** | 99.5% | 68.3% | **0.826** | **0.656** |
| **Optimized (w=64, k=11, manhattan, uniform) on contiguous-shot prep** | **99.12%** | 99.4% | **81.1%** | **0.852** | **0.708** |

† Old optimized's 94.2% not_normal recall is misleading: precision was 3.3%, so the model was over-flagging by ~30× (only 1 in 30 "not_normal" predictions was actually a fault). The new optimized's 81% recall comes with 63% precision — actually useful for fault detection.

## Data Attribution

The pump sensor data used in these examples is from the [Kaggle Pump Sensor Dataset](https://www.kaggle.com/datasets/nphantawee/pump-sensor-data), publicly available on Kaggle.

## API Reference

### Files API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/v0.5/files/uploads/initiate` | POST | Initiate upload, get presigned URLs |
| `{presigned_url}` | PUT | Upload part directly to S3 |
| `/v0.5/files/uploads/{upload_id}/complete` | POST | Finalize upload with ETags |
| `/v0.5/files/uploads/{upload_id}/abort` | POST | Cancel in-progress upload |
| `/v0.5/files` | POST | Simple upload (< 255 MB) |
| `/v0.5/files/info` | GET | List file storage summary |
| `/v0.5/files/metadata` | GET | List all file metadata |

### Batch Jobs API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/v0.5/batch/jobs` | POST | Create a batch job |
| `/v0.5/batch/jobs` | GET | List all jobs |
| `/v0.5/batch/jobs/{job_id}` | GET | Get job status |
| `/v0.5/batch/jobs/{job_id}/events` | GET | Get job events/logs |
| `/v0.5/batch/jobs/{job_id}/outputs` | GET | List output artifacts (paginated, presigned URLs) |

## License

Apache 2.0
