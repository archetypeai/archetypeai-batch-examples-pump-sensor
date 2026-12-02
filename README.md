# Machine State with a fine-tuned Omega head: pump sensor failures

Detect pump failures in sensor data on the Archetype AI platform. A classification head is fine-tuned on Omega embeddings of two of a water pump's seven failures and the normal operation around them, then used by a Machine State batch job to classify the pump's whole five-month recording as `normal` or `not_normal`: one file of 220,320 rows and 49 sensor channels, scored on failures the head has never seen.

```mermaid
flowchart LR
    A["Kaggle sensor.csv<br/>220K rows, 7 failures"] -->|"prepare_pump.py<br/>split by failure"| R["Segments 1, 5<br/>head files, n-shots, z-score stats"]
    A --> V["Segments 3, 7<br/>validation, 68K rows"]
    A --> T["The whole recording<br/>pump_test.csv, 220K rows"]
    R --> F["Fine-tuning job<br/>model omega, method head"]
    F --> K["checkpoint<br/>ckp_…"]
    K --> M["Machine State batch job<br/>worker.fine_tune_checkpoint"]
    V -->|choose the head| M
    T -->|segments 2, 4, 6, 8 scored once| M
    M --> E["evaluate_results.py<br/>macro-F1, recall per failure, false alarms"]
```

| Step | Script | What it does |
|---|---|---|
| 1. Prepare | `1_prepare_data/prepare_pump.py` | Label the rows, split the recording by failure, z-score, write the files |
| 2. Upload | `2_upload/upload_files.py` | Multipart upload of the files the jobs read |
| 3. Fine-tune | `3_fine_tune/create_fine_tune_job.py` | Train an Omega head on the head segments, save the best checkpoint |
| 4. Classify | `4_batch_job/create_machine_state_job.py` | Machine State job that uses the head |
| 5. Evaluate | `5_evaluate/evaluate_results.py` | Score the predictions against the labels |

**Quick start:** the raw `sensor.csv` and every prepared file, including the whole-recording test file, are in `data/` (the two large ones via Git LFS). After [Setup](#1-setup) you can go straight to [Step 2: Upload](#step-2-upload).

## 1. Setup

```bash
git clone https://github.com/archetypeai/batch-example-machine-state-pump-sensor.git
cd batch-example-machine-state-pump-sensor
git lfs pull

cp .env.example .env          # then set ATAI_API_KEY
python3 -m venv myenv
source myenv/bin/activate
pip install requests
```

`.env` holds `ATAI_API_KEY` and `ATAI_API_ENDPOINT` (`.env.example` points at production, `https://platform.u1.archetypeai.app`). A variable already exported in your shell takes precedence over `.env`, and the scripts warn when that happens.

The upload, fine-tune and batch job scripts take `--background [LOG]`: the script keeps running after you close the terminal, keeps a Mac awake, and writes to a log under `outputs/logs/`.

## 2. Dataset

The [pump sensor dataset](https://www.kaggle.com/datasets/nphantawee/pump-sensor-data) on Kaggle holds the readings of 52 sensors on one water pump serving a small, remote area, recorded once a minute from 2018-04-01 to 2018-08-31 (220,320 rows), with the pump's status. The pump failed 7 times in that period.

| Status | Rows | Label |
|---|---:|---|
| `NORMAL` | 205,836 | `normal` |
| `BROKEN` | 7 | `not_normal` |
| `RECOVERING` | 14,477 | `not_normal` |

Each failure is one `BROKEN` row followed by `RECOVERING` rows until the pump is back to normal. Both are `not_normal` here; 7 `BROKEN` rows are too few to learn as a class of their own. The recording has no time gaps.

**Channels.** `sensor_15` is empty. `sensor_50` is missing from Jul 9 to the end (35% of rows) and `sensor_51` for 11 days in June, so both are dropped too. That leaves 49 channels (`sensor_00`–`sensor_49` without `sensor_15`). The other sensors have short gaps, mostly where a sensor drops out during a failure; those are filled with the last reading, which is what a live system would have.

**Segments.** Segment *k* is failure *k* plus the normal operation before it, back to the end of failure *k* − 1; segment 8 is the normal operation after the last failure.

| Segment | Dates | Normal rows | Failure rows | Role |
|---:|---|---:|---:|---|
| 1 | Apr 1 – Apr 13 | 17,155 | 945 | Head |
| 2 | Apr 13 – Apr 20 | 6,410 | 3,111 | Test |
| 3 | Apr 20 – May 20 | 41,697 | 1,313 | Validation |
| 4 | May 20 – May 25 | 7,159 | 606 | Test |
| 5 | May 25 – Jul 4 | 49,644 | 8,391 | Head |
| 6 | Jul 4 – Jul 8 | 4,700 | 42 | Test |
| 7 | Jul 8 – Jul 25 | 25,267 | 76 | Validation |
| 8 | Jul 25 – Aug 31 | 53,804 | – | Test |

## 3. Steps

### Step 1: Prepare the data

`data/sensor.csv` is the Kaggle file as downloaded (also at the [Kaggle page](https://www.kaggle.com/datasets/nphantawee/pump-sensor-data)).

```bash
python 1_prepare_data/prepare_pump.py        # ~30 s; --input PATH for another copy of sensor.csv
```

The recording is split **by failure**, so every failure the test scores is one the head never saw:

| Role | Segments | Rows | Used for |
|---|---|---|---|
| Head training | 1, 5 | 66,799 normal (one file per day), 9,336 failure (one file per failure) | Training the head |
| Head validation | 3 | 41,697 normal, 1,313 failure | The fine-tune's own checkpoint selection |
| N-shot files | 5 | 1,000 rows of each class, from the middle of the longest normal stretch and of failure 5 | Required by the job (see Step 4) |
| Validation | 3, 7 | 66,964 normal, 1,389 failure | Choosing the head and window |
| Test | 2, 4, 6, 8 | 72,073 normal, 3,759 failure | Scored once, at the end |

Segment 3 is both the fine-tune's own validation data and part of the validation set, so validation scores lean slightly optimistic; the test segments are used for nothing else. Every channel is z-scored with the mean and standard deviation of the normal rows of segments 1 and 5 (`pump_zscore_stats.json`). Timestamps are seconds since 2018-04-01 00:00.

| File | Rows | Contents |
|---|---:|---|
| `sensor.csv` | 220,320 | The Kaggle data (Git LFS) |
| `head/pump_head_train_normal_s<segment>_d<day>.csv` | 47 files | Head training data, one day of normal operation each |
| `head/pump_head_train_not_normal_f<failure>.csv` | 945, 8,391 | Head training data, one failure each |
| `head/pump_head_val_*.csv` | 30 files | The fine-tune's own validation data (segment 3) |
| `pump_normal.csv`, `pump_not_normal.csv` | 1,000 each | N-shot files |
| `pump_quick_test.csv` | 1,106 | The 500 minutes before failure 4, then failure 4 |
| `pump_validation.csv` | 68,353 | Segments 3 and 7 |
| `pump_test.csv` | 220,320 | The whole recording (Git LFS) |
| `pump_<input>_truth.csv` | | One row per piece (one label within one segment) of each of the three files above: first row, row count, first timestamp, label and role |

### Step 2: Upload

```bash
python 2_upload/upload_files.py           # head files, n-shots, quick test, validation (~77 MB)
python 2_upload/upload_files.py --full    # also pump_test.csv (88 MB)
```

A file's name becomes its file id. If a file of that name is already uploaded with the same size, it is skipped. If the size differs, the script stops: rerun with `--replace` to delete the old copy and upload again, otherwise jobs would read the old data.

### Step 3: Fine-tune the head

```bash
python 3_fine_tune/create_fine_tune_job.py --seed 0    # ~5 min
```

```json
POST /api/fine-tuning/jobs
{
  "model": "omega",
  "seed": 0,
  "method": {"type": "head", "head": {
    "hyperparameters": {"batch_size": 32, "n_epochs": 30},
    "reader": {"window_size": 64, "step_size": 4, "data_columns": ["sensor_00", "...", "sensor_49"]}
  }},
  "training_files":   [{"type": "n_shot", "file_id": "pump_head_train_normal_s1_d01.csv", "label": "normal",     "format": "csv"},
                       {"type": "n_shot", "file_id": "pump_head_train_not_normal_f1.csv", "label": "not_normal", "format": "csv"}, "..."],
  "validation_files": [{"type": "n_shot", "file_id": "pump_head_val_normal_s3_d01.csv",   "label": "normal",     "format": "csv"}, "..."]
}
```

The Omega encoder stays frozen; only a small head on top of its embeddings is trained. The job saves a checkpoint each time its validation score improves, so the highest step is the best. Its id goes to `data/checkpoint_id.txt`, which Step 4 uses.

**Heads vary a lot by seed here**, so train a few and keep the one that scores best on the validation segments (see [Results](#4-results)). Checkpoints belong to your organization, so you fine-tune your own.

```bash
python 3_fine_tune/create_fine_tune_job.py --seed 2 --tag s2                    # saves data/checkpoint_id_s2.txt
python 4_batch_job/create_machine_state_job.py --input validation --tag s2
python 5_evaluate/evaluate_results.py --input validation --tag s2
```

### Step 4: Classify with the head

```bash
python 4_batch_job/create_machine_state_job.py                                       # quick test, 1,106 rows (~1 min)
python 4_batch_job/create_machine_state_job.py --input validation                    # 68,353 rows (~10 min)
python 4_batch_job/create_machine_state_job.py --input test --tag s2 --background    # 220,320 rows (~32 min)
```

The head is attached on `worker.fine_tune_checkpoint`:

```json
POST /api/batch/jobs
{
  "pipeline_type": "batch",
  "pipeline_key": "machine-state-classification",
  "inputs": {
    "worker.inference": [{"file_id": "pump_test.csv"}],
    "worker.n_shots": [
      {"file_id": "pump_normal.csv",     "metadata": {"class": "normal"}},
      {"file_id": "pump_not_normal.csv", "metadata": {"class": "not_normal"}}
    ],
    "worker.fine_tune_checkpoint": [{"kind": "checkpoint", "checkpoint_id": "ckp_...", "metadata": {}}]
  },
  "parameters": {"worker": {"parallelism": 1, "config": {
    "model_type": "omega_1_5_base",
    "reader_config": {"window_size": 64, "step_size": 1, "timestamp_column": "timestamp", "data_columns": ["sensor_00", "..."]},
    "classifier_config": {"n_neighbors": 5, "metric": "euclidean", "weights": "uniform"},
    "batch_size": 32,
    "flush_every_n_iteration": 1000
  }}}
}
```

- Inference costs about 8.7 ms per window with 49 channels, so the whole recording at step 1 (220K windows, one per minute of data) takes about 32 minutes.
- `window_size` must match the window the head was trained on; the script reads it from `data/finetune_window.txt`.
- `worker.n_shots` is required even with a checkpoint; the head ignores it.
- A job whose checkpoint isn't loaded can still complete, and its output looks the same. The script checks the job's events for `Loading fine-tuned configuration` and stops if it's missing.
- The output is a CSV of `timestamp,Prediction`, one row per window, where `timestamp` is the window's first row. A long output repeats the header row about every 475K rows ([PLDEV-2973](https://linear.app/archetype-ai/issue/PLDEV-2973)); Step 5 skips those rows.

`--knn` runs the same job without the checkpoint, classifying by a k-nearest-neighbour vote over the n-shot files. Use it for comparison.

### Step 5: Evaluate

```bash
python 5_evaluate/evaluate_results.py --input validation
python 5_evaluate/evaluate_results.py --input test --tag s2
python 5_evaluate/evaluate_results.py --input validation --compare    # head vs the KNN baseline
```

Window *k* covers input rows *k* × step to *k* × step + 63, so each prediction is matched to its rows by position (and its timestamp checked) using `pump_<input>_truth.csv`. A window is scored only if all its rows carry one label within one segment, and in the whole-recording file only if that segment is a test segment. The script prints accuracy, the confusion matrix, per-class precision, recall and F1, macro-F1, the false-alarm rate (normal windows called `not_normal`) and recall per failure. About 95% of rows are `normal`, so macro-F1 and recall per failure matter more than accuracy: always answering `normal` would already score 95%.

## 4. Results

Production, `omega_1_5_base`.

**Choosing the head (validation segments, step 1):**

| Head | Window | Macro-F1 | Not-normal recall | False alarms | Failure 3 recall | Failure 7 recall |
|---|---:|---:|---:|---:|---:|---:|
| Seed 0 | 64 | 0.895 | 76.6% | 0.31% | 77% | 31% |
| Seed 1 | 64 | 0.928 | 87.2% | 0.30% | 87% | 77% |
| **Seed 2** | **64** | **0.951** | **90.5%** | **0.18%** | **90%** | **100%** |
| Seed 0 | 32 | 0.861 | 77.1% | 0.69% | 79% | 24% |

68,101 scored windows at window 64; failure 7 is only 76 minutes long, so it has 13 windows. Unlike on TEP, the seed matters here: macro-F1 spans 0.895 to 0.951. A 32-minute window is worse than 64. A 128-minute window was not tried, because failure 7 would then have no window inside it. Seed 2 at window 64 is used below.

**The whole recording (test segments scored once, step 1):**

The whole `pump_test.csv` (all five months, 220,320 rows) in one job: 220,257 windows in 1,913 s (32 min). Only windows inside the test segments (2, 4, 6 and 8) are scored.

| Head | Accuracy | Normal recall | Not-normal recall | Macro-F1 | False alarms |
|---|---:|---:|---:|---:|---:|
| Seed 2 | 98.8% | 99.8% | 79.3% | 0.928 | 0.24% |

| Actual / predicted | normal | not_normal |
|---|---:|---:|
| normal | 71,646 | 175 |
| not_normal | 742 | 2,849 |

75,412 scored windows (861 span a label change or segment boundary, 143,984 are in head or validation segments and not scored).

| Failure | Length | Windows | Recall |
|---:|---:|---:|---:|
| 2 | 3,111 min | 3,048 | 84% |
| 4 | 606 min | 543 | 52% |
| 6 | 42 min | – | shorter than the window, not scored |

Normal operation is classified almost perfectly: 175 false alarms in 71,821 normal windows (0.24%), including the 37-day tail after the last failure. Failures the head never saw are caught less reliably: 84% of failure 2 and about half of failure 4, so the test's macro-F1 (0.928) sits below validation's (0.951). The head is trained on only two failures.

The job's status record reported `failed_inputs: 1`, although its events say every window succeeded (`Processed 220,257 items (220,257 success, 0 failed)`), the output is complete and the head was loaded. `create_machine_state_job.py` prints such a record as a warning and still checks the head.

## Data attribution

Pump sensor data from [pump_sensor_data](https://www.kaggle.com/datasets/nphantawee/pump-sensor-data) (version 1, 2019), published on Kaggle by UnknownClass (`nphantawee`), who credits a friend's team that maintains the pump for sharing it. Kaggle lists the dataset's license as **Unknown**: its terms of reuse are not stated. `data/sensor.csv` is the file as published.

## License

The code is licensed under [Apache 2.0](LICENSE). The dataset is subject to its own terms; see [Data attribution](#data-attribution).
