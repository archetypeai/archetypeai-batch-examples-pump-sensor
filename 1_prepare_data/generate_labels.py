#!/usr/bin/env python3
"""
Generate contiguous n-shot files, inference file, quick test, and optimizer
slice from pump_raw_labeled.csv.

Usage:
    python 1_prepare_data/generate_labels.py

Reads:
    data/pump_raw_labeled.csv

Output:
    data/pump_normal.csv          - 2,000-row contiguous shot (longest normal run)
    data/pump_not_normal.csv      - 2,000-row contiguous shot (longest not_normal run)
    data/pump_inference.csv       - Full labeled CSV minus the two shot row ranges
    data/pump_quick_test_200.csv  - 200-row contiguous block (from a non-shot normal run)
    data/pump_opt_slice.csv       - Class-balanced slice for the 96-combo optimizer
                                    (2,000 normal + ALL remaining not_normal)

Key changes from earlier random-sample prep:
  * Shots are 2,000 consecutive 1-minute rows from a single contiguous
    class run, preserving the temporal structure the omega model relies
    on. Previously, shots were `class_df.sample(n=2000, random_state=42)`
    rows scattered across the 208,785-row timeline -- non-contiguous,
    out of order, and invalid as time-series n-shot examples.
  * Inference excludes only the two shot row ranges -- two clean
    contiguous "holes" instead of 4,000 random per-row holes punched
    across the timeline.
  * Adds pump_opt_slice.csv (class-balanced contiguous slice) for the
    96-combo grid search. A single-class contiguous quick_test gives
    the optimizer no F1 signal (every config that finds the class scores
    100%); a class-balanced slice does. Mirrors the
    archetypeai/archetypeai-batch-examples-3w@24cae3f opt_slice pattern.

Cadence: rows are 1 minute apart (timestamp is unix epoch seconds).
98.2% normal / 1.8% not_normal across 208,785 total rows.

Requires: pandas
"""

import os
import sys
import time

import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, "data")
INPUT_FILE = os.path.join(DATA_DIR, "pump_raw_labeled.csv")

N_SHOT_PER_CLASS = 1000          # capped by the longest time-contiguous not_normal run (1,052 rows)
QUICK_TEST_SIZE = 200
OPT_SLICE_NORMAL_SIZE = 1000     # match shot size; not_normal in opt_slice = all of 2nd-longest run

CLASS_NAMES = ["normal", "not_normal"]
EXPECTED_DELTA_SEC = 60          # 1-minute cadence in pump_raw_labeled.csv


def find_class_runs(df: pd.DataFrame) -> dict:
    """Return {class_name: [(start_idx, end_idx, length), ...]} sorted by length desc.

    A "run" here is a maximal stretch where the label does NOT change AND the
    timestamp delta to the previous row is exactly EXPECTED_DELTA_SEC. This is
    stricter than label-only contiguity: the pump dataset has 51 timestamp
    jumps ranging from 2 min to 4+ days where the recording paused but the
    label kept its value. Splitting on those jumps too avoids n-shot files
    that look label-clean but have multi-day gaps the encoder would silently
    glue across.
    """
    runs = {c: [] for c in CLASS_NAMES}
    if df.empty:
        return runs
    labels = df["label"].to_numpy()
    timestamps = df["timestamp"].to_numpy()
    n = len(labels)
    current_class = labels[0]
    current_start = 0
    for i in range(1, n):
        delta = timestamps[i] - timestamps[i - 1]
        if labels[i] != current_class or delta != EXPECTED_DELTA_SEC:
            length = i - current_start
            if current_class in runs:
                runs[current_class].append((current_start, i, length))
            current_class = labels[i]
            current_start = i
    # final
    length = n - current_start
    if current_class in runs:
        runs[current_class].append((current_start, n, length))

    for cls in runs:
        runs[cls].sort(key=lambda r: r[2], reverse=True)
    return runs


def write_slice(df: pd.DataFrame, start: int, end: int, path: str) -> int:
    """Write df rows [start, end) without the label column."""
    sub = df.iloc[start:end].drop(columns=["label"])
    sub.to_csv(path, index=False)
    return len(sub)


def main():
    print("=" * 60)
    print(" Generate Contiguous N-Shot, Inference, Quick Test, and Opt-Slice (Pump Sensor)")
    print("=" * 60)
    print()

    if not os.path.exists(INPUT_FILE):
        print(f"  ERROR: {INPUT_FILE} not found.")
        print(f"  Run 'python 1_prepare_data/convert_pump_data.py' first.")
        sys.exit(1)

    # --- Stage 1: load + class runs ------------------------------------------
    print("[1/5] Loading pump_raw_labeled.csv and indexing class runs...")
    t0 = time.time()
    df = pd.read_csv(INPUT_FILE)
    print(f"      Loaded {len(df):,} rows ({time.time() - t0:.1f}s)")

    counts = df["label"].value_counts()
    for label, n in counts.items():
        print(f"      {label}: {n:,} ({100 * n / len(df):.1f}%)")

    runs = find_class_runs(df)
    for cls in CLASS_NAMES:
        top = runs[cls][:3]
        print(f"      {cls}: {len(runs[cls])} runs, top 3 lengths = "
              f"{[r[2] for r in top]}")
    print()

    # Sanity: shot allocation
    if runs["normal"][0][2] < N_SHOT_PER_CLASS:
        print(f"  ERROR: longest normal run is {runs['normal'][0][2]} rows, "
              f"need {N_SHOT_PER_CLASS}")
        sys.exit(1)
    if runs["not_normal"][0][2] < N_SHOT_PER_CLASS:
        print(f"  ERROR: longest not_normal run is {runs['not_normal'][0][2]} rows, "
              f"need {N_SHOT_PER_CLASS}")
        sys.exit(1)

    # --- Stage 2: shots ------------------------------------------------------
    print(f"[2/5] Writing contiguous shots ({N_SHOT_PER_CLASS} rows each)...")
    t0 = time.time()

    normal_shot_run = runs["normal"][0]
    not_normal_shot_run = runs["not_normal"][0]

    shot_ranges = {
        "normal":     (normal_shot_run[0], normal_shot_run[0] + N_SHOT_PER_CLASS),
        "not_normal": (not_normal_shot_run[0], not_normal_shot_run[0] + N_SHOT_PER_CLASS),
    }

    for cls, (s, e) in shot_ranges.items():
        path = os.path.join(DATA_DIR, f"pump_{cls}.csv")
        n = write_slice(df, s, e, path)
        print(f"  pump_{cls}.csv{' ' * (24 - len(cls))} {n:>6} rows  "
              f"src=longest {cls} run (idx [{s},{e}))")
    print(f"  ({time.time() - t0:.1f}s)")
    print()

    # --- Stage 3: inference (full labeled CSV minus shot ranges) -------------
    print("[3/5] Writing pump_inference.csv (full labeled CSV minus shot ranges)...")
    t0 = time.time()

    # Build a boolean mask: True = keep (not in any shot range)
    keep_mask = pd.Series([True] * len(df), index=df.index)
    for cls, (s, e) in shot_ranges.items():
        keep_mask.iloc[s:e] = False
    inference_df = df[keep_mask].drop(columns=["label"])
    inference_path = os.path.join(DATA_DIR, "pump_inference.csv")
    inference_df.to_csv(inference_path, index=False)
    print(f"  pump_inference.csv  {len(inference_df):,} rows  "
          f"(excluded {len(df) - len(inference_df):,} shot rows)  "
          f"{os.path.getsize(inference_path) / 1024 / 1024:.1f} MB  "
          f"({time.time() - t0:.1f}s)")
    print()

    # --- Stage 4: quick test (200 contiguous rows from a non-shot normal run) -
    print(f"[4/5] Writing pump_quick_test_200.csv "
          f"(contiguous {QUICK_TEST_SIZE}-row block from 2nd-longest normal run)...")
    t0 = time.time()

    qt_run = runs["normal"][1]  # 2nd-longest normal run
    qt_start, qt_end = qt_run[0], qt_run[0] + QUICK_TEST_SIZE
    if qt_end > qt_run[1]:
        print(f"  ERROR: 2nd-longest normal run too short for quick test "
              f"({qt_run[2]} < {QUICK_TEST_SIZE})")
        sys.exit(1)
    qt_path = os.path.join(DATA_DIR, "pump_quick_test_200.csv")
    write_slice(df, qt_start, qt_end, qt_path)
    print(f"  pump_quick_test_200.csv  {QUICK_TEST_SIZE} rows  "
          f"(from 2nd-longest normal run, idx [{qt_start},{qt_end}))")
    print(f"  ({time.time() - t0:.1f}s)")
    print()

    # --- Stage 5: optimizer slice (class-balanced) ---------------------------
    print(f"[5/5] Writing pump_opt_slice.csv (class-balanced contiguous slice)...")
    t0 = time.time()

    # Take 2,000 normal rows from a non-shot, non-quick-test normal run.
    # 3rd-longest normal run is comfortably > 2,000 rows.
    opt_normal_run = runs["normal"][2]
    if opt_normal_run[2] < OPT_SLICE_NORMAL_SIZE:
        print(f"  ERROR: 3rd-longest normal run too short for opt slice "
              f"({opt_normal_run[2]} < {OPT_SLICE_NORMAL_SIZE})")
        sys.exit(1)
    opt_normal_start = opt_normal_run[0]
    opt_normal_end = opt_normal_start + OPT_SLICE_NORMAL_SIZE

    # Take ALL of the 2nd-longest not_normal run (the longest is already a shot).
    # Total not_normal is only 3,718 rows; after the 2,000-row shot, the
    # available remaining largest contiguous not_normal block is ~744 rows.
    opt_not_normal_run = runs["not_normal"][1]
    opt_not_normal_start = opt_not_normal_run[0]
    opt_not_normal_end = opt_not_normal_run[1]
    opt_not_normal_n = opt_not_normal_end - opt_not_normal_start

    opt_path = os.path.join(DATA_DIR, "pump_opt_slice.csv")
    opt_normal_part = df.iloc[opt_normal_start:opt_normal_end].drop(columns=["label"])
    opt_not_normal_part = df.iloc[opt_not_normal_start:opt_not_normal_end].drop(columns=["label"])
    pd.concat([opt_normal_part, opt_not_normal_part], ignore_index=False).to_csv(
        opt_path, index=False
    )
    opt_total = OPT_SLICE_NORMAL_SIZE + opt_not_normal_n
    print(f"  pump_opt_slice.csv  {opt_total:,} rows  "
          f"({OPT_SLICE_NORMAL_SIZE} normal from 3rd-longest run, "
          f"{opt_not_normal_n} not_normal from 2nd-longest run)  "
          f"split = {100 * OPT_SLICE_NORMAL_SIZE / opt_total:.0f}/"
          f"{100 * opt_not_normal_n / opt_total:.0f}")
    print(f"  ({time.time() - t0:.1f}s)")
    print()

    # --- Summary -------------------------------------------------------------
    print("=" * 60)
    print(" Summary")
    print("=" * 60)
    print(f"  pump_normal.csv           {N_SHOT_PER_CLASS:>10,} rows  "
          f"(contiguous; longest normal run)")
    print(f"  pump_not_normal.csv       {N_SHOT_PER_CLASS:>10,} rows  "
          f"(contiguous; longest not_normal run)")
    print(f"  pump_inference.csv        {len(inference_df):>10,} rows  "
          f"(full labeled CSV minus shot ranges)")
    print(f"  pump_quick_test_200.csv   {QUICK_TEST_SIZE:>10,} rows  "
          f"(contiguous from 2nd-longest normal run)")
    print(f"  pump_opt_slice.csv        {opt_total:>10,} rows  "
          f"(class-balanced contiguous slice)")
    print()
    print("Done! Next steps:")
    print("  python 2_upload/upload_multipart.py data/pump_inference.csv")


if __name__ == "__main__":
    main()
