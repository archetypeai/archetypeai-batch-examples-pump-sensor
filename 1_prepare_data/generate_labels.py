#!/usr/bin/env python3
"""
Generate n-shot example files and inference split from pump_raw_labeled.csv.

Usage:
    python 1_prepare_data/generate_labels.py

Reads data/pump_raw_labeled.csv and produces:
    - data/pump_normal.csv       (2000 randomly sampled normal rows, no label)
    - data/pump_not_normal.csv   (2000 randomly sampled not_normal rows, no label)
    - data/pump_inference.csv    (remaining rows, no label)
    - data/pump_quick_test_200.csv (200 contiguous rows, no label)

Random seed: 42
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

SEED = 42
N_SHOT_PER_CLASS = 2000
QUICK_TEST_SIZE = 200

CLASS_NAMES = ["normal", "not_normal"]


def main():
    print("=" * 60)
    print(" Generate N-Shot and Inference Splits (Pump Sensor)")
    print("=" * 60)
    print()

    if not os.path.exists(INPUT_FILE):
        print(f"  ERROR: {INPUT_FILE} not found.")
        print(f"  Run 'python 1_prepare_data/convert_pump_data.py' first.")
        sys.exit(1)

    # --- Step 1: Load data ---------------------------------------------------
    print("[1/4] Loading pump_raw_labeled.csv...")
    t0 = time.time()
    df = pd.read_csv(INPUT_FILE)
    print(f"      Loaded {len(df):,} rows ({time.time() - t0:.1f}s)")

    label_counts = df["label"].value_counts()
    for label, count in label_counts.items():
        print(f"      {label}: {count:,}")
    print()

    # --- Step 2: Sample n-shot files ------------------------------------------
    print(f"[2/4] Sampling {N_SHOT_PER_CLASS} rows per class for n-shot files...")
    nshot_indices = set()

    for class_name in CLASS_NAMES:
        class_df = df[df["label"] == class_name]
        n_sample = min(N_SHOT_PER_CLASS, len(class_df))
        sampled = class_df.sample(n=n_sample, random_state=SEED)
        nshot_indices.update(sampled.index)

        # Write without label column
        out_path = os.path.join(DATA_DIR, f"pump_{class_name}.csv")
        sampled.drop(columns=["label"]).to_csv(out_path, index=False)
        file_size = os.path.getsize(out_path)
        print(f"      pump_{class_name}.csv: {len(sampled):,} rows, {file_size / 1024:.0f} KB")

    print()

    # --- Step 3: Quick test (contiguous block) --------------------------------
    print(f"[3/4] Selecting {QUICK_TEST_SIZE} contiguous rows for quick test...")

    # Pick a contiguous block from the remaining rows (exclude n-shot indices)
    remaining_mask = ~df.index.isin(nshot_indices)
    remaining_indices = df.index[remaining_mask].tolist()

    # Find a contiguous block of QUICK_TEST_SIZE within remaining indices
    block_start = None
    for i in range(len(remaining_indices) - QUICK_TEST_SIZE + 1):
        # Check if indices are contiguous in the original dataframe
        candidate = remaining_indices[i:i + QUICK_TEST_SIZE]
        if candidate[-1] - candidate[0] == QUICK_TEST_SIZE - 1:
            block_start = i
            break

    if block_start is None:
        print("      WARNING: Could not find a perfectly contiguous block, using first available segment")
        block_start = 0

    quick_test_indices = set(remaining_indices[block_start:block_start + QUICK_TEST_SIZE])
    quick_test_df = df.loc[sorted(quick_test_indices)]

    out_path = os.path.join(DATA_DIR, "pump_quick_test_200.csv")
    quick_test_df.drop(columns=["label"]).to_csv(out_path, index=False)
    file_size = os.path.getsize(out_path)

    # Show label distribution in quick test block
    qt_labels = quick_test_df["label"].value_counts()
    print(f"      pump_quick_test_200.csv: {len(quick_test_df)} rows, {file_size / 1024:.0f} KB")
    print(f"      Quick test label distribution:")
    for label, count in qt_labels.items():
        print(f"        {label}: {count}")
    print()

    # --- Step 4: Inference file (remaining rows) ------------------------------
    print("[4/4] Writing inference file (remaining rows)...")
    exclude_indices = nshot_indices | quick_test_indices
    inference_df = df[~df.index.isin(exclude_indices)]

    out_path = os.path.join(DATA_DIR, "pump_inference.csv")
    t0 = time.time()
    inference_df.drop(columns=["label"]).to_csv(out_path, index=False)
    file_size = os.path.getsize(out_path)
    print(f"      pump_inference.csv: {len(inference_df):,} rows, {file_size / 1024 / 1024:.1f} MB ({time.time() - t0:.1f}s)")
    print()

    # Summary
    print("=" * 60)
    print(" Summary")
    print("=" * 60)
    print(f"  pump_normal.csv:          {N_SHOT_PER_CLASS:,} rows (n-shot: normal)")
    print(f"  pump_not_normal.csv:      {N_SHOT_PER_CLASS:,} rows (n-shot: not_normal)")
    print(f"  pump_quick_test_200.csv:  {QUICK_TEST_SIZE} rows (contiguous block)")
    print(f"  pump_inference.csv:       {len(inference_df):,} rows (no labels)")
    print(f"  pump_raw_labeled.csv:     {len(df):,} rows (with labels)")
    print("=" * 60)


if __name__ == "__main__":
    main()
