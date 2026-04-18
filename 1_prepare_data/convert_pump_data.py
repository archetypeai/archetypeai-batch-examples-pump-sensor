#!/usr/bin/env python3
"""
Convert Kaggle pump sensor CSV to labeled format for Archetype AI batch processing.

Usage:
    python 1_prepare_data/convert_pump_data.py

Reads data/sensor.csv, selects all 52 sensor columns (sensor_00 through sensor_51),
drops rows with any NaN in sensor columns, converts timestamps to Unix epoch,
and maps machine_status to binary labels: normal / not_normal.

Output: data/pump_raw_labeled.csv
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
INPUT_FILE = os.path.join(DATA_DIR, "sensor.csv")
OUTPUT_FILE = os.path.join(DATA_DIR, "pump_raw_labeled.csv")

# All 52 sensor columns
SENSOR_COLUMNS = [f"sensor_{i:02d}" for i in range(52)]

# Label mapping: NORMAL -> normal, RECOVERING/BROKEN -> not_normal
LABEL_MAP = {
    "NORMAL": "normal",
    "RECOVERING": "not_normal",
    "BROKEN": "not_normal",
}


def main():
    print("=" * 60)
    print(" Convert Pump Sensor Data")
    print("=" * 60)
    print()

    if not os.path.exists(INPUT_FILE):
        print(f"  ERROR: {INPUT_FILE} not found.")
        print(f"  Download from Kaggle: https://www.kaggle.com/datasets/nphantawee/pump-sensor-data")
        sys.exit(1)

    # --- Step 1: Load data ---------------------------------------------------
    print("[1/4] Loading sensor.csv...")
    t0 = time.time()
    df = pd.read_csv(INPUT_FILE)
    print(f"      Loaded {len(df):,} rows x {len(df.columns)} columns ({time.time() - t0:.1f}s)")
    print()

    # --- Step 2: Check sensor coverage ---------------------------------------
    print("[2/4] Checking sensor column coverage...")
    total_rows = len(df)
    selected = []
    dropped = []

    for col in SENSOR_COLUMNS:
        if col not in df.columns:
            dropped.append((col, "missing from CSV"))
            continue
        non_null = df[col].notna().sum()
        coverage = non_null / total_rows * 100
        if coverage > 95:
            selected.append(col)
            print(f"      {col}: {coverage:6.2f}% coverage -> SELECTED")
        else:
            dropped.append((col, f"{coverage:.2f}% coverage"))
            print(f"      {col}: {coverage:6.2f}% coverage -> DROPPED")

    print()
    print(f"      Selected: {len(selected)} sensors")
    print(f"      Dropped:  {len(dropped)} sensors")
    if dropped:
        for col, reason in dropped:
            print(f"        - {col}: {reason}")
    print()

    # --- Step 3: Convert timestamps and labels --------------------------------
    print("[3/4] Converting timestamps and labels...")

    # Convert timestamp to Unix epoch
    df["timestamp"] = pd.to_datetime(df["timestamp"]).astype("int64") // 10**9

    # Map labels
    df["label"] = df["machine_status"].map(LABEL_MAP)
    unmapped = df["label"].isna().sum()
    if unmapped > 0:
        print(f"      WARNING: {unmapped:,} rows with unmapped machine_status (will be dropped)")
        unknown_statuses = df.loc[df["label"].isna(), "machine_status"].unique()
        print(f"      Unknown statuses: {unknown_statuses}")

    # Drop rows with unmapped labels
    df = df.dropna(subset=["label"])

    # Label distribution
    print(f"      Label distribution:")
    for label, count in df["label"].value_counts().items():
        print(f"        {label}: {count:,}")
    print()

    # --- Step 4: Drop NaN rows and write output -------------------------------
    print("[4/4] Dropping rows with NaN in selected sensor columns...")
    before = len(df)
    df = df.dropna(subset=selected)
    after = len(df)
    print(f"      Before: {before:,} rows")
    print(f"      After:  {after:,} rows")
    print(f"      Dropped: {before - after:,} rows with NaN")
    print()

    # Select output columns: timestamp + selected sensors + label
    output_cols = ["timestamp"] + selected + ["label"]
    df_out = df[output_cols]

    print(f"      Writing {OUTPUT_FILE}...")
    t0 = time.time()
    df_out.to_csv(OUTPUT_FILE, index=False)
    file_size = os.path.getsize(OUTPUT_FILE)
    print(f"      Done! {len(df_out):,} rows, {file_size / 1024 / 1024:.1f} MB ({time.time() - t0:.1f}s)")

    print()
    print("=" * 60)
    print(f" Output: {OUTPUT_FILE}")
    print(f" Rows:   {len(df_out):,}")
    print(f" Cols:   {', '.join(output_cols[:5])}... + label ({len(output_cols)} total)")
    print("=" * 60)


if __name__ == "__main__":
    main()
