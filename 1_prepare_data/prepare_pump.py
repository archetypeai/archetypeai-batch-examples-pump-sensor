#!/usr/bin/env python3
"""
Turn the Kaggle pump sensor CSV into the files this example uploads.

Usage:
    python 1_prepare_data/prepare_pump.py [--input data/sensor.csv]

One pump, 2018-04-01 to 2018-08-31, one row per minute (220,320 rows), 7 failures.
A failure is one BROKEN row followed by RECOVERING rows; both are `not_normal`, the
rest `normal`. Segment k is failure k plus the normal stretch before it; segment 8 is
the normal tail after the last failure. Segments are split by role, so the test
failures are ones the head never sees:

    head          segments 1, 5        head training (normal: one file per day)
                  segment 3            head validation (the fine-tune's own checkpoint choice)
    validation    segments 3, 7        choosing the head and window
    test          segments 2, 4, 6, 8  scored once, inside the whole-recording file

Channels: sensor_15 is empty; sensor_50 (missing from Jul 9) and sensor_51 (11 days in
June) are dropped. That leaves 49. Other gaps, mostly where a sensor drops out during
a failure, are filled with the last reading.

Writes (z-scored with the normal rows of the head-training segments):
    data/head/pump_head_{train,val}_normal_s<segment>_d<day>.csv
    data/head/pump_head_{train,val}_not_normal_f<failure>.csv
    data/pump_normal.csv, data/pump_not_normal.csv    n-shot files
    data/pump_{quick_test,validation,test}.csv        what the batch jobs classify
    data/pump_{quick_test,validation,test}_truth.csv  one row per piece (one label
        within one segment): segment, first row, rows, first timestamp, label, role
    data/pump_zscore_stats.json

Timestamps are seconds since 2018-04-01 00:00.
"""

import argparse
import csv
import json
import math
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import atai  # noqa: E402

DROPPED = ("sensor_15", "sensor_50", "sensor_51")
SAMPLE_SECONDS = 60
ROLES = {1: "head", 5: "head", 3: "validation", 7: "validation", 2: "test", 4: "test", 6: "test", 8: "test"}
HEAD_VAL_SEGMENTS = (3,)
DAY = 1440
NSHOT_ROWS = 1000
QUICK_SEGMENT, QUICK_NORMAL_ROWS = 4, 500


def load(path: str):
    with open(path) as f:
        r = csv.reader(f)
        header = next(r)
        cols = [header.index(c) for c in atai.CHANNELS]
        ts_col, lab_col = header.index("timestamp"), header.index("machine_status")
        times, values, labels = [], [], []
        for row in r:
            times.append(datetime.fromisoformat(row[ts_col]))
            values.append([float(row[c]) if row[c] else None for c in cols])
            labels.append("normal" if row[lab_col] == "NORMAL" else "not_normal")
    for k in range(1, len(times)):
        if (times[k] - times[k - 1]).total_seconds() != SAMPLE_SECONDS:
            sys.exit(f"{path}: rows {k - 1} and {k} are not one minute apart")
    filled = 0
    for c in range(len(atai.CHANNELS)):
        last = next(v[c] for v in values if v[c] is not None)  # leading gaps take the first reading
        for v in values:
            if v[c] is None:
                v[c] = last
                filled += 1
            last = v[c]
    t0 = times[0]
    seconds = [int((t - t0).total_seconds()) for t in times]
    print(f"  {len(values):,} rows, {len(atai.CHANNELS)} channels, {filled:,} missing values filled forward")
    return seconds, values, labels


def segments(labels: list) -> list:
    """[(segment, first row, end row exclusive)], segment k ending with failure k, then the tail."""
    out, start, k = [], 0, 0
    while k < len(labels):
        if labels[k] == "not_normal" and (k + 1 == len(labels) or labels[k + 1] == "normal"):
            out.append((len(out) + 1, start, k + 1))
            start = k + 1
        k += 1
    if start < len(labels):
        out.append((len(out) + 1, start, len(labels)))
    return out


def pieces(labels: list, a: int, b: int) -> list:
    """[(first row, end row, label)] of the runs of one label in rows [a, b)."""
    out = []
    for k in range(a, b):
        if out and out[-1][2] == labels[k]:
            out[-1][1] = k + 1
        else:
            out.append([k, k + 1, labels[k]])
    return out


class Writer:
    """A z-scored CSV of timestamp + channels; optionally a truth CSV of its pieces."""

    def __init__(self, path, means, stds, truth=False):
        self.means, self.stds, self.rows, self.path = means, stds, 0, path
        self.f = open(path, "w")
        self.f.write(",".join([atai.TIMESTAMP] + atai.CHANNELS) + "\n")
        self.t = None
        if truth:
            self.t = open(path.replace(".csv", "_truth.csv"), "w")
            self.t.write("segment,first_row,rows,first_timestamp,label,role\n")

    def write(self, seconds, values, a, b, segment=None, lab=None, role=None):
        if self.t:
            self.t.write(f"{segment},{self.rows},{b - a},{seconds[a]},{lab},{role}\n")
        for k in range(a, b):
            z = ",".join(f"{(x - m) / sd:.5f}" for x, m, sd in zip(values[k], self.means, self.stds))
            self.f.write(f"{seconds[k]},{z}\n")
        self.rows += b - a

    def close(self, quiet=False):
        self.f.close()
        if self.t:
            self.t.close()
        if not quiet:
            print(f"  {os.path.relpath(self.path)}: {self.rows:,} rows")


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare the pump sensor files for upload.")
    ap.add_argument("--input", default=str(atai.DATA_DIR / "sensor.csv"), help="the Kaggle sensor.csv")
    args = ap.parse_args()
    if not os.path.exists(args.input):
        sys.exit(f"Missing {args.input}. Download sensor.csv from Kaggle first (see README).")

    print("Reading")
    seconds, values, labels = load(args.input)
    segs = segments(labels)
    if len(segs) != len(ROLES):
        sys.exit(f"Found {len(segs)} segments, expected {len(ROLES)} (7 failures and the normal tail)")
    for seg, a, b in segs:
        n_bad = sum(1 for k in range(a, b) if labels[k] == "not_normal")
        print(f"  segment {seg} ({ROLES[seg]}): {b - a - n_bad:,} normal, {n_bad:,} not_normal rows")

    rows = [k for seg, a, b in segs if ROLES[seg] == "head" for k in range(a, b) if labels[k] == "normal"]
    means = [sum(values[k][c] for k in rows) / len(rows) for c in range(len(atai.CHANNELS))]
    stds = [math.sqrt(sum((values[k][c] - m) ** 2 for k in rows) / len(rows)) for c, m in enumerate(means)]
    flat = [ch for ch, sd in zip(atai.CHANNELS, stds) if sd < 1e-9]
    if flat:
        sys.exit(f"Channels with no variation in the head-training normal rows: {flat}")
    with open(atai.DATA_DIR / "pump_zscore_stats.json", "w") as f:
        json.dump({"source": "normal rows of the head-training segments", "n_rows": len(rows),
                   "dropped": list(DROPPED), "channels": atai.CHANNELS, "mean": means, "std": stds}, f, indent=1)
    print(f"Z-score stats from {len(rows):,} rows")

    print("Head files")
    atai.HEAD_DIR.mkdir(parents=True, exist_ok=True)
    for old in atai.HEAD_DIR.glob("pump_head_*.csv"):
        old.unlink()
    counts: dict = {}
    for seg, a, b in segs:
        split = "train" if ROLES[seg] == "head" else "val" if seg in HEAD_VAL_SEGMENTS else None
        if not split:
            continue
        for pa, pb, lab in pieces(labels, a, b):
            if lab == "normal":
                parts = [(d, pa + d * DAY, min(pa + (d + 1) * DAY, pb)) for d in range(math.ceil((pb - pa) / DAY))]
                names = [(f"normal_s{seg}_d{d + 1:02d}", x, y) for d, x, y in parts if y - x >= 2 * atai.WINDOW]
            else:
                names = [(f"not_normal_f{seg}", pa, pb)]
            for name, x, y in names:
                w = Writer(str(atai.HEAD_DIR / f"pump_head_{split}_{name}.csv"), means, stds)
                w.write(seconds, values, x, y)
                w.close(quiet=True)
                counts[(split, lab)] = counts.get((split, lab), 0) + (y - x)
    for split in ("train", "val"):
        print(f"  {split}: " + ", ".join(f"{counts.get((split, c), 0):,} {c}" for c in atai.CLASSES) + " rows")

    print("N-shot files")
    seg_of = {s: (a, b) for s, a, b in segs}
    head_pieces = [p for s, a, b in segs if ROLES[s] == "head" for p in pieces(labels, a, b)]
    for cls in atai.CLASSES:
        pa, pb, _ = max((p for p in head_pieces if p[2] == cls), key=lambda p: p[1] - p[0])
        mid = (pa + pb - NSHOT_ROWS) // 2  # the middle of the longest head piece of the class
        w = Writer(str(atai.DATA_DIR / atai.NSHOT_FILES[cls]), means, stds)
        w.write(seconds, values, mid, mid + NSHOT_ROWS)
        w.close()

    print("Files to classify")
    val = Writer(str(atai.DATA_DIR / "pump_validation.csv"), means, stds, truth=True)
    test = Writer(str(atai.DATA_DIR / "pump_test.csv"), means, stds, truth=True)
    for seg, a, b in segs:
        for pa, pb, lab in pieces(labels, a, b):
            test.write(seconds, values, pa, pb, seg, lab, ROLES[seg])
            if ROLES[seg] == "validation":
                val.write(seconds, values, pa, pb, seg, lab, "validation")
    quick = Writer(str(atai.DATA_DIR / "pump_quick_test.csv"), means, stds, truth=True)
    a, b = seg_of[QUICK_SEGMENT]
    normal, failure = pieces(labels, a, b)
    quick.write(seconds, values, normal[1] - QUICK_NORMAL_ROWS, normal[1], QUICK_SEGMENT, "normal", "test")
    quick.write(seconds, values, failure[0], failure[1], QUICK_SEGMENT, "not_normal", "test")
    for w in (val, quick, test):
        w.close()


if __name__ == "__main__":
    main()
