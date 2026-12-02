#!/usr/bin/env python3
"""
Score a Machine State job's predictions against the pump labels.

    python 5_evaluate/evaluate_results.py                          # quick test, head
    python 5_evaluate/evaluate_results.py --input validation       # validation segments
    python 5_evaluate/evaluate_results.py --input test             # the whole recording, test segments scored
    python 5_evaluate/evaluate_results.py --tag s1 [--input ...]   # the head saved with --tag s1
    python 5_evaluate/evaluate_results.py --knn                    # the KNN baseline run
    python 5_evaluate/evaluate_results.py --compare [--input ...]  # head vs KNN side by side
    python 5_evaluate/evaluate_results.py --job job_... [--input ...]

The output has one `timestamp,Prediction` row per window, where timestamp is the
window's first row. Window k covers input rows [k*step, k*step + window), so each
prediction is matched to its rows by position, and the timestamp is checked.

Ground truth is data/pump_<input>_truth.csv: one row per piece of the input (one label
within one segment: first row, row count, first timestamp, label, role). A window is
scored only if it lies inside one piece whose role matches the input: validation
pieces in the validation file, test pieces in the quick test and the whole-recording
file, so the whole recording is scored on the test segments only. Failure k is the not_normal piece of segment k; the script reports recall
per failure and the false-alarm rate on normal rows.
"""

import argparse
import bisect
import csv
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import atai  # noqa: E402

INPUTS = {"quick": "pump_quick_test.csv", "validation": "pump_validation.csv", "test": "pump_test.csv"}
SCORED_ROLE = {"quick": "test", "validation": "validation", "test": "test"}  # what each input scores
SAMPLE_SECONDS = 60


def pieces(run: str) -> list:
    with open(atai.DATA_DIR / INPUTS[run].replace(".csv", "_truth.csv")) as f:
        return [{"segment": int(r["segment"]), "first": int(r["first_row"]), "rows": int(r["rows"]),
                 "ts": int(r["first_timestamp"]), "label": r["label"], "role": r["role"]}
                for r in csv.DictReader(f)]


def predictions(job_id: str):
    """(timestamp, prediction) for every window, in output order.

    A long output repeats its header row about every 475K rows (once per chunk the
    platform appends, PLDEV-2973), so header rows inside the data are skipped."""
    for o in atai.list_all(f"/batch/jobs/{job_id}/outputs"):
        for r in csv.DictReader(io.StringIO(atai.fetch_ref(o["data"]["ref"]))):
            if r["Prediction"] == "Prediction":
                continue
            yield int(float(r.get("timestamp") or r.get(atai.TIMESTAMP))), r["Prediction"]


def evaluate(job_id: str, run: str, step: int, window: int) -> dict:
    ps = pieces(run)
    firsts = [p["first"] for p in ps]
    total_rows = ps[-1]["first"] + ps[-1]["rows"]
    cm = {a: {p: 0 for p in atai.CLASSES} for a in atai.CLASSES}
    failures: dict = {}
    n = crossing = not_held_out = mismatched = 0
    first_bad = None
    for k, (ts, pred) in enumerate(predictions(job_id)):
        n += 1
        start = k * step
        p = ps[bisect.bisect_right(firsts, start) - 1]
        if start + window > total_rows or ts != p["ts"] + (start - p["first"]) * SAMPLE_SECONDS:
            mismatched += 1
            first_bad = first_bad or (k, ts)
            continue
        if start + window > p["first"] + p["rows"]:
            crossing += 1
            continue
        if p["role"] != SCORED_ROLE[run]:
            not_held_out += 1
            continue
        cm[p["label"]][pred] += 1
        if p["label"] == "not_normal":
            hit, cnt = failures.get(p["segment"], (0, 0))
            failures[p["segment"]] = (hit + (pred == "not_normal"), cnt + 1)
    expected = (total_rows - window) // step + 1
    if n != expected:
        print(f"  [warn] {n:,} predictions, expected {expected:,} for {total_rows:,} rows at window {window}, step {step}")
    if mismatched:
        sys.exit(f"{mismatched:,} of {n:,} predictions don't line up with their input rows "
                 f"(window {window}, step {step}). First (window, timestamp): {first_bad}.")
    unscored = [p["segment"] for p in ps if p["label"] == "not_normal" and p["role"] == SCORED_ROLE[run]
                and p["segment"] not in failures]
    return {"cm": cm, "windows": n, "crossing": crossing, "not_held_out": not_held_out,
            "failures": failures, "unscored": unscored}


def report(label: str, res: dict, window: int) -> None:
    cm = res["cm"]
    total = sum(sum(r.values()) for r in cm.values())
    correct = sum(cm[c][c] for c in atai.CLASSES)
    print(f"\n{label}: {res['windows']:,} windows, {total:,} scored "
          f"({res['crossing']:,} span a label change or segment boundary"
          + (f", {res['not_held_out']:,} in head or validation segments, not scored" if res["not_held_out"] else "") + ")")
    if not total:
        return
    print(f"  accuracy {correct / total:.1%}")
    print("  " + "actual / predicted".ljust(20) + "".join(f"{c:>14}" for c in atai.CLASSES))
    for a in atai.CLASSES:
        print(f"  {a:<20}" + "".join(f"{cm[a][p]:>14,}" for p in atai.CLASSES))
    f1s = []
    for c in atai.CLASSES:
        tp = cm[c][c]
        fp = sum(cm[o][c] for o in atai.CLASSES if o != c)
        fn = sum(cm[c][o] for o in atai.CLASSES if o != c)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
        print(f"  {c:<14} precision {p:6.1%}  recall {r:6.1%}  F1 {f1s[-1]:.3f}")
    print(f"  macro-F1 {sum(f1s) / len(f1s):.3f}")
    normal = sum(cm["normal"].values())
    if normal:
        print(f"  false alarms: {cm['normal']['not_normal'] / normal:.2%} of normal windows")
    if res["failures"]:
        print("  recall by failure: " + "  ".join(f"{s}:{h / c:.0%} ({c:,})" for s, (h, c) in sorted(res["failures"].items())))
    for s in res["unscored"]:
        print(f"  failure {s} is shorter than the {window}-row window: no window lies inside it")


def main() -> None:
    ap = argparse.ArgumentParser(description="Score Machine State predictions against the pump labels.")
    ap.add_argument("--input", choices=INPUTS, default="quick", help="which file to score (default: quick)")
    ap.add_argument("--knn", action="store_true", help="the KNN baseline run (default: head)")
    ap.add_argument("--tag", default="", help="the head saved by 3_fine_tune --tag NAME")
    ap.add_argument("--compare", action="store_true", help="score the head and KNN runs side by side")
    ap.add_argument("--job", help="score this job id instead of the saved one")
    ap.add_argument("--window", type=int, help="the job's window (default: the saved one)")
    ap.add_argument("--step", type=int, help="the job's step (default: the saved one)")
    args = ap.parse_args()

    run, suffix = args.input, f"_{args.tag}" if args.tag else ""
    head = "head" + suffix
    classifiers = [head, "knn"] if args.compare else ["knn" if args.knn else head]
    for c in classifiers:
        job_id = args.job or atai.read_state(f"{run}_{c}_job_id.txt")
        if not job_id:
            sys.exit(f"No saved {run} {c} job. Run 4_batch_job/create_machine_state_job.py --input {run}"
                     f"{' --knn' if c == 'knn' else ' --tag ' + args.tag if args.tag else ''} first.")
        step = args.step or int(atai.read_state(f"{run}_{c}_step.txt") or 1)
        window = args.window or (int(atai.read_state(f"finetune_window{suffix}.txt") or atai.WINDOW)
                                 if c == head else atai.WINDOW)
        report(f"{'Fine-tuned head' if c == head else 'KNN baseline'} ({run}, {job_id})",
               evaluate(job_id, run, step, window), window)


if __name__ == "__main__":
    main()
