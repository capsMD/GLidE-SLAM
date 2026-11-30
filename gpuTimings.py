#!/usr/bin/env python3
# gpuTimings.py
#
# Usage:
#   python3 gpuTimings.py gpuTimings.csv
#   python3 gpuTimings.py            (defaults to ./gpuTimings.csv)

import csv
import os
import sys

def _to_float(s):
    s = str(s).strip()
    if not s:
        raise ValueError("empty")
    # allow comma decimals
    return float(s.replace(",", "."))

def percentile(vals, p):
    if not vals:
        return float("nan")
    v = sorted(vals)
    idx = int(round((p / 100.0) * (len(v) - 1)))
    if idx < 0: idx = 0
    if idx >= len(v): idx = len(v) - 1
    return v[idx]

def stats(vals):
    if not vals:
        return {"n": 0, "mean": float("nan"), "median": float("nan"), "p95": float("nan"),
                "min": float("nan"), "max": float("nan")}
    n = len(vals)
    s = sum(vals)
    return {
        "n": n,
        "mean": s / n,
        "median": percentile(vals, 50),
        "p95": percentile(vals, 95),
        "min": min(vals),
        "max": max(vals),
    }

def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "gpuTimings.csv"
    if not os.path.exists(path):
        print("File not found:", path)
        return 2

    rows = []
    per_kind = {}

    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            print("No header found.")
            return 1

        # Expect: frame,job_kind,ms
        for r in reader:
            try:
                frame = int(str(r.get("frame", "")).strip())
                kind = str(r.get("job_kind", "")).strip().lower()
                ms = _to_float(r.get("ms", ""))
            except Exception:
                continue

            rows.append((frame, kind, ms))
            per_kind.setdefault(kind, []).append(ms)

    # Combined (assumes triples: pyramid, *_cpu, *_gpu in that order)
    comb_track = []
    comb_pre = []
    i = 0
    while i < len(rows):
        frame, kind, ms = rows[i]
        if kind != "pyramid":
            i += 1
            continue
        if i + 2 >= len(rows):
            break
        f1, k1, m1 = rows[i + 1]
        f2, k2, m2 = rows[i + 2]
        if f1 != frame or f2 != frame:
            i += 1
            continue

        # find the *_gpu in the next two rows
        if k1 == "track_gpu" or k2 == "track_gpu":
            gpu_ms = m1 if k1 == "track_gpu" else m2
            comb_track.append(ms + gpu_ms)
        elif k1 == "precompute_gpu" or k2 == "precompute_gpu":
            gpu_ms = m1 if k1 == "precompute_gpu" else m2
            comb_pre.append(ms + gpu_ms)

        i += 3

    # Print
    total = len(rows)
    print("File:", path)
    print("Rows parsed:", total)
    print()

    print("Per-kind stats [ms]")
    print("kind             n       mean     median      p95       min       max")
    print("---------------------------------------------------------------------")
    for kind in sorted(per_kind.keys()):
        r = stats(per_kind[kind])
        print(f"{kind:16s} {r['n']:6d}  {r['mean']:9.3f}  {r['median']:9.3f}  {r['p95']:9.3f}  {r['min']:9.3f}  {r['max']:9.3f}")
    print()

    # Combined totals that you want for the paper
    if comb_track:
        r = stats(comb_track)
        print("Combined: pyramid + track_gpu [ms]")
        print(f"n={r['n']}  mean={r['mean']:.3f}  median={r['median']:.3f}  p95={r['p95']:.3f}")
    if comb_pre:
        r = stats(comb_pre)
        print("Combined: pyramid + precompute_gpu [ms]")
        print(f"n={r['n']}  mean={r['mean']:.3f}  median={r['median']:.3f}  p95={r['p95']:.3f}")

    return 0

if __name__ == "__main__":
    raise SystemExit(main())
