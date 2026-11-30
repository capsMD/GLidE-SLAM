#!/usr/bin/env python3
# count_track_types.py
#
# Counts % of frames tracked Direct (0) vs Indirect (1) from a CSV/TSV/whitespace file.
# Saves the report to a .txt file (default: <input_basename>_direct_indirect.txt)

import argparse
import csv
import os
import re
import sys
from collections import Counter

DIRECT_KEYS = {"0", "direct", "d"}
INDIRECT_KEYS = {"1", "indirect", "i"}

def is_number(s: str) -> bool:
    try:
        float(s)
        return True
    except Exception:
        return False

def sniff_dialect(sample: str):
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t ")
    except Exception:
        class D(csv.Dialect):
            delimiter = ","
            quotechar = '"'
            doublequote = True
            skipinitialspace = True
            lineterminator = "\n"
            quoting = csv.QUOTE_MINIMAL
        return D()

def looks_like_header(row):
    nonnum = 0
    for c in row:
        c = c.strip()
        if c == "":
            continue
        if not is_number(c):
            nonnum += 1
    return nonnum > 0

def norm_col(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.strip().lower())

def auto_pick_col(cols, candidates):
    cols_norm = [norm_col(c) for c in cols]
    for cand in candidates:
        cand_n = norm_col(cand)
        for i, cn in enumerate(cols_norm):
            if cn == cand_n:
                return i
    return None

def auto_pick_track_type_col(cols):
    idx = auto_pick_col(cols, ["track_type", "tracktype", "track", "type", "trackingtype"])
    if idx is not None:
        return idx
    return None

def auto_pick_frame_col(cols):
    return auto_pick_col(cols, ["frame_id", "frameid", "frame", "id", "frameidx", "frameindex"])

def parse_track_type(val: str):
    v = val.strip().lower()
    if v in DIRECT_KEYS:
        return 0
    if v in INDIRECT_KEYS:
        return 1
    if is_number(v):
        iv = int(float(v))
        if iv == 0:
            return 0
        if iv == 1:
            return 1
    return None

def default_out_path(in_path: str) -> str:
    base = os.path.basename(in_path)
    stem = os.path.splitext(base)[0]
    return stem + "_direct_indirect.txt"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", help="Path to data file (csv/tsv/whitespace).")
    ap.add_argument("--type-col", default="", help="Track type column name (e.g., track_type). If empty, auto-detect.")
    ap.add_argument("--frame-col", default="", help="Frame id column name (e.g., frame_id). If empty, auto-detect; else count rows.")
    ap.add_argument("--out", default="", help="Output txt file. Default: <input_basename>_direct_indirect.txt")
    args = ap.parse_args()

    if not os.path.isfile(args.file):
        print(f"[ERROR] file not found: {args.file}", file=sys.stderr)
        return 2

    out_path = args.out.strip() if args.out.strip() else default_out_path(args.file)

    with open(args.file, "r", newline="") as f:
        sample = f.read(4096)
        f.seek(0)
        dialect = sniff_dialect(sample)
        reader = csv.reader(f, dialect)

        first = next(reader, None)
        if first is None:
            print("[ERROR] empty file", file=sys.stderr)
            return 2

        has_header = looks_like_header(first)

        if has_header:
            cols = first
        else:
            cols = [f"col{i}" for i in range(len(first))]

        if args.type_col:
            type_idx = auto_pick_col(cols, [args.type_col])
        else:
            type_idx = auto_pick_track_type_col(cols)

        if args.frame_col:
            frame_idx = auto_pick_col(cols, [args.frame_col])
        else:
            frame_idx = auto_pick_frame_col(cols)

        # iterate rows
        if has_header:
            rows_iter = reader
        else:
            def chain_first_then_rest():
                yield first
                for r in reader:
                    yield r
            rows_iter = chain_first_then_rest()

        # If track type col still unknown, infer by scanning for a 0/1-only column
        if type_idx is None:
            buffered = []
            N = 500
            for i, r in enumerate(rows_iter):
                buffered.append(r)
                if i + 1 >= N:
                    break

            def col_ok(j):
                ok = 0
                bad = 0
                for rr in buffered:
                    if j >= len(rr):
                        continue
                    t = parse_track_type(rr[j])
                    if t is None:
                        bad += 1
                    else:
                        ok += 1
                return ok > 0 and bad == 0

            for j in range(len(cols)):
                if col_ok(j):
                    type_idx = j
                    break

            def chain():
                for rr in buffered:
                    yield rr
                for rr in rows_iter:
                    yield rr
            rows_iter = chain()

        if type_idx is None:
            print("[ERROR] could not find track type column. Use --type-col <name>.", file=sys.stderr)
            return 2

        per_frame = {}
        counts = Counter()
        unknown = 0

        for r in rows_iter:
            if type_idx >= len(r):
                continue
            tt = parse_track_type(r[type_idx])
            if tt is None:
                unknown += 1
                continue

            if frame_idx is not None and frame_idx < len(r):
                fid = r[frame_idx].strip()
                if fid == "":
                    counts[tt] += 1
                else:
                    per_frame[fid] = tt  # keep last
            else:
                counts[tt] += 1

        if per_frame:
            counts = Counter(per_frame.values())

        total = counts[0] + counts[1]
        if total == 0:
            print("[ERROR] no valid Direct/Indirect entries found.", file=sys.stderr)
            return 2

        def pct(x):
            return 100.0 * float(x) / float(total)

        mode = "unique frames" if per_frame else "rows"
        type_name = cols[type_idx] if has_header else f"col{type_idx}"
        frame_name = None
        if frame_idx is not None:
            frame_name = cols[frame_idx] if has_header else f"col{frame_idx}"

        report = []
        report.append(f"file: {args.file}")
        report.append(f"counting: {mode}")
        report.append(f"type_col: {type_name} (Direct=0, Indirect=1)")
        if frame_name:
            report.append(f"frame_col: {frame_name}")
        report.append("")
        report.append(f"Direct   : {counts[0]} ({pct(counts[0]):.2f}%)")
        report.append(f"Indirect : {counts[1]} ({pct(counts[1]):.2f}%)")
        if unknown:
            report.append(f"Unknown  : {unknown} (ignored)")

        text = "\n".join(report) + "\n"

        # print + save
        print(text, end="")
        with open(out_path, "w", newline="") as out:
            out.write(text)

        print(f"[saved] {out_path}")

    return 0

if __name__ == "__main__":
    raise SystemExit(main())
