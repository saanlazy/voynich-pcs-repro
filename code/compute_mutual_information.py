#!/usr/bin/env python3
import csv
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEG_PATH = ROOT / "data" / "processed" / "token_segments.csv"
OUT_PATH = ROOT / "results" / "table1_entropy.csv"


def mi(pairs):
    x = Counter(a for a, _ in pairs)
    y = Counter(b for _, b in pairs)
    xy = Counter(pairs)
    n = len(pairs)
    out = 0.0
    for (a, b), c in xy.items():
        pxy = c / n
        px = x[a] / n
        py = y[b] / n
        out += pxy * math.log2(pxy / (px * py))
    return out


def load_rows():
    rows = []
    with SEG_PATH.open("r", encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def main():
    rows = load_rows()
    mi_pc = mi([(r["prefix"], r["core"]) for r in rows])
    mi_cs = mi([(r["core"], r["suffix"]) for r in rows])
    mi_ps = mi([(r["prefix"], r["suffix"]) for r in rows])

    existing = {}
    if OUT_PATH.exists():
        with OUT_PATH.open("r", encoding="utf8", newline="") as f:
            for r in csv.DictReader(f):
                existing[r["metric"]] = r["value"]

    existing["MI_prefix_core"] = f"{mi_pc:.8f}"
    existing["MI_core_suffix"] = f"{mi_cs:.8f}"
    existing["MI_prefix_suffix"] = f"{mi_ps:.8f}"

    with OUT_PATH.open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        for k, v in existing.items():
            w.writerow([k, v])


if __name__ == "__main__":
    main()
