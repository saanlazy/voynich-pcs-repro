#!/usr/bin/env python3
import csv
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SEG_PATH = ROOT / "data" / "processed" / "token_segments.csv"
OUT_TABLE = ROOT / "results" / "table3_structure_break.csv"
FIG3 = ROOT / "figures" / "figure3_structure_break.png"


def get_font(size):
    for p in ["/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf"]:
        fp = Path(p)
        if fp.exists():
            from PIL import ImageFont
            return ImageFont.truetype(str(fp), size)
    from PIL import ImageFont
    return ImageFont.load_default()


def entropy_from_candidates(freqs):
    total = sum(freqs)
    if total == 0:
        return 0.0
    h = 0.0
    for f in freqs:
        p = f / total
        if p > 0:
            h -= p * math.log2(p)
    return h


def predict_metrics(tokens):
    freq = Counter(tokens)
    by_len = defaultdict(lambda: {"n": 0, "e": 0.0, "a": 0})
    uniq = list(freq.keys())

    for t in tokens:
        for l in range(1, len(t)+1):
            p = t[:l]
            cands = [u for u in uniq if u.startswith(p)]
            cand_freqs = [freq[c] for c in cands]
            e = entropy_from_candidates(cand_freqs)
            by_len[l]["n"] += 1
            by_len[l]["e"] += e
            if len(cands) > 1:
                by_len[l]["a"] += 1

    lengths = sorted(by_len.keys())
    ent = [by_len[l]["e"] / by_len[l]["n"] for l in lengths]
    amb = [by_len[l]["a"] / by_len[l]["n"] for l in lengths]
    return lengths, ent, amb


def l2(a, b):
    n = max(len(a), len(b))
    s = 0.0
    for i in range(n):
        av = a[i] if i < len(a) else 0.0
        bv = b[i] if i < len(b) else 0.0
        s += (av - bv) ** 2
    return s ** 0.5


def plot(rows, out_path):
    w, h = 2400, 1600
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    tf, ff = get_font(48), get_font(28)
    ml, mr, mt, mb = 220, 120, 140, 220
    pl, pr, pt, pb = ml, w - mr, mt, h - mb
    pw, ph = pr - pl, pb - pt

    vals = [r[1] for r in rows] + [r[2] for r in rows]
    vmax = max(vals) * 1.2 if vals else 1.0

    d.line([(pl, pt), (pl, pb)], fill="#111", width=4)
    d.line([(pl, pb), (pr, pb)], fill="#111", width=4)

    for i in range(6):
        yv = vmax * i / 5
        y = int(pb - (yv / vmax) * ph)
        d.line([(pl, y), (pr, y)], fill="#ddd", width=2)
        d.text((pl - 130, y - 14), f"{yv:.2f}", font=ff, fill="#333")

    step = pw / max(len(rows), 1)
    bw = step * 0.28
    for i, (name, e, a) in enumerate(rows):
        x = pl + i * step + step * 0.2
        e_h = int((e / vmax) * ph)
        a_h = int((a / vmax) * ph)
        d.rectangle((x, pb - e_h, x + bw, pb), fill="#2E86AB")
        d.rectangle((x + bw + 12, pb - a_h, x + 2*bw + 12, pb), fill="#E67E22")
        d.text((x, pb + 18), name, font=ff, fill="#222")

    d.text((w/2 - d.textlength("Structure Break Tests (L2 Distance)", font=tf)/2, 40), "Structure Break Tests (L2 Distance)", font=tf, fill="#111")
    d.text((pr - 280, pt + 20), "blue: entropy", font=ff, fill="#2E86AB")
    d.text((pr - 280, pt + 55), "orange: ambiguity", font=ff, fill="#E67E22")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, dpi=(300, 300))


def main():
    random.seed(42)
    rows = []
    with SEG_PATH.open("r", encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))

    base_tokens = [r["prefix"] + r["core"] + r["suffix"] for r in rows]
    lengths, base_e, base_a = predict_metrics(base_tokens)

    cores = [r["core"] for r in rows]
    suffixes = [r["suffix"] for r in rows]
    prefixes = [r["prefix"] for r in rows]

    random.shuffle(cores)
    random.shuffle(suffixes)
    random.shuffle(prefixes)

    break_sets = {
        "shuffle_cores": [rows[i]["prefix"] + cores[i] + rows[i]["suffix"] for i in range(len(rows))],
        "shuffle_suffixes": [rows[i]["prefix"] + rows[i]["core"] + suffixes[i] for i in range(len(rows))],
        "shuffle_prefixes": [prefixes[i] + rows[i]["core"] + rows[i]["suffix"] for i in range(len(rows))],
    }

    result_rows = []
    for name, tokens in break_sets.items():
        _, e, a = predict_metrics(tokens)
        result_rows.append((name, l2(base_e, e), l2(base_a, a)))

    with OUT_TABLE.open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "entropy_L2", "ambiguity_L2"])
        for r in result_rows:
            w.writerow([r[0], f"{r[1]:.8f}", f"{r[2]:.8f}"])

    plot(result_rows, FIG3)


if __name__ == "__main__":
    main()
