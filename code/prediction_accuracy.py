#!/usr/bin/env python3
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SEG_PATH = ROOT / "data" / "processed" / "token_segments.csv"
OUT_TABLE = ROOT / "results" / "table2_prediction.csv"
FIG2 = ROOT / "figures" / "figure2_prediction_accuracy.png"


def entropy(counter):
    t = sum(counter.values())
    if t <= 0:
        return 0.0
    s = 0.0
    for c in counter.values():
        p = c / t
        if p > 0:
            s -= p * math.log2(p)
    return s


def get_font(size):
    for p in ["/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf"]:
        fp = Path(p)
        if fp.exists():
            return ImageFont.truetype(str(fp), size)
    return ImageFont.load_default()


def plot(lines, labels, out_path):
    w, h = 2400, 1600
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    tf, af, ff = get_font(50), get_font(34), get_font(26)
    ml, mr, mt, mb = 220, 100, 140, 220
    pl, pr, pt, pb = ml, w - mr, mt, h - mb
    pw, ph = pr - pl, pb - pt

    d.line([(pl, pt), (pl, pb)], fill="#111", width=4)
    d.line([(pl, pb), (pr, pb)], fill="#111", width=4)
    for i in range(6):
        yv = i / 5
        y = int(pb - yv * ph)
        d.line([(pl, y), (pr, y)], fill="#ddd", width=2)
        d.text((pl - 80, y - 14), f"{yv:.1f}", font=ff, fill="#333")

    colors = ["#2E86AB", "#E67E22", "#27AE60"]
    step = pw / max(len(labels), 1)
    for idx, (name, vals) in enumerate(lines):
        pts = []
        for i, v in enumerate(vals):
            x = pl + i * step + step * 0.5
            y = int(pb - v * ph)
            pts.append((x, y))
        if len(pts) >= 2:
            d.line(pts, fill=colors[idx % len(colors)], width=5)
        for p in pts:
            d.ellipse((p[0]-5, p[1]-5, p[0]+5, p[1]+5), fill=colors[idx % len(colors)])

    for i, lab in enumerate(labels):
        x = pl + i * step + step * 0.35
        d.text((x, pb + 18), lab, font=ff, fill="#222")

    d.text((w/2 - d.textlength("Prediction Accuracy (Top-k)", font=tf)/2, 40), "Prediction Accuracy (Top-k)", font=tf, fill="#111")
    d.text((w/2 - d.textlength("Task", font=af)/2, h-90), "Task", font=af, fill="#111")

    lgx, lgy = pr - 430, pt + 30
    for i, (name, _) in enumerate(lines):
        y = lgy + i * 45
        d.line([(lgx, y+12), (lgx+60, y+12)], fill=colors[i % len(colors)], width=5)
        d.text((lgx + 75, y), name, font=ff, fill="#111")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, dpi=(300, 300))


def main():
    rows = []
    with SEG_PATH.open("r", encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))

    maps = {
        "core_from_prefix": defaultdict(Counter),
        "suffix_from_core": defaultdict(Counter),
        "suffix_from_prefix": defaultdict(Counter),
    }
    for r in rows:
        maps["core_from_prefix"][r["prefix"]][r["core"]] += 1
        maps["suffix_from_core"][r["core"]][r["suffix"]] += 1
        maps["suffix_from_prefix"][r["prefix"]][r["suffix"]] += 1

    out = []
    for task, mp in maps.items():
        top1 = top3 = 0
        ent = 0.0
        for r in rows:
            if task == "core_from_prefix":
                cond, target = r["prefix"], r["core"]
            elif task == "suffix_from_core":
                cond, target = r["core"], r["suffix"]
            else:
                cond, target = r["prefix"], r["suffix"]

            ranked = sorted(mp[cond].items(), key=lambda kv: (-kv[1], kv[0]))
            rank = next((i+1 for i, (v, _) in enumerate(ranked) if v == target), 999999)
            if rank == 1:
                top1 += 1
            if rank <= 3:
                top3 += 1
            ent += entropy(mp[cond])

        n = len(rows)
        out.append((task, top1 / n, top3 / n, ent / n))

    with OUT_TABLE.open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "top1", "top3", "entropy"])
        for row in out:
            w.writerow([row[0], f"{row[1]:.8f}", f"{row[2]:.8f}", f"{row[3]:.8f}"])

    labels = [r[0] for r in out]
    plot([
        ("top1", [r[1] for r in out]),
        ("top3", [r[2] for r in out]),
        ("entropy_scaled", [min(1.0, r[3] / 4.0) for r in out]),
    ], labels, FIG2)


if __name__ == "__main__":
    main()
