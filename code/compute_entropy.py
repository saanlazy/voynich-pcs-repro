#!/usr/bin/env python3
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SEG_PATH = ROOT / "data" / "processed" / "token_segments.csv"
OUT_TABLE = ROOT / "results" / "table1_entropy.csv"
FIG1 = ROOT / "figures" / "figure1_conditional_entropy.png"
FIG4 = ROOT / "figures" / "figure4_component_entropy.png"


def entropy(counter):
    total = sum(counter.values())
    if total == 0:
        return 0.0
    h = 0.0
    for c in counter.values():
        p = c / total
        if p > 0:
            h -= p * math.log2(p)
    return h


def conditional_entropy(rows, target, cond):
    cond_groups = defaultdict(Counter)
    for r in rows:
        cond_groups[r[cond]][r[target]] += 1
    total = len(rows)
    return sum((sum(cnt.values()) / total) * entropy(cnt) for cnt in cond_groups.values())


def load_rows():
    rows = []
    with SEG_PATH.open("r", encoding="utf8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    return rows


def get_font(size):
    for p in ["/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf"]:
        fp = Path(p)
        if fp.exists():
            return ImageFont.truetype(str(fp), size)
    return ImageFont.load_default()


def draw_bar(values, labels, title, y_label, out_path):
    w, h = 2400, 1600
    m = {"l": 220, "r": 80, "t": 140, "b": 220}
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    title_font = get_font(52)
    axis_font = get_font(36)
    tick_font = get_font(28)

    plot_l, plot_r = m["l"], w - m["r"]
    plot_t, plot_b = m["t"], h - m["b"]
    pw, ph = plot_r - plot_l, plot_b - plot_t

    vmax = max(values) if values else 1.0
    vmax = max(vmax * 1.1, 1.0)

    for i in range(6):
        v = vmax * i / 5
        y = int(plot_b - (v / vmax) * ph)
        d.line([(plot_l, y), (plot_r, y)], fill="#dddddd", width=2)
        d.text((plot_l - 120, y - 14), f"{v:.2f}", font=tick_font, fill="#333333")

    d.line([(plot_l, plot_t), (plot_l, plot_b)], fill="#111111", width=4)
    d.line([(plot_l, plot_b), (plot_r, plot_b)], fill="#111111", width=4)

    n = len(values)
    bw = pw / max(n, 1) * 0.55
    gap = pw / max(n, 1)
    for i, (lab, val) in enumerate(zip(labels, values)):
        x0 = plot_l + i * gap + gap * 0.225
        x1 = x0 + bw
        y1 = plot_b
        y0 = int(plot_b - (val / vmax) * ph)
        d.rectangle((x0, y0, x1, y1), fill="#3572A5")
        d.text((x0, plot_b + 18), lab, font=tick_font, fill="#222222")

    tw = d.textlength(title, font=title_font)
    d.text(((w - tw) / 2, 40), title, font=title_font, fill="#111111")
    d.text((plot_l + pw / 2 - d.textlength(y_label, font=axis_font) / 2, h - 90), y_label, font=axis_font, fill="#111111")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, dpi=(300, 300))


def main():
    rows = load_rows()
    h_core_prefix = conditional_entropy(rows, "core", "prefix")
    h_suffix_core = conditional_entropy(rows, "suffix", "core")
    h_suffix_prefix = conditional_entropy(rows, "suffix", "prefix")

    prefix_counts = Counter(r["prefix"] for r in rows)
    core_counts = Counter(r["core"] for r in rows)
    suffix_counts = Counter(r["suffix"] for r in rows)
    h_prefix = entropy(prefix_counts)
    h_core = entropy(core_counts)
    h_suffix = entropy(suffix_counts)

    OUT_TABLE.parent.mkdir(parents=True, exist_ok=True)
    with OUT_TABLE.open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        w.writerow(["H_core_given_prefix", f"{h_core_prefix:.8f}"])
        w.writerow(["H_suffix_given_core", f"{h_suffix_core:.8f}"])
        w.writerow(["H_suffix_given_prefix", f"{h_suffix_prefix:.8f}"])
        w.writerow(["H_prefix", f"{h_prefix:.8f}"])
        w.writerow(["H_core", f"{h_core:.8f}"])
        w.writerow(["H_suffix", f"{h_suffix:.8f}"])

    draw_bar(
        [h_core_prefix, h_suffix_core, h_suffix_prefix],
        ["H(core|prefix)", "H(suffix|core)", "H(suffix|prefix)"],
        "Conditional Entropy by Component Dependency",
        "Entropy (bits)",
        FIG1,
    )
    draw_bar(
        [h_prefix, h_core, h_suffix],
        ["prefix", "core", "suffix"],
        "Component Entropy Comparison",
        "Entropy (bits)",
        FIG4,
    )


if __name__ == "__main__":
    main()
