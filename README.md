# Conditional Structure and Generative Dependencies in Voynich Tokens: A Prefix-Core-Suffix Analysis

## Overview
This repository provides a complete reproducibility package for the preprint by Youngsan Chang. The study quantifies conditional dependencies among prefix, core, and suffix components in Voynich tokens under a Prefix-Core-Suffix decomposition and validates a constrained generator against observed token structure.

The main empirical result is a strong asymmetric dependency profile. In particular, the conditional uncertainty of suffix given core is low (`H(suffix | core) = 0.8370`), while other conditionings remain substantially higher, indicating non-uniform structural coupling.

## Prefix-Core-Suffix Decomposition
Tokens are segmented as:
- `prefix`: first 2 characters
- `suffix`: last 1 character
- `core`: substring between prefix and suffix (non-empty)

This decomposition supports conditional entropy, mutual information, prediction tasks, and structure-break controls.

## Dataset
- Source transcription: **not redistributed in this repository** (license/distribution policy)
- System: ZL3b EVA transcription
- Processed segmentation table: `data/processed/token_segments.csv`
- Generator outputs: `data/generated/generated_tokens.txt`, `data/generated/generator_diagnostics.md`

Users must obtain the transcription from the original source and place it at:
- `data/raw/ZL3b_transcription.txt`

Original source:
- https://www.voynich.nu/

## Reproduction (minimal)
From `voynich-conditional-structure/`:

```bash
python3 code/compute_entropy.py
python3 code/compute_mutual_information.py
python3 code/prediction_accuracy.py
python3 code/structure_break_experiments.py
```

These commands regenerate:
- `results/table1_entropy.csv`
- `results/table2_prediction.csv`
- `results/table3_structure_break.csv`
- `figures/figure1_conditional_entropy.png`
- `figures/figure2_prediction_accuracy.png`
- `figures/figure3_structure_break.png`
- `figures/figure4_component_entropy.png`

## Regenerate Figures
Figures are regenerated directly by the analysis scripts above:
- `compute_entropy.py` writes Figure 1 and Figure 4
- `prediction_accuracy.py` writes Figure 2
- `structure_break_experiments.py` writes Figure 3

All figure exports use 300 dpi.

## Run PCS Generator
From `code/`:

```bash
node interactive_pcs_generator.mjs ../data/raw/ZL3b_transcription.txt --count 200 --seed 42 --compare
```

Optional controls:
- `--prefix <2-char-prefix>`
- `--core <core-string>`
- `--top-suffixes-core <core-string>`
- `--output-dir ../data/generated`

## Paper
- `paper/Chang_2026c_Prefix_Core_Suffix_Voynich.pdf`

## Environment and Dependency Notes
- Python 3.9+
- Pillow (for PNG figure rendering)
- Node.js 18+
- Fixed random seed: `42` in all scripts unless explicitly overridden

## Reproducibility Guarantees
- Deterministic seed defaults
- Explicit file-based intermediate artifacts
- No hidden runtime services
- No network dependency for core analysis
