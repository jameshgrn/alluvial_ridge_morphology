# Alluvial Ridge Morphology on Avulsing Rivers

Analysis code and data for:

> Gearon, J.H. and Edmonds, D.A. Alluvial Ridge Morphology on Avulsing Rivers. *Sedimentology*.

## Reproducing the figures

```bash
python run_all.py
```

This generates all main-text and supplementary figures in `output/figures/`.

## Requirements

Python >= 3.10 with: numpy, pandas, matplotlib, seaborn, scipy, statsmodels.

```bash
pip install -e .
```

## Repository structure

```
analysis/          9 scripts, one per figure (called by run_all.py)
utils/             Shared utilities (I/O, river metadata, statistics)
processed_data/    Consolidated flank datasets (8,970 flanks)
data/              Per-river results and ICESat-2 validation data
output/figures/    Generated figures (created by run_all.py)
```

## Data

- `processed_data/all_rivers_final_flanks.csv` — Primary dataset (8,970 ridge flanks after filtering)
- `processed_data/all_rivers_classified_flanks.csv` — Curvature-classified subset (6,572 flanks)
- `data/*_final_results.csv` — Per-river node-level results for downstream analysis

## License

Code: MIT. Data: CC-BY-4.0.
