# RMSF analysis

- [`calculate_rmsf.py`](calculate_rmsf.py) calculates standard per-atom RMSF after alignment.
- [`calculate_rmsf_bootstrap.py`](calculate_rmsf_bootstrap.py) adds bootstrap standard deviations and percentile confidence intervals.
- [`plot_rmsf.py`](plot_rmsf.py) compares RMSF profiles and can display bootstrap confidence bands.

## Dependencies

- Python 3.9 or newer
- MDAnalysis 2.5 or newer
- NumPy 1.23 or newer
- Matplotlib 3.7 or newer for plotting

Install dependencies from the repository root with `python -m pip install -r requirements.txt`.

## Standard RMSF

```bash
python RMSF/calculate_rmsf.py topol.tpr production.xtc \
  --reference reference.pdb \
  --align-selection "protein and backbone" \
  --selection "protein and name CA" \
  --output rmsf.csv
```

This version updates the RMSF statistics frame by frame and does not retain the complete coordinate array in memory.

## RMSF with bootstrap uncertainty

```bash
python RMSF/calculate_rmsf_bootstrap.py topol.tpr production.xtc \
  --reference reference.pdb \
  --align-selection "protein and backbone" \
  --selection "protein and name CA" \
  --replicates 1000 \
  --block-size 50 \
  --confidence 95 \
  --seed 2026 \
  --output rmsf_bootstrap.csv
```

`--block-size 1` performs ordinary frame bootstrap sampling. Correlated trajectory frames generally require a block size based on the trajectory output interval and estimated correlation time.

## Plot RMSF

```bash
python RMSF/plot_rmsf.py rmsf_bootstrap.csv \
  --confidence-band \
  --output rmsf.png
```

Use `--value-column bootstrap_mean_A` to plot the bootstrap mean or supply multiple input files with matching `--labels` for comparison.
