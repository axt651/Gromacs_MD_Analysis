# RMSD analysis

- [`calculate_rmsd.py`](calculate_rmsd.py) aligns each frame to a reference and calculates RMSD for a selected group.
- [`calculate_pairwise_rmsd.py`](calculate_pairwise_rmsd.py) produces a symmetric pairwise matrix within one trajectory set.
- [`calculate_cross_system_rmsd.py`](calculate_cross_system_rmsd.py) produces a rectangular matrix between two trajectory sets.
- [`plot_rmsd.py`](plot_rmsd.py) plots RMSD time series, and [`plot_pairwise_rmsd.py`](plot_pairwise_rmsd.py) plots either pairwise matrix as a heatmap.

## Dependencies

- Python 3.9 or newer
- MDAnalysis 2.5 or newer
- NumPy 1.23 or newer
- Matplotlib 3.7 or newer for plotting

Install dependencies from the repository root with `python -m pip install -r requirements.txt`.

## RMSD against a reference

The alignment and RMSD selections may be different:

```bash
python RMSD/calculate_rmsd.py topol.tpr production.xtc \
  --reference reference.pdb \
  --align-selection "protein and backbone" \
  --selection "resname LIG and not name H*" \
  --output rmsd.csv
```

Plot one or more RMSD time series:

```bash
python RMSD/plot_rmsd.py rmsd.csv --output rmsd.png
```

## Pairwise RMSD within one trajectory set

Every selected frame pair is fitted before RMSD is measured:

```bash
python RMSD/calculate_pairwise_rmsd.py topol.tpr production.xtc \
  --selection "protein and name CA" \
  --step 10 \
  --output pairwise_rmsd.csv
```

## Pairwise RMSD between two trajectory sets

```bash
python RMSD/calculate_cross_system_rmsd.py \
  --topology-a system_a.tpr \
  --trajectories-a system_a.xtc \
  --topology-b system_b.tpr \
  --trajectories-b system_b.xtc \
  --selection-a "protein and name CA" \
  --selection-b "protein and name CA" \
  --step-a 10 \
  --step-b 10 \
  --output cross_system_rmsd.csv
```

The selections must contain corresponding atoms in the same order. Matching atom counts alone does not establish correspondence.

Plot either pairwise matrix:

```bash
python RMSD/plot_pairwise_rmsd.py pairwise_rmsd.csv \
  --title "Pairwise RMSD" \
  --output pairwise_rmsd.png
```

Pairwise calculations scale with the product of the selected frame counts. Increase the frame step for long trajectories.
