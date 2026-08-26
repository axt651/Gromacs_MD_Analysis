# Dihedral analysis

- [`calculate_dihedral.py`](calculate_dihedral.py) calculates a signed angle from four single-atom selections.
- Angles are written from −180° to 180° for every selected frame.
- [`plot_dihedral.py`](plot_dihedral.py) plots one or more angle time series and can unwrap periodic angle jumps.

## Dependencies

- Python 3.9 or newer
- MDAnalysis 2.5 or newer
- NumPy 1.23 or newer
- Matplotlib 3.7 or newer for plotting

Install dependencies from the repository root with `python -m pip install -r requirements.txt`.

## Calculate a dihedral

Each expression supplied to `--atoms` must select exactly one atom:

```bash
python Dihedral/calculate_dihedral.py topol.tpr production.xtc \
  --atoms \
    "protein and resid 100 and name N" \
    "protein and resid 100 and name CA" \
    "protein and resid 100 and name CB" \
    "protein and resid 100 and name CG" \
  --output dihedral.csv
```

Use `--start`, `--stop`, and `--step` for frame selection and `--time-unit ps` when picoseconds are preferred.

## Plot the angle

```bash
python Dihedral/plot_dihedral.py dihedral.csv \
  --title "Side-chain dihedral" \
  --output dihedral.png
```

Add `--unwrap` to display a continuous angular trace instead of restricting the y-axis to −180° through 180°. Multiple CSV files and matching `--labels` can be supplied for comparison.
