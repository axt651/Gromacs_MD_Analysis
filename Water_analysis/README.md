# Pocket-water analysis

- [`analyze_pocket_water.py`](analyze_pocket_water.py) counts unique water residues near a pocket selection in every frame.
- It reports continuous or intermittent residence events and can count waters bridging two selections by distance.
- [`plot_water_analysis.py`](plot_water_analysis.py) plots one or more pocket-water occupancy time series.

## Dependencies

- Python 3.9 or newer
- MDAnalysis 2.5 or newer
- NumPy 1.23 or newer
- Matplotlib 3.7 or newer for plotting

Install dependencies from the repository root with `python -m pip install -r requirements.txt`.

## Calculate water occupancy and residence

Choose a water-oxygen selection that matches the water model:

```bash
python Water_analysis/analyze_pocket_water.py topol.tpr production.xtc \
  --pocket-selection "resname LIG" \
  --water-selection "resname SOL and name OW" \
  --cutoff 5.0 \
  --intermittent-tolerance 2 \
  --pbc \
  --occupancy-output pocket_water_occupancy.csv \
  --residence-output pocket_water_residence.csv
```

The tolerance is the number of analyzed frames for which a water may be absent without ending an intermittent residence event.

Add a second selection to count bridging waters:

```bash
python Water_analysis/analyze_pocket_water.py topol.tpr production.xtc \
  --pocket-selection "resname LIG" \
  --water-selection "resname SOL and name OW" \
  --bridge-selection "protein and not name H*" \
  --bridge-cutoff 3.5 \
  --occupancy-output pocket_water_occupancy.csv
```

This is a distance-based bridging-water count, not a hydrogen-bond angle calculation.

## Plot water occupancy

```bash
python Water_analysis/plot_water_analysis.py pocket_water_occupancy.csv \
  --show-bridges \
  --output pocket_water.png
```

Multiple occupancy files and matching `--labels` can be supplied for comparison.
