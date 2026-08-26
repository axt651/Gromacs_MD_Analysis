# Distance analysis

- [`calculate_distance.py`](calculate_distance.py) measures the distance between two atom selections in every selected frame.
- It supports center-of-geometry, center-of-mass, and minimum atom-pair distances.
- [`plot_distance.py`](plot_distance.py) plots one or more calculation CSV files without fixed system names or paths.

## Dependencies

- Python 3.9 or newer
- MDAnalysis 2.5 or newer
- NumPy 1.23 or newer
- Matplotlib 3.7 or newer for plotting

Install all shared dependencies from the repository root with `python -m pip install -r requirements.txt`.

## Calculate distances

Run from the repository root:

```bash
python Distance/calculate_distance.py topol.tpr production.xtc \
  --selection-a "protein and resid 100" \
  --selection-b "resname LIG" \
  --method cog \
  --pbc \
  --output distance.csv
```

Available methods are `cog`, `com`, and `minimum`. Center-of-mass calculations require atomic masses. Use `--pbc` only with valid unit-cell dimensions and molecules prepared appropriately for periodic boundaries.

Use `--start`, `--stop`, and `--step` to select trajectory frames. Multiple trajectory files can be supplied after the topology.

## Plot distances

Plot one result:

```bash
python Distance/plot_distance.py distance.csv --output distance.png
```

Compare several results:

```bash
python Distance/plot_distance.py run_1.csv run_2.csv \
  --labels "Run 1" "Run 2" \
  --title "Selection distance" \
  --output distance_comparison.png
```

The plotting script automatically uses `time_ns`, `time_ps`, or `frame` for the x-axis. Override this with `--x-column` or select another numeric y-column with `--value-column`.
