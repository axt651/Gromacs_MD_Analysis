# Contact-frequency analysis

- [`calculate_contact_frequency.py`](calculate_contact_frequency.py) measures how often residues in one selection contact atoms in another selection.
- Each residue is counted at most once per frame, regardless of the number of atom contacts.
- Optional moving-block bootstrap calculations provide uncertainty and confidence intervals.
- [`plot_contact_frequency.py`](plot_contact_frequency.py) creates a general residue-frequency bar plot.

## Dependencies

- Python 3.9 or newer
- MDAnalysis 2.5 or newer
- NumPy 1.23 or newer
- Matplotlib 3.7 or newer for plotting

Install dependencies from the repository root with `python -m pip install -r requirements.txt`.

## Calculate contact frequencies

```bash
python Contact_frequency/calculate_contact_frequency.py topol.tpr production.xtc \
  --selection-a "resname LIG and not name H*" \
  --selection-b "protein and not name H*" \
  --cutoff 4.5 \
  --minimum-frequency 0.05 \
  --output contact_frequency.csv
```

Add `--pbc` to use periodic distances. To calculate moving-block bootstrap uncertainty:

```bash
python Contact_frequency/calculate_contact_frequency.py topol.tpr production.xtc \
  --selection-a "resname LIG and not name H*" \
  --selection-b "protein and not name H*" \
  --bootstrap-replicates 1000 \
  --block-size 50 \
  --confidence 95 \
  --output contact_frequency_bootstrap.csv
```

Choose the block size in frames using the trajectory output interval and an estimate of the correlation time.

## Plot contact frequencies

```bash
python Contact_frequency/plot_contact_frequency.py contact_frequency.csv \
  --minimum-frequency 0.1 \
  --top 30 \
  --output contact_frequency.png
```

`--top` retains the highest-frequency residues after applying `--minimum-frequency`.
