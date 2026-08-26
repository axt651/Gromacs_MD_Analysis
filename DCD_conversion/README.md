# XTC-to-DCD conversion

- [`convert_all_xtc_to_dcd.py`](convert_all_xtc_to_dcd.py) converts one or more GROMACS XTC trajectories to DCD.
- It can search recursively, select atoms, skip frames, and locate a topology beside each trajectory.
- A matching PDB is written whenever an atom subset is exported.

## Dependencies

- Python 3.9 or newer
- MDAnalysis 2.5 or newer

Install dependencies from the repository root with `python -m pip install -r requirements.txt`.

## Convert one trajectory

```bash
python DCD_conversion/convert_all_xtc_to_dcd.py production.xtc \
  --topology topol.tpr \
  --output-dir dcd
```

## Convert trajectories below a directory

```bash
python DCD_conversion/convert_all_xtc_to_dcd.py simulations/ \
  --recursive \
  --topology-name topol.tpr \
  --selection "protein or resname LIG" \
  --stride 10 \
  --output-dir dcd
```

Without `--topology`, the script looks beside each XTC for a matching-basename TPR, the name supplied by `--topology-name`, `topol.tpr`, or `confout.gro`. Existing outputs are skipped unless `--overwrite` is used.

Trajectory conversion does not produce a numerical analysis table, so this folder does not include a plotting script.
