# Dihedral analysis

- [`compute_dihedral.py`](compute_dihedral.py) discovers `prod*` replicas and calculates residue chi1 and chi2 angles with VMD.
- [`plot_dihedral.py`](plot_dihedral.py) filters replicas and creates circular KDE, system, and publication-panel figures.
- The original pickle-based workflow is retained with three dummy systems.

## Dependencies

- Python 3.9+
- NumPy, Matplotlib, and SciPy
- VMD Python bindings providing `molecule`, `atomsel`, and `measure`

Install the standard packages with `python -m pip install -r requirements.txt`. Install VMD separately.

## Configure and run

```text
/path/to/simulations/system_1/MD/production/prod/
├── system_1*.dcd
└── analysis/protein_lig/pdb/xyz_with_chains.pdb
```

In `compute_dihedral.py`, set `base_dir`, `results_base_dir`, `target_resid`, `target_chain`, and `system_definitions`.

```bash
python Dihedral/compute_dihedral.py
```

The script writes per-replica chi-angle pickle files below `/path/to/analysis/dihedral/<residue>/`.

Use the same residue and paths in `plot_dihedral.py`; edit `TRAJECTORY_FILTER`, panels, colors, and line styles if needed.

```bash
python Dihedral/plot_dihedral.py
```

Figures are written to the residue's `figures/` and `figures/Manuscript/` directories.
