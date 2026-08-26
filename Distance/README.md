# Distance analysis

- [`calc_residue_distance_multiple_traj.py`](calc_residue_distance_multiple_traj.py) automatically discovers `prod*` replicas, aligns each trajectory in VMD, and calculates the configured residue distance.
- Each trajectory is saved as a pickle file containing frame, time in ns, and distance in Å; a separate log is also written.
- [`plot_residue_distance_selective_traj.py`](plot_residue_distance_selective_traj.py) retains the original time-series, smoothing, KDE, system pooling, panel plotting, and summary-statistics workflow.
- The scripts contain dummy paths and three example systems. Replace only the values in their `USER CONFIGURATION` sections.

## Dependencies

- Python 3.9 or newer
- NumPy 1.23 or newer
- Matplotlib 3.7 or newer
- SciPy 1.10 or newer
- VMD Python bindings providing `from vmd import molecule, atomsel`

Install the standard Python dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
```

VMD and its Python bindings must be installed separately.

## Expected directory layout

The calculation script keeps the original automatic directory discovery. Its three dummy systems illustrate the expected structure:

```text
/path/to/simulations/
├── system_1/MD/production/
│   ├── prod/
│   │   ├── system_1*.dcd
│   │   └── analysis/protein_lig/pdb/xyz_with_chains.pdb
│   └── prod_r1/
├── system_2/MD/production/
└── system_3/MD/production/
```

For each system, edit `folder`, `md_path`, `dcd_name`, integration time step, and trajectory save frequency in `system_definitions`. Add or remove systems using the same dictionary structure.

## Configure the calculation

At the top of [`calc_residue_distance_multiple_traj.py`](calc_residue_distance_multiple_traj.py), set:

```python
base_dir = "/path/to/simulations"
output_base_dir = "/path/to/analysis/distance"
```

Then set the two residue or ligand selections. When `res2_id = None`, the script finds the second residue from `res2_resname` separately in every trajectory.

The example alignment selection is:

```python
alignment_sel = "protein and name CA"
```

Replace it with the same structural alignment selection used in the simulations.

## Run the calculation

Run with a Python environment that provides the VMD module:

```bash
python Distance/calc_residue_distance_multiple_traj.py
```

The output structure is retained from the original workflow:

```text
/path/to/analysis/distance/<pair_name>/
├── system_1_<pair_name>_distances.pkl
├── system_1_prod_r1_<pair_name>_distances.pkl
└── logs/
```

## Configure and run plotting

Use the same `base_dir`, `output_base_dir`, residue selections, and ligand selection in [`plot_residue_distance_selective_traj.py`](plot_residue_distance_selective_traj.py). `TRAJECTORY_FILTER` controls which replicas are used, `SYSTEM_MERGE_MAP` optionally pools system labels, and `SYSTEM_COLORS` plus `SYSTEM_LINESTYLES` control plot appearance.

```bash
python Distance/plot_residue_distance_selective_traj.py
```

The plotting script reads every matching `*_distances.pkl` file automatically and creates:

- Smoothed distance-versus-time plots.
- Separate time-series plots for each system.
- KDE plots for individual trajectories and pooled systems.
- Publication-style KDE figures.
- Two-panel and four-panel example figures.
- Printed summary statistics and system-grouping checks.

Figures are written below:

```text
/path/to/analysis/distance/<pair_name>/figures/
```
