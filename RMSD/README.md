# RMSD analysis

- [`calc_rmsd_multiple_traj.py`](calc_rmsd_multiple_traj.py) calculates reference RMSD for every replica; [`plot_rmsd.py`](plot_rmsd.py) creates smoothed multi-panel figures.
- [`calc_pairwise_rmsd.py`](calc_pairwise_rmsd.py) bootstraps pairwise RMSD within receptors; [`plot_pairwise_rmsd.py`](plot_pairwise_rmsd.py) creates KDE summaries.
- [`calc_cross_system_pairwise_rmsd.py`](calc_cross_system_pairwise_rmsd.py) compares receptors between systems; [`plot_cross_system_pairwise_rmsd.py`](plot_cross_system_pairwise_rmsd.py) creates summary heatmaps.
- [`vmd_rmsd.py`](vmd_rmsd.py) and [`cross_system_pairwise_rmsd_core.py`](cross_system_pairwise_rmsd_core.py) contain calculation functions called by the drivers; within-system pairwise fitting remains in its original driver.

## Dependencies

- Python 3.9+, NumPy, Matplotlib, SciPy, and Seaborn
- VMD Python bindings
- `anal_rawdata.gen_random_picks` for the bootstrap drivers; change `BOOTSTRAP_TOOL_DIR` to its location

Install standard packages with `python -m pip install -r requirements.txt`.

## Input layout

```text
/path/to/simulations/system_1/MD/production/prod/
├── system_1*.dcd
└── analysis/protein_lig/pdb/xyz_with_chains.pdb
```

Edit `SYSTEM_CONFIG`, timing values, trajectory filters, atom selections, and dummy paths as needed.

## Run

```bash
python RMSD/calc_rmsd_multiple_traj.py -calc_system system_1 -sim_dir /path/to/simulations
python RMSD/plot_rmsd.py

python RMSD/calc_pairwise_rmsd.py -calc_system system_1 \
  -sim_dir /path/to/simulations -output_dir /path/to/analysis/rmsd
python RMSD/plot_pairwise_rmsd.py --ns 300 --stride 10

python RMSD/calc_cross_system_pairwise_rmsd.py -sys_A system_1 -sys_B system_2 \
  -sim_dir /path/to/simulations -output_dir /path/to/analysis/rmsd
python RMSD/plot_cross_system_pairwise_rmsd.py \
  -input_dir /path/to/analysis/rmsd \
  -within_sys_dir /path/to/analysis/rmsd \
  -output_dir /path/to/analysis/rmsd/plots
```

The drivers write `RMSDs_*.pkl`, `Pairwise_RMSDs_*.pkl`, `Cross_Pairwise_RMSD_*.pkl`, and logs. Plot paths at the top of the plotting scripts must match those locations.
