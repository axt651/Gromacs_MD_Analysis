# RMSF analysis

- [`calc_rmsf_multiple_traj.py`](calc_rmsf_multiple_traj.py) calculates TM-aligned RMSF independently for each replica.
- [`calc_rmsf_bootstrap.py`](calc_rmsf_bootstrap.py) pools selected replicas, samples frames, and reports bootstrap RMSF distributions.
- [`mda_rmsf.py`](mda_rmsf.py) and [`mda_rmsf_bootstrap.py`](mda_rmsf_bootstrap.py) contain the MDAnalysis calculation functions.
- [`plot_rmsf.py`](plot_rmsf.py) creates per-system, averaged-comparison, and all-system figures.

## Dependencies

- Python 3.9+
- MDAnalysis, NumPy, and Matplotlib
- `anal_rawdata.gen_random_picks` for bootstrap sampling; change `BOOTSTRAP_TOOL_DIR` to its location

Install standard packages with `python -m pip install -r requirements.txt`.

## Input layout

```text
/path/to/simulations/system_1/MD/production/prod/
├── system_1*.dcd
└── analysis/protein_lig/pdb/xyz_with_chains.pdb
```

Edit `SYSTEM_CONFIG`, trajectory filters, timing values, selections, and output paths before running.

## Standard RMSF

```bash
python RMSF/calc_rmsf_multiple_traj.py \
  -calc_system system_1 -sim_dir /path/to/simulations -align_type receptor
```

This writes `RMSF_system_1_aligned_by_receptor.pkl` below the configured RMSF analysis directory.

## Bootstrap RMSF

```bash
python RMSF/calc_rmsf_bootstrap.py \
  -calc_system system_1 -sim_dir /path/to/simulations \
  -output_dir /path/to/analysis/rmsf -align_type receptor -skip_ns 200
```

Set `NREPEAT` and `NSAMPLE` in the script for the desired bootstrap size. Output includes the bootstrap pickle, sampled DCD files, and logs.

## Plot

Set `analysis_dir`, `TRAJECTORY_SELECTION`, system colors, and comparison groups in `plot_rmsf.py`, then run:

```bash
python RMSF/plot_rmsf.py
```

Figures are written to `<analysis_dir>/selective_traj/`.
