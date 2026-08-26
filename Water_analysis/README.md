# Pocket-water analysis

- [`calc_water_analysis.py`](calc_water_analysis.py) discovers full-system no-jump XTC files and calculates pocket occupancy, residence, and bridging waters.
- [`mdanalysis_water_analysis.py`](mdanalysis_water_analysis.py) contains the MDAnalysis calculation functions called by the driver.
- [`plot_water_analysis.py`](plot_water_analysis.py) creates distribution, average, per-replica, and time-evolution figures.

## Dependencies

- Python 3.9+
- MDAnalysis, NumPy, Matplotlib, Seaborn, and SciPy

Install with `python -m pip install -r requirements.txt`.

## Input layout

```text
/path/to/simulations/system_1/MD/production/prod/
└── analysis/full_system/
    ├── *_nojump.xtc
    └── pdb/*_with_chains.pdb
```

The default helper selections use ligand residue names `LIG` and `LIG2` and water residue name `TP3`; edit them to match the topology.

## Calculate

```bash
python Water_analysis/calc_water_analysis.py \
  -calc_system system_1 -sim_dir /path/to/simulations \
  -pocket_cutoff 5.0 -intermittent_tolerance 2
```

Set the output base near the top of the script. Results are saved as `water_analysis_<system>_OBS_XTC.pkl` in the cutoff directory.

## Plot

Set `BASE`, `FRAME_SELECTION`, `SELECTIVE_SYSTEMS`, time steps, colors, and comparison groups in `plot_water_analysis.py`.

```bash
python Water_analysis/plot_water_analysis.py
```

Figures are written below `/path/to/analysis/water/3-angstrom/figures/`. Keep the plotting cutoff directory consistent with the calculation cutoff.
