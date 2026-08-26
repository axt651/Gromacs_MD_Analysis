# POVME pocket-volume analysis

- [`calc_binding_site_volume.py`](calc_binding_site_volume.py) discovers per-frame PDB files, builds multi-model trajectories and POVME3 configurations, and runs POVME3.
- [`plot_povme_volumes.py`](plot_povme_volumes.py) reads per-replica volume tables and creates system-average bars with replica standard deviations.
- The original workflow is retained with three dummy systems and Python 3 syntax.

## Dependencies

- Python 3.9+
- NumPy and Matplotlib
- POVME3 with `POVME3.py` available on `PATH`

Install public Python packages with `python -m pip install -r requirements.txt`; install POVME3 separately.

## Input layout

```text
/path/to/simulations/system_1/MD/production/prod/
└── analysis/protein_lig/pdb/
    ├── frame_e0_30.pdb
    └── frame_e30_60.pdb
```

Edit `SYSTEM_CONFIG` for the folder, MD path, and ligand residue name.

## Calculate

```bash
python POVME/calc_binding_site_volume.py \
  -calc_system system_1 system_2 system_3 \
  -sim_dir /path/to/simulations -output_dir /path/to/analysis/povme \
  -grid_spacing 1.0 -distance_cutoff 1.09
```

Use `-calc_system all` to process all three examples. Each replica receives a combined trajectory PDB, POVME configuration, logs, and volume output under its own directory.

## Plot

Set `povme_dir`, `SELECTIVE_SYSTEMS`, `FRAME_SELECTION`, and colors in `plot_povme_volumes.py`, then run:

```bash
python POVME/plot_povme_volumes.py
```

The plot is saved below `/path/to/analysis/povme/VOLUME_PLOTS/combined/`.
