# Contact-frequency analysis

- [`bootstrap_contact_frequency.py`](bootstrap_contact_frequency.py) discovers replicas, pools trajectories, bootstraps frames, and runs the original ligand-contact workflow.
- [`plot_contact_frequency.py`](plot_contact_frequency.py) calculates frequency cutoffs, pairwise differences, CSV tables, and heatmaps.
- [`get_contact_freq.py`](get_contact_freq.py) calculates residue frequencies; [`plot_heatmap_1d.py`](plot_heatmap_1d.py) provides the one-dimensional heatmap.
- Three dummy systems replace private system names and paths.

## Dependencies

- Python 3.9+
- MDAnalysis, NumPy, pandas, Matplotlib, tqdm, and natsort
- `anal_rawdata.gen_random_picks` in `/path/to/helper/modules`
- The original contact extractor, shown as `/path/to/get_ligand_contact_AT.py`
- `common_gpcr` for receptor-number conversion used by the plotting script

Install public packages with `python -m pip install -r requirements.txt`, then change the helper paths to local copies.

## Input layout

```text
/path/to/simulations/system_1/MD/production/prod/
├── mda_protein.pdb
└── *.dcd
```

## Calculate

Set `base_dir`, `output_dir`, bootstrap parameters, ligand residue names, helper paths, `ligand_system_groups`, and `md_folder_map` in `bootstrap_contact_frequency.py`.

```bash
python Contact_frequency/bootstrap_contact_frequency.py
```

It writes ligand-contact pickle files, backbone and side-chain variants, bootstrap summaries, and logs below `/path/to/analysis/contact_frequency/bootstrap-example/`.

## Plot and compare

In `plot_contact_frequency.py`, use the same `run_name` and `bootstrap_dir`, update the receptor identifier if BW conversion is required, and edit `systems`, `pairwise_comparisons`, and `cutoff_values`.

```bash
python Contact_frequency/plot_contact_frequency.py
```

The script saves contact-frequency figures, pairwise heatmaps, CSV tables, and `complete_multi_cutoff_results.pkl` beside the bootstrap results.
