# XTC-to-DCD conversion

- [`convert_all_xtc_to_dcd.py`](convert_all_xtc_to_dcd.py) discovers `prod*` replicas and validates every no-jump XTC before conversion.
- It combines trajectory segments, keeps protein and configured ligands, and writes a matching PDB.
- Edit only the `USER SETTINGS` block; the three included systems are examples.

## Dependencies

- Python 3.9+
- MDAnalysis 2.5+
- tqdm 4.65+

Install with `python -m pip install -r requirements.txt` from the repository root.

## Input layout

```text
/path/to/simulations/system_1/MD/production/prod/
└── analysis/full_system/
    ├── *_nojump.xtc
    └── pdb/*_with_chains.pdb
```

Set `base_dir`, `SYSTEM_PATTERNS`, `output_base_dir`, and `COMMON_LIGANDS` near the top of the script, then run:

```bash
python DCD_conversion/convert_all_xtc_to_dcd.py
```

Converted DCD and PDB files are written below `/path/to/analysis/dcd`. Existing valid outputs are checked before conversion.
