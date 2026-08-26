# POVME pocket-volume analysis

- [`run_povme.py`](run_povme.py) converts selected trajectory frames to a multi-model PDB and writes a POVME3 configuration.
- It can align frames before export and either stop after preparing inputs or run POVME3 directly.
- [`plot_povme.py`](plot_povme.py) plots volume or surface-area values from POVME output files.

## Dependencies

- Python 3.9 or newer
- MDAnalysis 2.5 or newer
- Matplotlib 3.7 or newer for plotting
- POVME3 installed separately for the volume calculation

Install the Python dependencies from the repository root with `python -m pip install -r requirements.txt`. The `POVME3.py` command must be available on `PATH`, or its executable path must be supplied with `--povme-command`.

## Prepare and run POVME3

```bash
python POVME/run_povme.py topol.tpr production.xtc \
  --ligand-resname LIG \
  --selection "protein or resname LIG" \
  --reference reference.pdb \
  --align-selection "protein and backbone" \
  --step 10 \
  --grid-spacing 1.0 \
  --distance-cutoff 1.09 \
  --output-dir povme_output
```

Alignment is optional. When `--align-selection` is present, the topology is used as the reference unless `--reference` is supplied.

Use `--config-only` to create `povme_input.pdb` and `povme.ini` without running POVME3. Review the pocket definition, grid spacing, and distance cutoff before beginning a full calculation.

## Plot POVME results

Plot the volume column from a native pipe-delimited POVME output file:

```bash
python POVME/plot_povme.py povme_output/povme_output.txt \
  --metric volume \
  --output povme_volume.png
```

Use `--metric surface-area` for the surface-area column. Multiple output files and matching `--labels` can be supplied for comparison.
