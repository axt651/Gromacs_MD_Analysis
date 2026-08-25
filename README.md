# GROMACS MD Analysis

This repository contains small command-line tools for common molecular-dynamics trajectory analyses. The scripts accept standard topology and trajectory files plus [MDAnalysis selection expressions](https://userguide.mdanalysis.org/stable/selections.html), so they can be used without editing source code or reproducing a particular directory layout.

No simulation data are included. Verify atom names, residue numbering, units, periodic-boundary treatment, and alignment selections for each system before interpreting the results.

## Scripts

| Script | What it does |
| --- | --- |
| [`convert_all_xtc_to_dcd.py`](scripts/convert_all_xtc_to_dcd.py) | Finds XTC trajectories and converts them to DCD, optionally writing only an atom selection. |
| [`calculate_rmsd.py`](scripts/calculate_rmsd.py) | Aligns each frame to a reference and calculates RMSD for a selected group. |
| [`calculate_pairwise_rmsd.py`](scripts/calculate_pairwise_rmsd.py) | Calculates a fitted pairwise RMSD matrix among frames from one trajectory set. |
| [`calculate_cross_system_rmsd.py`](scripts/calculate_cross_system_rmsd.py) | Calculates a fitted pairwise RMSD matrix between frames from two trajectory sets. |
| [`calculate_rmsf.py`](scripts/calculate_rmsf.py) | Calculates standard per-atom RMSF without resampling and without loading all frames into memory. |
| [`calculate_rmsf_bootstrap.py`](scripts/calculate_rmsf_bootstrap.py) | Calculates RMSF with bootstrap standard deviations and percentile confidence intervals. |
| [`calculate_distance.py`](scripts/calculate_distance.py) | Calculates center-of-geometry, center-of-mass, or minimum-atom distances between two selections. |
| [`calculate_dihedral.py`](scripts/calculate_dihedral.py) | Calculates a signed dihedral angle from four single-atom selections. |
| [`calculate_contact_frequency.py`](scripts/calculate_contact_frequency.py) | Calculates residue contact frequencies with optional moving-block bootstrap uncertainty. |
| [`analyze_pocket_water.py`](scripts/analyze_pocket_water.py) | Calculates pocket-water occupancy, residence events, and optional bridging-water counts. |
| [`run_povme.py`](scripts/run_povme.py) | Prepares a multi-model PDB and configuration, then optionally runs POVME3 pocket-volume analysis. |

## Requirements

- Python 3.9 or newer
- MDAnalysis 2.5 or newer
- NumPy 1.23 or newer

Install the dependencies in a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

MDAnalysis reads GROMACS XTC, TRR, TPR, and GRO files as well as DCD and PDB files. A trajectory and its topology must describe the same atoms in the same order.

## Convert XTC trajectories to DCD

Convert a single trajectory using a common topology:

```bash
python scripts/convert_all_xtc_to_dcd.py production.xtc \
  --topology topol.tpr \
  --output-dir dcd
```

Convert every XTC below a directory, retain only protein and ligand atoms, and write every tenth frame:

```bash
python scripts/convert_all_xtc_to_dcd.py simulations/ \
  --recursive \
  --topology-name topol.tpr \
  --selection "protein or resname LIG" \
  --stride 10 \
  --output-dir dcd
```

Without `--topology`, the script searches beside each XTC for a matching-basename TPR, the filename supplied through `--topology-name`, `topol.tpr`, or `confout.gro`. Each DCD is accompanied by a PDB containing the same selected atoms. Existing DCD files are skipped unless `--overwrite` is used.

## RMSD

The RMSD selection and alignment selection can be different. For example, align on the protein backbone and calculate ligand heavy-atom RMSD:

```bash
python scripts/calculate_rmsd.py topol.tpr production.xtc \
  --reference reference.pdb \
  --align-selection "protein and backbone" \
  --selection "resname LIG and not name H*" \
  --output ligand_rmsd.csv
```

The output contains frame number, time, and RMSD in Å. Time is written in ns by default; use `--time-unit ps` when required.

## Pairwise RMSD within one trajectory set

This calculation fits every selected frame pair before measuring RMSD and writes a symmetric frame-by-frame matrix in Å:

```bash
python scripts/calculate_pairwise_rmsd.py topol.tpr production.xtc \
  --selection "protein and name CA" \
  --step 10 \
  --output pairwise_rmsd.csv
```

Multiple trajectories can be supplied after the topology and are treated as one continuous set of frames.

## Pairwise RMSD between two trajectory sets

Use the cross-system script to fit every selected frame from system B to every selected frame from system A:

```bash
python scripts/calculate_cross_system_rmsd.py \
  --topology-a system_a.tpr \
  --trajectories-a system_a.xtc \
  --topology-b system_b.tpr \
  --trajectories-b system_b.xtc \
  --selection-a "protein and name CA" \
  --selection-b "protein and name CA" \
  --step-a 10 \
  --step-b 10 \
  --output cross_system_rmsd.csv
```

The two selections must contain corresponding atoms in the same order. Matching atom counts alone do not guarantee correct correspondence, especially when the systems have mutations, missing residues, or different numbering.

Pairwise calculations scale with the product of the selected frame counts. Use `--step` or `--step-a` and `--step-b` to reduce the matrix size for long trajectories. The scripts load the selected coordinates into memory and do not alter the input trajectories.

## RMSF without bootstrap

Calculate C-alpha RMSF after backbone alignment:

```bash
python scripts/calculate_rmsf.py topol.tpr production.xtc \
  --reference reference.pdb \
  --align-selection "protein and backbone" \
  --selection "protein and name CA" \
  --output protein_rmsf.csv
```

The output contains atom identity and RMSF in Å. Multiple trajectory files can be supplied after the topology.

## RMSF with bootstrap uncertainty

The bootstrap version stores the aligned coordinates in memory and resamples the selected frames. It reports the original RMSF, bootstrap mean, bootstrap standard deviation, and percentile confidence limits for each atom:

```bash
python scripts/calculate_rmsf_bootstrap.py topol.tpr production.xtc \
  --reference reference.pdb \
  --align-selection "protein and backbone" \
  --selection "protein and name CA" \
  --replicates 1000 \
  --block-size 50 \
  --confidence 95 \
  --seed 2026 \
  --output protein_rmsf_bootstrap.csv
```

`--block-size 1` performs ordinary frame bootstrap sampling. Molecular-dynamics frames are correlated, so a moving-block bootstrap is usually more appropriate. Set the block size in frames using an estimate of the correlation time and the trajectory output interval. Bootstrap intervals describe uncertainty from resampling frames; independent simulation repeats should still be analyzed separately.

## Distance

Calculate the center-of-geometry distance between two residues:

```bash
python scripts/calculate_distance.py topol.tpr production.xtc \
  --selection-a "protein and resid 100" \
  --selection-b "resname LIG" \
  --method cog \
  --pbc \
  --output residue_ligand_distance.csv
```

Available methods are `cog`, `com`, and `minimum`. Center-of-mass calculations require masses in the topology. Use `--pbc` only when the unit-cell dimensions are valid and the selections have been made whole as needed.

## Dihedral

Each expression supplied to `--atoms` must select exactly one atom:

```bash
python scripts/calculate_dihedral.py topol.tpr production.xtc \
  --atoms \
    "protein and resid 100 and name N" \
    "protein and resid 100 and name CA" \
    "protein and resid 100 and name CB" \
    "protein and resid 100 and name CG" \
  --output chi1.csv
```

The output angle is reported in degrees from −180° to 180°.

## Contact frequency

Calculate how often each protein residue is within 4.5 Å of a ligand selection:

```bash
python scripts/calculate_contact_frequency.py topol.tpr production.xtc \
  --selection-a "resname LIG and not name H*" \
  --selection-b "protein and not name H*" \
  --cutoff 4.5 \
  --minimum-frequency 0.05 \
  --output ligand_contacts.csv
```

Each residue is counted at most once per frame. Add `--pbc` for periodic distances when valid unit-cell dimensions are present. Optional moving-block bootstrap uncertainty can be calculated with, for example, `--bootstrap-replicates 1000 --block-size 50 --confidence 95 --seed 2026`.

## Pocket-water analysis

Calculate the number of water molecules near a ligand and their residence events:

```bash
python scripts/analyze_pocket_water.py topol.tpr production.xtc \
  --pocket-selection "resname LIG" \
  --water-selection "resname SOL and name OW" \
  --cutoff 5.0 \
  --intermittent-tolerance 2 \
  --pbc \
  --occupancy-output pocket_water_occupancy.csv \
  --residence-output pocket_water_residence.csv
```

The tolerance is the number of analyzed frames for which a water may leave the pocket without ending an intermittent residence event. Use `--bridge-selection "protein and not name H*" --bridge-cutoff 3.5` to add the count of waters simultaneously close to the pocket and the second selection. This is a distance-based bridging-water count, not a hydrogen-bond geometry calculation.

## POVME pocket volume

This wrapper writes the selected frames as a multi-model PDB and creates a POVME3 configuration file:

```bash
python scripts/run_povme.py topol.tpr production.xtc \
  --ligand-resname LIG \
  --selection "protein or resname LIG" \
  --reference reference.pdb \
  --align-selection "protein and backbone" \
  --step 10 \
  --grid-spacing 1.0 \
  --distance-cutoff 1.09 \
  --output-dir povme_output
```

Alignment is optional; when `--align-selection` is supplied, the topology is the default reference unless `--reference` is also given. POVME3 must be installed separately and its `POVME3.py` command must be available on `PATH`. Use `--povme-command` for another executable name or `--config-only` to prepare the inputs without running POVME3. Review the generated `povme.ini`, pocket definition, grid spacing, and distance cutoff for the system being studied.

## Frame selection

The calculation scripts accept `--start`, `--stop`, and `--step` as zero-based frame indices. For example, `--start 100 --stop 1000 --step 5` analyzes every fifth frame from frame 100 through frame 995.
