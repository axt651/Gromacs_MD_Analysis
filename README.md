# GROMACS MD Analysis

This repository contains reusable command-line tools for common molecular-dynamics trajectory analyses. Every analysis has its own folder with focused instructions, and each numerical analysis includes calculation and general plotting scripts.

## Analysis folders

| Folder | Contents |
| --- | --- |
| [DCD conversion](DCD_conversion/README.md) | Convert GROMACS XTC trajectories to DCD. |
| [RMSD](RMSD/README.md) | Reference RMSD, within-trajectory pairwise RMSD, and cross-system pairwise RMSD. |
| [RMSF](RMSF/README.md) | Standard and bootstrap RMSF calculations. |
| [Distance](Distance/README.md) | Distances between two atom selections. |
| [Dihedral](Dihedral/README.md) | Four-atom dihedral-angle analysis. |
| [Contact frequency](Contact_frequency/README.md) | Residue contact frequencies with optional bootstrap uncertainty. |
| [Water analysis](Water_analysis/README.md) | Pocket-water occupancy, residence events, and bridging-water counts. |
| [POVME](POVME/README.md) | POVME3 input preparation, execution, and volume plotting. |

## Installation

Python 3.9 or newer is recommended. Install the shared dependencies in a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

POVME3 is an external program and must be installed separately when running the POVME analysis.

No simulation data or machine-specific paths are included. Verify atom selections, residue numbering, units, periodic-boundary treatment, and trajectory preprocessing for each system before interpreting results.
