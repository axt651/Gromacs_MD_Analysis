"""
VMD-based cross-system pairwise RMSD.

Computes an (N_A × N_B) RMSD matrix where:
  - rows    = sampled frames from system A  (pre-loaded molid)
  - columns = sampled frames from system B  (pre-loaded molid)

Alignment and RMSD are both computed on the TM-region CA atoms (chain R).
"""

import numpy as np
from vmd import molecule, atomsel

# RECEPTOR TM-region CA atoms (chain R) – alignment + RMSD selection
TM_SEL = (
    "resid 11 to 51 58 to 86 93 to 127 136 to 161 "
    "192 to 224 295 to 298 310 to 347 and name CA and chain R"
)


def calc_cross_system_pairwise_rmsd_vmd(molid_A, frames_A, molid_B, frames_B):
    """
    Compute pairwise RMSD between two sets of frames from two pre-loaded VMD molecules.

    Parameters
    ----------
    molid_A, molid_B : int
        VMD molecule IDs (already loaded with all replica DCDs stacked).
    frames_A, frames_B : list[int]
        Frame indices to use from each molecule (bootstrap sample).

    Returns
    -------
    rmsd_matrix : np.ndarray, shape (len(frames_A), len(frames_B))
        rmsd_matrix[i, j] = RMSD (Å) between frames_A[i] and frames_B[j].
    """
    n_A = len(frames_A)
    n_B = len(frames_B)

    sel_A = atomsel(TM_SEL, molid=molid_A)   # reference  – stays in system A
    sel_B = atomsel(TM_SEL, molid=molid_B)   # target     – aligned onto A

    rmsd_matrix = np.zeros((n_A, n_B))

    for i, fi in enumerate(frames_A):
        if i % 50 == 0:
            print(f"    row {i+1}/{n_A} …")

        molecule.set_frame(molid_A, fi)
        sel_A.update()

        for j, fj in enumerate(frames_B):
            molecule.set_frame(molid_B, fj)
            sel_B.update()

            mat = sel_B.fit(sel_A)    # align TM of B onto TM of A
            sel_B.move(mat)
            rmsd_matrix[i, j] = sel_B.rmsd(sel_A)

    return rmsd_matrix
