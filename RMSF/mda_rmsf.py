#!/usr/bin/env python
"""
MDAnalysis-based RMSF calculation for RECEPTOR systems.
Drop-in replacement for the VMD-based mda_rmsf.py (TM-helix alignment).

"""

import sys
import numpy as np
import MDAnalysis as mda


# ── TM-helix residues (BWI numbering, mirrors VMD: "resid 11 to 51 58 to 86 …")
TM_SEL = ("(resid 11-51 or resid 58-86 or resid 93-127 or "
           "resid 136-161 or resid 192-224 or resid 295-298 or "
           "resid 310-347) and name CA and chainID R")

CA_SEL = "name CA and chainID R"


# ═════════════════════════════════════════════════════════════════════════════
# INTERNAL: Kabsch alignment (pure numpy, no VMD dependency)
# ═════════════════════════════════════════════════════════════════════════════

def _kabsch_align(mobile: np.ndarray, reference: np.ndarray):
    """
    Compute the optimal rotation (Kabsch algorithm) that superimposes
    *mobile* onto *reference* (both shape (N, 3)).

    Returns
    -------
    rmsd  : float         – RMSD after superposition
    R     : (3,3) ndarray – rotation matrix
    t_mob : (3,)  ndarray – centroid of mobile  (subtract before rotating)
    t_ref : (3,)  ndarray – centroid of reference (add after rotating)

    Apply as:
        mobile_aligned = (mobile - t_mob) @ R.T + t_ref
    """
    t_mob = mobile.mean(axis=0)
    t_ref = reference.mean(axis=0)
    mob_c = mobile    - t_mob
    ref_c = reference - t_ref

    H = mob_c.T @ ref_c
    U, S, Vt = np.linalg.svd(H)

    # Correct for reflections (ensure proper rotation, det = +1)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T

    mob_rot = mob_c @ R.T
    rmsd    = np.sqrt(((mob_rot - ref_c) ** 2).sum() / len(mobile))
    return rmsd, R, t_mob, t_ref


# ═════════════════════════════════════════════════════════════════════════════
# PUBLIC API  (identical signatures to the original VMD module)
# ═════════════════════════════════════════════════════════════════════════════

def quick_rmsd_check(pdb_file, dcd_file,
                     align_sel=None,
                     stride=10):
    """
    Quick RMSD stability check for trajectory quality control.

    Parameters
    ----------
    pdb_file  : str – PDB structure file
    dcd_file  : str – DCD trajectory file
    align_sel : str – MDAnalysis selection for alignment (default: TM helices)
    stride    : int – read every nth frame (default 10)

    Returns
    -------
    dict with keys: rmsd_values, mean_rmsd, max_rmsd, drift, is_stable
    """
    if align_sel is None:
        align_sel = TM_SEL

    print(f"  Running quick RMSD stability check (stride={stride})...")

    u = mda.Universe(pdb_file, dcd_file)

    # Reference: frame 0
    u.trajectory[0]
    ref_positions = u.select_atoms(align_sel).positions.copy()

    mobile_sel = u.select_atoms(align_sel)
    rmsd_values = []

    for ts in u.trajectory[::stride]:
        if ts.frame == 0:
            continue
        rmsd, *_ = _kabsch_align(mobile_sel.positions, ref_positions)
        rmsd_values.append(rmsd)

    rmsd_array = np.array(rmsd_values)
    mean_rmsd  = float(np.mean(rmsd_array))
    max_rmsd   = float(np.max(rmsd_array))

    if len(rmsd_values) > 1:
        drift = float(np.polyfit(np.arange(len(rmsd_values)), rmsd_array, 1)[0])
    else:
        drift = 0.0

    is_stable = (mean_rmsd < 4.0) and (abs(drift) < 0.01) and (max_rmsd < 6.0)

    print(f"    Mean RMSD : {mean_rmsd:.2f} Å")
    print(f"    Max RMSD  : {max_rmsd:.2f} Å")
    print(f"    Drift     : {drift:.4f} Å/frame")
    print(f"    Status    : {'✓ STABLE' if is_stable else '✗ UNSTABLE'}")

    return {
        'rmsd_values': rmsd_values,
        'mean_rmsd':   mean_rmsd,
        'max_rmsd':    max_rmsd,
        'drift':       drift,
        'is_stable':   is_stable,
    }


def calc_receptor_rmsf_vmd(pdb_file, dcd_file,
                        align_type='receptor',
                        skip_ns=300,
                        timestep=0.02):
    """
    Calculate RMSF for RECEPTOR receptor CA atoms (TM-helix alignment).

    Parameters
    ----------
    pdb_file   : str   – PDB topology file
    dcd_file   : str   – DCD trajectory file
    align_type : str   – 'receptor' (TM helices) or 'all'
    skip_ns    : float – nanoseconds to skip for equilibration (default 300)
    timestep   : float – ns per frame (default 0.02 = 20 ps)

    Returns
    -------
    resids, resnames, rmsf_values  (arrays of length n_CA_atoms)
    """
    print(f"\n  {'='*60}")
    print(f"  RMSF Calculation — MDAnalysis (TM alignment)")
    print(f"  {'='*60}")
    print(f"    PDB        : {pdb_file}")
    print(f"    DCD        : {dcd_file}")
    print(f"    Alignment  : {align_type}")
    print(f"    Skip       : {skip_ns} ns")
    print(f"    Timestep   : {timestep} ns/frame")
    print(f"  {'='*60}\n")

    # ── Load ──────────────────────────────────────────────────────────────
    try:
        u = mda.Universe(pdb_file, dcd_file)
    except Exception as e:
        print(f"  ✗ ERROR loading trajectory: {e}")
        return None, None, None

    num_steps = len(u.trajectory)
    print(f"  ✓ Loaded {num_steps} frames")

    # ── Frame range ────────────────────────────────────────────────────────
    start_frame = max(1, int(skip_ns / timestep))
    if start_frame >= num_steps:
        print(f"  ⚠  skip_ns ({skip_ns}) exceeds trajectory — using frame 1 onward.")
        start_frame = 1

    n_frames = num_steps - start_frame
    print(f"\n  Trajectory Statistics:")
    print(f"    Total frames : {num_steps}")
    print(f"    Total time   : {(num_steps-1)*timestep:.1f} ns")
    print(f"    Skipping     : {start_frame} frames  ({start_frame*timestep:.1f} ns)")
    print(f"    Analysing    : {n_frames} frames  ({n_frames*timestep:.1f} ns)")
    print(f"    Frame range  : {start_frame} → {num_steps-1}\n")

    # ── Validate selections ────────────────────────────────────────────────
    u.trajectory[0]
    tm_ag = u.select_atoms(TM_SEL)
    ca_ag = u.select_atoms(CA_SEL)

    if len(ca_ag) == 0:
        print("  ✗ ERROR: No CA atoms found in chainID R.")
        return None, None, None

    if align_type == 'receptor' and len(tm_ag) == 0:
        print("  ✗ ERROR: No TM-helix CA atoms found for alignment.")
        return None, None, None

    if align_type not in ('receptor', 'all'):
        print(f'  ✗ ERROR: Unknown align_type "{align_type}". Use "receptor" or "all".')
        return None, None, None

    n_atoms  = len(ca_ag)
    resids   = ca_ag.resids.copy()
    resnames = ca_ag.resnames.copy()

    print(f"  CA atoms        : {n_atoms}  (residues {resids[0]}–{resids[-1]})")
    print(f"  TM atoms (align): {len(tm_ag)}")

    # Snapshot of reference alignment positions at frame 0
    if align_type == 'receptor':
        ref_align_pos = tm_ag.positions.copy()
        mobile_align  = u.select_atoms(TM_SEL)
    else:
        ref_align_pos = u.select_atoms("all").positions.copy()
        mobile_align  = u.select_atoms("all")

    mobile_all = u.select_atoms("all")
    mobile_ca  = u.select_atoms(CA_SEL)

    # ── Collect aligned positions ──────────────────────────────────────────
    positions       = np.zeros((n_frames, n_atoms, 3))
    report_interval = max(100, n_frames // 20)

    print(f"\n  Aligning and collecting coordinates...")

    for idx, ts in enumerate(u.trajectory[start_frame:]):
        if idx % report_interval == 0 or idx == n_frames - 1:
            print(f"    Progress: {idx/n_frames*100:5.1f}%  "
                  f"(frame {ts.frame}/{num_steps-1})")

        _, R, t_mob, t_ref = _kabsch_align(mobile_align.positions, ref_align_pos)
        mobile_all.positions = (mobile_all.positions - t_mob) @ R.T + t_ref
        positions[idx] = mobile_ca.positions.copy()

    # ── RMSF ──────────────────────────────────────────────────────────────
    print("\n  Computing average positions and RMSF...")
    avg_pos     = np.mean(positions, axis=0)
    dev_sq      = np.sum((positions - avg_pos)**2, axis=2)
    rmsf_values = np.sqrt(np.mean(dev_sq, axis=0))

    max_idx = np.argmax(rmsf_values)
    print(f"\n  RMSF Statistics:")
    print(f"    Mean RMSF : {np.mean(rmsf_values):.2f} Å")
    print(f"    Max RMSF  : {rmsf_values[max_idx]:.2f} Å  (residue {resids[max_idx]})")
    print(f"    Min RMSF  : {np.min(rmsf_values):.2f} Å")
    print(f"  ✓ RMSF calculation complete!\n")

    return resids, resnames, rmsf_values


def calc_rmsf_multiple_conditions(pdb_file, dcd_file,
                                   skip_ns_list=None,
                                   align_type='receptor',
                                   timestep=0.02):
    """
    Calculate RMSF with multiple equilibration skip periods for comparison.

    Returns
    -------
    dict : {skip_ns: (resids, resnames, rmsf_values)}
    """
    if skip_ns_list is None:
        skip_ns_list = [0, 50, 100, 150]

    print(f"\n{'='*70}")
    print(f"MULTI-CONDITION RMSF ANALYSIS")
    print(f"Testing skip periods: {skip_ns_list} ns")
    print(f"{'='*70}\n")

    results = {}
    for skip_ns in skip_ns_list:
        print(f"\n{'─'*70}")
        print(f"Condition: Skip first {skip_ns} ns")
        print(f"{'─'*70}")
        resids, resnames, rmsf_values = calc_receptor_rmsf_vmd(
            pdb_file, dcd_file,
            align_type=align_type,
            skip_ns=skip_ns,
            timestep=timestep)
        if resids is not None:
            results[skip_ns] = (resids, resnames, rmsf_values)

    return results
