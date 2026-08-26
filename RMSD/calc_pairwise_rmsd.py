#!/usr/bin/env python3
"""
Purpose: Bootstrap within-system pairwise RMSD after TM-helix alignment in VMD.
Usage: python calc_pairwise_rmsd.py -calc_system system_1 -sim_dir /path/to/simulations
"""

import os
import sys
import glob
import time
import pickle
import logging
import argparse
import numpy as np
from vmd import molecule, atomsel

# ── Bootstrap utility ────────────────────────────────────────────────────────
BOOTSTRAP_TOOL_DIR = "/path/to/helper/modules"
sys.path.insert(0, BOOTSTRAP_TOOL_DIR)
from anal_rawdata import gen_random_picks

# ═══════════════════════════════════════════════════════════════════════════════
# PATHS
# ═══════════════════════════════════════════════════════════════════════════════
DEFAULT_SIM_DIR    = "/path/to/simulations"
DEFAULT_OUTPUT_DIR = "/path/to/analysis/rmsd"

# ═══════════════════════════════════════════════════════════════════════════════
# BOOTSTRAP PARAMETERS
# ═══════════════════════════════════════════════════════════════════════════════
NREPEAT      = 10
NSAMPLE      = 1000
CONTROL_SEED = 2020
SKIP_NS      = 000.0   # skip this many ns from the start of each trajectory

# ═══════════════════════════════════════════════════════════════════════════════
# SYSTEM CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════
SYSTEM_CONFIG = {
    "system_1": {"folder": "system_1", "md_path": "MD/production", "dcd_name": "system_1*.dcd",
                 "dt_prod": 0.001, "save_freq_prod": 50000, "dt_prod_r": 0.002, "save_freq_prod_r": 500000},
    "system_2": {"folder": "system_2", "md_path": "MD/production", "dcd_name": "system_2*.dcd",
                 "dt_prod": 0.002, "save_freq_prod": 50000, "dt_prod_r": 0.002, "save_freq_prod_r": 500000},
    "system_3": {"folder": "system_3", "md_path": "MD/production", "dcd_name": "system_3*.dcd",
                 "dt_prod": 0.002, "save_freq_prod": 50000, "dt_prod_r": 0.002, "save_freq_prod_r": 500000},
}

# ═══════════════════════════════════════════════════════════════════════════════
# TRAJECTORY FILTER
# List specific prod* folders to include, or "all" to use everything discovered.
# ═══════════════════════════════════════════════════════════════════════════════
TRAJECTORY_FILTER = {
    "system_1": "all",
    "system_2": "all",
    "system_3": ["prod", "prod_r1", "prod_r2"],
}

# TM-region Cα selection for alignment and RMSD
TM_SEL = (
    "resid 11 to 51 58 to 86 93 to 127 136 to 161 "
    "192 to 224 295 to 298 310 to 347 and name CA and chain R"
)

# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def setup_logger(log_path):
    logger = logging.getLogger(log_path)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    fmt = logging.Formatter('[%(asctime)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    fh = logging.FileHandler(log_path, mode='w')
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    return logger


def discover_trajectories(sim_dir, system_name, log):
    """Return list of dicts with pdb_file, dcd_file, skip_frames, replica_name."""
    if system_name not in SYSTEM_CONFIG:
        log.error(f"Unknown system '{system_name}'. Available: {list(SYSTEM_CONFIG)}")
        return []

    config  = SYSTEM_CONFIG[system_name]
    md_base = os.path.join(sim_dir, config["folder"], config["md_path"])

    if not os.path.exists(md_base):
        log.error(f"MD directory not found: {md_base}")
        return []

    allowed = TRAJECTORY_FILTER.get(system_name, "all")

    trajectories = []
    for item in sorted(os.listdir(md_base)):
        if not item.startswith("prod"):
            continue
        prod_path = os.path.join(md_base, item)
        if not os.path.isdir(prod_path):
            continue

        if allowed != "all" and item not in allowed:
            log.info(f"  — {item}: skipped (not in TRAJECTORY_FILTER)")
            continue

        dcd_matches = glob.glob(os.path.join(prod_path, config["dcd_name"]))
        pdb_file    = os.path.join(prod_path, "analysis", "protein_lig", "pdb", "xyz_with_chains.pdb")

        if dcd_matches and os.path.exists(pdb_file):
            dcd_file     = dcd_matches[0]
            replica_name = f"{system_name}_{item}" if item != "prod" else system_name

            if item == "prod":
                dt, save_freq = config["dt_prod"], config["save_freq_prod"]
                load_step = config.get("load_step_prod", 1)
            else:
                dt, save_freq = config["dt_prod_r"], config["save_freq_prod_r"]
                load_step = config.get("load_step_prod_r", 1)
            time_per_frame_ns = dt * save_freq / 1000.0
            skip_frames = int(SKIP_NS / time_per_frame_ns)

            trajectories.append({
                'replica_name': replica_name,
                'dcd_file':     dcd_file,
                'pdb_file':     pdb_file,
                'skip_frames':  skip_frames,
                'load_step':    load_step,
            })
            log.info(f"  ✓ {replica_name}  (skip first {skip_frames} frames = {SKIP_NS:.0f} ns)")
        else:
            missing = []
            if not dcd_matches:          missing.append(config['dcd_name'])
            if not os.path.exists(pdb_file): missing.append("xyz_with_chains.pdb")
            log.warning(f"  ⚠ {item}: missing {', '.join(missing)}")

    log.info(f"  → {len(trajectories)} replica(s) found for '{system_name}'")
    return trajectories


def load_system_vmd(trajectories, log):
    """
    Load all replica DCDs for a system into a single VMD molecule.
    Frames are skipped at load time via beg=skip_frames.

    Returns
    -------
    molid    : int  – VMD molecule ID
    ref_pdb  : str  – topology PDB path (first replica)
    n_frames : int  – total frames loaded
    """
    ref_pdb = trajectories[0]['pdb_file']
    molid   = molecule.load("pdb", ref_pdb)

    for traj in trajectories:
        if os.path.exists(traj['dcd_file']):
            step = traj.get('load_step', 1)
            molecule.read(molid, "dcd", traj['dcd_file'], traj['skip_frames'], -1, step, -1)
            log.info(f"  Loaded: {traj['replica_name']}  (beg={traj['skip_frames']}, step={step})")
        else:
            log.warning(f"  ⚠ DCD not found, skipping: {traj['dcd_file']}")

    time.sleep(1)
    n_frames = molecule.numframes(molid)
    log.info(f"  Total frames loaded: {n_frames}")
    return molid, ref_pdb, n_frames


def _calc_pairwise_rmsd(molid_ref, frames_ref, molid_target, frames_target):
    """
    Compute pairwise RMSD between two sets of frames from two pre-loaded VMD molecules.
    molid_ref is the outer-loop reference (never moved).
    molid_target is the inner-loop target (coordinates overwritten by move()).
    """
    n_ref    = len(frames_ref)
    n_target = len(frames_target)

    sel_ref    = atomsel(TM_SEL, molid=molid_ref)
    sel_target = atomsel(TM_SEL, molid=molid_target)

    rmsd_matrix = np.zeros((n_ref, n_target))

    for i, fi in enumerate(frames_ref):
        if i % 50 == 0:
            print(f"    row {i+1}/{n_ref} …")
        molecule.set_frame(molid_ref, fi)
        sel_ref.update()

        for j, fj in enumerate(frames_target):
            molecule.set_frame(molid_target, fj)
            sel_target.update()
            mat = sel_target.fit(sel_ref)
            sel_target.move(mat)
            rmsd_matrix[i, j] = sel_target.rmsd(sel_ref)

    return rmsd_matrix


# ═══════════════════════════════════════════════════════════════════════════════
# SYSTEM RUNNER
# ═══════════════════════════════════════════════════════════════════════════════

def run_system(system_name, sim_dir, output_dir):
    # ── Directory / logger setup ──────────────────────────────────────────
    logs_dir = os.path.join(output_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    log_file = os.path.join(logs_dir, f"{system_name}_pairwise_rmsd.log")
    log      = setup_logger(log_file)

    log.info("=" * 65)
    log.info("  Within-System Pairwise RMSD  –  Bootstrap (VMD only)")
    log.info(f"  System    : {system_name}")
    log.info(f"  Bootstrap : {NREPEAT} repeats × {NSAMPLE} frames  (seed {CONTROL_SEED})")
    log.info(f"  Skip      : first {SKIP_NS:.0f} ns of each trajectory")
    log.info("=" * 65)

    # ── Step 1: Discover trajectories ─────────────────────────────────────
    log.info(f"\n[Step 1] Discovering trajectories …")
    trajectories = discover_trajectories(sim_dir, system_name, log)

    if not trajectories:
        log.error("No trajectories found – aborting.")
        return

    # ── Step 2: Load into VMD twice (ref + target to avoid coord corruption)
    log.info(f"\n[Step 2] Loading '{system_name}' into VMD (reference copy) …")
    molid_ref, ref_pdb, n_frames = load_system_vmd(trajectories, log)

    log.info(f"\n[Step 2] Loading '{system_name}' into VMD (target copy) …")
    molid_target, _, _ = load_system_vmd(trajectories, log)

    if n_frames == 0:
        log.error("0 frames loaded – aborting.")
        molecule.delete(molid_ref)
        molecule.delete(molid_target)
        return

    # ── Step 3: Bootstrap pairwise RMSD ───────────────────────────────────
    log.info(f"\n[Step 3] Bootstrap sampling and pairwise RMSD …")

    seednums = gen_random_picks(control_seed=CONTROL_SEED, num_point=NREPEAT,
                                max_value=10000, Verbose=False)
    bootstrap_results = {}

    for i in range(NREPEAT):
        log.info(f"\n  [{i+1:2d}/{NREPEAT}] Bootstrap repeat {i+1}")

        frames = gen_random_picks(control_seed=seednums[i], num_point=NSAMPLE,
                                  max_value=n_frames, Verbose=False)

        try:
            rmsd_matrix = _calc_pairwise_rmsd(molid_ref, frames, molid_target, frames)

            key = f"bootstrap_{i+1:02d}"
            bootstrap_results[key] = rmsd_matrix

            mask     = ~np.eye(NSAMPLE, dtype=bool)
            mean_val = float(np.mean(rmsd_matrix[mask]))
            std_val  = float(np.std(rmsd_matrix[mask]))
            log.info(f"  ✅ shape {rmsd_matrix.shape}  "
                     f"mean = {mean_val:.1f} Å  std = {std_val:.1f} Å")

        except Exception as e:
            log.error(f"  ❌ Bootstrap {i+1} failed: {e}")
            import traceback; log.error(traceback.format_exc())

    # ── Cleanup VMD molecules ─────────────────────────────────────────────
    molecule.delete(molid_ref)
    molecule.delete(molid_target)

    # ── Step 4: Save results ──────────────────────────────────────────────
    log.info(f"\n[Step 4] Saving results …")
    output_pkl = os.path.join(output_dir, f"Pairwise_RMSDs_{system_name}.pkl")

    with open(output_pkl, 'wb') as fp:
        pickle.dump(bootstrap_results, fp, protocol=pickle.HIGHEST_PROTOCOL)

    log.info(f"  ✅ Saved → {output_pkl}")
    log.info(f"     Successful repeats : {len(bootstrap_results)} / {NREPEAT}")

    # ── Step 5: Summary ───────────────────────────────────────────────────
    if bootstrap_results:
        all_means, all_stds = [], []
        for mat in bootstrap_results.values():
            mask = ~np.eye(mat.shape[0], dtype=bool)
            all_means.append(float(np.mean(mat[mask])))
            all_stds.append(float(np.std(mat[mask])))
        log.info(f"\n  Grand mean RMSD : {np.mean(all_means):.1f} Å")
        log.info(f"  Grand std RMSD  : {np.mean(all_stds):.1f} Å")

    log.info("\n✅ All done.")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Bootstrap within-system pairwise RMSD (RECEPTOR, VMD only)"
    )
    parser.add_argument('-calc_system', required=True,
                        help=f"System name. Available: {list(SYSTEM_CONFIG)}")
    parser.add_argument('-sim_dir',    default=DEFAULT_SIM_DIR)
    parser.add_argument('-output_dir', default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    run_system(args.calc_system, args.sim_dir, args.output_dir)


if __name__ == "__main__":
    main()
