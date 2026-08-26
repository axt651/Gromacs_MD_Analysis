#!/usr/bin/env python3
"""
Purpose: Bootstrap pairwise RMSD matrices between two receptor systems in VMD.
Usage: python calc_cross_system_pairwise_rmsd.py -sys_A system_1 -sys_B system_2
"""

import os
import sys
import glob
import time
import pickle
import logging
import argparse
import numpy as np
from datetime import datetime
from vmd import molecule

# ── Bootstrap utility ────────────────────────────────────────────────────────
BOOTSTRAP_TOOL_DIR = "/path/to/helper/modules"
sys.path.insert(0, BOOTSTRAP_TOOL_DIR)
from anal_rawdata import gen_random_picks

# ── Cross-system RMSD (VMD) ───────────────────────────────────────────────────
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, script_dir)
from cross_system_pairwise_rmsd_core import calc_cross_system_pairwise_rmsd_vmd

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
SKIP_NS      = 000.0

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

# ── Default pairs ─────────────────────────────────────────────────────────────
DEFAULT_PAIRS = [
    ("system_1", "system_2"),
    ("system_1", "system_3"),
    ("system_2", "system_3"),
]

# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def setup_logger(log_path):
    logger = logging.getLogger(log_path)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()      # always clear to avoid duplicate handlers on re-use
    logger.propagate = False     # don't bubble up to root logger (avoids duplicate lines)
    fmt = logging.Formatter('[%(asctime)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    fh = logging.FileHandler(log_path, mode='w')
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    return logger


def discover_trajectories(sim_dir, system_name, log):
    """Return list of dicts with pdb_file, dcd_file, replica_name."""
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
            if not dcd_matches:  missing.append(config['dcd_name'])
            if not os.path.exists(pdb_file): missing.append("xyz_with_chains.pdb")
            log.warning(f"  ⚠ {item}: missing {', '.join(missing)}")

    log.info(f"  → {len(trajectories)} replica(s) found for '{system_name}'")
    return trajectories


def load_system_vmd(trajectories, log):
    """
    Load all replica DCDs for a system into a single VMD molecule.
    Multiple molecule.read() calls stack frames sequentially.

    Returns
    -------
    molid     : int  – VMD molecule ID
    ref_pdb   : str  – path to topology PDB (first replica)
    n_frames  : int  – total frames loaded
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


# ═══════════════════════════════════════════════════════════════════════════════
# PAIR RUNNER
# ═══════════════════════════════════════════════════════════════════════════════

def run_pair(sys_A, sys_B, sim_dir, output_dir):
    pair_label = f"{sys_A}_vs_{sys_B}"

    # ── Directory / logger setup ──────────────────────────────────────────
    logs_dir = os.path.join(output_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    log_file = os.path.join(logs_dir, f"{pair_label}_cross_pairwise_rmsd.log")
    log      = setup_logger(log_file)

    log.info("=" * 65)
    log.info("  Cross-System Pairwise RMSD  –  Bootstrap (VMD only)")
    log.info(f"  System A  : {sys_A}")
    log.info(f"  System B  : {sys_B}")
    log.info(f"  Bootstrap : {NREPEAT} repeats × {NSAMPLE} frames  (seed {CONTROL_SEED})")
    log.info("=" * 65)

    # ── Step 1: Discover trajectories ─────────────────────────────────────
    log.info(f"\n[Step 1] Discovering trajectories …")
    trajs_A = discover_trajectories(sim_dir, sys_A, log)
    trajs_B = discover_trajectories(sim_dir, sys_B, log)

    if not trajs_A or not trajs_B:
        log.error("Trajectory discovery failed – aborting this pair.")
        return

    # ── Step 2: Load into VMD (frames stack automatically) ────────────────
    log.info(f"\n[Step 2] Loading '{sys_A}' into VMD …")
    molid_A, ref_pdb_A, n_frames_A = load_system_vmd(trajs_A, log)

    log.info(f"\n[Step 2] Loading '{sys_B}' into VMD …")
    molid_B, ref_pdb_B, n_frames_B = load_system_vmd(trajs_B, log)

    if n_frames_A == 0 or n_frames_B == 0:
        log.error("One or both systems have 0 frames – aborting this pair.")
        molecule.delete(molid_A)
        molecule.delete(molid_B)
        return

    # ── Step 3: Bootstrap RMSD ────────────────────────────────────────────
    log.info(f"\n[Step 3] Bootstrap sampling and cross-system RMSD …")

    # Independent seeds for A and B so they draw different frame sets
    seednums_A = gen_random_picks(control_seed=CONTROL_SEED,        num_point=NREPEAT, max_value=10000, Verbose=False)
    seednums_B = gen_random_picks(control_seed=CONTROL_SEED + 1000, num_point=NREPEAT, max_value=10000, Verbose=False)

    bootstrap_results = {}

    for i in range(NREPEAT):
        log.info(f"\n  [{i+1:2d}/{NREPEAT}] Bootstrap repeat {i+1}")

        frames_A = gen_random_picks(control_seed=seednums_A[i], num_point=NSAMPLE, max_value=n_frames_A, Verbose=False)
        frames_B = gen_random_picks(control_seed=seednums_B[i], num_point=NSAMPLE, max_value=n_frames_B, Verbose=False)

        try:
            rmsd_matrix = calc_cross_system_pairwise_rmsd_vmd(molid_A, frames_A, molid_B, frames_B)

            key = f"bootstrap_{i+1:02d}"
            bootstrap_results[key] = {
                'rmsd_matrix': rmsd_matrix,
                'frames_A':    frames_A,
                'frames_B':    frames_B,
                'shape':       rmsd_matrix.shape,
                'mean_rmsd':   float(np.mean(rmsd_matrix)),
                'std_rmsd':    float(np.std(rmsd_matrix)),
            }
            log.info(f"  ✅ shape {rmsd_matrix.shape}  "
                     f"mean = {rmsd_matrix.mean():.1f} Å  "
                     f"std = {rmsd_matrix.std():.1f} Å")

        except Exception as e:
            log.error(f"  ❌ Bootstrap {i+1} failed: {e}")
            import traceback; log.error(traceback.format_exc())

    # ── Cleanup VMD molecules ─────────────────────────────────────────────
    molecule.delete(molid_A)
    molecule.delete(molid_B)

    # ── Step 4: Save results ──────────────────────────────────────────────
    log.info(f"\n[Step 4] Saving results …")
    output_pkl = os.path.join(output_dir, f"Cross_Pairwise_RMSD_{pair_label}.pkl")

    with open(output_pkl, 'wb') as fp:
        pickle.dump({
            'pair_label':        pair_label,
            'sys_A':             sys_A,
            'sys_B':             sys_B,
            'nrepeat':           NREPEAT,
            'nsample':           NSAMPLE,
            'control_seed':      CONTROL_SEED,
            'ref_pdb_A':         ref_pdb_A,
            'ref_pdb_B':         ref_pdb_B,
            'bootstrap_results': bootstrap_results,
        }, fp, protocol=pickle.HIGHEST_PROTOCOL)

    log.info(f"  ✅ Saved → {output_pkl}")
    log.info(f"     Successful repeats : {len(bootstrap_results)} / {NREPEAT}")

    # ── Step 5: Summary ───────────────────────────────────────────────────
    if bootstrap_results:
        all_means = [v['mean_rmsd'] for v in bootstrap_results.values()]
        all_stds  = [v['std_rmsd']  for v in bootstrap_results.values()]
        log.info(f"\n  Bootstrap RMSD Summary  ({sys_A}  vs  {sys_B})")
        log.info(f"  {'Repeat':<12} {'Mean RMSD (Å)':>15} {'Std RMSD (Å)':>14}")
        log.info(f"  {'-'*44}")
        for key, v in bootstrap_results.items():
            log.info(f"  {key:<12} {v['mean_rmsd']:>15.1f} {v['std_rmsd']:>14.1f}")
        log.info(f"\n  Grand mean RMSD : {np.mean(all_means):.1f} Å")
        log.info(f"  Grand std RMSD  : {np.mean(all_stds):.1f} Å")

    log.info("\n✅ All done.")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Bootstrap cross-system pairwise RMSD (RECEPTOR, VMD only)"
    )
    parser.add_argument('-sys_A',      default=None, help="First system (omit to run all default pairs)")
    parser.add_argument('-sys_B',      default=None, help="Second system (omit to run all default pairs)")
    parser.add_argument('-sim_dir',    default=DEFAULT_SIM_DIR)
    parser.add_argument('-output_dir', default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    # Set up a startup log before anything else runs so import errors are captured
    logs_dir = os.path.join(args.output_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)
    startup_log = os.path.join(logs_dir, "startup.log")
    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[
            logging.FileHandler(startup_log, mode='w'),
            logging.StreamHandler(sys.stdout),
        ]
    )
    logging.info("Script started — imports complete, arguments parsed.")

    if args.sys_A and args.sys_B:
        pairs_to_run = [(args.sys_A, args.sys_B)]
    elif args.sys_A or args.sys_B:
        print("ERROR: provide both -sys_A and -sys_B, or neither to run all default pairs.")
        sys.exit(1)
    else:
        pairs_to_run = DEFAULT_PAIRS
        print(f"No pair specified — running all {len(pairs_to_run)} default pairs sequentially.\n")

    for sys_A, sys_B in pairs_to_run:
        run_pair(sys_A, sys_B, args.sim_dir, args.output_dir)


if __name__ == "__main__":
    main()
