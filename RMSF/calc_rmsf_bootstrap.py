#!/usr/bin/env python3
"""
Purpose: Pool selected replicas and calculate bootstrap TM-aligned RMSF distributions.
Usage: python calc_rmsf_bootstrap.py -calc_system system_1 -sim_dir /path/to/simulations
"""

import os
import sys
import glob
import pickle
import logging
import argparse
import numpy as np
from datetime import datetime

# ── Bootstrap module ──────────────────────────────────────────────────────────
BOOTSTRAP_TOOL_DIR = "/path/to/helper/modules"
sys.path.insert(0, BOOTSTRAP_TOOL_DIR)

# ── RMSF module (MDAnalysis-based, no VMD) ────────────────────────────────────
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, script_dir)

# ═════════════════════════════════════════════════════════════════════════════
# ARGUMENTS (partial parse for early logging setup)
# ═════════════════════════════════════════════════════════════════════════════
parser = argparse.ArgumentParser(
    description="Bootstrap TM-aligned RMSF for RECEPTOR systems", add_help=False)
parser.add_argument('-calc_system', required=True)
parser.add_argument('-output_dir',
    default="/path/to/analysis/rmsf")
args_early, _ = parser.parse_known_args()

# ── Logger setup ──────────────────────────────────────────────────────────────
os.makedirs(os.path.join(args_early.output_dir, "logs"), exist_ok=True)
log_file = os.path.join(args_early.output_dir, "logs",
                        f"{args_early.calc_system}_tm_rmsf_bootstrap.log")

def setup_logger(log_path):
    logger = logging.getLogger(log_path)
    logger.setLevel(logging.INFO)
    if logger.handlers:
        logger.handlers.clear()
    fmt = logging.Formatter('[%(asctime)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    fh = logging.FileHandler(log_path, mode='a')
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    return logger

log = setup_logger(log_file)
log.info(f"Process started. PID: {os.getpid()}")

# ── Heavy imports ─────────────────────────────────────────────────────────────
try:
    import MDAnalysis as mda
    from anal_rawdata import gen_random_picks
    import mda_rmsf_bootstrap
    from mda_rmsf_bootstrap import get_binding_site_residues
except ImportError as e:
    log.error(f"FATAL: Missing dependency: {e}")
    log.error(f"Python: {sys.executable}")
    log.error(f"Path: {sys.path}")
    sys.exit(1)

# ── Full argument parser ───────────────────────────────────────────────────────
parser = argparse.ArgumentParser(
    description="Bootstrap TM-aligned RMSF for RECEPTOR systems")
parser.add_argument('-calc_system', required=True,
                    help="System name as defined in SYSTEM_CONFIG")
parser.add_argument('-sim_dir',
                    default="/path/to/simulations",
                    help="Base simulation directory")
parser.add_argument('-output_dir',
                    default="/path/to/analysis/rmsf",
                    help="Output directory for results")
parser.add_argument('-align_type',
                    default='receptor',
                    choices=['receptor', 'all'],
                    help="Alignment strategy: 'receptor' (TM helices) or 'all'")
parser.add_argument('-skip_ns',
                    type=float,
                    default=200.0,
                    help="Initial time (ns) to exclude from each trajectory segment")
args = parser.parse_args()

system_name = args.calc_system
sim_dir     = args.sim_dir
output_dir  = args.output_dir
align_type  = args.align_type
skip_ns     = args.skip_ns

# ── Bootstrap parameters ──────────────────────────────────────────────────────
NREPEAT      = 20       # bootstrap repeats
NSAMPLE      = 20000    # frames sampled per repeat
CONTROL_SEED = 2020     # master seed for reproducibility

# ── Replicate filter ──────────────────────────────────────────────────────────
# "all"         : include all discovered prod* directories
# ["prod", ...] : include only these specific directories
REPLICATE_FILTER = {
    "system_1": "all",
    "system_2": "all",
    "system_3": ["prod", "prod_r1", "prod_r2"],
}

# ── Per-system timestep metadata ──────────────────────────────────────────────
# dt (ps/step) × nstxout (steps/frame) / 1000 = ns/frame
SYSTEM_METADATA = {
    "system_1": {"dt_prod": 0.001, "dt_prod_r": 0.002, "sf_prod": 50000, "sf_prod_r": 500000},
    "system_2": {"dt_prod": 0.002, "dt_prod_r": 0.002, "sf_prod": 50000, "sf_prod_r": 500000},
    "system_3": {"dt_prod": 0.002, "dt_prod_r": 0.002, "sf_prod": 50000, "sf_prod_r": 500000},
}

# ── System configuration ──────────────────────────────────────────────────────
SYSTEM_CONFIG = {
    "system_1": {"folder": "system_1", "md_path": "MD/production", "dcd_name": "system_1*.dcd"},
    "system_2": {"folder": "system_2", "md_path": "MD/production", "dcd_name": "system_2*.dcd"},
    "system_3": {"folder": "system_3", "md_path": "MD/production", "dcd_name": "system_3*.dcd"},
}


# ═════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═════════════════════════════════════════════════════════════════════════════

def discover_trajectories(sim_dir, system_name, log):
    """
    Return list of dicts with pdb_file, dcd_file, replica_name for a system.
    dcd_name is treated as a glob pattern so extension segments are auto-found.
    """
    if system_name not in SYSTEM_CONFIG:
        log.error(f"Unknown system '{system_name}'. Available: {list(SYSTEM_CONFIG)}")
        return []

    config   = SYSTEM_CONFIG[system_name]
    md_base  = os.path.join(sim_dir, config["folder"], config["md_path"])
    dcd_name = config["dcd_name"]

    if not os.path.exists(md_base):
        log.error(f"MD directory not found: {md_base}")
        return []

    log.info(f"  DCD pattern : {dcd_name}")
    log.info(f"  Searching   : {md_base}")

    trajectories = []

    for item in sorted(os.listdir(md_base)):
        if not item.startswith("prod"):
            continue

        # Apply replicate filter
        allowed = REPLICATE_FILTER.get(system_name, "all")
        if isinstance(allowed, list):
            if item not in allowed:
                continue
        elif allowed != "all":
            if item != allowed:
                continue

        prod_path = os.path.join(md_base, item)
        if not os.path.isdir(prod_path):
            continue

        matches  = sorted(glob.glob(os.path.join(prod_path, dcd_name)))
        pdb_file = os.path.join(prod_path, "analysis", "protein_lig",
                                "pdb", "xyz_with_chains.pdb")

        if not matches:
            log.warning(f"  ⚠ {item}: no DCD matching '{dcd_name}'")
            continue

        if not os.path.exists(pdb_file):
            log.warning(f"  ⚠ {item}: DCD(s) found but missing xyz_with_chains.pdb — skipping")
            continue

        if len(matches) > 1:
            log.info(f"  ℹ {item}: {len(matches)} segment(s) matched — all pooled")

        for dcd_file in matches:
            dcd_stem     = os.path.splitext(os.path.basename(dcd_file))[0]
            replica_name = f"{system_name}_{item}_{dcd_stem}"
            trajectories.append({
                'replica_name': replica_name,
                'replica_path': prod_path,
                'dcd_file':     dcd_file,
                'pdb_file':     pdb_file,
            })
            log.info(f"  ✓ {item}  →  {os.path.basename(dcd_file)}")

    log.info(f"  → {len(trajectories)} trajectory segment(s) found for {system_name}")
    return trajectories


def pool_and_bootstrap(trajectories, system_name, output_dir, log, skip_ns=0.0):
    """
    Pool all replica/extension DCDs and write NREPEAT bootstrap DCDs
    of NSAMPLE randomly-drawn frames each.

    Returns
    -------
    ref_pdb        : str  – path to the reference PDB
    bootstrap_dcds : list – paths to the NREPEAT bootstrap DCD files
    system_out_dir : str  – per-system output sub-directory
    """
    log.info(f"Pooling {len(trajectories)} trajectory segment(s) for bootstrapping ...")
    if skip_ns > 0:
        log.info(f"  Filtering: skipping first {skip_ns} ns of each segment.")

    system_out_dir = os.path.join(output_dir, system_name)
    os.makedirs(system_out_dir, exist_ok=True)

    ref_pdb = trajectories[0]['pdb_file']
    log.info(f"  Reference topology : {ref_pdb}")

    ref_u   = mda.Universe(ref_pdb, trajectories[0]['dcd_file'])
    n_atoms = len(ref_u.select_atoms("all"))
    log.info(f"  Atoms in system    : {n_atoms}")

    # ── Write temporary per-segment DCDs ─────────────────────────────────
    temp_dcds        = []
    compatible_trajs = []

    for i, traj in enumerate(trajectories):
        log.info(f"  [{i+1}/{len(trajectories)}] Writing temp DCD: {traj['replica_name']}")
        try:
            u        = mda.Universe(ref_pdb, traj['dcd_file'])
            temp_dcd = os.path.join(system_out_dir, f"_temp_replica_{i}.dcd")

            # Determine ns per frame from metadata
            dt_ns = 0.0
            if system_name in SYSTEM_METADATA:
                meta = SYSTEM_METADATA[system_name]
                if 'prod_r' in traj['replica_name']:
                    dt_ns = (meta['dt_prod_r'] * meta['sf_prod_r']) / 1000.0
                else:
                    dt_ns = (meta['dt_prod'] * meta['sf_prod']) / 1000.0

            if dt_ns <= 0:
                dt_ns = u.trajectory.dt / 1000.0 if u.trajectory.dt > 0 else 0.001

            n_skip         = int(round(skip_ns / dt_ns)) if skip_ns > 0 and dt_ns > 0 else 0
            n_frames_total = len(u.trajectory)

            if n_skip >= n_frames_total:
                log.warning(f"      ⚠ segment has {n_frames_total} frames, "
                            f"skip requires {n_skip} — segment is EMPTY, skipping.")
                continue

            with mda.Writer(temp_dcd, n_atoms) as W:
                n_written = 0
                for ts in u.trajectory[n_skip:]:
                    W.write(u.select_atoms("all"))
                    n_written += 1

            temp_dcds.append(temp_dcd)
            compatible_trajs.append(traj)
            log.info(f"      ✓ {n_written} frames written "
                     f"(skipped first {n_skip} = {n_skip*dt_ns:.1f} ns)")

        except Exception as e:
            log.warning(f"      ✗ Skipping {traj['replica_name']}: {e}")

    if not temp_dcds:
        raise ValueError("No compatible trajectory segments found for pooling.")

    # ── Load pooled trajectory ─────────────────────────────────────────────
    pooled_u   = mda.Universe(ref_pdb, temp_dcds)
    max_nframe = len(pooled_u.trajectory)
    log.info(f"  Total pooled frames : {max_nframe}")

    if max_nframe < NSAMPLE:
        log.warning(f"  ⚠ Pooled frames ({max_nframe}) < NSAMPLE ({NSAMPLE}). "
                    f"Sampling will be with replacement.")

    # ── Generate per-repeat seeds ──────────────────────────────────────────
    seednums = gen_random_picks(control_seed=CONTROL_SEED, num_point=NREPEAT,
                                max_value=10000, Verbose=False)

    # ── Save bootstrap metadata ────────────────────────────────────────────
    info_file = os.path.join(system_out_dir, f"{system_name}_bootstrap_info.txt")
    with open(info_file, 'w') as f:
        print(f"system              = '{system_name}'",                                file=f)
        print(f"total_pooled_frames = {max_nframe}",                                   file=f)
        print(f"n_compatible_trajs  = {len(compatible_trajs)}",                        file=f)
        print(f"nrepeat             = {NREPEAT}",                                      file=f)
        print(f"nsample             = {NSAMPLE}",                                      file=f)
        print(f"control_seed        = {CONTROL_SEED}",                                 file=f)
        print(f"align_type          = '{align_type}'",                                 file=f)
        print(f"binding_site        = {get_binding_site_residues(system_name)}",       file=f)
        print(f"date                = {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", file=f)
        print("# Trajectories included:",                                              file=f)
        for t in compatible_trajs:
            print(f"#   {t['replica_name']}: {t['dcd_file']}",                        file=f)

    log.info(f"  Bootstrap metadata saved → {info_file}")

    # ── Write bootstrap DCDs ───────────────────────────────────────────────
    log.info(f"  Writing {NREPEAT} bootstrap DCDs ({NSAMPLE} frames each) ...")
    bootstrap_dcds   = []
    pooled_all_atoms = pooled_u.select_atoms("all")

    for irepeat in range(NREPEAT):
        bs = gen_random_picks(control_seed=seednums[irepeat], num_point=NSAMPLE,
                              max_value=max_nframe, Verbose=False)

        bs_dcd = os.path.join(system_out_dir,
                              f"{system_name}_bootstrap_{irepeat+1:02d}.dcd")
        bootstrap_dcds.append(bs_dcd)

        max_attempts = 3
        for attempt in range(1, max_attempts + 1):
            with mda.Writer(bs_dcd, n_atoms) as W:
                for frame_idx in bs:
                    pooled_u.trajectory[frame_idx]
                    W.write(pooled_all_atoms)

            try:
                chk      = mda.Universe(ref_pdb, bs_dcd)
                n_written = len(chk.trajectory)
                if n_written != NSAMPLE:
                    raise ValueError(f"Expected {NSAMPLE} frames, got {n_written}")
                log.info(f"    bootstrap {irepeat+1:2d}/{NREPEAT} written "
                         f"({n_written} frames verified) → {os.path.basename(bs_dcd)}")
                break
            except Exception as e:
                log.warning(f"    ⚠ Attempt {attempt}/{max_attempts} failed "
                            f"for bootstrap {irepeat+1}: {e}")
                if attempt == max_attempts:
                    log.error(f"    ✗ bootstrap {irepeat+1} could not be written "
                              f"after {max_attempts} attempts — skipping.")
                    bootstrap_dcds[-1] = None

    # ── Clean up temp files ────────────────────────────────────────────────
    log.info("  Removing temporary pooled DCDs ...")
    for temp_dcd in temp_dcds:
        if os.path.exists(temp_dcd):
            os.remove(temp_dcd)

    return ref_pdb, bootstrap_dcds, system_out_dir


# ═════════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════════

log.info("=" * 65)
log.info("  TM-aligned RMSF  –  Bootstrap Analysis")
log.info(f"  System      : {system_name}")
log.info(f"  Alignment   : {align_type}")
log.info(f"  Skip ns     : {skip_ns}")
log.info(f"  Bootstrap   : {NREPEAT} repeats × {NSAMPLE} frames  (seed {CONTROL_SEED})")
log.info(f"  Binding site: {get_binding_site_residues(system_name)}")
log.info(f"  sim_dir     : {sim_dir}")
log.info(f"  output_dir  : {output_dir}")
log.info(f"  Python      : {sys.executable}")
log.info("=" * 65)

# ── 1. Discover trajectories ──────────────────────────────────────────────────
log.info("\n[Step 1] Discovering trajectories ...")
trajectories = discover_trajectories(sim_dir, system_name, log)

if not trajectories:
    log.error("No trajectories found — aborting.")
    sys.exit(1)

# ── 2. Pool segments and generate bootstrap DCDs ──────────────────────────────
log.info("\n[Step 2] Pooling segments and generating bootstrap samples ...")
try:
    ref_pdb, bootstrap_dcds, system_out_dir = pool_and_bootstrap(
        trajectories, system_name, output_dir, log, skip_ns=skip_ns)
except Exception as e:
    log.error(f"Bootstrap preparation failed: {e}")
    import traceback
    log.error(traceback.format_exc())
    sys.exit(1)

# ── 3. TM-aligned RMSF on each bootstrap DCD ─────────────────────────────────
log.info(f"\n[Step 3] Computing TM-aligned RMSF on {len(bootstrap_dcds)} "
         f"bootstrap samples ...")
bootstrap_results = {}

for i, bs_dcd in enumerate(bootstrap_dcds, 1):
    if bs_dcd is None:
        log.warning(f"\n  [{i:2d}/{NREPEAT}] Bootstrap {i} : skipped (write failed)")
        continue

    log.info(f"\n  [{i:2d}/{NREPEAT}] Bootstrap {i} : {os.path.basename(bs_dcd)}")

    try:
        resids, resnames, rmsf_values, \
        bs_resids, bs_resnames, bs_rmsf_values = mda_rmsf_bootstrap.calc_receptor_rmsf_vmd(
            pdb_file    = ref_pdb,
            dcd_file    = bs_dcd,
            align_type  = align_type,
            skip_ns     = 0,        # frames already randomly sampled; skip nothing
            system_name = system_name,
        )

        if resids is None:
            log.warning(f"  ❌ Bootstrap {i}: RMSF returned None — skipping.")
            continue

        bootstrap_results[f"bootstrap_{i:02d}"] = {
            'resids':      resids,
            'resnames':    resnames,
            'rmsf':        rmsf_values,
            'bs_resids':   bs_resids,
            'bs_resnames': bs_resnames,
            'bs_rmsf':     bs_rmsf_values,
            'dcd_file':    bs_dcd,
        }
        log.info(f"  ✅ Bootstrap {i} done  |  "
                 f"mean RMSF = {np.mean(rmsf_values):.2f} Å  |  "
                 f"mean BS RMSF = {np.mean(bs_rmsf_values):.2f} Å")

    except Exception as e:
        log.error(f"  ❌ Bootstrap {i} failed: {e}")
        import traceback
        log.error(traceback.format_exc())

# ── 4. Save results ───────────────────────────────────────────────────────────
log.info(f"\n[Step 4] Saving results ...")
output_pkl = os.path.join(
    output_dir,
    f"RMSF_TM_{system_name}_aligned_by_{align_type}_bootstrap.pkl")

with open(output_pkl, 'wb') as fp:
    pickle.dump({
        'system':                system_name,
        'align_type':            align_type,
        'nrepeat':               NREPEAT,
        'nsample':               NSAMPLE,
        'skip_ns':               skip_ns,
        'control_seed':          CONTROL_SEED,
        'ref_pdb':               ref_pdb,
        'binding_site_residues': get_binding_site_residues(system_name),
        'bootstrap_results':     bootstrap_results,
    }, fp, protocol=pickle.HIGHEST_PROTOCOL)

log.info(f"  ✅ Saved → {output_pkl}")
log.info(f"     Successful samples : {len(bootstrap_results)} / {NREPEAT}")

# ── 5. Summary statistics ─────────────────────────────────────────────────────
if bootstrap_results:
    # Full receptor RMSF summary
    all_rmsf  = np.array([v['rmsf'] for v in bootstrap_results.values()])
    mean_rmsf = np.mean(all_rmsf, axis=0)
    std_rmsf  = np.std( all_rmsf, axis=0)

    first_key = list(bootstrap_results.keys())[0]
    resids    = bootstrap_results[first_key]['resids']
    resnames  = bootstrap_results[first_key]['resnames']

    log.info(f"\n  Full Receptor RMSF Summary  "
             f"(TM-aligned, {len(bootstrap_results)} samples)")
    log.info(f"  {'Resid':<8} {'Resname':<10} "
             f"{'Mean RMSF (Å)':>14} {'Std RMSF (Å)':>13}")
    log.info(f"  {'-'*48}")
    for j, (rid, rname) in enumerate(zip(resids, resnames)):
        log.info(f"  {rid:<8} {rname:<10} "
                 f"{mean_rmsf[j]:>14.3f} {std_rmsf[j]:>13.3f}")
    log.info(f"\n  Overall mean RMSF : {np.mean(mean_rmsf):.3f} Å")
    log.info(f"  Overall std  RMSF : {np.mean(std_rmsf):.3f} Å")

    # Binding site RMSF summary
    bs_rmsf_arrays = [v['bs_rmsf'] for v in bootstrap_results.values()
                      if v.get('bs_rmsf') is not None and len(v['bs_rmsf']) > 0]

    if bs_rmsf_arrays:
        all_bs_rmsf  = np.array(bs_rmsf_arrays)
        mean_bs_rmsf = np.mean(all_bs_rmsf, axis=0)
        std_bs_rmsf  = np.std( all_bs_rmsf, axis=0)
        bs_resids    = bootstrap_results[first_key]['bs_resids']
        bs_resnames  = bootstrap_results[first_key]['bs_resnames']

        log.info(f"\n  Binding Site RMSF Summary  "
                 f"({len(bs_rmsf_arrays)} samples)")
        log.info(f"  {'Resid':<8} {'Resname':<10} "
                 f"{'Mean RMSF (Å)':>14} {'Std RMSF (Å)':>13}")
        log.info(f"  {'-'*48}")
        for j, (rid, rname) in enumerate(zip(bs_resids, bs_resnames)):
            log.info(f"  {rid:<8} {rname:<10} "
                     f"{mean_bs_rmsf[j]:>14.3f} {std_bs_rmsf[j]:>13.3f}")
        log.info(f"\n  Overall mean BS RMSF : {np.mean(mean_bs_rmsf):.3f} Å")
        log.info(f"  Overall std  BS RMSF : {np.mean(std_bs_rmsf):.3f} Å")

# ── (Optional) remove bootstrap DCDs after saving ─────────────────────────────
# Uncomment to save disk space once the pickle is verified.
# log.info("\nCleaning up bootstrap DCDs ...")
# for bs_dcd in bootstrap_dcds:
#     if bs_dcd and os.path.exists(bs_dcd):
#         os.remove(bs_dcd)

log.info("\n✅ All done.")
