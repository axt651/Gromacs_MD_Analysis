#!/usr/bin/env python3
"""
Automatically discovers and converts XTC trajectories to DCD for all production runs.
Scans for 'prod*' directories within simulation system folders and processes them.
"""

import os
import sys
import glob
import logging
import warnings
import re
from pathlib import Path
from tqdm import tqdm
import MDAnalysis as mda

# Suppress benign MDAnalysis warnings
warnings.filterwarnings(
    "ignore",
    message="Failed to guess the mass for the following atom types",
    category=UserWarning,
    module="MDAnalysis.topology.guessers"
)

# ──────────────────────────────────────────────────────────────
# USER SETTINGS
# Edit these dummy values to match the local directory layout.
# ------------------------------------------------------------
base_dir = "/path/to/simulations"
SYSTEM_PATTERNS = ["system_1", "system_2", "system_3"]
output_base_dir = "/path/to/analysis/dcd"
COMMON_LIGANDS = ["LIG", "LIG2"]

# Setup shared logger
tf_logger = logging.getLogger("dcd_converter_auto")
tf_logger.setLevel(logging.INFO)
# Console handler
tf_ch = logging.StreamHandler(sys.stdout)
tf_ch.setFormatter(logging.Formatter('[%(asctime)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S'))
tf_logger.addHandler(tf_ch)

def check_xtc_integrity(xtc_file):
    """
    Check if an XTC file can be read properly.
    Returns (is_valid, n_frames, error_message)
    """
    try:
        # Try to create a minimal universe just to test the XTC
        u_test = mda.Universe(xtc_file)
        n_frames = len(u_test.trajectory)

        # Try to read the first and last frames
        u_test.trajectory[0]
        u_test.trajectory[-1]

        return True, n_frames, None
    except Exception as e:
        return False, 0, str(e)

def discover_and_validate_nojump_files(system_path):
    """
    Return a dict with validated no-jump trajectories and reference PDB from analysis folder.
    Filters out corrupted XTC files.
    """
    analysis_path = os.path.join(system_path, "analysis", "full_system")
    pdb_path = os.path.join(analysis_path, "pdb")

    # Look for no-jump trajectories with pattern *_nojump.xtc
    all_nojump = glob.glob(os.path.join(analysis_path, "*_nojump.xtc"))

    def extract_time_key(f):
        # Prefer the _eSTART_ pattern for sorting
        match = re.search(r'_e(\d+)_', os.path.basename(f))
        if match:
            return int(match.group(1))
        # Fallback to natural sort for other patterns
        return [int(text) if text.isdigit() else text.lower()
                for text in re.split('([0-9]+)', f)]

    nojump_xtcs = sorted(all_nojump, key=extract_time_key)

    # Look for reference PDB with chains
    ref_pdbs = glob.glob(os.path.join(pdb_path, "*_with_chains.pdb"))

    if not nojump_xtcs:
        tf_logger.warning(f"No *_nojump.xtc files found in {analysis_path}")
        return None

    if not ref_pdbs:
        tf_logger.warning(f"No *_with_chains.pdb files found in {pdb_path}")
        return None

    # Validate each XTC file
    valid_xtcs = []
    corrupted_xtcs = []
    total_frames = 0

    tf_logger.info(f"Validating {len(nojump_xtcs)} XTC files...")
    for xtc in nojump_xtcs:
        is_valid, n_frames, error_msg = check_xtc_integrity(xtc)
        if is_valid:
            valid_xtcs.append(xtc)
            total_frames += n_frames
            tf_logger.info(f"✓ {os.path.basename(xtc)}: {n_frames} frames")
        else:
            corrupted_xtcs.append((xtc, error_msg))
            tf_logger.error(f"✗ {os.path.basename(xtc)}: {error_msg}")

    if not valid_xtcs:
        tf_logger.error("No valid XTC files found!")
        return None

    return {
        'nojump_xtcs': valid_xtcs,  # List of validated no-jump .xtc files
        'ref_pdb': ref_pdbs[0],  # Reference PDB with chains
        'corrupted_xtcs': corrupted_xtcs,  # List of corrupted files for reporting
        'total_frames': total_frames
    }

def convert_to_dcd_robust(system_name, system_path):
    """
    Robust version of convert_to_dcd with enhanced error handling.
    Automatically searches for ligands from COMMON_LIGANDS.
    """
    files = discover_and_validate_nojump_files(system_path)
    if not files:
        tf_logger.error(f"{system_name}: No valid no-jump trajectories or reference PDB found")
        return None

    nojump_xtcs = files['nojump_xtcs']
    ref_pdb = files['ref_pdb']
    corrupted_xtcs = files['corrupted_xtcs']

    tf_logger.info(f"{system_name}: Found {len(nojump_xtcs)} valid no-jump trajectories")
    tf_logger.info(f"{system_name}: Using reference PDB: {os.path.basename(ref_pdb)}")

    # Calculate time range from FILENAMES (e.g., _e1800_1830_)
    try:
        all_times = []
        for xtc in nojump_xtcs:
            # Match pattern like _e1800_1830_ or _e0_30_
            match = re.search(r'_e(\d+)_(\d+)_', os.path.basename(xtc))
            if match:
                all_times.append(int(match.group(1)))
                all_times.append(int(match.group(2)))

        if all_times:
            start_time = min(all_times)
            end_time = max(all_times)
            time_suffix = f"_e{start_time}_{end_time}"
            tf_logger.info(f"{system_name}: Determined time range from filenames: {start_time} - {end_time} ns")
        else:
            tf_logger.warning(f"{system_name}: No time patterns found in filenames, falling back to data timestamps")
            # Fallback to internal data timestamps if filename parsing fails
            u_temp = mda.Universe(ref_pdb, nojump_xtcs)
            u_temp.trajectory[0]
            start_time = int(u_temp.trajectory.time / 1000)
            u_temp.trajectory[-1]
            end_time = int(u_temp.trajectory.time / 1000)
            time_suffix = f"_e{start_time}_{end_time}"
    except Exception as e:
        tf_logger.warning(f"{system_name}: Could not determine time range from filenames or data: {e}")
        time_suffix = ""

    dcd_path = os.path.join(system_path, f"{system_name}{time_suffix}.dcd")
    sel_pdb = os.path.join(system_path, f"{system_name}{time_suffix}_sel.pdb")

    # Load Universe with reference PDB and validated no-jump trajectories
    try:
        tf_logger.info(f"{system_name}: Loading Universe...")
        u = mda.Universe(ref_pdb, nojump_xtcs)
    except Exception as e:
        tf_logger.error(f"{system_name}: Failed to load Universe even with validated files: {e}")
        return None

    # Select only protein and ligand atoms
    protein_sel = u.select_atoms("protein")

    # Automatic ligand discovery
    ligand_sel = None
    found_ligands = []

    for lig_name in COMMON_LIGANDS:
        try_sel = u.select_atoms(f"resname {lig_name}")
        if len(try_sel) > 0:
            if ligand_sel is None:
                ligand_sel = try_sel
            else:
                ligand_sel = ligand_sel + try_sel
            found_ligands.append(lig_name)
            tf_logger.info(f"{system_name}: Found {len(try_sel)} atoms for ligand {lig_name}")

    if ligand_sel is None or len(ligand_sel) == 0:
        tf_logger.error(f"{system_name}: No ligand atoms found. Available resnames: {set(u.atoms.resnames)}")
        return None

    # Combine protein and ligand
    sel = protein_sel + ligand_sel
    tf_logger.info(f"{system_name}: Selected {len(protein_sel)} protein + {len(ligand_sel)} ligand atoms (total: {len(sel)})")

    # Write protein+ligand selection PDB
    tf_logger.info(f"{system_name}: Writing selection PDB → {sel_pdb}")
    try:
        sel.write(sel_pdb)
    except Exception as e:
        tf_logger.error(f"{system_name}: Failed to write selection PDB: {e}")
        return None

    # Write protein+ligand DCD
    tf_logger.info(f"{system_name}: Writing DCD with time range {time_suffix} → {dcd_path}")
    try:
        with mda.Writer(dcd_path, sel.n_atoms) as W:
            for ts in tqdm(u.trajectory, desc=f"{system_name} DCD"):
                W.write(sel)
    except Exception as e:
        tf_logger.error(f"{system_name}: Failed to write DCD: {e}")
        return None

    tf_logger.info(f"{system_name}: Successfully created DCD file with {len(u.trajectory)} frames")

    return {
        system_name: {
            'status': 'success',
            'ligand': found_ligands,
            'n_frames': len(u.trajectory),
            'n_atoms': len(sel),
            'dcd_path': dcd_path,
            'sel_pdb_path': sel_pdb,
            'corrupted_files': len(corrupted_xtcs),
            'valid_files': len(nojump_xtcs),
            'path': system_path
        }
    }

def discover_all_systems(base_path, patterns=None):
    """
    Search for all 'prod*' directories in simulation system folders.
    If patterns are provided, only folders matching at least one pattern will be processed.
    Returns a dict {system_name: system_path}
    """
    discovered_systems = {}

    # Simulation folders are directories in base_path (excluding ANALYSIS and analysis)
    potential_system_folders = [f for f in glob.glob(os.path.join(base_path, "*")) if os.path.isdir(f)]

    for sys_folder in potential_system_folders:
        folder_name = os.path.basename(sys_folder)

        # Map each configured pattern to possible folder or subfolder layouts.

        relevant_patterns = []
        if patterns:
            for p in patterns:
                # If pattern is system_1, it matches folder system_1 or system_1-no-gp etc
                if p.startswith(folder_name):
                    relevant_patterns.append(p)

            if not relevant_patterns:
                continue

        if folder_name.lower() in ["analysis", "example_project"]:
            continue

        # Strategy: Find all 'MD' folders within this system folder up to 2 levels deep
        # Level 1: sys_folder/MD
        # Level 2: sys_folder/*/MD
        md_candidates = glob.glob(os.path.join(sys_folder, "MD")) + \
                        glob.glob(os.path.join(sys_folder, "*", "MD"))

        for md_path in md_candidates:
            if not os.path.isdir(md_path):
                continue

            # Look for simulation subfolders below each MD directory.
            subfolders = [f for f in glob.glob(os.path.join(md_path, "*")) if os.path.isdir(f)]

            for sub in subfolders:
                sub_name = os.path.basename(sub)
                # Look for prod directories inside each subfolder
                prod_dirs = sorted(glob.glob(os.path.join(sub, "prod*")))
                for prod in prod_dirs:
                    if not os.path.isdir(prod):
                        continue

                    # Check if it contains the analysis/full_system folder
                    if os.path.exists(os.path.join(prod, "analysis", "full_system")):
                        prod_name = os.path.basename(prod)

                        # Determine unique name
                        # We try to match with one of the relevant_patterns
                        # Example: folder_name=system_1, sub_name=system_1, prod_name=prod
                        # An optional intermediate directory becomes part of the label.

                        intermediate = ""
                        parts = Path(md_path).parts
                        if parts[-2] != folder_name:
                            intermediate = parts[-2]

                        unique_name = folder_name
                        if intermediate:
                            unique_name += f"-{intermediate}"

                        if prod_name != "prod":
                            unique_name += f"_{prod_name}"

                        # If patterns are specified, only keep if it matches one
                        if patterns:
                            matched_p = False
                            for p in relevant_patterns:
                                # Loose match: unique_name might be system_1_prod_r1
                                # but pattern is system_1
                                if p in unique_name:
                                    matched_p = True
                                    break
                            if not matched_p:
                                # Also check if simple folder_name matches a pattern
                                # (for systems without intermediate levels)
                                if folder_name in patterns and not intermediate:
                                    pass
                                else:
                                    continue

                        discovered_systems[unique_name] = prod

    return discovered_systems

if __name__ == '__main__':
    # Ensure the output directory exists
    os.makedirs(output_base_dir, exist_ok=True)

    if SYSTEM_PATTERNS:
        tf_logger.info(f"Scanning for systems matching patterns {SYSTEM_PATTERNS} in {base_dir}...")
    else:
        tf_logger.info(f"Scanning for all systems in {base_dir}...")

    all_discovered = discover_all_systems(base_dir, SYSTEM_PATTERNS)
    tf_logger.info(f"Discovered {len(all_discovered)} potential production systems.")

    summaries = {}

    for name, path in sorted(all_discovered.items()):
        # Set up per-system logging to file in output directory
        log_file = os.path.join(output_base_dir, f"{name}.log")
        fh = logging.FileHandler(log_file, mode='w')
        fh.setFormatter(logging.Formatter('[%(asctime)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S'))
        tf_logger.addHandler(fh)

        try:
            tf_logger.info(f"--- Starting DCD conversion for {name} ---")
            tf_logger.info(f"Path: {path}")

            res = convert_to_dcd_robust(name, path)

            if res:
                summaries.update(res)
                # Write individual summary
                summary_log = os.path.join(output_base_dir, f"{name}_summary.log")
                with open(summary_log, 'w') as sf:
                    sf.write(f"System: {name}\n")
                    sf.write(f"Path: {path}\n")
                    sf.write(f"Ligand: {res[name]['ligand']}\n")
                    sf.write(f"Status: {res[name]['status']}\n")
                    sf.write(f"Number of frames: {res[name]['n_frames']}\n")
                    sf.write(f"Number of atoms (protein+ligand): {res[name]['n_atoms']}\n")
                    sf.write(f"Valid XTC files used: {res[name]['valid_files']}\n")
                    sf.write(f"Corrupted XTC files excluded: {res[name]['corrupted_files']}\n")
                    sf.write(f"DCD file: {res[name]['dcd_path']}\n")
                    sf.write(f"Selection PDB: {res[name]['sel_pdb_path']}\n")
                    sf.write(f"Processing completed\n")
                tf_logger.info(f"{name}: Saved summary to {summary_log}")
            else:
                summaries[name] = {
                    'status': 'failed',
                    'ligand': 'unknown',
                    'n_frames': 0,
                    'n_atoms': 0,
                    'corrupted_files': 0,
                    'valid_files': 0,
                    'path': path
                }
        except Exception as e:
            tf_logger.error(f"CRITICAL ERROR processing {name}: {e}")
            tf_logger.exception(e)
            summaries[name] = {'status': 'failed', 'path': path, 'error': str(e)}
        finally:
            tf_logger.removeHandler(fh)
            fh.close()

    # Final overall summary
    all_summary_log = os.path.join(output_base_dir, "auto_dcd_conversion_summary.log")
    with open(all_summary_log, 'w') as af:
        af.write("=== AUTO DCD CONVERSION SUMMARY ===\n\n")
        for sys_name, sys_info in sorted(summaries.items()):
            af.write(f"System: {sys_name}\n")
            af.write(f"  Path: {sys_info['path']}\n")
            af.write(f"  Status: {sys_info['status']}\n")
            af.write(f"  Ligand: {sys_info['ligand']}\n")
            if sys_info['status'] == 'success':
                af.write(f"  Frames: {sys_info['n_frames']}\n")
                af.write(f"  Valid files: {sys_info['valid_files']}\n")
            af.write("\n")

        # Summary statistics
        total_systems = len(summaries)
        successful_systems = sum(1 for info in summaries.values() if info['status'] == 'success')
        total_frames = sum(info.get('n_frames', 0) for info in summaries.values())

        af.write(f"Total systems processed: {total_systems}\n")
        af.write(f"Successful: {successful_systems}\n")
        af.write(f"Failed: {total_systems - successful_systems}\n")
        af.write(f"Total frames processed: {total_frames}\n")

    tf_logger.info(f"Done. Processed {len(summaries)} systems. Summary: {all_summary_log}")
