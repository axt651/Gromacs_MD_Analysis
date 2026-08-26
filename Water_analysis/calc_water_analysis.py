"""
Purpose: Calculate pocket-water occupancy, residence, and bridges from full-system XTC files.
Usage: python calc_water_analysis.py -calc_system system_1 -sim_dir /path/to/simulations
"""

import os
import glob
import pickle
import argparse
import mdanalysis_water_analysis

parser = argparse.ArgumentParser()
parser.add_argument('-calc_system', required=True, help='System name')
parser.add_argument('-sim_dir', default="/path/to/simulations")
parser.add_argument('-pocket_cutoff', type=float, default=5.0)
parser.add_argument('-intermittent_tolerance', type=int, default=2)
args = parser.parse_args()

system_name = args.calc_system
sim_dir = args.sim_dir

cutoff_folder = f"{args.pocket_cutoff:g}-angstrom"
analysis_dir = os.path.join(
    "/path/to/analysis/water",
    cutoff_folder
)
os.makedirs(analysis_dir, exist_ok=True)

# System configuration
SYSTEM_CONFIG = {
    "system_1": {"folder": "system_1", "md_path": "MD/production", "dcd_name": "system_1*.dcd"},
    "system_2": {"folder": "system_2", "md_path": "MD/production", "dcd_name": "system_2*.dcd"},
    "system_3": {"folder": "system_3", "md_path": "MD/production", "dcd_name": "system_3*.dcd"},
}


def discover_xtc_trajectories(sim_dir, system_name):
    """
    Discover XTC trajectory files with full system (including waters).
    Uses the *_nojump.xtc files from analysis/full_system/ — these
    contain protein + ligand + waters and are ready for water analysis.
    """
    if system_name not in SYSTEM_CONFIG:
        print(f"ERROR: Unknown system '{system_name}'")
        return []

    config = SYSTEM_CONFIG[system_name]
    md_base = os.path.join(sim_dir, config["folder"], config["md_path"])

    if not os.path.exists(md_base):
        print(f"ERROR: MD directory not found: {md_base}")
        return []

    trajectories = []

    for item in sorted(os.listdir(md_base)):
        if not item.startswith("prod"):
            continue

        prod_path = os.path.join(md_base, item)
        if not os.path.isdir(prod_path):
            continue

        # Full system XTC files (protein + ligand + waters)
        full_system_path = os.path.join(prod_path, "analysis", "full_system")

        if not os.path.exists(full_system_path):
            print(f"⚠ {item}: No analysis/full_system directory")
            continue

        # Find nojump XTC files — pattern matches all systems
        search_path = os.path.join(full_system_path, "*_nojump.xtc")
        print(f"  Searching: {search_path}")
        nojump_xtcs = sorted(glob.glob(search_path))

        if not nojump_xtcs:
            print(f"⚠ {item}: No *_nojump.xtc files found")
            continue

        # Find topology PDB
        pdb_path = os.path.join(full_system_path, "pdb")
        topology_files = glob.glob(os.path.join(pdb_path, "*_with_chains.pdb"))

        if not topology_files:
            print(f"⚠ {item}: No topology PDB found in {pdb_path}")
            continue

        topology = topology_files[0]

        # Validate files
        valid_xtcs = []
        total_size = 0
        for xtc in nojump_xtcs:
            if os.path.exists(xtc):
                size = os.path.getsize(xtc)
                if size > 1000:  # At least 1KB
                    valid_xtcs.append(xtc)
                    total_size += size

        if not valid_xtcs:
            print(f"⚠ {item}: No valid XTC files")
            continue

        replica_name = f"{system_name}_{item}"
        trajectories.append({
            'replica_name': replica_name,
            'replica_path': prod_path,
            'topology': topology,
            'trajectories': valid_xtcs,  # List of XTC files
            'n_files': len(valid_xtcs),
            'total_size_mb': total_size / 1e6
        })

        print(f"✓ Found {item}: {len(valid_xtcs)} XTC files ({total_size/1e6:.1f} MB)")

    print(f"\nFound {len(trajectories)} replicas for {system_name}\n")
    return trajectories


def analyze_water_for_system(trajectories, pocket_cutoff=5.0,
                             intermittent_tolerance=2):
    """Run water analysis for all trajectories of a system using XTC files."""

    results = {
        'occupancy': {},
        'residence': {},
        'bridges': {},
        'metadata': {
            'pocket_cutoff': pocket_cutoff,
            'intermittent_tolerance': intermittent_tolerance,
            'file_format': 'XTC (full system with waters)',
            'water_model': 'TP3',
            'pocket': 'orthosteric (LIG/LIG2 only)'
        }
    }

    for i, traj in enumerate(trajectories, 1):
        print(f"\n{'='*70}")
        print(f"[{i}/{len(trajectories)}] {traj['replica_name']}")
        print(f"  Topology: {os.path.basename(traj['topology'])}")
        print(f"  XTC files: {traj['n_files']} ({traj['total_size_mb']:.1f} MB)")
        print(f"{'='*70}")

        try:
            water_results = mdanalysis_water_analysis.full_water_analysis(
                topology=traj['topology'],
                trajectory=traj['trajectories'],  # Pass list of DCD files
                pocket_cutoff=pocket_cutoff,
                water_sel="resname TP3",
                analyze_occupancy=True,
                analyze_residence=True,
                analyze_bridges=True,
                intermittent_tolerance=intermittent_tolerance
            )

            replica_path = traj['replica_path']
            results['occupancy'][replica_path] = water_results['occupancy']
            results['residence'][replica_path] = water_results['residence']
            results['bridges'][replica_path] = water_results['bridges']

            print(f"✅ {traj['replica_name']} complete!\n")

        except Exception as e:
            print(f"❌ ERROR processing {traj['replica_name']}: {e}")
            import traceback
            traceback.print_exc()
            continue

    return results


# Main execution
print("\n" + "="*70)
print(f"WATER THERMODYNAMICS ANALYSIS - {system_name}")
print("Analyzing ORTHOSTERIC pocket only (LIG/LIG2 ligands)")
print("="*70 + "\n")

trajectories = discover_xtc_trajectories(sim_dir, system_name)

if not trajectories:
    print("❌ No trajectories found!")
    print("\nTroubleshooting:")
    print("  1. Check if analysis/full_system/ directories exist")
    print("  2. Look for *_nojump.xtc files inside analysis/full_system/")
    print("  3. Verify *_with_chains.pdb exists in pdb/ subdirectory")
    exit(1)

print(f"Starting analysis with parameters:")
print(f"  • Pocket: Orthosteric (LIG/LIG2 only)")
print(f"  • Pocket cutoff: {args.pocket_cutoff} Å")
print(f"  • Intermittent tolerance: {args.intermittent_tolerance} frames")
print(f"  • File format: XTC (full system with waters)")
print(f"  • Water model: TP3\n")

results = analyze_water_for_system(
    trajectories,
    pocket_cutoff=args.pocket_cutoff,
    intermittent_tolerance=args.intermittent_tolerance
)

# Save results
output_file = os.path.join(analysis_dir, f"water_analysis_{system_name}_OBS_XTC.pkl")

with open(output_file, 'wb') as fp:
    pickle.dump(results, fp, protocol=pickle.HIGHEST_PROTOCOL)

print(f"\n{'='*70}")
print(f"✅ ANALYSIS COMPLETE!")
print(f"📁 Results saved to: {output_file}")
print(f"{'='*70}\n")

log_fh.flush()
log_fh.close()
