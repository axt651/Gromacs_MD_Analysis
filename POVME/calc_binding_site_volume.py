#!/usr/bin/env python3
"""Calculate binding-site volumes with POVME3.

Usage: python calc_binding_site_volume.py -calc_system all
"""

import os
import glob
import argparse
import subprocess
import shutil

# === ARGUMENT PARSING ===
parser = argparse.ArgumentParser()
parser.add_argument('-calc_system', nargs='+', required=True, help='System name(s), "all", or "all_with_nogp"')
parser.add_argument('-sim_dir', default="/path/to/simulations", help='Base simulation directory')
parser.add_argument('-output_dir', default="/path/to/analysis/povme", help='Output directory')
parser.add_argument('-grid_spacing', default=1.0, type=float, help='Grid spacing in Angstroms')
parser.add_argument('-distance_cutoff', default=1.09, type=float, help='Distance cutoff in Angstroms')
args = parser.parse_args()

system_names_input = args.calc_system
sim_dir = args.sim_dir
analysis_dir = args.output_dir
grid_spacing = args.grid_spacing
distance_cutoff = args.distance_cutoff

# === SYSTEM CONFIGURATION ===
SYSTEM_CONFIG = {
    "system_1": {"folder": "system_1", "md_path": "MD/production", "ligand": "LIG"},
    "system_2": {"folder": "system_2", "md_path": "MD/production", "ligand": "LIG"},
    "system_3": {"folder": "system_3", "md_path": "MD/production", "ligand": "LIG2"},
}

# Handle "all" keyword
if "all" in system_names_input or "all_with_nogp" in system_names_input:
    system_names = list(SYSTEM_CONFIG)
else:
    system_names = system_names_input

# === CREATE ANALYSIS DIRECTORY ===
if not os.path.exists(analysis_dir):
    os.makedirs(analysis_dir)


def discover_trajectories(sim_dir, system_name):
    """Discover all trajectory PDB files for a given system."""
    if system_name not in SYSTEM_CONFIG:
        print("ERROR: Unknown system '%s'" % system_name)
        return []

    config = SYSTEM_CONFIG[system_name]
    md_base = os.path.join(sim_dir, config["folder"], config["md_path"])

    if not os.path.exists(md_base):
        print("ERROR: MD directory not found: %s" % md_base)
        return []

    trajectories = []

    # Find all prod* directories
    for item in sorted(os.listdir(md_base)):
        if not item.startswith("prod"):
            continue

        prod_path = os.path.join(md_base, item)
        if not os.path.isdir(prod_path):
            continue

        pdb_dir = os.path.join(prod_path, "analysis", "protein_lig", "pdb")

        if not os.path.exists(pdb_dir):
            print("  WARNING: Skipping %s: PDB directory not found" % item)
            continue

        # Find all PDB files in this directory
        pdb_files_unsorted = glob.glob(os.path.join(pdb_dir, "*.pdb"))

        # Sort numerically by extracting frame numbers from filename
        # Expected format: frame_e0_30.pdb, frame_e30_60.pdb, etc.
        import re
        def extract_frame_number(filename):
            basename = os.path.basename(filename)
            # Extract first number after 'e' (start frame)
            match = re.search(r'_e(\d+)_', basename)
            if match:
                return int(match.group(1))
            # Fallback to alphabetical if pattern doesn't match
            return 0

        pdb_files = sorted(pdb_files_unsorted, key=extract_frame_number)

        if not pdb_files:
            print("  WARNING: Skipping %s: No PDB files found" % item)
            continue

        replica_name = "%s_%s" % (system_name, item) if item != "prod" else system_name

        trajectories.append({
            'replica_name': replica_name,
            'replica_path': prod_path,
            'pdb_dir': pdb_dir,
            'pdb_files': pdb_files,
            'num_frames': len(pdb_files)
        })

        print("  Found %s: %d PDB frames" % (item, len(pdb_files)))

    print("\nFound %d trajectories for %s\n" % (len(trajectories), system_name))
    return trajectories


def create_multi_frame_pdb(pdb_files, output_file):
    """Combine multiple PDB files into a single multi-frame PDB trajectory."""
    print("  Creating multi-frame PDB with %d frames..." % len(pdb_files))

    with open(output_file, 'w') as outf:
        for i, pdb_file in enumerate(pdb_files):
            with open(pdb_file, 'r') as inf:
                lines = inf.readlines()

                # Write MODEL line
                outf.write("MODEL     %4d\n" % (i+1))

                # Write all non-END lines
                for line in lines:
                    if not line.startswith("END"):
                        outf.write(line)

                # Write ENDMDL
                outf.write("ENDMDL\n")

        # Write final END
        outf.write("END\n")

    print("  Created: %s" % output_file)


def create_povme_config(traj_pdb_file, output_prefix, ligand_resname, grid_spacing, distance_cutoff):
    """Create POVME configuration file."""

    config_content = """# POVME 3.0 Configuration File
# Auto-generated for receptor binding site volume analysis

# Grid spacing
GridSpacing            %s

# Define pocket by ligand
DefinePocketByLigand   %s

# Input trajectory
PDBFileName            %s

# Distance cutoff
DistanceCutoff         %s

# Convex hull exclusion
ConvexHullExclusion    first

# Contiguous points criteria
ContiguousPointsCriteria    3

# Number of processors
NumProcessors          4

# Output settings
OutputFilenamePrefix   %s

# Compression
CompressOutput         false
""" % (grid_spacing, ligand_resname, traj_pdb_file, distance_cutoff, output_prefix)

    return config_content


def run_povme_analysis(trajectories, ligand_resname, grid_spacing, distance_cutoff, analysis_dir):
    """Run POVME analysis on all discovered trajectories."""

    results = {}

    for i, traj in enumerate(trajectories, 1):
        print("\n" + "="*70)
        print("[%d/%d] Processing: %s" % (i, len(trajectories), traj['replica_name']))
        print("="*70)

        # Create replica-specific output directory
        replica_output_dir = os.path.join(analysis_dir, traj['replica_name'])
        if not os.path.exists(replica_output_dir):
            os.makedirs(replica_output_dir)

        # Create multi-frame PDB trajectory
        traj_pdb_file = os.path.join(replica_output_dir, "%s_trajectory.pdb" % traj['replica_name'])
        create_multi_frame_pdb(traj['pdb_files'], traj_pdb_file)

        # Create POVME config file
        config_file = os.path.join(replica_output_dir, "%s_povme.ini" % traj['replica_name'])
        output_prefix = os.path.join(replica_output_dir, "%s_" % traj['replica_name'])

        config_content = create_povme_config(
            traj_pdb_file,
            output_prefix,
            ligand_resname,
            grid_spacing,
            distance_cutoff
        )

        with open(config_file, 'w') as f:
            f.write(config_content)

        print("\n  Created config: %s" % config_file)

        # Run POVME
        print("\n  Running POVME3...")
        try:
            result = subprocess.Popen(
                ['POVME3.py', config_file],
                cwd=replica_output_dir,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE
            )

            stdout, stderr = result.communicate()

            if result.returncode == 0:
                print("  POVME completed successfully!")

                # Check for volume output file
                volume_file = "%svolume_trajectory.pdb" % output_prefix
                if os.path.exists(volume_file):
                    print("  Volume trajectory created: %s" % volume_file)

                results[traj['replica_name']] = {
                    'status': 'success',
                    'output_dir': replica_output_dir,
                    'num_frames': traj['num_frames']
                }
            else:
                print("  POVME failed!")
                print("  Error: %s" % stderr)
                results[traj['replica_name']] = {'status': 'failed', 'error': stderr}

        except Exception as e:
            print("  Error running POVME: %s" % str(e))
            results[traj['replica_name']] = {'status': 'error', 'error': str(e)}

    return results


# === MAIN EXECUTION ===
print("\n" + "="*70)
print("POVME3 Binding Site Volume Analysis")
print("="*70)
print("Systems: %s" % ', '.join(system_names))
print("Grid spacing: %.1f A" % grid_spacing)
print("Distance cutoff: %.2f A" % distance_cutoff)
print("Output directory: %s" % analysis_dir)
print("="*70 + "\n")

all_results = {}

for system_name in system_names:
    print("\n" + "#"*70)
    print("# PROCESSING SYSTEM: %s" % system_name)
    print("#"*70)

    if system_name not in SYSTEM_CONFIG:
        print("ERROR: Unknown system '%s'" % system_name)
        print("Available systems: %s" % ', '.join(list(SYSTEM_CONFIG.keys())))
        continue

    ligand_resname = SYSTEM_CONFIG[system_name]["ligand"]
    print("Ligand residue name: %s\n" % ligand_resname)

    # Discover trajectories
    trajectories = discover_trajectories(sim_dir, system_name)

    if not trajectories:
        print("No trajectories found for %s!\n" % system_name)
        continue

    # Run POVME analysis
    results = run_povme_analysis(
        trajectories,
        ligand_resname,
        grid_spacing,
        distance_cutoff,
        analysis_dir
    )

    all_results[system_name] = results

# Print summary
print("\n" + "="*70)
print("SUMMARY")
print("="*70)
for system_name, results in list(all_results.items()):
    print("\n%s:" % system_name)
    for replica_name, result in list(results.items()):
        status = result['status']
        if status == 'success':
            print("  SUCCESS: %s (%d frames)" % (replica_name, result['num_frames']))
        else:
            print("  %s: %s" % (status.upper(), replica_name))
print("="*70 + "\n")

print("All results saved to: %s" % analysis_dir)
print("\nTo visualize results in VMD:")
print("  cd %s/<replica_name>" % analysis_dir)
print("  vmd -m <replica_name>_volume_trajectory.pdb <replica_name>_trajectory.pdb")
