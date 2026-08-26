#!/usr/bin/env python3
"""
Plot RMSF for RECEPTOR systems with SELECTIVE TRAJECTORY FILTERING.
Allows you to choose which trajectories to include for each system.
"""

import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.patches as mpatches

# ======== CONFIGURATION ========
analysis_dir = "/path/to/simulations/ANALYSIS/MD/RMSF"
output_dir = os.path.join(analysis_dir, "selective_traj")

os.makedirs(output_dir, exist_ok=True)

# ======================================================================
# TRAJECTORY SELECTION CONFIGURATION
# ======================================================================
# For each system, specify which trajectories to INCLUDE
# Options:
#   - 'all': Include all available trajectories
#   - ['prod', 'prod_r1', 'prod_r2']: Include only specified trajectories
#   - []: Empty list = exclude this system entirely

TRAJECTORY_SELECTION = {
    "system_1": "all",
    "system_2": "all",
    "system_3": ["prod", "prod_r1", "prod_r2"],
}

# ======================================================================

# Systems to plot (will be filtered based on TRAJECTORY_SELECTION)
SYSTEMS = ["system_1", "system_2", "system_3"]

# Updated TM helix regions with BWI notation
TM_HELICES = [
    (21, 51, 'TM1', '1.30-1.60'),
    (58, 86, 'TM2', '2.38-2.66'),
    (93, 127, 'TM3', '3.22-3.56'),
    (136, 161, 'TM4', '4.37-4.62'),
    (192, 224, 'TM5', '5.36-5.68'),
    (265, 297, 'TM6', '6.28-6.60'),
    (310, 336, 'TM7', '7.32-7.54')
]

# Intracellular and extracellular loops
LOOPS = [
    (52, 57, 'ICL1', 'gray', 0.15),
    (87, 92, 'ECL1', 'lightblue', 0.15),
    (128, 135, 'ICL2', 'gray', 0.15),
    (162, 191, 'ECL2', 'lightblue', 0.15),
    (225, 264, 'ICL3', 'gray', 0.15),
    (298, 309, 'ECL3', 'lightblue', 0.15)
]

# UNIFIED COLOR SCHEME
COLOR_MAP = {
    "system_1": "#d62728",
    "system_2": "#1f77b4",
    "system_3": "#2ca02c",
}

# Define which systems are bound/unbound for line styling
BOUND_SYSTEMS = {"system_2", "system_3"}
UNBOUND_SYSTEMS = {"system_1"}

# Define comparison groups
COMPARISON_GROUPS = {
    "Example comparisons": [
        ("system_1", "system_2"),
        ("system_1", "system_3"),
    ]
}

print("=" * 80)
print("RECEPTOR RMSF PLOTTING - SELECTIVE TRAJECTORY FILTERING")
print("=" * 80)
print(f"Analysis dir: {analysis_dir}")
print(f"Output dir: {output_dir}\n")

# Display trajectory selection configuration
print("TRAJECTORY SELECTION CONFIGURATION:")
print("-" * 80)
for system, selection in TRAJECTORY_SELECTION.items():
    if selection == 'all':
        print(f"  {system:15s} → ALL trajectories")
    elif isinstance(selection, list) and len(selection) == 0:
        print(f"  {system:15s} → EXCLUDED (no trajectories)")
    elif isinstance(selection, list):
        print(f"  {system:15s} → {', '.join(selection)}")
print()

# Find all RMSF pickle files
pkl_files = [os.path.join(analysis_dir, f) for f in os.listdir(analysis_dir)
             if f.startswith("RMSF_") and f.endswith("_aligned_by_receptor.pkl")]

if not pkl_files:
    print("✗ No RMSF pickle files found!")
    exit(1)

print(f"Found {len(pkl_files)} RMSF files\n")

# ===================================================================
# LOAD AND FILTER DATA
# ===================================================================
def filter_trajectories(system_name, trajectories, selection_criteria):
    """
    Filter trajectories based on selection criteria.

    Parameters:
    -----------
    system_name : str
        Name of the system
    trajectories : dict
        Dictionary of trajectory data {path: data}
    selection_criteria : str or list
        'all' or list of trajectory names to include

    Returns:
    --------
    dict: Filtered trajectories
    """
    if selection_criteria == 'all':
        return trajectories

    if isinstance(selection_criteria, list) and len(selection_criteria) == 0:
        return {}

    # Filter based on trajectory names
    filtered = {}
    for traj_path, traj_data in trajectories.items():
        # Extract trajectory name from path
        # Path looks like: .../prod_r1/... or .../prod/...
        path_parts = traj_path.split(os.sep)

        # Find the 'prod*' directory in the path
        traj_name = None
        for part in path_parts:
            if part.startswith('prod'):
                traj_name = part
                break

        if traj_name is None:
            continue

        # Check if this trajectory should be included
        if traj_name in selection_criteria:
            filtered[traj_path] = traj_data

    return filtered

# Load all data and apply filters
all_data = {}
selection_summary = {}

for pkl_file in pkl_files:
    system_name = os.path.basename(pkl_file).replace("RMSF_", "").replace("_aligned_by_receptor.pkl", "")

    with open(pkl_file, 'rb') as f:
        data = pickle.load(f)

    if data and system_name in TRAJECTORY_SELECTION:
        # Apply trajectory filter
        selection = TRAJECTORY_SELECTION[system_name]
        filtered_data = filter_trajectories(system_name, data, selection)

        if filtered_data:
            all_data[system_name] = filtered_data

            # Extract trajectory names properly
            traj_names = []
            for p in filtered_data.keys():
                path_parts = p.split(os.sep)
                for part in path_parts:
                    if part.startswith('prod'):
                        traj_names.append(part)
                        break

            selection_summary[system_name] = {
                'total': len(data),
                'selected': len(filtered_data),
                'trajectories': traj_names
            }
            print(f"✓ {system_name}: {len(filtered_data)}/{len(data)} trajectories selected")

# Display detailed selection summary
print("\n" + "=" * 80)
print("SELECTION SUMMARY:")
print("=" * 80)
for system_name, summary in selection_summary.items():
    print(f"\n{system_name}:")
    print(f"  Total available: {summary['total']}")
    print(f"  Selected: {summary['selected']}")
    if summary['trajectories']:
        print(f"  Trajectories: {', '.join(summary['trajectories'])}")
print()

# Find global max RMSF for consistent y-axis
global_max_rmsf = 0
for system_name, trajectories in all_data.items():
    for traj_path, traj_data in trajectories.items():
        if 'rmsf' in traj_data:
            global_max_rmsf = max(global_max_rmsf, np.max(traj_data['rmsf']))

global_max_rmsf *= 1.1

print(f"Global max RMSF: {global_max_rmsf:.2f} Å\n")

# ===================================================================
# Helper function to add TM and loop annotations
# ===================================================================
def add_tm_and_loop_annotations(ax, global_max_rmsf):
    """Add TM helix and loop background shading with labels."""

    # Add loop shading
    for loop_start, loop_end, loop_name, color, alpha in LOOPS:
        ax.axvspan(loop_start, loop_end, alpha=alpha, color=color, zorder=0)

    # Add TM helix shading
    for tm_start, tm_end, tm_name, bwi in TM_HELICES:
        ax.axvspan(tm_start, tm_end, alpha=0.1, color='yellow', zorder=0)

    # Add TM helix labels at the top with BWI notation
    for tm_start, tm_end, tm_name, bwi in TM_HELICES:
        mid = (tm_start + tm_end) / 2
        label_text = f"{tm_name}\n{bwi}"
        ax.text(mid, global_max_rmsf * 0.97, label_text, ha='center', fontsize=8,
               bbox=dict(boxstyle='round,pad=0.4', facecolor='lightyellow', alpha=0.9, edgecolor='gray'),
               fontweight='bold')

    # Add loop labels at the bottom
    for loop_start, loop_end, loop_name, color, alpha in LOOPS:
        mid = (loop_start + loop_end) / 2
        ax.text(mid, global_max_rmsf * 0.02, loop_name, ha='center', fontsize=7,
               bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor='gray'),
               fontweight='bold')

# ===================================================================
# Plot individual systems
# ===================================================================
print("=" * 80)
print("Creating individual system plots...")
print("=" * 80)

colors_for_trajectories = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']

for system_name in sorted(all_data.keys()):
    print(f"\n📊 Plotting {system_name}...")

    trajectories = all_data[system_name]

    fig, ax = plt.subplots(figsize=(16, 7))

    # Add annotations
    add_tm_and_loop_annotations(ax, global_max_rmsf)

    # Plot each trajectory with different shades
    for i, (traj_path, traj_data) in enumerate(sorted(trajectories.items())):
        # Extract trajectory name
        traj_name = None
        for part in traj_path.split(os.sep):
            if part.startswith('prod'):
                traj_name = part
                break

        if traj_name is None:
            traj_name = os.path.basename(traj_path)

        resids = traj_data['resids']
        rmsf = traj_data['rmsf']

        color = colors_for_trajectories[i % len(colors_for_trajectories)]
        ax.plot(resids, rmsf, label=traj_name, color=color, linewidth=1.5, alpha=0.8)

    ax.set_xlabel('Residue Number', fontsize=13, fontweight='bold')
    ax.set_ylabel('RMSF (Å)', fontsize=13, fontweight='bold')

    # Add number of trajectories to title
    n_traj = len(trajectories)
    ax.set_title(f'{system_name} - Receptor (Chain R) RMSF (n={n_traj} trajectories)',
                fontsize=15, fontweight='bold')
    ax.set_ylim(0, global_max_rmsf)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(loc='upper left', fontsize=9, ncol=2, bbox_to_anchor=(0.0, 0.92))
    ax.set_xlim(0, 350)

    output_file = os.path.join(output_dir, f"{system_name}_RMSF_selective.png")
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  ✅ Saved: {output_file}")

# ===================================================================
# Create averaged example comparison plots
# ===================================================================
print("\n" + "=" * 80)
print("Creating averaged example comparison plots...")
print("=" * 80)

for gp_condition, groups in COMPARISON_GROUPS.items():
    print(f"\n📊 Creating averaged comparisons: {gp_condition}...")

    for unbound_system, bound_system in groups:
        if unbound_system not in all_data or bound_system not in all_data:
            print(f"  ⚠️  Skipping {unbound_system} vs {bound_system} - data not found")
            continue

        fig, ax = plt.subplots(figsize=(16, 7))

        # Add annotations
        add_tm_and_loop_annotations(ax, global_max_rmsf)

        # Get colors from unified COLOR_MAP
        unbound_color = COLOR_MAP[unbound_system]
        bound_color = COLOR_MAP[bound_system]

        # Calculate and plot averaged RMSF for unbound system
        unbound_trajs = all_data[unbound_system]
        all_rmsf_unbound = []
        resids = None

        for traj_path, traj_data in unbound_trajs.items():
            if resids is None:
                resids = traj_data['resids']
            all_rmsf_unbound.append(traj_data['rmsf'])

        if all_rmsf_unbound:
            avg_rmsf_unbound = np.mean(all_rmsf_unbound, axis=0)
            ax.plot(resids, avg_rmsf_unbound,
                   label=f"{unbound_system} (n={len(all_rmsf_unbound)})",
                   color=unbound_color, linewidth=2.5, alpha=0.9, linestyle='-')

        # Calculate and plot averaged RMSF for bound system
        bound_trajs = all_data[bound_system]
        all_rmsf_bound = []
        resids = None

        for traj_path, traj_data in bound_trajs.items():
            if resids is None:
                resids = traj_data['resids']
            all_rmsf_bound.append(traj_data['rmsf'])

        if all_rmsf_bound:
            avg_rmsf_bound = np.mean(all_rmsf_bound, axis=0)
            ax.plot(resids, avg_rmsf_bound,
                   label=f"{bound_system} (n={len(all_rmsf_bound)})",
                   color=bound_color, linewidth=2.5, alpha=0.9, linestyle='-')

        ax.set_xlabel('Residue Number', fontsize=13, fontweight='bold')
        ax.set_ylabel('Average RMSF (Å)', fontsize=13, fontweight='bold')
        ax.set_title(f'Example Comparison (Averaged): {unbound_system} vs {bound_system} - {gp_condition}',
                    fontsize=14, fontweight='bold')
        ax.set_ylim(0, global_max_rmsf)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.legend(loc='upper left', fontsize=11, framealpha=0.95, bbox_to_anchor=(0.0, 0.90))
        ax.set_xlim(0, 350)

        output_file = os.path.join(output_dir, f"comparison_avg_{unbound_system}_vs_{bound_system}_selective.png")
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"  ✅ Saved: {output_file}")

# ===================================================================
# Create global comparison plot
# ===================================================================
print("\n📊 Creating global comparison plot...")

fig, ax = plt.subplots(figsize=(18, 8))

# Add annotations
add_tm_and_loop_annotations(ax, global_max_rmsf)

for system_name in sorted(all_data.keys()):
    trajectories = all_data[system_name]

    # Average RMSF across all trajectories
    all_rmsf = []
    resids = None

    for traj_path, traj_data in trajectories.items():
        if resids is None:
            resids = traj_data['resids']
        all_rmsf.append(traj_data['rmsf'])

    if all_rmsf:
        avg_rmsf = np.mean(all_rmsf, axis=0)

        # Get color from unified COLOR_MAP
        color = COLOR_MAP[system_name]

        # Determine line style (solid for unbound, dashed for bound)
        if system_name in BOUND_SYSTEMS:
            linestyle = '--'
        else:
            linestyle = '-'

        ax.plot(resids, avg_rmsf,
               label=f"{system_name} (n={len(all_rmsf)})",
               color=color, linewidth=2, alpha=0.8, linestyle=linestyle)

ax.set_xlabel('Residue Number', fontsize=13, fontweight='bold')
ax.set_ylabel('Average RMSF (Å)', fontsize=13, fontweight='bold')
ax.set_title('RECEPTOR Receptor RMSF Comparison - All Systems (Selective Trajectories)',
            fontsize=15, fontweight='bold')
ax.set_ylim(0, global_max_rmsf)
ax.grid(True, alpha=0.3, linestyle='--')
ax.legend(loc='upper left', fontsize=10, ncol=2, framealpha=0.95, bbox_to_anchor=(0.0, 0.92))
ax.set_xlim(0, 350)

output_file = os.path.join(output_dir, "all_systems_RMSF_comparison_selective.png")
plt.savefig(output_file, dpi=300, bbox_inches='tight')
plt.close()

print(f"  ✅ Saved: {output_file}")

# ===================================================================
# Create with G protein systems comparison figure
# ===================================================================
print("\n📊 Creating with G protein systems comparison figure...")

fig, ax = plt.subplots(figsize=(16, 7))

# Add annotations
add_tm_and_loop_annotations(ax, global_max_rmsf)

with_gp_systems_list = ["system_1", "system_2", "system_3"]

for system_name in with_gp_systems_list:
    if system_name not in all_data:
        continue

    trajectories = all_data[system_name]

    # Calculate average RMSF
    all_rmsf = []
    resids = None

    for traj_path, traj_data in trajectories.items():
        if resids is None:
            resids = traj_data['resids']
        all_rmsf.append(traj_data['rmsf'])

    if all_rmsf:
        avg_rmsf = np.mean(all_rmsf, axis=0)

        # Get color from unified COLOR_MAP
        color = COLOR_MAP[system_name]

        ax.plot(resids, avg_rmsf,
               label=f"{system_name} (n={len(all_rmsf)})",
               color=color, linewidth=2.5, alpha=0.90, linestyle='-')

ax.set_xlabel('Residue Number', fontsize=12, fontweight='bold')
ax.set_ylabel('Average RMSF (Å)', fontsize=12, fontweight='bold')
ax.set_title('With G protein Systems Comparison (Selective Trajectories)',
            fontsize=13, fontweight='bold')
ax.set_ylim(0, global_max_rmsf)
ax.grid(True, alpha=0.3, linestyle='--')
ax.legend(loc='upper left', fontsize=11, framealpha=0.95, bbox_to_anchor=(0.0, 0.92))
ax.set_xlim(0, 350)

output_file = os.path.join(output_dir, "comparison_with_gprotein_systems_selective.png")
plt.savefig(output_file, dpi=300, bbox_inches='tight')
plt.close()

print(f"  ✅ Saved: {output_file}")

# ===================================================================
# Create alternative global comparison plot (G protein presence via line style)
# ===================================================================
print("\n📊 Creating alternative global comparison plot (G protein line style distinction)...")

fig, ax = plt.subplots(figsize=(18, 8))

# Add annotations
add_tm_and_loop_annotations(ax, global_max_rmsf)

# Define systems with and without G protein
with_gp_systems = {"system_1", "system_2"}
without_gp_systems = {"system_3"}

for system_name in sorted(all_data.keys()):
    trajectories = all_data[system_name]

    # Average RMSF across all trajectories
    all_rmsf = []
    resids = None

    for traj_path, traj_data in trajectories.items():
        if resids is None:
            resids = traj_data['resids']
        all_rmsf.append(traj_data['rmsf'])

    if all_rmsf:
        avg_rmsf = np.mean(all_rmsf, axis=0)

        # Get color from unified COLOR_MAP
        color = COLOR_MAP[system_name]

        # Determine line style based on G protein presence
        if system_name in with_gp_systems:
            linestyle = '-'  # Solid for with G protein
            gp_status = 'with G protein'
        else:
            linestyle = '--'  # Dashed for without G protein
            gp_status = 'no G protein'

        ax.plot(resids, avg_rmsf, label=f"{system_name} ({gp_status}, n={len(all_rmsf)})",
               color=color, linewidth=2, alpha=0.8, linestyle=linestyle)

ax.set_xlabel('Residue Number', fontsize=13, fontweight='bold')
ax.set_ylabel('Average RMSF (Å)', fontsize=13, fontweight='bold')
ax.set_title('RECEPTOR Receptor RMSF Comparison - All Systems (Selective Trajectories)\n(Solid=With G protein, Dashed=Without G protein)',
             fontsize=15, fontweight='bold')
ax.set_ylim(0, global_max_rmsf)
ax.grid(True, alpha=0.3, linestyle='--')
ax.legend(loc='upper left', fontsize=10, ncol=2, framealpha=0.95, bbox_to_anchor=(0.0, 0.90))
ax.set_xlim(0, 350)

output_file = os.path.join(output_dir, "all_systems_RMSF_comparison_by_gprotein.png")
plt.savefig(output_file, dpi=300, bbox_inches='tight')
plt.close()

print(f"  ✅ Saved: {output_file}")

# ===================================================================
# Create example system groups comparison figure
# ===================================================================
print("\n📊 Creating example system groups comparison figure...")

fig, axes = plt.subplots(2, 1, figsize=(16, 12))

group_1_systems = [s for s in ["system_1", "system_2"] if s in all_data]
group_2_systems = [s for s in ["system_3"] if s in all_data]

systems_to_plot = [
    (axes[0], group_1_systems, "Systems 1 and 2 (Selective Trajectories)"),
    (axes[1], group_2_systems, "System 3 (Selective Trajectories)"),
]

for ax, systems, title in systems_to_plot:
    # Add annotations
    add_tm_and_loop_annotations(ax, global_max_rmsf)

    for system_name in systems:
        if system_name not in all_data:
            continue

        trajectories = all_data[system_name]

        # Calculate average RMSF
        all_rmsf = []
        resids = None

        for traj_path, traj_data in trajectories.items():
            if resids is None:
                resids = traj_data['resids']
            all_rmsf.append(traj_data['rmsf'])

        if all_rmsf:
            avg_rmsf = np.mean(all_rmsf, axis=0)

            # Get color from unified COLOR_MAP
            color = COLOR_MAP[system_name]

            ax.plot(resids, avg_rmsf, label=f"{system_name} (n={len(all_rmsf)})",
                   color=color, linewidth=2.5, alpha=0.90, linestyle='-')

    ax.set_xlabel('Residue Number', fontsize=12, fontweight='bold')
    ax.set_ylabel('Average RMSF (Å)', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_ylim(0, global_max_rmsf)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(loc='upper left', fontsize=10, ncol=2, framealpha=0.95, bbox_to_anchor=(0.0, 0.90))
    ax.set_xlim(0, 350)

plt.tight_layout()
output_file = os.path.join(output_dir, "comparison_example_system_groups.png")
plt.savefig(output_file, dpi=300, bbox_inches='tight')
plt.close()

print(f"  ✅ Saved: {output_file}")

print("\n" + "=" * 80)
print(f"✅ All RMSF plots saved to: {output_dir}")
print("=" * 80)
print("\nTrajectories used in analysis:")
for system_name, summary in selection_summary.items():
    print(f"  {system_name}: {summary['selected']} trajectories")
print("=" * 80)
