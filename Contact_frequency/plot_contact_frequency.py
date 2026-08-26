import pandas as pd
import numpy as np
import glob
from natsort import natsorted
import sys
import os
import pickle
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from itertools import combinations

HELPER_DIR = "/path/to/helper/modules"

# Resolve scripts/ relative to this file's location, not the working directory
script_dir  = os.path.dirname(os.path.abspath(__file__))
scripts_dir = os.path.join(script_dir, "scripts")

sys.path.insert(0, HELPER_DIR)
sys.path.insert(0, scripts_dir)

from common_gpcr import *
from plot_heatmap_1d import *
from get_contact_freq import *

# ──────────────────────────────────────────────────────────────
# USER SETTINGS - DEFINE YOUR SYSTEMS AND COMPARISONS HERE
# ──────────────────────────────────────────────────────────────

# ← Change this to match the run_name used in the bootstrap script
run_name = "bootstrap-example"

# Base directory — reads input from and saves results to the same folder
bootstrap_dir = f"/path/to/analysis/contact_frequency/{run_name}"

# Define systems and their corresponding file patterns
systems = {
    "system_1": "system_1_ligand_contact_bootstrap.p",
    "system_2": "system_2_ligand_contact_bootstrap.p",
    "system_3": "system_3_ligand_contact_bootstrap.p",
}

# Define pairwise comparisons — format: (system1, system2) → system1 - system2
pairwise_comparisons = [
    ("system_1", "system_2"),
    ("system_1", "system_3"),
    ("system_2", "system_3"),
]

# Receptor name for BW table
receptor = "RECEPTOR"

# Cutoff values to analyze
cutoff_values = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]

# Save plots
save_plots = True

# ──────────────────────────────────────────────────────────────
# END USER SETTINGS
# ──────────────────────────────────────────────────────────────

def load_system_contact(system_name):
    """Load ligand contact data for a specific system."""
    filename = systems[system_name]
    file_path = os.path.join(bootstrap_dir, filename)

    if not os.path.exists(file_path):
        print(f"Error: File not found for {system_name}: {file_path}")
        return None

    try:
        with open(file_path, 'rb') as f:
            system_contact = pickle.load(f)
        print(f"Successfully loaded {system_name}: {len(system_contact)} frames")
        return system_contact
    except Exception as e:
        print(f"Error loading {system_name}: {e}")
        return None


def process_single_system(system_name, cutoff_contact_freq=0.4, receptor="RECEPTOR", save_plots=True):
    """Process a single system following your exact workflow."""
    print(f"\nProcessing {system_name} with cutoff {cutoff_contact_freq}...")

    try:
        bwtable = convert_Residue2TMs(gpcrin=receptor)
    except Exception as e:
        print(f"Error loading BW table for {receptor}: {e}")
        return None

    ls_contact = load_system_contact(system_name)
    if ls_contact is None:
        return None

    try:
        ls_resids, ls_bw, ls_contact = get_contact_freq(ls_contact, cutoff_contact_freq, bwtable)

        plt.figure(figsize=(15, 8))
        plt.subplots_adjust(left=0.1, right=0.9, top=0.9, bottom=0.2)
        heatmap1D(ls_bw, ls_contact, system_name)
        plt.title(f"{system_name} Contact Frequency (cutoff={cutoff_contact_freq})", fontsize=14, pad=20)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()

        if save_plots:
            plot_file = os.path.join(bootstrap_dir,
                                     f"{system_name}_contact_frequency_cutoff_{cutoff_contact_freq}.png")
            plt.savefig(plot_file, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"  Saved contact frequency plot: {plot_file}")
        plt.close()

        _df = pd.DataFrame()
        _df[f'{system_name}_bw']      = ls_bw
        _df[f'{system_name}_contact'] = ls_contact

        print(f"  Found {len(ls_bw)} contacts above {cutoff_contact_freq} threshold")

        return {
            'resids':    ls_resids,
            'bw':        ls_bw,
            'contact':   ls_contact,
            'dataframe': _df,
            'cutoff':    cutoff_contact_freq,
        }

    except Exception as e:
        print(f"Error processing {system_name}: {e}")
        return None


def create_pairwise_dataframe(all_results, system1, system2, cutoff_contact_freq):
    """Create a dataframe for pairwise comparison."""
    print(f"\nCreating pairwise dataframe for {system1} vs {system2} (cutoff {cutoff_contact_freq})...")

    if system1 not in all_results or system2 not in all_results:
        print(f"  Missing data for comparison")
        return None

    data1 = all_results[system1]
    data2 = all_results[system2]

    all_bw    = set(data1['bw']) | set(data2['bw'])
    union_bw  = natsorted(list(all_bw))
    print(f"  Total unique BW positions: {len(union_bw)}")

    rows = []
    for bw_pos in union_bw:
        row  = {'BW_Position': bw_pos}
        freq1 = data1['contact'][data1['bw'].index(bw_pos)] if bw_pos in data1['bw'] else 0.0
        freq2 = data2['contact'][data2['bw'].index(bw_pos)] if bw_pos in data2['bw'] else 0.0
        row[f"{system1}_freq"] = freq1
        row[f"{system2}_freq"] = freq2
        rows.append(row)

    df = pd.DataFrame(rows)
    df[f'{system1}_vs_{system2}_diff']     = df[f'{system1}_freq'] - df[f'{system2}_freq']
    df[f'{system1}_vs_{system2}_abs_diff'] = df[f'{system1}_vs_{system2}_diff'].abs()

    diff_col = f'{system1}_vs_{system2}_diff'
    print(f"  diff range: {df[diff_col].min():.3f} to {df[diff_col].max():.3f}")
    print(f"    Negative: {len(df[df[diff_col] < 0])}, Positive: {len(df[df[diff_col] > 0])}")

    return df


def create_difference_heatmap(bw_positions, difference_values, title, filename, vmin=-1.0, vmax=1.0):
    """Create a difference heatmap with blue-white-red color scheme."""
    fig, ax = plt.subplots(figsize=(20, 3))
    heatmap_data = np.array(difference_values).reshape(1, -1)

    colors = ['#0000FF', '#FFFFFF', '#FF0000']
    cmap   = mcolors.LinearSegmentedColormap.from_list('difference', colors, N=256)

    mpl_ver = tuple(map(int, matplotlib.__version__.split('.')))
    if mpl_ver >= (3, 3, 0):
        norm = mcolors.TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)
    elif mpl_ver >= (3, 1, 0):
        norm = mcolors.DivergingNorm(vmin=vmin, vcenter=0, vmax=vmax)
    else:
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

    im = ax.imshow(heatmap_data, cmap=cmap, norm=norm, aspect='auto')
    ax.set_xticks(range(len(bw_positions)))
    ax.set_xticklabels(bw_positions, rotation=45, ha='right', fontsize=10)
    ax.set_yticks([])

    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Difference in Contact Frequency', rotation=270, labelpad=15)
    cbar.set_ticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    cbar.set_ticklabels(['-1.0', '-0.5', '0.0', '+0.5', '+1.0'])

    plt.title(title, fontsize=14, pad=20)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"    Saved heatmap: {filename}")


def analyze_with_difference_cutoff(df, system1, system2, cutoff_contact_freq, cutoff_diff):
    abs_diff_col  = f'{system1}_vs_{system2}_abs_diff'
    filtered_df   = df[df[abs_diff_col] >= cutoff_diff].copy()
    result = {'comparison': f'{system1} vs {system2}', 'filtered_df': filtered_df,
              'num_significant': len(filtered_df)}
    if len(filtered_df) > 0:
        print(f"  {system1} vs {system2}: {len(filtered_df)} positions with |diff| >= {cutoff_diff}")
    else:
        print(f"  {system1} vs {system2}: No positions with |diff| >= {cutoff_diff}")
    return result


def save_pairwise_results(df, result, system1, system2, cutoff_contact_freq, cutoff_diff):
    cutoff_dir = os.path.join(bootstrap_dir, f"cutoff_{cutoff_contact_freq}")
    os.makedirs(cutoff_dir, exist_ok=True)

    complete_file = os.path.join(cutoff_dir,
        f"{system1}_vs_{system2}_complete_analysis_cutoff_{cutoff_contact_freq}.csv")
    df.to_csv(complete_file, index=False)
    print(f"  Saved complete analysis: {complete_file}")

    if result and result['num_significant'] > 0:
        filtered_file = os.path.join(cutoff_dir,
            f"{system1}_vs_{system2}_filtered_cutoff_{cutoff_contact_freq}_diff_{cutoff_diff}.csv")
        result['filtered_df'].to_csv(filtered_file, index=False)
        print(f"  Saved filtered results: {filtered_file}")


def create_pairwise_difference_heatmap(df, system1, system2, cutoff_contact_freq, cutoff_diff):
    cutoff_dir   = os.path.join(bootstrap_dir, f"cutoff_{cutoff_contact_freq}")
    os.makedirs(cutoff_dir, exist_ok=True)

    diff_col     = f'{system1}_vs_{system2}_diff'
    abs_diff_col = f'{system1}_vs_{system2}_abs_diff'

    filtered_df  = df[df[abs_diff_col] >= cutoff_diff].sort_values('BW_Position')
    if len(filtered_df) == 0:
        print(f"  {system1} vs {system2}: No differences >= {cutoff_diff}")
        return

    bw_positions      = filtered_df['BW_Position'].tolist()
    difference_values = filtered_df[diff_col].tolist()

    title    = (f"{system1} vs {system2} - Difference Heatmap "
                f"(|diff| >= {cutoff_diff}, Contact Cutoff={cutoff_contact_freq})")
    filename = os.path.join(cutoff_dir,
        f"{system1}_vs_{system2}_difference_heatmap_cutoff_{cutoff_contact_freq}_diff_{cutoff_diff}.png")

    create_difference_heatmap(bw_positions, difference_values, title, filename)


def process_all_systems_single_cutoff(system_names, cutoff_contact_freq, receptor="RECEPTOR", save_plots=True):
    print(f"\nProcessing all systems with cutoff {cutoff_contact_freq}...")
    all_results = {}
    for system_name in system_names:
        result = process_single_system(system_name, cutoff_contact_freq, receptor, save_plots)
        if result is not None:
            all_results[system_name] = result
    return all_results


def analyze_multiple_cutoffs(system_names, pairwise_comparisons, cutoff_values, receptor="RECEPTOR", save_plots=True):
    print("="*80)
    print("MULTI-CUTOFF SYSTEM CONTACT ANALYSIS")
    print("="*80)
    print(f"Run name     : {run_name}")
    print(f"Bootstrap dir: {bootstrap_dir}")
    print(f"Cutoff values: {cutoff_values}")
    print(f"Systems      : {', '.join(system_names)}")
    print(f"Comparisons  : {len(pairwise_comparisons)}")

    print("\nChecking input files...")
    for sn in system_names:
        fp = os.path.join(bootstrap_dir, systems[sn])
        status = "FOUND  " if os.path.exists(fp) else "MISSING"
        print(f"  [{status}] {fp}")

    all_cutoff_results      = {}
    all_cutoff_comparisons  = {}

    for cutoff in cutoff_values:
        print(f"\n{'='*80}\nPROCESSING CUTOFF: {cutoff}\n{'='*80}")
        cutoff_results = process_all_systems_single_cutoff(system_names, cutoff, receptor, save_plots)

        if cutoff_results:
            all_cutoff_results[cutoff] = cutoff_results
            cutoff_comparisons = {}

            for system1, system2 in pairwise_comparisons:
                if system1 not in cutoff_results or system2 not in cutoff_results:
                    print(f"  Skipping {system1} vs {system2} — one or both systems missing")
                    continue

                df = create_pairwise_dataframe(cutoff_results, system1, system2, cutoff)
                if df is not None:
                    result = analyze_with_difference_cutoff(df, system1, system2, cutoff, cutoff)
                    cutoff_comparisons[f'{system1}_vs_{system2}'] = result
                    save_pairwise_results(df, result, system1, system2, cutoff, cutoff)
                    create_pairwise_difference_heatmap(df, system1, system2, cutoff, cutoff)

            all_cutoff_comparisons[cutoff] = cutoff_comparisons
        else:
            print(f"No systems processed for cutoff {cutoff}")

    complete_results_file = os.path.join(bootstrap_dir, "complete_multi_cutoff_results.pkl")
    with open(complete_results_file, 'wb') as f:
        pickle.dump({
            'results':              all_cutoff_results,
            'comparisons':          all_cutoff_comparisons,
            'cutoff_values':        cutoff_values,
            'pairwise_comparisons': pairwise_comparisons,
        }, f)
    print(f"\nComplete results saved to: {complete_results_file}")

    return all_cutoff_results, all_cutoff_comparisons


# ── Run ───────────────────────────────────────────────────────
systems_to_analyze = list(systems.keys())

all_cutoff_results, all_cutoff_comparisons = analyze_multiple_cutoffs(
    systems_to_analyze, pairwise_comparisons, cutoff_values, receptor, save_plots
)

if all_cutoff_results:
    print(f"\n{'='*80}")
    print("ANALYSIS COMPLETE")
    print(f"{'='*80}")
    print(f"Run name     : {run_name}")
    print(f"Results saved: {bootstrap_dir}")
    print(f"Cutoffs processed : {len(cutoff_values)}")
    print(f"Comparisons done  : {len(pairwise_comparisons)}")
else:
    print("No results generated. Check input files above.")
