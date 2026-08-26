"""
Purpose: Plot selective-replica water distributions, averages, and time evolution.
Usage: set BASE, FRAME_SELECTION, and SELECTIVE_SYSTEMS, then run python plot_water_analysis.py
"""

import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.ndimage import gaussian_filter1d

# ── Publication style ─────────────────────────────────────────────────────────
sns.set_style("whitegrid")
sns.set_context("paper", font_scale=1.5)
plt.rcParams.update({'figure.dpi': 300, 'savefig.dpi': 300,
                     'font.family': 'sans-serif'})

# =============================================================================
# TIME-STEP CONFIGURATION
# Only dt and save_freq are needed for converting frame indices → nanoseconds.
# Fallback: dt=0.002 ps, save_freq=500 000 frames (= 1 ns/frame).
# =============================================================================
TIME_STEP_CONFIG = {
    "system_1": {"dt_prod": 0.001, "save_freq_prod": 50_000, "dt_prod_r": 0.002, "save_freq_prod_r": 500_000},
    "system_2": {"dt_prod": 0.002, "save_freq_prod": 50_000, "dt_prod_r": 0.002, "save_freq_prod_r": 500_000},
    "system_3": {"dt_prod": 0.002, "save_freq_prod": 50_000, "dt_prod_r": 0.002, "save_freq_prod_r": 500_000},
}

# =============================================================================
# SELECTIVE TRAJECTORY CONFIGURATION
# 'all'  → include every replica found in the PKL file
# [list] → include only the named replicas
# =============================================================================
SELECTIVE_SYSTEMS = {
    "system_1": "all",
    "system_2": "all",
    "system_3": ["prod", "prod_r1", "prod_r2"],
}

# Side-by-side time-series comparisons
TS_SIDE_BY_SIDE_GROUPS = [
    ("system_1", "system_2"),
    ("system_1", "system_3"),
    ("system_2", "system_3"),
]

# =============================================================================
# FRAME SELECTION  ←  change this
# Options: 'last_5' | 'last_20' | 'last_50' | 'all'
# =============================================================================
FRAME_SELECTION = 'all'

# =============================================================================
# COLOURS — one entry per system, must match SELECTIVE_SYSTEMS exactly
# =============================================================================
GROUP_A_SYSTEMS = {"system_1", "system_2"}

COLORS_SYSTEM = {
    "system_1": "#d62728",
    "system_2": "#1f77b4",
    "system_3": "#2ca02c",
}

COLOR_SHADES = {
    "system_1": ["#8b0000", "#b22222", "#d62728", "#ff6b6b"],
    "system_2": ["#00008b", "#0000cd", "#1f77b4", "#6baed6"],
    "system_3": ["#1e6b3e", "#3cb371", "#6fcf97", "#a8dfc0"],
}

# =============================================================================
# HELPERS
# =============================================================================

def get_frame_config():
    options = {
        'last_5':  (5,    'last5',  'Last 5 Frames'),
        'last_20': (20,   'last20', 'Last 20 Frames'),
        'last_50': (50,   'last50', 'Last 50 Frames'),
        'all':     (None, 'all',    'All Frames'),
    }
    if FRAME_SELECTION not in options:
        raise ValueError(f"Invalid FRAME_SELECTION '{FRAME_SELECTION}'. "
                         "Choose from: 'last_5', 'last_20', 'last_50', 'all'.")
    return options[FRAME_SELECTION]


def is_group_a_system(name):
    return name in GROUP_A_SYSTEMS


def replica_basename(path):
    return os.path.basename(path.rstrip('/'))


def should_include_replica(system_name, replica_path):
    allowed = SELECTIVE_SYSTEMS.get(system_name)
    if allowed is None or allowed == "all":
        return True
    name = replica_basename(replica_path)
    return any(name == a or a.endswith(name) for a in allowed)


def get_time_step_ns(system_name, replica_name):
    cfg = TIME_STEP_CONFIG.get(system_name)
    if cfg is None:
        return 0.002 * 500_000 / 1000.0   # default: 1 ns/frame
    if replica_name == "prod":
        dt, freq = cfg["dt_prod"], cfg["save_freq_prod"]
    else:
        dt, freq = cfg["dt_prod_r"], cfg["save_freq_prod_r"]
    return dt * freq / 1000.0


def _canonical_replica(system_name, raw_name):
    """Strip system prefix so e.g. 'system_1_prod_r1' → 'prod_r1'."""
    prefix = f"{system_name}_"
    if raw_name.startswith(prefix):
        return raw_name[len(prefix):]
    if "prod" in raw_name:
        for part in raw_name.split("_"):
            if part.startswith("prod"):
                return part
    return raw_name


def load_pkl(analysis_dir, system_name):
    candidates = [
        f"water_analysis_{system_name}_OBS_XTC.pkl",
        f"water_analysis_{system_name}_XTC.pkl",
        f"water_analysis_{system_name}.pkl",
    ]
    for fname in candidates:
        path = os.path.join(analysis_dir, fname)
        if os.path.exists(path):
            with open(path, 'rb') as f:
                data = pickle.load(f)
            print(f"  Loaded: {fname}")
            return data
    print(f"  No PKL found for '{system_name}'")
    return None


def get_last_n_frames(occupancy_dict, system_name, n_frames):
    result = {}
    for replica_path, occ_data in occupancy_dict.items():
        if not should_include_replica(system_name, replica_path):
            print(f"    SKIP  {replica_basename(replica_path)}")
            continue

        counts   = occ_data['counts']
        raw_name = replica_basename(replica_path)
        canon    = _canonical_replica(system_name, raw_name)
        dt_ns    = get_time_step_ns(system_name, canon)

        if n_frames is None or len(counts) <= n_frames:
            idx = np.arange(len(counts))
            sel = counts
        else:
            idx = np.arange(len(counts) - n_frames, len(counts))
            sel = counts[-n_frames:]

        times = idx * dt_ns
        result[replica_path] = {
            'counts': sel,
            'times':  times,
            'mean':   float(np.mean(sel)),
            'std':    float(np.std(sel)),
        }
        print(f"    OK    {raw_name}  n={len(sel)}  "
              f"mean={np.mean(sel):.1f}  "
              f"t=[{times[0]:.1f}, {times[-1]:.1f}] ns")
    return result


def _shades(system_name):
    return COLOR_SHADES.get(system_name,
                            [COLORS_SYSTEM.get(system_name, '#333333')] * 4)


def _ordered_systems():
    """Group A systems first (insertion order), then Group B."""
    return ([s for s in SELECTIVE_SYSTEMS if is_group_a_system(s)] +
            [s for s in SELECTIVE_SYSTEMS if not is_group_a_system(s)])


# =============================================================================
# PLOTTING FUNCTIONS
# =============================================================================

def plot_comparison_distributions(analysis_dir, output_dir,
                                      n_frames, suffix, label):
    """Plot four example comparisons using the configured systems."""
    comparisons = [
        ('All systems', ['system_1', 'system_2', 'system_3']),
        ('Systems 1 and 2', ['system_1', 'system_2']),
        ('Systems 2 and 3', ['system_2', 'system_3']),
        ('Systems 1 and 3', ['system_1', 'system_3']),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    print(f"\nexample comparison distributions ({label})...")

    for ax, (panel_label, systems) in zip(axes.flatten(), comparisons):
        all_counts, all_means = {}, {}
        skip = False
        for sys in systems:
            data = load_pkl(analysis_dir, sys)
            if data is None or 'occupancy' not in data:
                ax.text(0.5, 0.5, f'No data for\n{sys}',
                        ha='center', va='center', transform=ax.transAxes)
                skip = True; break
            last   = get_last_n_frames(data['occupancy'], sys, n_frames)
            counts = [c for rd in last.values() for c in rd['counts']]
            if not counts:
                skip = True; break
            all_counts[sys] = counts
            all_means[sys]  = float(np.mean(counts))

        if skip:
            ax.set_title(panel_label, fontweight='bold'); continue

        max_val = max(max(v) for v in all_counts.values())
        bins = np.arange(0, max_val + 2) - 0.5
        for sys in systems:
            color = COLORS_SYSTEM.get(sys, '#333333')
            mean  = all_means[sys]
            ax.hist(all_counts[sys], bins=bins, alpha=0.5, label=sys,
                    color=color, density=True, edgecolor='black', linewidth=0.5)
            ax.axvline(mean, color=color, linestyle='--', linewidth=2,
                       label=f'Mean: {mean:.1f}')

        ref    = all_means[systems[0]]
        deltas = '\n'.join(f'Δ({s} − {systems[0]}) = {all_means[s]-ref:+.1f}'
                           for s in systems[1:])
        ax.text(0.05, 0.95, deltas, transform=ax.transAxes,
                fontsize=10, va='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        ax.set_xlabel('Waters in Pocket')
        ax.set_ylabel('Probability Density')
        ax.set_title(panel_label, fontweight='bold')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(alpha=0.3)

    plt.suptitle(f'Water Count Distributions — {label} (±GP, Selective)',
                 fontsize=16, fontweight='bold', y=0.998)
    plt.tight_layout()
    out = os.path.join(output_dir, f'comparison_distributions_{suffix}.png')
    plt.savefig(out, bbox_inches='tight'); plt.close()
    print(f"  Saved: {os.path.basename(out)}")


def plot_system_averages(analysis_dir, output_dir, n_frames, suffix, label):
    print(f"\nSystem average bar graph ({label})...")
    names, means, stds, colors, gp_flags = [], [], [], [], []

    for sys in _ordered_systems():
        data = load_pkl(analysis_dir, sys)
        if data is None or 'occupancy' not in data:
            continue
        last   = get_last_n_frames(data['occupancy'], sys, n_frames)
        counts = [c for rd in last.values() for c in rd['counts']]
        if not counts:
            continue
        names.append(sys)
        means.append(float(np.mean(counts)))
        stds.append(float(np.std(counts)))
        colors.append(COLORS_SYSTEM.get(sys, '#333333'))
        gp_flags.append(is_group_a_system(sys))

    if not names:
        print("  No data."); return

    fig, ax = plt.subplots(figsize=(14, 7))
    x    = np.arange(len(names))
    bars = ax.bar(x, means, yerr=stds, color='white', capsize=5,
                  linewidth=2.5, error_kw={'linewidth': 2, 'ecolor': 'black'})
    for bar, col, gp in zip(bars, colors, gp_flags):
        bar.set_edgecolor(col)
        bar.set_hatch('**' if gp else '//')

    top = max(means)
    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(i, m + s + top * 0.02, f'{m:.1f}±{s:.1f}',
                ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax.set_ylabel('Waters in Pocket', fontsize=12, fontweight='bold')
    ax.set_xlabel('System',           fontsize=12, fontweight='bold')
    ax.set_title(f'System Averages — {label}  (**=+GP  //=−GP)',
                 fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha='right', fontsize=10)
    ax.grid(axis='y', linestyle='--', alpha=0.3)
    ax.set_axisbelow(True)
    plt.tight_layout()
    out = os.path.join(output_dir, f'system_averages_{suffix}.png')
    plt.savefig(out, bbox_inches='tight'); plt.close()
    print(f"  Saved: {os.path.basename(out)}")


def plot_individual_trajectories(analysis_dir, output_dir, n_frames, suffix, label):
    print(f"\nIndividual trajectory bar graphs ({label})...")

    for sys in _ordered_systems():
        data = load_pkl(analysis_dir, sys)
        if data is None or 'occupancy' not in data:
            continue
        last = get_last_n_frames(data['occupancy'], sys, n_frames)
        if not last:
            continue

        shades_ = _shades(sys)
        gp      = is_group_a_system(sys)
        rep_names, rep_means, rep_stds, rep_colors = [], [], [], []

        for idx, (rp, rd) in enumerate(sorted(last.items())):
            rep_names.append(replica_basename(rp))
            rep_means.append(rd['mean'])
            rep_stds.append(rd['std'])
            rep_colors.append(shades_[idx % len(shades_)])

        fig, ax = plt.subplots(figsize=(10, 6))
        x    = np.arange(len(rep_names))
        bars = ax.bar(x, rep_means, yerr=rep_stds, color='white', capsize=5,
                      linewidth=2.5, error_kw={'linewidth': 2, 'ecolor': 'black'})
        for bar, col in zip(bars, rep_colors):
            bar.set_edgecolor(col)
            bar.set_hatch('**' if gp else '//')

        top = max(rep_means) if rep_means else 1
        for i, (m, s) in enumerate(zip(rep_means, rep_stds)):
            ax.text(i, m + s + top * 0.02, f'{m:.1f}±{s:.1f}',
                    ha='center', va='bottom', fontsize=10, fontweight='bold')

        ax.set_ylabel('Waters in Pocket', fontsize=12, fontweight='bold')
        ax.set_xlabel('Trajectory',       fontsize=12, fontweight='bold')
        ax.set_title(f'{sys} — {label}  (**=+GP  //=−GP)',
                     fontsize=13, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(rep_names, rotation=45, ha='right', fontsize=10)
        ax.grid(axis='y', linestyle='--', alpha=0.3)
        ax.set_axisbelow(True)
        plt.tight_layout()
        out = os.path.join(output_dir, f'{sys}_trajectories_{suffix}.png')
        plt.savefig(out, dpi=300, bbox_inches='tight'); plt.close()
        print(f"  Saved: {os.path.basename(out)}")


def _plot_system_on_ax(ax, system_name, last_data, global_limits=None):
    """Draw all replicas for one system onto ax. Returns system mean."""
    shades_    = _shades(system_name)
    all_counts = []
    for idx, (rp, rd) in enumerate(sorted(last_data.items())):
        sigma    = max(1, len(rd['counts']) // 200)
        smoothed = gaussian_filter1d(rd['counts'], sigma=sigma)
        color    = shades_[idx % len(shades_)]
        ax.plot(rd['times'], smoothed, color=color, linewidth=1.5, alpha=0.7,
                label=replica_basename(rp))
        ax.axhline(rd['mean'], color=color, linestyle=':', linewidth=1.0, alpha=0.3)
        all_counts.extend(rd['counts'])

    sys_mean = float(np.mean(all_counts))
    ax.axhline(sys_mean, color='black', linestyle='--', linewidth=2.0,
               label=f'System mean: {sys_mean:.1f}')
    if global_limits:
        ax.set_xlim(global_limits['x_min'], global_limits['x_max'])
        ax.set_ylim(global_limits['y_min'], global_limits['y_max'])
    ax.set_xlabel('Time (ns)', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    return sys_mean


def plot_water_evolution_all(output_dir, suffix, label,
                              all_data_cache, global_limits=None):
    print(f"\nAll-systems water evolution ({label})...")
    fig, ax = plt.subplots(figsize=(14, 8))

    for sys in _ordered_systems():
        if sys not in all_data_cache:
            continue
        color = COLORS_SYSTEM.get(sys, '#333333')
        ls    = '-' if is_group_a_system(sys) else '--'
        first = True
        all_counts = []
        for rp, rd in sorted(all_data_cache[sys].items()):
            sigma    = max(1, len(rd['counts']) // 200)
            smoothed = gaussian_filter1d(rd['counts'], sigma=sigma)
            ax.plot(rd['times'], smoothed, color=color, linestyle=ls,
                    linewidth=1.5, alpha=0.7, label=sys if first else "")
            all_counts.extend(rd['counts'])
            first = False
        ax.axhline(np.mean(all_counts), color=color, linestyle=':',
                   linewidth=1.0, alpha=0.5)

    if global_limits:
        ax.set_xlim(global_limits['x_min'], global_limits['x_max'])
        ax.set_ylim(global_limits['y_min'], global_limits['y_max'])

    ax.set_xlabel('Time (ns)',        fontsize=12, fontweight='bold')
    ax.set_ylabel('Waters in Pocket', fontsize=12, fontweight='bold')
    ax.set_title(f'Water Evolution — {label}\n'
                 'Solid=+GP  Dashed=−GP  Dotted=mean (smoothed)',
                 fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=9, ncol=2)
    plt.tight_layout()
    out = os.path.join(output_dir, f'water_evolution_{suffix}.png')
    plt.savefig(out, dpi=300, bbox_inches='tight'); plt.close()
    print(f"  Saved: {os.path.basename(out)}")


def plot_water_evolution_per_system(output_dir, suffix, label,
                                     all_data_cache, global_limits=None):
    print(f"\nPer-system evolution plots ({label})...")
    for sys in _ordered_systems():
        if sys not in all_data_cache:
            continue
        fig, ax = plt.subplots(figsize=(14, 7))
        _plot_system_on_ax(ax, sys, all_data_cache[sys], global_limits)
        ax.set_ylabel('Waters in Pocket', fontsize=12, fontweight='bold')
        ax.set_title(f'{sys} — Water Evolution — {label} (smoothed)\n'
                     'Dotted = replica means', fontsize=13, fontweight='bold')
        ax.legend(loc='best', fontsize=9)
        plt.tight_layout()
        out = os.path.join(output_dir, f'{sys}_evolution_{suffix}.png')
        plt.savefig(out, dpi=300, bbox_inches='tight'); plt.close()
        print(f"  Saved: {os.path.basename(out)}")


def plot_water_evolution_side_by_side(output_dir, suffix, label,
                                       all_data_cache, global_limits=None):
    print(f"\nSide-by-side evolution plots ({label})...")
    for left_sys, right_sys in TS_SIDE_BY_SIDE_GROUPS:
        if left_sys not in all_data_cache and right_sys not in all_data_cache:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(18, 7), sharey=True)
        fig.suptitle(f'Water Evolution: {left_sys} vs {right_sys} ({label})',
                     fontsize=16, fontweight='bold')
        for ax, sys in zip(axes, [left_sys, right_sys]):
            if sys not in all_data_cache:
                ax.text(0.5, 0.5, f'No data for {sys}',
                        ha='center', va='center', fontsize=14)
                ax.set_title(sys, fontweight='bold'); continue
            _plot_system_on_ax(ax, sys, all_data_cache[sys], global_limits)
            ax.set_title(sys, fontsize=14, fontweight='bold')
            ax.legend(loc='best', fontsize=8)
        axes[0].set_ylabel('Waters in Pocket', fontsize=12, fontweight='bold')
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        out = os.path.join(output_dir,
                           f'{left_sys}_vs_{right_sys}_evolution_{suffix}.png')
        plt.savefig(out, dpi=300, bbox_inches='tight'); plt.close()
        print(f"  Saved: {os.path.basename(out)}")


# =============================================================================
# MAIN
# =============================================================================
def main():
    n_frames, suffix, label = get_frame_config()

    BASE         = "/path/to/analysis/water"
    analysis_dir = os.path.join(BASE, "3-angstrom")
    output_dir   = os.path.join(analysis_dir, "figures", f"selective_traj_{suffix}")
    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "=" * 70)
    print(f"WATER ANALYSIS — SELECTIVE TRAJECTORIES ({label.upper()})")
    print("=" * 70)
    print(f"\nFrame selection : {label}")
    print(f"n_frames        : {'ALL' if n_frames is None else n_frames}")
    print(f"Output dir      : {output_dir}\n")
    print("Selective filter:")
    for sys, trajs in SELECTIVE_SYSTEMS.items():
        tag = 'all' if trajs == 'all' else ', '.join(trajs)
        print(f"  {sys}: {tag}")
    print("=" * 70 + "\n")

    # ── Pre-load all data and compute global axis limits ──────────────────────
    print("Pre-loading PKL data...")
    all_data_cache  = {}
    all_times_flat  = []
    all_counts_flat = []

    for sys in _ordered_systems():
        data = load_pkl(analysis_dir, sys)
        if data is None or 'occupancy' not in data:
            continue
        last = get_last_n_frames(data['occupancy'], sys, n_frames)
        if not last:
            continue
        all_data_cache[sys] = last
        for rd in last.values():
            all_times_flat.extend(rd['times'])
            all_counts_flat.extend(rd['counts'])

    if not all_data_cache:
        print("No data found for any system. Exiting.")
        return

    global_limits = {
        'x_min': min(all_times_flat),
        'x_max': max(all_times_flat),
        'y_min': min(all_counts_flat) * 0.95,
        'y_max': max(all_counts_flat) * 1.05,
    }
    print(f"\nGlobal limits — "
          f"X: [{global_limits['x_min']:.1f}, {global_limits['x_max']:.1f}] ns  "
          f"Y: [{global_limits['y_min']:.1f}, {global_limits['y_max']:.1f}]")

    # ── Generate all plots ────────────────────────────────────────────────────
    plot_comparison_distributions(analysis_dir, output_dir, n_frames, suffix, label)
    plot_system_averages             (analysis_dir, output_dir, n_frames, suffix, label)
    plot_individual_trajectories     (analysis_dir, output_dir, n_frames, suffix, label)
    # note: evolution functions use the pre-loaded cache, not analysis_dir directly
    plot_water_evolution_all         (output_dir, suffix, label, all_data_cache, global_limits)
    plot_water_evolution_per_system  (output_dir, suffix, label, all_data_cache, global_limits)
    plot_water_evolution_side_by_side(output_dir, suffix, label, all_data_cache, global_limits)

    print("\n" + "=" * 70)
    print("DONE — all plots saved to:")
    print(f"  {output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
