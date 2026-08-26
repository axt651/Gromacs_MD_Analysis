import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors
try:
    import seaborn as sns
except ImportError:
    sns = None
import argparse
from scipy.stats import gaussian_kde

# ─────────────────────────────────────────────────────────────────────────────
# System Timing Configuration
# ─────────────────────────────────────────────────────────────────────────────
SYSTEM_TIMING = {
    "system_1": {"dt_prod": 0.001, "dt_prod_r": 0.002, "save_freq_prod": 50000, "save_freq_prod_r": 500000},
    "system_2": {"dt_prod": 0.002, "dt_prod_r": 0.002, "save_freq_prod": 50000, "save_freq_prod_r": 500000},
    "system_3": {"dt_prod": 0.002, "dt_prod_r": 0.002, "save_freq_prod": 50000, "save_freq_prod_r": 500000},
}

DEFAULT_DT_PROD      = 0.002
DEFAULT_NSTXOUT_PROD = 50000
TOTAL_EQUIL_FRAMES   = 9000

# ─────────────────────────────────────────────────────────────────────────────
# Color scheme
# ─────────────────────────────────────────────────────────────────────────────
SYSTEM_COLORS = {
    "system_1": "#E63946",
    "system_2": "#457B9D",
    "system_3": "#2A9D8F",
}

# ─────────────────────────────────────────────────────────────────────────────
# 4-panel group definitions
# ─────────────────────────────────────────────────────────────────────────────
SYSTEM_GROUPS = {
    "All systems": ["system_1", "system_2", "system_3"],
    "Systems 1 and 2": ["system_1", "system_2"],
    "Systems 2 and 3": ["system_2", "system_3"],
    "Systems 1 and 3": ["system_1", "system_3"],
}
GROUP_ORDER = list(SYSTEM_GROUPS)


def get_color(sys_name):
    if sys_name in SYSTEM_COLORS:
        return SYSTEM_COLORS[sys_name]
    return plt.cm.tab10(hash(sys_name) % 10)


def shade_color(hex_color, shade_idx, n_shades):
    """
    Return a shade variant of hex_color by interpolating toward white.
    shade_idx=0  → closest to original (darkest)
    shade_idx=n-1 → most lightened
    If n_shades==1 the original colour is returned unchanged.
    """
    if n_shades <= 1:
        return hex_color
    r, g, b = mcolors.to_rgb(hex_color)
    # range: 0.0 (no lightening) to 0.65 (quite light)
    factor = 0.65 * (shade_idx / (n_shades - 1))
    return (r + (1 - r) * factor,
            g + (1 - g) * factor,
            b + (1 - b) * factor)


# ─────────────────────────────────────────────────────────────────────────────
# Replica-name → system-name  (robust longest-prefix match)
# ─────────────────────────────────────────────────────────────────────────────
def extract_system_name(replica_name):
    """
    Longest-match wins so 'system_3_prod' is not confused with 'system_1_prod'.
    e.g.  system_3_prod  -> system_3
          system_1_prod       -> system_1
          system_1_prod -> system_1
          system_1_prod  -> system_1
    """
    candidates = sorted(SYSTEM_TIMING.keys(), key=len, reverse=True)
    for sys in candidates:
        if replica_name == sys:
            return sys
        if replica_name.startswith(sys + '_') or replica_name.startswith(sys + '-'):
            return sys
    # fallback
    parts = replica_name.split('_')
    return '_'.join(parts[:2]) if len(parts) >= 2 else parts[0]


def get_upper_tri(matrix):
    return matrix[np.triu_indices(matrix.shape[0], k=1)]


# ─────────────────────────────────────────────────────────────────────────────
# KDE drawing helper
# ─────────────────────────────────────────────────────────────────────────────
def draw_kde(ax, rmsds, label, color, lw=2, alpha_fill=0.12, xmax=5.0):
    rmsds = np.asarray(rmsds, dtype=float)
    if len(rmsds) < 2:
        return
    if sns is not None:
        try:
            sns.kdeplot(rmsds, ax=ax, label=label, color=color, lw=lw,
                        clip=(0, xmax))          # ← restrict KDE to [0, xmax]
            ax.set_xlim(0, xmax)
            return
        except Exception:
            pass
    kde = gaussian_kde(rmsds)
    x   = np.linspace(0, xmax, 400)
    y   = kde(x)
    ax.plot(x, y, label=label, color=color, lw=lw)
    ax.fill_between(x, y, alpha=alpha_fill, color=color)


def style_ax(ax, title, xmax=5.0):
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel("Pairwise RMSD (Å)", fontsize=10)
    ax.set_ylabel("Density",           fontsize=10)
    ax.set_xlim(0, xmax)
    # Ensure all subplots have identical ticks if they share the same x-range
    ax.xaxis.set_major_locator(plt.MultipleLocator(1.0) if xmax <= 10 else plt.MaxNLocator(integer=True))
    # Double check limit
    ax.set_xlim(0, xmax)
    ax.legend(title="System", fontsize=8, title_fontsize=9,
              bbox_to_anchor=(1.02, 1), loc='upper left', framealpha=0.8)


# ─────────────────────────────────────────────────────────────────────────────
# Plot 1: 2-panel summary (first / last window, all systems)
# ─────────────────────────────────────────────────────────────────────────────
def plot_summary_kde(system_data_first, system_data_last, window_ns, output_dir, xmax=5.0):
    fig, axes = plt.subplots(2, 1, figsize=(11, 12), sharex=True)
    for ax, data_dict, title in zip(
        axes,
        [system_data_first, system_data_last],
        [f"First {window_ns:.0f} ns (Production)", f"Last {window_ns:.0f} ns"]
    ):
        for sys_name, rmsds in sorted(data_dict.items()):
            draw_kde(ax, rmsds, sys_name, get_color(sys_name), xmax=xmax)
        style_ax(ax, title, xmax=xmax)
    plt.suptitle("Pairwise Receptor RMSD – KDE Summary", fontsize=14, y=1.01)
    # Shared y-axis: match density scale across both panels
    global_ymax = max(ax.get_ylim()[1] for ax in axes) * 1.10
    for ax in axes:
        ax.set_xlim(0, xmax)
        ax.set_ylim(0, global_ymax)
    plt.tight_layout()
    out = os.path.join(output_dir,
                       f"Pairwise_RMSD_KDE_Summary_{int(window_ns)}ns.png")
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✅  Saved summary KDE → {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 2: individual replicas with shaded variants of the system colour
# ─────────────────────────────────────────────────────────────────────────────
def plot_individual_trajectory_kde(replica_data_all, output_dir, xmax=5.0):
    """
    One subplot per system; each replica gets a progressively lighter shade
    of the system base colour so curves are individually identifiable while
    clearly belonging to the same system group.

    Shade order (sorted replica name):
      shade 0 → darkest  (closest to the base colour)
      shade N → lightest
    """
    sys_to_replicas = {}
    for rep_name, rmsds in replica_data_all.items():
        sys_name = extract_system_name(rep_name)
        sys_to_replicas.setdefault(sys_name, []).append((rep_name, rmsds))

    n_sys = len(sys_to_replicas)
    if n_sys == 0:
        print("⚠️  No replica data for individual KDE plot.")
        return

    ncols = min(3, n_sys)
    nrows = int(np.ceil(n_sys / ncols))
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(6 * ncols, 4 * nrows),
                             sharex=True)
    axes = np.array(axes).flatten()

    for idx, (sys_name, replicas) in enumerate(sorted(sys_to_replicas.items())):
        ax         = axes[idx]
        base_color = get_color(sys_name)
        n_rep      = len(replicas)

        for r_idx, (rep_name, rmsds) in enumerate(sorted(replicas)):
            color = shade_color(base_color, r_idx, n_rep)
            draw_kde(ax, np.asarray(rmsds), label=rep_name,
                     color=color, lw=2.0, alpha_fill=0.08, xmax=xmax)

        # Legend inside the axes
        ax.legend(title="Replica", fontsize=7, title_fontsize=8,
                  loc='upper right', framealpha=0.75)
        ax.set_title(sys_name, fontsize=12, fontweight='bold',
                     color=mcolors.to_rgb(base_color))
        ax.set_xlabel("Pairwise RMSD (Å)", fontsize=10)
        ax.set_ylabel("Density",           fontsize=10)
        ax.set_xlim(0, xmax)
        ax.xaxis.set_major_locator(plt.MultipleLocator(1.0) if xmax <= 10 else plt.MaxNLocator(integer=True))

    for j in range(idx + 1, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle(
        "Pairwise Receptor RMSD – KDE per Individual Trajectory (All Data)\n"
        "Shades: darkest = replica 1  →  lightest = last replica",
        fontsize=13, y=1.01
    )
    plt.tight_layout()
    out = os.path.join(output_dir,
                       "Pairwise_RMSD_KDE_Individual_Trajectories.png")
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✅  Saved individual trajectory KDE → {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 3: 4-panel grouped KDE (first / last / all data)
# ─────────────────────────────────────────────────────────────────────────────
def plot_group_panels(data_dict, version_label, window_ns, output_dir, xmax=5.0):
    fig = plt.figure(figsize=(16, 11))
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.40)
    axes = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(2)]

    for ax, group_label in zip(axes, GROUP_ORDER):
        members = SYSTEM_GROUPS[group_label]
        plotted = []
        missing = []

        for sys_name in members:
            rmsds = data_dict.get(sys_name, [])
            if len(rmsds) >= 2:
                draw_kde(ax, np.asarray(rmsds), label=sys_name,
                         color=get_color(sys_name), xmax=xmax)
                plotted.append(sys_name)
            else:
                missing.append(sys_name)

        if missing:
            print(f"   ⚠️  [{version_label}] Panel '{group_label}': "
                  f"no data for {missing}")
            ax.text(0.98, 0.97,
                    "No data: " + ", ".join(missing),
                    transform=ax.transAxes, fontsize=7, color='grey',
                    ha='right', va='top', style='italic')

        if not plotted:
            ax.text(0.5, 0.5, "No data available",
                    ha='center', va='center',
                    transform=ax.transAxes, color='grey', fontsize=11)

        style_ax(ax, group_label, xmax=xmax)
        # Force a hard reset of limits and ticks AFTER all plotting is done
        ax.set_xlim(0, xmax)
        ax.xaxis.set_major_locator(plt.MultipleLocator(1.0) if xmax <= 10 else plt.MaxNLocator(integer=True))

    human_label = version_label.replace("_", " ")
    plt.suptitle(
        f"Pairwise Receptor RMSD – KDE by Group\n({human_label})",
        fontsize=14, y=1.02
    )
    # ── Shared axes: enforce identical x AND y limits across all 4 panels ─────
    # Collect the tallest density value drawn across all panels, add 10% headroom
    global_ymax = max(ax.get_ylim()[1] for ax in axes)
    global_ymax = global_ymax * 1.10   # 10 % breathing room above tallest peak
    for ax in axes:
        ax.set_xlim(0, xmax)
        ax.set_ylim(0, global_ymax)
        ax.xaxis.set_major_locator(
            plt.MultipleLocator(1.0) if xmax <= 10 else plt.MaxNLocator(integer=True)
        )
    out = os.path.join(output_dir,
                       f"Pairwise_RMSD_KDE_Groups_{version_label}.png")
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✅  Saved group KDE ({human_label}) → {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Plot KDE of pairwise receptor RMSD – extended version")
    parser.add_argument('--ns',     type=float, default=300.0,
                        help="Window size in nanoseconds (default 300)")
    parser.add_argument('--stride', type=int,   default=10,
                        help="Stride used during calculation (default 10)")
    args = parser.parse_args()

    window_ns   = args.ns
    calc_stride = args.stride

    data_dir  = "/path/to/analysis/rmsd"
    import glob
    pkl_files = glob.glob(os.path.join(data_dir, "Pairwise_RMSDs_*.pkl"))

    if not pkl_files:
        print(f"⚠️  No .pkl files found in {data_dir}")
        return

    # ── Accumulators ──────────────────────────────────────────────────────────
    system_data_first = {}
    system_data_last  = {}
    system_data_all   = {}
    replica_data_all  = {}

    # ── Load & slice ──────────────────────────────────────────────────────────
    for pkl in sorted(pkl_files):
        print(f"📂  Loading {pkl}")
        with open(pkl, 'rb') as f:
            data = pickle.load(f)

        for replica_name, matrix in data.items():
            sys_name = extract_system_name(replica_name)
            config   = SYSTEM_TIMING.get(sys_name, {})

            if not config:
                print(f"   ⚠️  Unknown system '{sys_name}' (replica '{replica_name}'), "
                      f"using defaults.")

            dt_prod   = config.get("dt_prod",         DEFAULT_DT_PROD)
            dt_prod_r = config.get("dt_prod_r",        DEFAULT_DT_PROD)
            sf_prod   = config.get("save_freq_prod",   DEFAULT_NSTXOUT_PROD)
            sf_prod_r = config.get("save_freq_prod_r", DEFAULT_NSTXOUT_PROD)

            time_per_frame_orig = (dt_prod_r * sf_prod_r / 1000
                                   if 'prod_r' in replica_name
                                   else dt_prod * sf_prod / 1000)
            time_per_frame_matrix = time_per_frame_orig * calc_stride

            total_frames = matrix.shape[0]

            # In this project, if we only have one DCD file and it's in a 'prod' folder,
            # it might NOT contain the equilibration frames (9000 frames).
            # If total_frames is small, we assume it's production-only.
            if total_frames < (TOTAL_EQUIL_FRAMES // calc_stride) * 0.8:
                # Likely production-only
                equil_frames = 0
            else:
                equil_frames = TOTAL_EQUIL_FRAMES // calc_stride

            window_frames = int(window_ns / time_per_frame_matrix)

            print(f"   {replica_name:35s}  sys={sys_name:20s}  "
                  f"total={total_frames}  equil={equil_frames}  "
                  f"window={window_frames}")

            if total_frames <= equil_frames + 2:
                print(f"   ⚠️  Not enough frames — skipping {replica_name}")
                continue

            prod_frames    = total_frames - equil_frames
            frames_to_take = min(window_frames, prod_frames)

            # First window
            end_first = min(equil_frames + window_frames, total_frames)
            if end_first > equil_frames + 1:
                sub  = matrix[equil_frames:end_first, equil_frames:end_first]
                vals = get_upper_tri(sub).tolist()
                system_data_first.setdefault(sys_name, []).extend(vals)

            # Last window
            if frames_to_take > 1:
                start_last = total_frames - frames_to_take
                sub        = matrix[start_last:, start_last:]
                vals       = get_upper_tri(sub).tolist()
                system_data_last.setdefault(sys_name, []).extend(vals)

            # All production
            sub_all  = matrix[equil_frames:, equil_frames:]
            vals_all = get_upper_tri(sub_all).tolist()
            system_data_all.setdefault(sys_name,      []).extend(vals_all)
            replica_data_all.setdefault(replica_name, []).extend(vals_all)

    # ── Diagnostic summary ────────────────────────────────────────────────────
    print("\n── Systems found in data ──────────────────────────────────────────")
    global_max_rmsd = 0.0
    for k in sorted(system_data_all):
        nf = len(system_data_first.get(k, []))
        nl = len(system_data_last.get(k,  []))
        na = len(system_data_all.get(k,   []))
        print(f"   {k:25s}  first={nf:>8d}  last={nl:>8d}  all={na:>8d}")

    # Track global max for axis scaling
    all_vals = []
    for k in system_data_all:
        if system_data_all[k]:
            all_vals.extend(system_data_all[k])

    if all_vals:
        global_max_rmsd = np.max(all_vals)
    else:
        global_max_rmsd = 5.0

    # Use a small buffer and round up for cleaner axes
    xmax = float(np.ceil(global_max_rmsd / 0.5) * 0.5 + 0.5)
    if xmax < 5.0: xmax = 5.0 # Minimum 5A for consistency
    print(f"\n📏  Setting global RMSD x-axis limit to: {xmax:.1f} Å")

    all_expected = [s for grp in SYSTEM_GROUPS.values() for s in grp]
    missing = [s for s in all_expected if s not in system_data_all]
    if missing:
        print(f"\n   ⚠️  Systems with NO data at all: {missing}")
    print()

    # ── Generate all plots ────────────────────────────────────────────────────
    print("🎨  Generating plots …\n")
    plot_summary_kde(system_data_first, system_data_last, window_ns, data_dir, xmax=xmax)
    plot_individual_trajectory_kde(replica_data_all, data_dir, xmax=xmax)
    plot_group_panels(system_data_first, f"First_{int(window_ns)}ns", window_ns, data_dir, xmax=xmax)
    plot_group_panels(system_data_last,  f"Last_{int(window_ns)}ns",  window_ns, data_dir, xmax=xmax)
    plot_group_panels(system_data_all,   "All_Data",                  window_ns, data_dir, xmax=xmax)
    print("\n✅  All plots saved.")


if __name__ == "__main__":
    main()
