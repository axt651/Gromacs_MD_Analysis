#!/usr/bin/env python3
"""
Purpose: Plot grand-mean cross-system pairwise RMSD as a summary heatmap.
Usage: python plot_cross_system_pairwise_rmsd.py -input_dir /path/to/results -output_dir /path/to/plots
"""

import os, glob, pickle, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns

# ── Colour zones ──────────────────────────────────────────────────────────────
CMAP_VMIN  = 0.8
CMAP_VMAX  = 2.2
GREEN_UPTO = 1.0
GREY_UPTO  = 1.5

def _p(v):
    return (v - CMAP_VMIN) / (CMAP_VMAX - CMAP_VMIN)

# Forest teal → mint  |  warm linen → stone  |  terracotta → deep wine
CUSTOM_CMAP = LinearSegmentedColormap.from_list(
    "rmsd_pub",
    [
        (0.0,                   "#1b4332"),   # deep forest green
        (_p(GREEN_UPTO)*0.5,    "#40916c"),   # mid teal-green
        (_p(GREEN_UPTO),        "#95d5b2"),   # light mint
        (_p(GREEN_UPTO)+1e-4,   "#e9ddd0"),   # warm linen (zone boundary)
        (_p(GREY_UPTO)*0.55
         +_p(GREEN_UPTO)*0.45,  "#d4c5b2"),   # warm stone mid-grey
        (_p(GREY_UPTO),         "#bfae9e"),   # deeper warm taupe
        (_p(GREY_UPTO)+1e-4,    "#e07a5f"),   # terracotta
        (_p(GREY_UPTO)*0.4
         +1.0*0.6,              "#c1121f"),   # bright crimson
        (1.0,                   "#6b1c1c"),   # deep wine
    ],
    N=512,
)

# ── Defaults ──────────────────────────────────────────────────────────────────
DEFAULT_INPUT_DIR      = "/path/to/analysis/rmsd"
DEFAULT_WITHIN_SYS_DIR = "/path/to/analysis/rmsd"
DEFAULT_OUTPUT_DIR     = os.path.join(DEFAULT_INPUT_DIR, "plots")

GROUPS = {
    "A_Examples": ["system_1", "system_2", "system_3"],
}
PANEL_LABELS = {
    "A_Examples": "A — Example systems",
}
SYSTEM_ORDER = [s for g in GROUPS.values() for s in g]
SYSTEM_LABELS = {
    "system_1": "System 1",
    "system_2": "System 2",
    "system_3": "System 3",
}

# Pool results from the additional trajectory tree into the existing
# system_3 heatmap row/column, matching the distance-analysis merge behavior.
SYSTEM_MERGE_MAP = {}

def canonical_system(system_name):
    return SYSTEM_MERGE_MAP.get(system_name, system_name)

# ── Data loading ──────────────────────────────────────────────────────────────

def load_all_pkls(input_dir):
    files = sorted(glob.glob(os.path.join(input_dir, "Cross_Pairwise_RMSD_*.pkl")))
    if not files:
        print(f"No pkl files in {input_dir}"); return {}
    out = {}
    for p in files:
        with open(p, 'rb') as f: d = pickle.load(f)
        source_pair = d['pair_label']
        sys_a = canonical_system(d['sys_A'])
        sys_b = canonical_system(d['sys_B'])
        canonical_pair = f"{sys_a}_vs_{sys_b}"

        if canonical_pair not in out:
            out[canonical_pair] = {
                **d,
                'pair_label': canonical_pair,
                'sys_A': sys_a,
                'sys_B': sys_b,
                'bootstrap_results': {},
                'source_pairs': [],
            }

        merged = out[canonical_pair]
        merged['source_pairs'].append(source_pair)
        for repeat_key, repeat_data in d['bootstrap_results'].items():
            # Prefix keys so bootstrap_01 from multiple source systems cannot
            # overwrite another repeat after canonicalization.
            merged['bootstrap_results'][f"{source_pair}:{repeat_key}"] = repeat_data

        merge_note = f" -> {canonical_pair}" if source_pair != canonical_pair else ""
        print(f"  Loaded : {source_pair}{merge_note}  "
              f"({len(d['bootstrap_results'])} repeats)")
    return out

def load_within_system_rmsd(within_dir, systems):
    wm = {}
    ws = {}
    for sys in systems:
        total_count = 0
        total_sum = 0.0
        total_sumsq = 0.0
        sources = [sys] + [source for source, target in SYSTEM_MERGE_MAP.items()
                           if target == sys]
        loaded_sources = []
        for source in sources:
            path = os.path.join(within_dir, f"Pairwise_RMSDs_{source}.pkl")
            if not os.path.exists(path):
                print(f"  ⚠  Not found: {path}")
                continue
            with open(path, 'rb') as f:
                data = pickle.load(f)
            loaded_sources.append(source)
            for mat in data.values():
                n = mat.shape[0]; mask = ~np.eye(n, dtype=bool)
                values = mat[mask]
                total_count += values.size
                total_sum += float(np.sum(values))
                total_sumsq += float(np.sum(np.square(values)))
        if total_count:
            wm[sys] = total_sum / total_count
            variance = max(0.0, total_sumsq / total_count - wm[sys] ** 2)
            ws[sys] = float(np.sqrt(variance))
            print(f"  Within {sys:<20} mean = {wm[sys]:.1f} Å, std = {ws[sys]:.1f} Å "
                  f"(sources: {', '.join(loaded_sources)})")
    return wm, ws

def grand_mean(d):
    return float(np.mean([v['mean_rmsd'] for v in d['bootstrap_results'].values()]))

def grand_std(d):
    return float(np.mean([v['std_rmsd'] for v in d['bootstrap_results'].values()]))

def grand_ci95(d):
    ms = np.array([v['mean_rmsd'] for v in d['bootstrap_results'].values()])
    return float(1.96 * ms.std() / np.sqrt(len(ms)))

def build_matrix(all_data, systems, within_means=None, within_stds=None):
    n = len(systems); idx = {s: i for i, s in enumerate(systems)}
    mat = np.full((n, n), np.nan); std = np.full((n, n), np.nan)
    for s, i in idx.items():
        mat[i, i] = (within_means or {}).get(s, 0.0)
        std[i, i] = (within_stds or {}).get(s, 0.0)
    for d in all_data.values():
        a, b = d['sys_A'], d['sys_B']
        if a not in idx or b not in idx: continue
        i, j = idx[a], idx[b]
        mat[i,j] = mat[j,i] = grand_mean(d)
        std[i,j] = std[j,i] = grand_std(d)

    # Debug print grand statistics
    for d in all_data.values():
        if d['sys_A'] in idx and d['sys_B'] in idx:
            print(f"  Across {d['sys_A']} vs {d['sys_B']}: mean={grand_mean(d):.1f}, std={grand_std(d):.1f}")

    return mat, std

def _txt(val):
    """Dark text in the warm-neutral zone, white elsewhere."""
    return "#2d2d2d" if GREEN_UPTO <= val <= GREY_UPTO else "white"

# ── Draw one panel onto a pre-created Axes ────────────────────────────────────

def draw_panel(ax, systems, matrix, std_mat, title):
    n    = len(systems)
    lbls = [SYSTEM_LABELS.get(s, s) for s in systems]

    sns.heatmap(
        matrix, ax=ax,
        cmap=CUSTOM_CMAP,
        vmin=CMAP_VMIN, vmax=CMAP_VMAX,
        annot=False, linewidths=0.8, linecolor="#1a1a1a",
        square=True, cbar=False,
        xticklabels=lbls, yticklabels=lbls,
    )

    for i in range(n):
        for j in range(n):
            if np.isnan(matrix[i, j]): continue
            v = matrix[i, j]
            s = std_mat[i, j]

            # Text layout: Mean in large bold, std smaller below it
            txt = f"{v:.1f}\n±{s:.1f}"

            kw  = dict(ha='center', va='center', fontsize=9.5,
                       fontweight='bold', color=_txt(v), zorder=5)
            if i == j: kw['style'] = 'italic'
            ax.text(j+0.5, i+0.5, txt, **kw)

    ax.set_xticklabels(lbls, rotation=40, ha='right', fontsize=11, fontweight='semibold', color="#333333")
    ax.set_yticklabels(lbls, rotation=0,  fontsize=11, fontweight='semibold', color="#333333")
    ax.tick_params(length=0)

    # Elegant title with thin underline rule
    ax.set_title(title, fontsize=13, fontweight='bold', pad=16,
                 color="#1a1a2e", fontfamily='DejaVu Sans')

    # Subtle outer border
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor("#1a1a1a")
        spine.set_linewidth(1.0)

    nmiss = int(np.sum(np.isnan(matrix[np.triu_indices(n, k=1)])))
    if nmiss:
        ax.set_xlabel(f"⚠ {nmiss} pair(s) not yet computed",
                      fontsize=8.5, color='#cc4400', style='italic')

# ── Combined figure using add_axes for pixel-precise placement ────────────────

def plot_combined(group_data, output_dir):
    # Figure geometry (all in inches)
    CELL   = 1.55       # cell size (square)
    L_MAR  = 1.1        # left  margin
    R_MAR  = 1.6        # right margin (colourbar + labels)
    T_MAR  = 0.3        # top   margin
    B_MAR  = 1.2        # bottom margin (x-tick labels)
    GAP    = 0.85       # gap between panels
    CB_W   = 0.22       # colorbar width
    CB_GAP = 0.35       # gap between last panel and colorbar

    sizes   = [len(g[1]) for g in group_data]          # cells per panel
    pw      = [s * CELL for s in sizes]                # panel width in inches
    fig_w   = L_MAR + sum(pw) + GAP*(len(pw)-1) + CB_GAP + CB_W + R_MAR
    fig_h   = max(sizes) * CELL + T_MAR + B_MAR

    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="#faf8f5")

    # Place panel axes
    panel_axes = []
    x_cursor = L_MAR
    for i, (gkey, systems, matrix, std_mat) in enumerate(group_data):
        n  = len(systems)
        ph = n * CELL                           # panel height
        # vertically centre shorter panels
        y0 = B_MAR + (max(sizes) * CELL - ph) / 2
        rect = [x_cursor/fig_w, y0/fig_h, pw[i]/fig_w, ph/fig_h]
        ax   = fig.add_axes(rect)
        panel_axes.append(ax)
        draw_panel(ax, systems, matrix, std_mat, PANEL_LABELS[gkey])
        x_cursor += pw[i] + GAP

    # Colourbar axis
    cb_h  = max(sizes) * CELL * 0.72
    cb_y0 = B_MAR + (max(sizes) * CELL - cb_h) / 2
    cb_x0 = (x_cursor - GAP + CB_GAP)           # after last panel
    cb_rect = [cb_x0/fig_w, cb_y0/fig_h, CB_W/fig_w, cb_h/fig_h]
    cbar_ax = fig.add_axes(cb_rect)

    sm = plt.cm.ScalarMappable(
        cmap=CUSTOM_CMAP,
        norm=mcolors.Normalize(vmin=CMAP_VMIN, vmax=CMAP_VMAX)
    )
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_ticks([CMAP_VMIN, GREEN_UPTO, GREY_UPTO, CMAP_VMAX])
    cbar.set_ticklabels([
        f"{CMAP_VMIN} Å",
        f"{GREEN_UPTO} Å",
        f"{GREY_UPTO} Å",
        f"{CMAP_VMAX} Å",
    ])
    cbar.ax.tick_params(labelsize=9.5, colors="#333333")
    cbar.outline.set_edgecolor("#ccbbaa")
    cbar.outline.set_linewidth(1.2)
    cbar.set_label("Pairwise RMSD (Å)", fontsize=10.5, labelpad=12, color="#333333")

    # Super-title


    os.makedirs(output_dir, exist_ok=True)
    out = os.path.join(output_dir, "Summary_RMSD_heatmap_AB.png")
    plt.savefig(out, dpi=300, bbox_inches='tight', facecolor="#faf8f5")
    print(f"\n  ✅ Saved (300 DPI): {out}")
    plt.close(fig)

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-input_dir',      default=DEFAULT_INPUT_DIR)
    parser.add_argument('-within_sys_dir', default=DEFAULT_WITHIN_SYS_DIR)
    parser.add_argument('-output_dir',     default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    print(f"\nLoading pkl files from:\n  {args.input_dir}")
    all_data = load_all_pkls(args.input_dir)
    if not all_data: return

    systems_seen = set()
    for d in all_data.values(): systems_seen.update([d['sys_A'], d['sys_B']])

    all_systems  = [s for s in SYSTEM_ORDER if s in systems_seen]
    print(f"\nLoading within-system RMSD from:\n  {args.within_sys_dir}")
    within_means, within_stds = load_within_system_rmsd(args.within_sys_dir, all_systems)

    group_data = []
    for gkey, grp_sys in GROUPS.items():
        systems = [s for s in grp_sys if s in systems_seen]
        if not systems:
            print(f"⚠  No data for {gkey} — skipping."); continue
        mat, std = build_matrix(all_data, systems, within_means, within_stds)

        lbls = [SYSTEM_LABELS.get(s, s) for s in systems]
        w = max(len(l) for l in lbls) + 2
        print(f"\nGroup {gkey}")
        print(f"{'':>{w}}" + "  ".join(f"{l:>10}" for l in lbls))
        for i, rl in enumerate(lbls):
            row = "  ".join(
                f"{'—':>10}"         if i==j else
                f"{'N/C':>10}"       if np.isnan(mat[i,j]) else
                f"{mat[i,j]:>10.1f}" for j in range(len(systems)))
            print(f"{rl:>{w}}{row}")

        group_data.append((gkey, systems, mat, std))

    if group_data:
        print("\nPlotting …")
        plot_combined(group_data, args.output_dir)
    print("\n✅ Done.")

if __name__ == "__main__":
    main()
