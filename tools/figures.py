"""Draws the paper's result figures from results/: python tools/figures.py [OUT_DIR] (default results/figures).

Each figure is written as .pdf (used by the paper) and .png.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from results import SEEDS, hours_to, pct, per_seed, runs, trajectory

ROOT = Path(__file__).resolve().parents[1]


def save(fig, out, name, dpi=220, tight=False):
    extra = dict(bbox_inches='tight', pad_inches=0.03) if tight else {}
    fig.savefig(out / f'{name}.png', dpi=dpi, **extra)
    fig.savefig(out / f'{name}.pdf', **extra)
    plt.close(fig)
    print(f'wrote {out / name}.pdf')


# The style of the submitted paper: serif type, dark ink, VISTA cyan, flat LSTM magenta
RESULTS = ROOT / 'results'
V1_RC = {
    'font.family': 'serif', 'font.serif': ['DejaVu Serif', 'Times New Roman', 'Times'],
    'mathtext.fontset': 'dejavuserif', 'font.size': 7.5, 'axes.labelsize': 7.8, 'axes.titlesize': 8.6,
    'axes.titleweight': 'semibold', 'legend.fontsize': 7.1, 'xtick.labelsize': 6.6, 'ytick.labelsize': 6.7,
    'axes.linewidth': 0.65, 'axes.edgecolor': '#373241', 'axes.labelcolor': '#373241', 'text.color': '#373241',
    'xtick.color': '#514B5B', 'ytick.color': '#514B5B', 'figure.facecolor': 'white', 'axes.facecolor': '#FCFBFD',
    'grid.color': '#DDD9E3', 'grid.linewidth': 0.5, 'grid.alpha': 0.72, 'pdf.fonttype': 42, 'ps.fonttype': 42,
}
METHOD = {   # label, colour, marker, line style
    'vista': ('VISTA', '#00B8D9', 'o', '-'),
    'lstm': ('Flat LSTM', '#D642A6', 's', '--'),
    'sched': ('Scheduler', '#40365D', 'D', '-.'),
    'rollout': ('Planner', '#FF8A00', '^', ':'),
}
ID_COLOUR, PARITY_COLOUR = '#8D8695', '#009E7A'
SOFT, IDLE = '#6B6472', '#E4E1E9'   # secondary ink, and the fill of time without a measurement


def method_handles(methods):
    return [Line2D([0], [0], color=METHOD[m][1], ls=METHOD[m][3], marker=METHOD[m][2], ms=4.2, mfc=METHOD[m][1],
                   mec='white', mew=0.45, lw=1.7, label=METHOD[m][0]) for m in methods]


def ci95(values):
    values = np.asarray(values, float)
    return 1.96 * values.std(ddof=1) / np.sqrt(values.size)


# one-factor shifts of Phase I: x shown, in-distribution x, tick positions and labels
ONESHOT = {
    'catalogue_size': ('Catalogue size', 'Number of RSOs', 30, [30, 60, 90, 120], None),
    'inclination_shift': ('Inclination', 'Band centre (deg)', 60, [30, 60, 90, 120, 150], None),
    'eccentricity': ('Eccentricity', r'Maximum $e$', 0.005, [0.005, 0.02, 0.04, 0.055], ['.005', '.020', '.040', '.055']),
    'initial_uncertainty': (r'Initial $U$', r'Initial scale ($\times$)', 1.0, [0.5, 1, 2, 4], ['0.5', '1', '2', '4']),
    'measurement_noise': ('Meas. noise', r'$\sigma_{\rm meas}$ (m)', 50, [25, 50, 100, 150, 200], None),
}


def oneshot_table(value='u_avg_km'):
    """Catalogue mean uncertainty of each method, test point and episode, time-averaged (u_avg_km) or final (u_end_km)
    (learned policies: mean over the training seeds), with the in-distribution point added to every family."""
    d = pd.read_csv(RESULTS / 'oneshot_p1.csv')
    d = d.groupby(['family', 'x', 'method', 'seed'], as_index=False)[value].mean().rename(columns={value: 'u_km'})
    shifted = d[d.family != 'id'].copy()
    shifted['x'] = shifted.x.astype(float)
    shifted.loc[shifted.family == 'inclination_shift', 'x'] += 60.0   # shift of the 35-85 deg band -> band centre
    return pd.concat([shifted] + [d[d.family == 'id'].assign(family=family, x=float(spec[2]))
                                  for family, spec in ONESHOT.items()])


def oneshot_panels(axes, ref='rollout', methods=('vista', 'lstm', 'rollout'), value='u_avg_km'):
    """One-factor zero-shot tests of Phase I on a 2 x 5 grid of axes. Upper row: each method's catalogue mean
    uncertainty under one shifted setting, time-averaged (u_avg_km) or at the end of the episode (u_end_km), with the
    95 % confidence interval over the paired episodes. Lower row: excess degradation against the reference method (the
    planner), the geometric mean over episodes of [U_m(x) / U_m(ID)] / [U_ref(x) / U_ref(ID)]."""
    final = value == 'u_end_km'
    d = oneshot_table(value)
    for col, (family, (title, xlabel, x_id, ticks, ticklabels)) in enumerate(ONESHOT.items()):
        top, bottom = axes[0, col], axes[1, col]
        f = d[d.family == family]
        wide = f.pivot_table(index=['x', 'seed'], columns='method', values='u_km')
        base = wide.xs(x_id, level='x')
        for m in methods:
            g = wide[m].groupby(level='x')
            x, y, e = g.mean().index.values, g.mean().values, g.apply(ci95).values
            top.fill_between(x, np.maximum(y - e, 1e-3), y + e, color=METHOD[m][1], alpha=0.105, lw=0)
            top.plot(x, y, color=METHOD[m][1], ls=METHOD[m][3], marker=METHOD[m][2], ms=3.25,
                     mfc=METHOD[m][1], mec='white', mew=0.4, lw=1.55)
            if m == ref:
                continue
            logr = np.log(wide[m] / wide[m].index.get_level_values('seed').map(base[m]).values
                          / (wide[ref] / wide[ref].index.get_level_values('seed').map(base[ref]).values))
            g = logr.groupby(level='x')
            x, c, e = g.mean().index.values, g.mean().values, g.apply(ci95).fillna(0).values
            bottom.fill_between(x, np.exp(c - e), np.exp(c + e), color=METHOD[m][1], alpha=0.105, lw=0)
            bottom.plot(x, np.exp(c), color=METHOD[m][1], ls=METHOD[m][3], marker=METHOD[m][2], ms=3.25,
                        mfc=METHOD[m][1], mec='white', mew=0.4, lw=1.55)
        for ax in (top, bottom):
            ax.axvline(x_id, color=ID_COLOUR, ls=(0, (2, 2)), lw=1.3, zorder=0)
            ax.grid(True, which='major')
            ax.spines[['top', 'right']].set_visible(False)
            ax.set_xticks(ticks)
            if ticklabels:
                ax.set_xticklabels(ticklabels)
            if family in ('initial_uncertainty', 'measurement_noise'):   # first two ticks are close
                labels = ax.get_xticklabels()
                labels[0].set_ha('right')
                labels[1].set_ha('left')
        if family == 'inclination_shift':
            for ax in (top, bottom):
                ax.axvline(90, color='#B6AFBF', lw=0.65, ls=(0, (1, 2)))
        bottom.axhline(1.0, color=PARITY_COLOUR, ls=(0, (5, 2)), lw=1.15, zorder=0)
        top.set_title(title, pad=5)
        top.tick_params(labelbottom=False)
        bottom.set_xlabel(xlabel, labelpad=3)
        top.set_yscale('log')
        bottom.set_yscale('log', base=2)
        if col:
            top.tick_params(labelleft=False)
            bottom.tick_params(labelleft=False)
    if final:
        share_y(axes[0], ticks=[0.1, 0.2, 0.3, 0.5, 1, 2, 3, 5, 10, 20, 30])
        share_y(axes[1], ticks=[0.125, 0.25, 0.5, 1, 2, 4, 8])
    else:
        share_y(axes[0], ticks=[3, 5, 10, 20, 30])
        share_y(axes[1], ticks=[0.8, 0.9, 1, 1.1, 1.2, 1.3, 1.4, 1.6])
    axes[0, 0].set_ylabel(r'Final $\bar U$ (km)' if final else r'Time-averaged $\bar U$ (km)')
    axes[1, 0].set_ylabel(f'Degradation vs. {METHOD[ref][0].lower()}')


def share_y(axes, ticks):
    """One y range for a row of log axes, with the given plain tick labels inside it."""
    lo = min(ax.dataLim.y0 for ax in axes) / 1.08   # from the plotted data, with a small margin
    hi = max(ax.dataLim.y1 for ax in axes) * 1.08
    for ax in axes:
        ax.set_ylim(lo, hi)
        ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([t for t in ticks if lo <= t <= hi]))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())


def log_kde(values, grid):
    """Lightly smoothed density in log10 uncertainty (as the submitted paper's ridges)."""
    x, g = np.log10(np.asarray(values)), np.log10(grid)
    bw = np.clip(0.8 * 1.06 * x.std(ddof=1) * x.size ** -0.2, 0.055, 0.18)
    return np.exp(-0.5 * ((g[:, None] - x[None, :]) / bw) ** 2).sum(axis=1) / (x.size * bw * np.sqrt(2 * np.pi))


def recovery_panels(ax, rx, methods=('vista', 'lstm', 'sched', 'rollout')):
    """Phase I recovery on two axes. ax: catalogue mean uncertainty against time on the 100 held-out episodes; learned
    policies are the mean over three training seeds with a 95 % confidence band over episodes. rx: VISTA's per-object
    uncertainty at each hour, all objects of the 100 episodes and three seeds; each ridge is normalised on its own."""
    from matplotlib.colors import LogNorm
    runs_of = {'vista': [f'P1SEED-vista{s}' for s in ('-s0', '-s1', '-s2')],
               'lstm': [f'P1SEED-lstm{s}' for s in ('-s0', '-s1', '-s2')],
               'sched': ['SCHED-p1'], 'rollout': ['REF-p1-rollout']}
    for m in methods:
        t = pd.concat([trajectory(r) for r in runs_of[m]]).groupby(['seed', 'time_s']).mean_u_km.mean()
        g = t.groupby(level='time_s')
        x, y, e = g.mean().index.values / 3600, g.mean().values, g.apply(ci95).values
        if m in ('vista', 'lstm'):
            ax.fill_between(x, np.maximum(y - e, 1e-3), y + e, color=METHOD[m][1], alpha=0.11, lw=0)
        ax.plot(x, y, color=METHOD[m][1], ls=METHOD[m][3], lw=2.0 if m == 'vista' else 1.4,
                marker=METHOD[m][2], markevery=max(len(x) // 10, 1), ms=3.2, mfc='white', mew=0.7,
                zorder=5 if m == 'vista' else 3)
    ax.set_yscale('log')
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
    ax.set_xlim(0, 5.6)
    ax.set_xlabel('Simulated time (h)')
    ax.set_ylabel(r'Mean uncertainty $\bar U$ (km)')
    ax.grid(True, which='major')
    ax.spines[['top', 'right']].set_visible(False)

    rso = pd.read_csv(RESULTS / 'rso_p1.csv.gz')
    rso = rso[rso.method == 'vista']
    grid = np.logspace(np.log10(0.02), np.log10(125.0), 420)
    cmap, norm = plt.get_cmap('RdYlGn_r'), LogNorm(vmin=grid.min(), vmax=grid.max())
    for hour in range(6):
        dens = log_kde(rso.loc[rso.hour == hour, 'u_km'].clip(lower=grid[0]), grid)
        dens = dens / max(dens.max(), 1e-12) * 0.78
        for i in range(len(grid) - 1):
            rx.fill_between(grid[i:i + 2], hour, hour + dens[i:i + 2], color=cmap(norm(np.sqrt(grid[i] * grid[i + 1]))),
                            lw=0, alpha=0.88)
        rx.plot(grid, hour + dens, color='#3C3740', lw=0.55)
        rx.axhline(hour, color='#BBB5BE', lw=0.35, zorder=0)
    rx.set_xscale('log')
    rx.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
    rx.set_xlim(grid[0], grid[-1])
    rx.set_ylim(-0.08, 5.95)
    rx.set_yticks(range(6), [f'{h} h' for h in range(6)])
    rx.set_xlabel(r'Per-RSO uncertainty $U_i$ (km)')
    rx.set_ylabel('Simulated time')
    rx.spines[['top', 'right']].set_visible(False)


def fig_phase1(out):
    """Phase I in one figure. (a) Recovery over the 5.56-h episode. (b) VISTA's per-object uncertainty at each hour.
    (c) One-factor zero-shot tests: time-averaged uncertainty (upper row) and degradation against the planner (lower
    row)."""
    with plt.rc_context(V1_RC):
        fig = plt.figure(figsize=(7.16, 6.05))
        ax = fig.add_axes([0.072, 0.690, 0.40, 0.232])
        rx = fig.add_axes([0.575, 0.690, 0.41, 0.232])
        recovery_panels(ax, rx)
        grid = fig.add_gridspec(2, 5, left=0.092, right=0.985, bottom=0.070, top=0.530, wspace=0.24, hspace=0.16)
        axes = np.array([[fig.add_subplot(grid[i, j]) for j in range(5)] for i in range(2)])
        oneshot_panels(axes)
        fig.align_xlabels(axes[1])
        fig.legend(handles=method_handles(('vista', 'lstm', 'sched', 'rollout')), loc='upper center', ncol=4,
                   bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=6.8, handlelength=2.3, columnspacing=1.8)
        refs = [Line2D([0], [0], color=ID_COLOUR, ls='none', marker='|', ms=9, mew=1.5,
                       label=r'Training setting ($N_{\rm RSO}=K=30$)'),
                Line2D([0], [0], color=PARITY_COLOUR, ls=(0, (5, 2)), lw=1.3, label='Same degradation as the planner')]
        fig.legend(handles=refs, loc='upper center', ncol=2, bbox_to_anchor=(0.54, 0.612), frameon=False,
                   fontsize=6.4, handlelength=1.55, columnspacing=1.6, handletextpad=0.4)
        for y, label in ((0.415, 'Absolute outcome'), (0.185, 'Zero-shot transfer')):
            fig.text(0.012, y, label, rotation=90, va='center', ha='center', fontsize=6.9, fontweight='semibold',
                     color=SOFT)
        for tag, x, y in (('a', 0.012, 0.932), ('b', 0.512, 0.932), ('c', 0.012, 0.585)):
            fig.text(x, y, f'({tag})', fontsize=8, fontweight='semibold', ha='left', va='bottom')
        save(fig, out, 'fig_phase1', dpi=300, tight=True)


DIAG_SCENARIOS = {   # label, marker
    'id': (r'Training: $N_{\rm RSO}=K=30$', 'o'),
    'catalogue_120': (r'$N_{\rm RSO}=120$', 's'),
    'inclination_150': (r'Band centre $150^\circ$', '^'),
}
FEATURE_LABELS = {'uncertainty': r'$U$', 'age': 'Age', 'visibility': 'Selectable', 'quality': 'Quality',
                  'slew': 'Slew', 'relative_speed': r'$v_{\rm rel}$'}


def fig_diagnostics_p1(out):
    """(a) Joint UMAP projections of VISTA's encoder summary (left) and recurrent state (right) in three Phase I
    scenarios, coloured by the catalogue mean uncertainty, with the hourly medians. (b) Correlation between each
    head's attention to a candidate and the candidate's features (tools/diagnostics.py)."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    d = pd.read_csv(RESULTS / 'diagnostics_p1' / 'umap.csv')
    assoc = pd.read_csv(RESULTS / 'diagnostics_p1' / 'associations.csv')
    unorm, ucmap = LogNorm(vmin=0.08, vmax=30.0), plt.get_cmap('plasma')
    acmap = LinearSegmentedColormap.from_list('association', ['#147DFF', '#F7F7FA', '#FF2E63'])
    with plt.rc_context({**V1_RC, 'axes.titlesize': 8.3, 'legend.fontsize': 6.5}):
        fig = plt.figure(figsize=(7.25, 5.6))
        outer = fig.add_gridspec(3, 1, height_ratios=(1.0, 0.12, 0.62), left=0.085, right=0.93, bottom=0.12,
                                 top=0.96, hspace=0.12)
        top = outer[0].subgridspec(1, 2, wspace=0.11)
        for col, state in enumerate(('encoder', 'recurrent')):
            ax = fig.add_subplot(top[0, col])
            for s, (_, marker) in DIAG_SCENARIOS.items():
                c = d[d.scenario == s]
                ax.scatter(c[f'{state}_1'], c[f'{state}_2'], c=c.mean_u_km, cmap=ucmap, norm=unorm, marker=marker,
                           s=9.0, alpha=0.30, linewidths=0, rasterized=True)
                h = (c.assign(hour=np.rint(c.time_h).clip(0, 5).astype(int)).groupby('hour')
                     [[f'{state}_1', f'{state}_2', 'mean_u_km']].median())
                ax.plot(h[f'{state}_1'], h[f'{state}_2'], color='#625B69', lw=0.85, alpha=0.78, zorder=4)
                ax.scatter(h[f'{state}_1'], h[f'{state}_2'], c=h.mean_u_km, cmap=ucmap, norm=unorm, marker=marker,
                           s=34, edgecolor='white', linewidth=0.65, zorder=5)
                for hour in ((0, 5) if s == 'id' else ()):   # the scenarios start together: label one path
                    if hour in h.index:
                        ax.annotate(f'{hour} h', (h.loc[hour, f'{state}_1'], h.loc[hour, f'{state}_2']),
                                    xytext=(4, 4), textcoords='offset points', fontsize=6.4, fontweight='semibold',
                                    color='#302A38', zorder=6,
                                    bbox=dict(boxstyle='round,pad=0.13', fc='white', ec='none', alpha=0.84))
            ax.set_title(('Encoder state', 'Recurrent state')[col], pad=5)
            ax.set_xlabel('UMAP 1')
            ax.set_ylabel('UMAP 2' if col == 0 else '')
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_box_aspect(1)
            ax.spines[['top', 'right']].set_visible(False)
            if col == 0:
                ax.text(-0.12, 1.04, '(a)', transform=ax.transAxes, fontweight='bold')
        box = ax.get_position()
        bar = fig.colorbar(ScalarMappable(norm=unorm, cmap=ucmap), cax=fig.add_axes([0.945, box.y0 + 0.02, 0.012,
                                                                                     box.height - 0.04]))
        bar.set_label('Mean catalogue uncertainty (km)', labelpad=2)
        bar.set_ticks([0.1, 0.3, 1, 3, 10, 30], labels=['0.1', '0.3', '1', '3', '10', '30'])
        bar.outline.set_linewidth(0.45)
        leg = fig.add_subplot(outer[1])
        leg.axis('off')
        handles = [Line2D([0], [0], ls='none', marker=mk, ms=5.0, mfc='#817A89', mec='white', mew=0.55, label=lab)
                   for lab, mk in DIAG_SCENARIOS.values()]
        handles.append(Line2D([0], [0], color='#625B69', lw=0.9, marker='>', ms=4.0,
                              label=r'Hourly median: 0 h $\rightarrow$ 5 h'))
        leg.legend(handles=handles, frameon=False, ncol=4, loc='center', fontsize=6.0, columnspacing=0.9)

        heads = sorted(assoc['head'].unique())
        bottom = outer[2].subgridspec(1, len(heads), wspace=0.08)
        feats = list(FEATURE_LABELS)
        for col, head in enumerate(heads):
            ax = fig.add_subplot(bottom[0, col])
            m = np.array([[assoc[(assoc.scenario == s) & (assoc['head'] == head) & (assoc.feature == f)].rho.iloc[0]
                           for f in feats] for s in DIAG_SCENARIOS])
            image = ax.imshow(m, cmap=acmap, vmin=-0.8, vmax=0.8, aspect='auto', interpolation='nearest')
            ax.set_title(f'Head {head}', pad=4)
            ax.set_xticks(range(len(feats)), [FEATURE_LABELS[f] for f in feats], rotation=40)
            ax.set_yticks(range(len(DIAG_SCENARIOS)), [('Training', '120 RSOs', r'$150^\circ$')[i]
                                                       for i in range(len(DIAG_SCENARIOS))] if col == 0 else [])
            ax.tick_params(length=0, pad=1)
            for (r, c), v in np.ndenumerate(m):   # '-': the feature is constant there (no candidate in view)
                ax.text(c, r, '\u2013' if np.isnan(v) else f'{v:+.2f}', ha='center', va='center', fontsize=4.8,
                        color='white' if abs(v) > 0.47 else '#373241')
            for spine in ax.spines.values():
                spine.set_visible(False)
            if col == 0:
                ax.text(-0.55, 1.12, '(b)', transform=ax.transAxes, fontweight='bold')
        cb = fig.colorbar(image, cax=fig.add_axes([0.33, 0.025, 0.42, 0.014]), orientation='horizontal')
        cb.set_label(r'Attention-feature correlation ($\rho_s$; selectable: $r_{pb}$)', labelpad=1)
        cb.set_ticks([-0.8, -0.4, 0, 0.4, 0.8])
        cb.outline.set_linewidth(0.45)
        save(fig, out, 'fig_diagnostics_p1', dpi=350, tight=True)


P2_RUNS = {'vista': ['P2FINAL-vista', 'P2SEED-vista-s1', 'P2SEED-vista-s2'],
           'lstm': ['P2FINAL-lstm', 'P2SEED-lstm-s1', 'P2SEED-lstm-s2'],
           'sched': ['REF-p2v5-sched'], 'rollout': ['REF-p2v6-rollout']}


def p2_cells(method):
    """Phase II capacity cells of one method: {(thousand objects, sensors): run}, from the grid (G<k>k-s<S>-<m>), the
    zero-shot runs with 12 sensors (S<k>k-<m>) and the reference with 20,000 objects and 12 sensors."""
    cells = {(20, 12): P2_RUNS[method][0]}
    for r in runs('G'):
        k, s, m = r[1:].split('-')
        if m == method:
            cells[(int(k[:-1]), int(s[1:]))] = r
    for k in (2, 40, 60):
        if trajectory(f'S{k}k-{method}') is not None:
            cells[(k, 12)] = f'S{k}k-{method}'
    return cells


def fig_phase2(out, threshold=1.0, horizon=5.0, share=0.8):
    """Phase II in the layout of the submitted Fig. 5. (a) Catalogue mean uncertainty over the 12-h episode with
    20,000 objects and 12 sensors (learned policies: mean of three training seeds, 95 % band over episodes). (b) The
    policies trained with 20,000 objects on 40,000 and 60,000: time-averaged mean uncertainty (top) and its paired
    change against the planner (bottom). A configuration is successful when at least 80 % of its episodes bring the
    catalogue below 1 km within 5 h, and (c) and (d) use the catalogues of 20,000 objects and more. (c) VISTA's median
    time to 1 km in the successful configurations against the objects per sensor, one marker for all of them as in the
    submitted figure, with interquartile bars, their least-squares line and its equation. (d) Smallest successful network per catalogue size, searched in steps of three sensors, as
    paired bars, with the objects per sensor of a line through the origin for each method. (e) VISTA trained with K
    drawn per episode in [15, 90], evaluated with K = 15 to 90, and VISTA trained with one K at that K (three seeds
    each): paired change against the planner, with the decision time of the team at each K on the top axis."""
    cy = METHOD['vista'][1]
    with plt.rc_context(V1_RC):
        fig = plt.figure(figsize=(7.16, 4.45))
        r1, h1, r2, h2 = 0.565, 0.315, 0.095, 0.30
        axa = fig.add_axes([0.072, r1, 0.40, h1])
        axb = fig.add_axes([0.575, r1 + 0.165, 0.41, h1 - 0.165])
        axr = fig.add_axes([0.575, r1, 0.41, 0.140], sharex=axb)
        axc = fig.add_axes([0.072, r2, 0.235, h2])
        axd = fig.add_axes([0.405, r2, 0.235, h2])
        axe = fig.add_axes([0.750, r2, 0.235, h2 - 0.068])

        # (a) reference recovery
        for m in ('sched', 'rollout', 'lstm', 'vista'):
            t = pd.concat([trajectory(r) for r in P2_RUNS[m]]).groupby(['seed', 'time_s']).mean_u_km.mean()
            g = t.groupby(level='time_s')
            x, y, e = g.mean().index.values / 3600, g.mean().values, g.apply(ci95).values
            if m in ('vista', 'lstm'):
                axa.fill_between(x, np.maximum(y - e, 1e-3), y + e, color=METHOD[m][1], alpha=0.12, lw=0)
            axa.plot(x, y, color=METHOD[m][1], ls=METHOD[m][3], lw=2.0 if m == 'vista' else 1.4,
                     marker=METHOD[m][2], markevery=max(len(x) // 9, 1), ms=3.4, mfc='white', mew=0.7,
                     zorder=5 if m == 'vista' else 3)
        axa.set_yscale('log')
        axa.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
        axa.set_xlim(0, 12)
        axa.set_xticks(range(0, 13, 2))
        axa.set_xlabel('Simulated time (h)')
        axa.set_ylabel(r'Mean uncertainty $\bar U$ (km)')
        axa.set_title('Reference recovery')

        # (b) zero-shot catalogue scaling: time-averaged uncertainty, and its change against the planner
        sizes = (20, 40, 60)
        run = lambda m, k: P2_RUNS[m][0] if k == 20 else f'S{k}k-{m}'
        for m in ('sched', 'rollout', 'lstm', 'vista'):
            vals = [per_seed(run(m, k)) for k in sizes]
            kw = dict(color=METHOD[m][1], ls=METHOD[m][3], marker=METHOD[m][2], ms=4.0, mfc='white', mew=1.0,
                      lw=2.0 if m == 'vista' else 1.4, zorder=5 if m == 'vista' else 3)
            axb.plot(sizes, [v.mean() for v in vals], **kw)
            if m == 'rollout':
                axr.axhline(0, color=METHOD[m][1], ls=METHOD[m][3], lw=1.5)
            else:
                axr.plot(sizes, [pct(run(m, k), run('rollout', k)) for k in sizes], **kw)
        for ax in (axb, axr):
            ax.axvline(20, color=ID_COLOUR, ls=(0, (2, 2)), lw=1.2, zorder=0)
            ax.set_xlim(17, 63)
        axb.annotate('training size', (20, 1.0), xycoords=('data', 'axes fraction'), xytext=(4, -9),
                     textcoords='offset points', fontsize=6.3, color=SOFT)
        axb.set_yscale('log')
        axb.set_ylim(10, 70)
        axb.set_yticks([10, 20, 50], ['10', '20', '50'])
        axb.minorticks_off()
        axb.tick_params(labelbottom=False)
        axb.set_ylabel(r'$\bar U$ (km)')
        axb.set_title('Zero-shot catalogue scaling')
        axr.set_xticks(sizes)
        axr.set_ylim(-13, 7)
        axr.set_yticks([-10, -5, 0, 5])
        axr.set_xlabel('Catalogue size (thousand RSOs)')
        axr.set_ylabel('vs. planner (%)', fontsize=7.2)

        # (c) recovery-time scaling, drawn as in the submitted figure: VISTA's median time to 1 km against the objects
        # per sensor in every successful configuration with 20,000 objects or more, and their least-squares line
        pts = []
        for (k, sens), r in p2_cells('vista').items():
            hh = hours_to(r, threshold)
            if k >= 20 and np.mean(hh <= horizon) >= share:
                pts.append((k * 1000 / sens, np.median(hh), *np.percentile(hh, [25, 75])))
        pts = np.array(sorted(pts))
        b, a = np.polyfit(pts[:, 0], pts[:, 1], 1)
        r2c = 1 - np.sum((pts[:, 1] - a - b * pts[:, 0]) ** 2) / np.sum((pts[:, 1] - pts[:, 1].mean()) ** 2)
        xs = np.linspace(pts[:, 0].min() - 60, pts[:, 0].max() + 60, 50)
        axc.plot(xs, a + b * xs, color=SOFT, ls=(0, (5, 2)), lw=1.3, zorder=2, label='Empirical fit')
        axc.errorbar(pts[:, 0], pts[:, 1], yerr=[pts[:, 1] - pts[:, 2], pts[:, 3] - pts[:, 1]], ls='none', marker='o',
                     ms=4.6, mfc='white', mec=cy, mew=1.1, ecolor=cy, elinewidth=0.9, capsize=2, zorder=4,
                     label='Successful configurations')
        axc.text(0.975, 0.04, f'$T_{{\\rm rec}} = {a:.3f} + {b:.5f}\\,(N_{{\\rm RSO}}/N_{{\\rm sens}})$ h\n'
                 f'$R^2 = {r2c:.3f}$', transform=axc.transAxes, ha='right', va='bottom', fontsize=5.6, color=SOFT,
                 linespacing=1.25)
        axc.set_xlabel('Catalogue load (RSOs/sensor)')
        axc.set_ylabel('Median recovery time (h)')
        axc.set_ylim(0, 6.6)
        axc.set_yticks(range(0, 7))
        axc.set_title('Recovery-time scaling')
        axc.legend(loc='upper left', frameon=False, fontsize=6.2, handlelength=1.9, borderaxespad=0.2)

        # (d) sensor-count scaling: smallest successful tested network, catalogues of 20,000 objects and more
        fits = {}
        for m, dx in (('sched', -2.0), ('vista', 2.0)):
            c = p2_cells(m)
            least = {}
            for k in sorted({k for k, _ in c if k >= 20}):
                ok = [s for (kk, s), r in c.items() if kk == k and np.mean(hours_to(r, threshold) <= horizon) >= share]
                if ok:
                    least[k] = min(ok)
            x, y = np.array(list(least), float), np.array(list(least.values()), float)
            fits[m] = 1000 * np.sum(x * x) / np.sum(x * y)   # objects per sensor, line through the origin
            axd.bar(x + dx, y, width=3.4, color=METHOD[m][1], lw=0, zorder=3)
            for xi, yi in zip(x, y):
                axd.text(xi + dx, yi + 1.0, f'{yi:.0f}', ha='center', va='bottom', fontsize=5.8)
        axd.set_xlim(13, 67)
        axd.set_ylim(0, 84)
        axd.set_xticks([20, 30, 40, 50, 60])
        axd.set_yticks([0, 20, 40, 60])
        axd.set_xlabel('Catalogue size (thousand RSOs)')
        axd.set_ylabel('Minimum sensors')
        axd.set_title('Sensor-count scaling')
        axd.legend(handles=[Patch(fc=METHOD[m][1], lw=0, label=rf'{METHOD[m][0]}, $N_{{\rm RSO}}/{fits[m]:.0f}$')
                            for m in ('sched', 'vista')],
                   loc='upper left', frameon=False, fontsize=6.3, handlelength=1.0, handleheight=0.8,
                   borderaxespad=0.2, labelspacing=0.35)

        # (e) context vs compute: VISTA trained with K drawn per episode, and with one K, against the planner
        kt = pd.read_csv(RESULTS / 'ktrain_p2.csv', dtype={'train_k': str})
        kt = pd.concat([kt, pd.read_csv(RESULTS / 'topk_p2.csv').assign(train_k='60')])
        roll = per_seed('REF-p2v6-rollout')

        def change(g):   # mean over the training seeds of the paired change against the planner
            return np.mean([float((q.set_index('seed').u_avg_km - roll).dropna().mean() / roll.mean() * 100)
                            for _, q in g.groupby('model_seed')])
        mixed = kt[kt.train_k == '15-90']
        ks = np.array(sorted(mixed.top_k.unique()))
        axe.plot(ks, [change(mixed[mixed.top_k == k]) for k in ks], color=cy, lw=2.0, marker='o', ms=4.6,
                 mfc='white', mew=1.0, zorder=4)
        own = [(k, change(kt[(kt.train_k == str(k)) & (kt.top_k == k)])) for k in (15, 60, 90)]
        axe.plot(*zip(*own), ls='none', marker='D', ms=4.4, mfc=METHOD['sched'][1], mec='white', mew=0.6, zorder=5)
        axe.set_xticks(ks)
        axe.set_xlim(8, 97)
        axe.set_ylim(-12, -3)
        axe.set_xlabel(r'Candidate-set size $K$')
        axe.set_ylabel('Change vs. planner (%)')
        timing = pd.read_csv(RESULTS / 'topk_p2_timing.csv').query("method == 'vista'").set_index('top_k').ms_median
        lat = axe.twiny()
        lat.set_xlim(axe.get_xlim())
        lat.set_xticks(ks, [f'{timing.loc[k]:.1f}' for k in ks])
        lat.tick_params(axis='x', colors=SOFT, length=2.5, pad=1.5)
        lat.set_xlabel('Decision latency (ms)', color=SOFT, labelpad=3.5, fontsize=7.2)
        lat.spines[['right']].set_visible(False)
        lat.spines['top'].set_color('#B6AFBF')
        axe.set_title('Context vs. compute', pad=6 + 0.068 * fig.get_figheight() * 72)   # level with (c), (d)
        axe.legend(handles=[Line2D([0], [0], color=cy, lw=2.0, marker='o', ms=4.6, mfc='white', mew=1.0,
                                   label='Trained with $K$ drawn\nper episode'),
                            Line2D([0], [0], ls='none', marker='D', ms=4.4, mfc=METHOD['sched'][1], mec='white',
                                   mew=0.6, label='Trained with that $K$ only')],
                   loc='upper right', frameon=False, fontsize=6.2, handlelength=1.8, borderaxespad=0.3,
                   labelspacing=0.45)

        for ax in (axa, axb, axr, axc, axd, axe):
            ax.grid(True, which='major')
            ax.spines[['top', 'right']].set_visible(False)
        for ax, tag, x in ((axa, 'a', 0.012), (axb, 'b', 0.497), (axc, 'c', 0.012), (axd, 'd', 0.345), (axe, 'e', 0.690)):
            fig.text(x, (r2 + h2 if ax is axe else ax.get_position().y1) + 0.02, f'({tag})', fontsize=8,
                     fontweight='semibold', ha='left', va='bottom')
        fig.legend(handles=method_handles(('vista', 'lstm', 'sched', 'rollout')), loc='upper center', ncol=4,
                   bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=6.8, handlelength=2.3, columnspacing=1.8)
        save(fig, out, 'fig_phase2', dpi=300, tight=True)


def seed_dots(ax, pos, vals, colour, horizontal=False, marker='o', ms=4.6):
    """Every training seed as a faint dot, their mean as the marker, their standard deviation as the bar."""
    vals = np.asarray(vals, float)
    m, sd = vals.mean(), vals.std(ddof=1)
    jit = np.linspace(-0.14, 0.14, len(vals))
    kw = dict(marker=marker, ms=ms, mfc=colour, mec='white', mew=0.6, zorder=5, ls='none')
    if horizontal:
        ax.scatter(vals, pos + jit, s=7, color=colour, alpha=0.45, lw=0, zorder=3)
        ax.errorbar(m, pos, xerr=sd, fmt='none', ecolor=colour, elinewidth=0.9, capsize=2.0, zorder=4)
        ax.plot([m], [pos], **kw)
    else:
        ax.scatter(pos + jit, vals, s=7, color=colour, alpha=0.45, lw=0, zorder=3)
        ax.errorbar(pos, m, yerr=sd, fmt='none', ecolor=colour, elinewidth=0.9, capsize=2.0, zorder=4)
        ax.plot([pos], [m], **kw)


def fig_phase3(out, n=1920):
    """Phase III in one figure. (a) Change against the scheduler for each catalogue size. (b) Where the radars' time
    goes. (c) One component of VISTA changed at a time. (d) What the LSTM is worth. (e) Delayed shared catalogue.
    (f) What the teammate tokens are worth."""
    cy, mg = METHOD['vista'][1], METHOD['lstm'][1]
    with plt.rc_context(V1_RC):
        fig = plt.figure(figsize=(7.16, 4.2))
        top, low, h = 0.59, 0.145, 0.27
        axa = fig.add_axes([0.072, top, 0.235, h])
        axb = fig.add_axes([0.418, top, 0.205, h])
        axc = fig.add_axes([0.790, top, 0.195, h])
        axd = fig.add_axes([0.072, low, 0.235, h])
        axe = fig.add_axes([0.418, low, 0.235, h])
        axf = fig.add_axes([0.750, low, 0.235, h])

        # (a) catalogue size
        counts = (240, 480, 960, 1920)
        x = np.arange(len(counts))
        axa.axhline(0, color=METHOD['sched'][1], ls=METHOD['sched'][3], lw=1.4)
        axa.plot(x, [pct(f'ROLLR3-{c}', f'SCHEDR-{c}') for c in counts], color=METHOD['rollout'][1],
                 ls=METHOD['rollout'][3], marker=METHOD['rollout'][2], ms=4.2, mfc='white', mew=1.0, lw=1.5)
        for pol in ('lstm', 'vista'):
            vals = np.array([[pct(f'R{c}{s}-{pol}', f'SCHEDR-{c}') for s in SEEDS] for c in counts])
            for xi, v in zip(x, vals):
                axa.scatter([xi] * len(v), v, s=6, color=METHOD[pol][1], alpha=0.4, lw=0, zorder=3)
            axa.plot(x, vals.mean(1), color=METHOD[pol][1], ls=METHOD[pol][3], marker=METHOD[pol][2], ms=4.4,
                     mfc='white', mew=1.0, lw=2.0 if pol == 'vista' else 1.5, zorder=5 if pol == 'vista' else 4)
        axa.set_xticks(x, [f'{c:,}' for c in counts])
        axa.set_xlim(-0.3, 3.3)
        axa.set_ylim(-22, 6)
        axa.set_yticks([-20, -15, -10, -5, 0, 5])
        axa.set_xlabel('Catalogue size (RSOs)')
        axa.set_ylabel('vs. scheduler (%)')
        axa.set_title('Catalogue size')

        # (b) radar time budget
        a = pd.read_csv(RESULTS / 'allocation_p3.csv')
        a = a[(a.objects == n) & (a.type == 'radar')]
        order = [m for m in ('vista', 'lstm', 'rollout', 'sched') if (a.method == m).any()]
        for i, m in enumerate(order):
            t = a[a.method == m][['steps', 'measured', 'missed', 'slewing']].sum()
            share = 100 * t[['measured', 'missed', 'slewing']] / t.steps
            c = METHOD[m][1]
            axb.barh(i, share.measured, color=c, height=0.6, lw=0)
            axb.barh(i, share.missed, left=share.measured, color=c, alpha=0.38, height=0.6, lw=0)
            axb.barh(i, share.slewing, left=share.measured + share.missed, color=IDLE, height=0.6, lw=0)
        axb.set_yticks(range(len(order)), [METHOD[m][0] for m in order])
        axb.set_xlim(0, 100)
        axb.set_xticks([0, 25, 50, 75, 100])
        axb.set_ylim(-0.55, len(order) + 0.25)
        axb.set_xlabel('Share of radar time (%)')
        axb.set_title('Radar time budget')
        axb.legend(handles=[Patch(fc='#5A5463', lw=0, label='Measuring'), Patch(fc='#5A5463', lw=0, alpha=0.38, label='Missed'),
                            Patch(fc=IDLE, lw=0, label='Slewing')], loc='upper center', bbox_to_anchor=(0.5, 1.02),
                   ncol=3, frameon=False, fontsize=6.2, handlelength=0.9, handleheight=0.8, columnspacing=0.9,
                   handletextpad=0.4, borderaxespad=0.2)

        # (c) one change at a time, against VISTA of the same training seed
        vista = [f'R{n}{s}-vista' for s in SEEDS]
        rows = [('Categorical head', 'A{n}{s}-categorical', cy), ('Random shortlist', 'A{n}{s}-retr_random', cy),
                ('Mean pooling', 'A{n}{s}-pool', cy), ('No LSTM', 'A{n}{s}-nolstm', cy),
                ('No teammate tokens', 'A{n}{s}-noteam', cy), None,
                ('Flat LSTM', 'R{n}{s}-lstm', mg), ('3.1 M VISTA', 'R{n}{s}-3m-vista', cy)]
        axc.axvline(0, color=cy, lw=2.0, zorder=1)
        ypos, labels = [], []
        y = len(rows) - 1.0
        for row in rows:
            if row is None:
                axc.axhline(y + 0.25, color='#B6AFBF', lw=0.6, ls=(0, (1, 2)))
                y -= 0.5
                continue
            label, pattern, colour = row
            seed_dots(axc, y, [pct(pattern.format(n=n, s=s), v) for s, v in zip(SEEDS, vista)], colour,
                      horizontal=True, marker='s' if colour == mg else 'o')
            ypos.append(y); labels.append(label)
            y -= 1.0
        axc.set_yticks(ypos, labels)
        axc.set_ylim(min(ypos) - 0.6, max(ypos) + 0.6)
        axc.set_xlim(-5, 9)
        axc.set_xticks([-4, 0, 4, 8])
        axc.set_xlabel('Change vs. VISTA (%)')
        axc.set_title('Ablations')

        # (d) temporal memory: VISTA without the LSTM against VISTA
        tests = [('No alerts\n0.65', 'A{n}{s}-nolstm', 'R{n}{s}-vista'), ('Alerts\n0.65', 'AL{n}{s}-nolstm', 'AL{n}{s}-vista'),
                 ('Alerts\n0.75', 'ALG75-{n}{s}-nolstm', 'ALG75-{n}{s}-vista'),
                 ('Alerts\n0.85', 'ALG85-{n}{s}-nolstm', 'ALG85-{n}{s}-vista')]
        axd.axhline(0, color=cy, lw=2.0, zorder=1)
        for i, (_, r, v) in enumerate(tests):
            seed_dots(axd, i, [pct(r.format(n=n, s=s), v.format(n=n, s=s)) for s in SEEDS], cy)
        axd.set_xticks(range(len(tests)), [t[0] for t in tests])
        axd.set_xlim(-0.5, len(tests) - 0.5)
        axd.set_ylim(-0.6, 4.2)
        axd.set_xlabel(r'Scenario and discount factor $\gamma$')
        axd.set_ylabel('No LSTM vs. VISTA (%)')
        axd.set_title('Temporal memory')

        # (e) delayed shared catalogue, against the scheduler that uses the broadcasts
        steps = (0, 12, 60, 180, 720)
        ref = lambda y: f'SCHEDR-{n}' if y == 0 else f'CATTM{y}-{n}-sched'
        for pol in ('lstm', 'vista'):
            c = METHOD[pol][1]
            y0 = [np.mean([pct(f'R{n}{s}-{pol}' if y == 0 else f'CAT{y}-{n}{s}-{pol}', ref(y)) for s in SEEDS])
                  for y in steps]
            axe.plot(range(5), y0, color=c, ls=(0, (3, 1.6)), marker=METHOD[pol][2], ms=4.2, mfc='white', mew=1.0,
                     lw=1.3, zorder=4)
            keep = (0, 2, 3, 4)
            y1 = [np.mean([pct(f'D180at{steps[i]}-{n}{s}-{pol}', ref(steps[i])) for s in SEEDS]) for i in keep]
            axe.plot(keep, y1, color=c, ls='-', marker=METHOD[pol][2], ms=4.2, mfc=c, mec='white', mew=0.6,
                     lw=2.0 if pol == 'vista' else 1.5, zorder=5)
        axe.axhline(0, color=METHOD['sched'][1], ls=METHOD['sched'][3], lw=1.4, zorder=2)
        axe.set_xticks(range(5), ['0', '1', '5', '15', '60'])
        axe.set_xlim(-0.3, 4.3)
        axe.set_ylim(-9, 6.5)
        axe.set_yticks([-8, -6, -4, -2, 0, 2])
        axe.set_xlabel('Catalogue shared every (min)')
        axe.set_ylabel('vs. scheduler (%)')
        axe.set_title('Delayed catalogue')
        axe.legend(handles=[Line2D([0], [0], color=SOFT, ls=(0, (3, 1.6)), marker='o', mfc='white', ms=4, lw=1.3,
                                   label='Trained with instant sharing'),
                            Line2D([0], [0], color=SOFT, ls='-', marker='o', mfc=SOFT, mec='white', ms=4, lw=1.6,
                                   label='Trained with 15-min sharing')],
                   loc='upper left', frameon=False, fontsize=6.0, handlelength=2.3, borderaxespad=0.3)

        # (f) teammate tokens: VISTA trained without them against VISTA
        tests = [('Shared\ncatalogue', 'A{n}{s}-noteam', 'R{n}{s}-vista'),
                 ('15-min\ncatalogue', 'D180at180-{n}{s}-noteam', 'D180at180-{n}{s}-vista'),
                 ('Bistatic\npair', 'BF240{s}-noteam', 'BF240{s}-vista')]
        axf.axhline(0, color=cy, lw=2.0, zorder=1)
        for i, (_, r, v) in enumerate(tests):
            seed_dots(axf, i, [pct(r.format(n=n, s=s), v.format(n=n, s=s)) for s in SEEDS], cy)
        axf.set_xticks(range(len(tests)), [t[0] for t in tests])
        axf.set_xlim(-0.5, len(tests) - 0.5)
        axf.set_ylim(-4, 40)
        axf.set_ylabel('No tokens vs. VISTA (%)')
        axf.set_title('Teammate tokens')

        for ax in (axa, axb, axc, axd, axe, axf):
            ax.grid(True, which='major', axis='x' if ax in (axb, axc) else 'both')
            ax.spines[['top', 'right']].set_visible(False)
        for ax, tag, x in ((axa, 'a', 0.012), (axb, 'b', 0.345), (axc, 'c', 0.672), (axd, 'd', 0.012),
                           (axe, 'e', 0.345), (axf, 'f', 0.672)):
            fig.text(x, ax.get_position().y1 + 0.022, f'({tag})', fontsize=8, fontweight='semibold', ha='left',
                     va='bottom')
        fig.legend(handles=method_handles(('vista', 'lstm', 'sched', 'rollout')), loc='upper center', ncol=4,
                   bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=6.8, handlelength=2.3, columnspacing=1.8)
        save(fig, out, 'fig_phase3', dpi=300, tight=True)


if __name__ == '__main__':   # the paper's result figures (its first figure, the architecture, is drawn by hand)
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'results' / 'figures'
    out.mkdir(parents=True, exist_ok=True)
    fig_phase1(out)
    fig_phase2(out)
    fig_phase3(out)
