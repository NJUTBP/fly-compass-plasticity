#!/usr/bin/env python3
"""Supplementary Figure 2. Path-integration comparison and internal population/synaptic dynamics during learning.
(Numbering and labels revised 2026-11-21 to match the refactored manuscript).

  A-C  comparison of map learning from uniform weights under the calibrated and uncalibrated P-EN drives
       (data/pi_comparison/calibrated and data/pi_comparison/baseline; s = 1, 300 s)
  D    internal population dynamics over the same 30-s trajectory segment shown in Fig. 1C
       (despiked fly f06, start 0 s, DA_k10, s = 0.037, calibrated P-EN drive): angular velocity v(t),
       lP-EN (odd i, N = 32) and rP-EN (even i, N = 32) bridge activities P_i(t), and RU visual activities g_j(t)
  E    representative visual synaptic weight trajectories W_ij(t) over the same 30-s segment for RU j = 64
       (theta_j = 0 deg) paired with coactive (theta_i = 0 deg), bump-flank (theta_i = 56.25 deg) and opposite
       (theta_i = 180 deg) E-PG units; light shading marks intervals when g_j(t) exceeds threshold theta_g = 0.78.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from matplotlib.lines import Line2D

import si_style as fs
import sources as src

STEM = 'S2_Fig'
C = fs.C
WIN_D = (0.0, 30.0)
X0, XW = 1.55, 11.45
THETA_G = 0.78


def _ensure_dyn_keys(run):
    req = ('P_win0', 'g_win0', 'W_sample_win0', 'W_sample_epg_deg')
    missing = [k for k in req if k not in run]
    if missing:
        raise KeyError(
            f"Missing {missing} in data/examples/fig1_example_run.npz; "
            f"run `python experiments/fig_examples.py dynamics30` first."
        )


def make(outdir=fs.FIG_DIR / 'si', formats=fs.FORMATS):
    sd = fs.SourceData()
    run = src.examples('run')
    _ensure_dyn_keys(run)

    fig = fs.new_fig_cm(17.5)
    rm = {pi: src.p0_2(pi) for pi in ('original', 'calibrated')}
    s_p02 = src.p0_2_eta_scale()
    sd.add('A-C', 'learning-rate scale of P0-2', 's', s_p02, source='experiments/pi_comparison.py (--eta-scale default)')

    # ---- A: time course with both PI references
    fs.letter(fig, 0.0, 0.75, 'A')
    ax = fs.axes(fig, 1.2, 1.35, 4.3, 3.55)
    ts = [30, 60, 120, 300]
    for pi, ls in [('original', (0, (3, 1.6))), ('calibrated', '-')]:
        for rule in ('fixed', 'DA_k10', 'none'):
            y = [float(rm[pi][0].loc[rule, f'probe_rmse_t{t}']) for t in ts]
            st = fs.RULE_STYLE[rule]
            ax.plot(ts, y, ls=ls, marker=st['marker'], ms=5.4, color=C[rule], lw=1.3, clip_on=False,
                    mfc=C[rule] if (pi == 'calibrated' and rule != 'fixed') else 'white', mec=C[rule], mew=1.0)
            sd.add_many('A', f'{rule} | {pi} PI', ts, y, quantity='offset-free probe RMSE',
                        source=f'{src.P02[pi]}/rule_means.csv')
    for pi in ('original', 'calibrated'):
        for rule in ('fixed', 'DA_k10'):
            sd.add('A', f'{rule} | {pi} PI', 'probe_rmse_mean', float(rm[pi][0].loc[rule, 'probe_rmse_mean']),
                   note='summary, not drawn: mean of the 30/60/120/300-s probes',
                   source=f'{src.P02[pi]}/rule_means.csv')
    fs.log_ticks(ax, 'x', ts, lim=(26, 340))
    ax.set(ylim=(-3, 110), yticks=[0, 25, 50, 75, 100], xlabel='Learning time (s)', ylabel='Probe RMSE (\u00b0)')
    h = [fs.rule_handle('fixed'), fs.rule_handle('DA_k10'),
         Line2D([], [], color=C['none'], marker='x', ls='none', ms=5.4, label='No plasticity')]
    fig.legend(handles=h, loc='upper left', bbox_to_anchor=(1.2 / 15.0, 0.995), ncol=3,
               handlelength=1.8, columnspacing=1.2, frameon=False)
    fs.legend_row(ax, [Line2D([], [], color=C['ink'], ls='-', lw=1.3, label='Calibrated'),
                       Line2D([], [], color=C['ink'], ls=(0, (3, 1.6)), lw=1.3, label='Uncalibrated')],
                  handlelength=1.6, columnspacing=0.6)

    # ---- B: weight-derived map consistency at 300 s
    fs.letter(fig, 6.05, 0.75, 'B')
    ax = fs.axes(fig, 7.1, 1.35, 1.85, 3.55)
    for i, pi in enumerate(('original', 'calibrated')):
        for rule, dx in (('fixed', -0.12), ('DA_k10', 0.12)):
            v = float(rm[pi][0].loc[rule, 'map_consistency'])
            st = fs.RULE_STYLE[rule]
            ax.plot([i + dx], [v], marker=st['marker'], ms=5.6, color=C[rule], mfc=st['mfc'] or C[rule], mec=C[rule],
                    mew=1.0, ls='none', clip_on=False, zorder=3)
            sd.add('B', f'{rule} | {pi} PI', 'map consistency at 300 s', v, statistic='mean of 8 fly means (4 starts each)',
                   source=f'{src.P02[pi]}/rule_means.csv')
    ax.set(xlim=(-0.55, 1.55), ylim=(-0.03, 1.04), yticks=[0, 0.25, 0.5, 0.75, 1], xticks=[0, 1],
           ylabel='Map consistency')
    ax.set_xticklabels(['Uncal.', 'Cal.'])

    # ---- C: fly-paired differences from Constant
    fs.letter(fig, 9.25, 0.75, 'C')
    ax = fs.axes(fig, 11.35, 1.35, 3.4, 3.55)
    rules = ['DA', 'DA_k3', 'DA_k10', 'speed', 'const_low']
    labels = ['DA', r'DA$_{\mathrm{k3}}$', fs.DA_K10, 'Bounded speed', 'Constant/3']
    colors = [C['DA'], C['DA_k3'], C['DA_k10'], C['vabs'], C['low']]
    ys = np.arange(len(rules))[::-1].astype(float)
    for pi, off, filled in [('calibrated', 0.17, True), ('original', -0.17, False)]:
        con = rm[pi][1]
        for y, r, col in zip(ys, rules, colors):
            row = src.one(con, metric='probe_rmse_mean', contrast=f'{r} \u2212 fixed')
            ax.plot([row.ci_low, row.ci_high], [y + off] * 2, color=col, lw=1.1, solid_capstyle='butt')
            ax.plot([row['mean']], [y + off], 'o', ms=5.4, mfc=col if filled else 'white', mec=col, mew=1.0)
            sd.add('C', f'{r} - fixed | {pi} PI', 'mean probe RMSE difference', float(row['mean']),
                   ci_low=float(row.ci_low), ci_high=float(row.ci_high), n=int(row.n), n_neg=int(row.n_neg),
                   p_wilcoxon=float(row.p_wilcoxon), p_holm=float(row.p_holm), source=f'{src.P02[pi]}/contrasts.csv')
    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
    fs.ref_v(ax, 0)
    ax.set(ylim=(-0.6, len(rules) - 0.4), xlim=(-15, 5), xticks=[-15, -10, -5, 0, 5],
           xlabel='Difference from Constant (\u00b0)')
    fs.legend_row(ax, [fs.marker_handle('Calibrated', 'o', C['ink'], True, ms=5.4),
                       fs.marker_handle('Uncalibrated', 'o', C['ink'], False, ms=5.4)],
                  x=1.0, loc='lower right', handlelength=0.6, columnspacing=0.6)

    # ---- D: internal population activities during the same 30-s segment as Fig. 1C
    fs.letter(fig, 0.0, 5.85, 'D')
    tb = (np.arange(len(run['v_10ms'])) + 1) * 0.01
    mv = (tb > WIN_D[0]) & (tb <= WIN_D[1])

    # D1: angular velocity reference strip (despiked physiological range)
    axv = fs.axes(fig, X0, 6.45, XW, 0.90)
    v_seg = run['v_10ms'][mv].astype(float)
    v_lim = max(340.0, float(np.ceil(np.abs(v_seg).max() / 100.0) * 100.0 + 40.0))
    v_tick = 300 if v_lim <= 400 else 500
    axv.plot(tb[mv], v_seg, color=C['ink'], lw=0.75)
    axv.set(xlim=WIN_D, ylim=(-v_lim, v_lim), yticks=[-v_tick, 0, v_tick])
    axv.set_yticklabels([fs.MINUS + f'{v_tick}', '0', f'{v_tick}'])
    axv.set_ylabel(r'$v$ (' + fs.DEG_S + ')', labelpad=1)
    fs.end_label(axv, 0.62 * v_lim, 'CW', color=C['muted'])
    fs.end_label(axv, -0.62 * v_lim, 'CCW', color=C['muted'])
    fs.hide_x(axv)
    sd.add_many('D', 'angular velocity v (deg/s), 10-ms bin means, 0-30 s (despiked f06)', tb[mv], v_seg,
                source='examples/fig1_example_run.npz')

    n_dyn = len(run['P_win0'])
    td = run['t_win0'][:n_dyn]
    md = (td > WIN_D[0]) & (td <= WIN_D[1])
    t_seg = td[md]
    P_seg = run['P_win0'][md].astype(float)
    g_seg = run['g_win0'][md].astype(float)
    dth = 360.0 / 64.0
    dth_sub = 360.0 / 32.0

    # D2: lP-EN (1-based odd indices 1, 3, ..., 63 -> Python 0::2; centers 5.625 .. 354.375 deg -> extent [0, 360])
    P_left = P_seg[:, 0::2]
    ax_pl = fs.axes(fig, X0, 7.53, XW, 1.55, frame=True)
    im_p = ax_pl.imshow(P_left.T, origin='lower', aspect='auto', cmap=fs.PARULA, vmin=0, vmax=1,
                        interpolation='nearest', extent=[t_seg[0] - 0.005, t_seg[-1] + 0.005, 0.0, 360.0],
                        rasterized=True)
    ax_pl.set(xlim=WIN_D, ylim=(0.0, 360.0), yticks=[0, 180], ylabel=r'lP-EN $\theta_i$ (' + fs.DEG + ')')
    ax_pl.set_yticklabels(['0', '180'])
    fs.hide_x(ax_pl)
    sd.add('D', 'lP-EN activity P_i (odd 1-based indices, N = 32), 10-ms samples, 0-30 s', 'see file',
           'examples/fig1_example_run.npz: P_win0[:, 0::2]', min=float(P_left.min()), max=float(P_left.max()),
           source='examples/fig1_example_run.npz')

    # D3: rP-EN (1-based even indices 2, 4, ..., 64 -> Python 1::2; roll +1 puts unit 64 at 0 deg first)
    P_right = np.roll(P_seg[:, 1::2], 1, axis=1)
    ax_pr = fs.axes(fig, X0, 9.25, XW, 1.55, frame=True)
    ax_pr.imshow(P_right.T, origin='lower', aspect='auto', cmap=fs.PARULA, vmin=0, vmax=1,
                 interpolation='nearest',
                 extent=[t_seg[0] - 0.005, t_seg[-1] + 0.005, -dth_sub / 2, 360.0 - dth_sub / 2],
                 rasterized=True)
    ax_pr.set(xlim=WIN_D, ylim=(-dth_sub / 2, 360.0 - dth_sub / 2), yticks=[0, 180],
              ylabel=r'rP-EN $\theta_i$ (' + fs.DEG + ')')
    ax_pr.set_yticklabels(['0', '180'])
    fs.hide_x(ax_pr)
    fs.colorbar_top(fig, im_p, X0 + XW + 0.35, 7.95, 0.18, 2.85, r'$P_i$', ticks=[0, 0.5, 1],
                    ticklabels=['0', '0.5', '1'])
    sd.add('D', 'rP-EN activity P_i (even 1-based indices, N = 32), 10-ms samples, 0-30 s', 'see file',
           'examples/fig1_example_run.npz: P_win0[:, 1::2] rolled by +1 (0 deg first)',
           min=float(P_right.min()), max=float(P_right.max()), source='examples/fig1_example_run.npz')

    # D4: RU visual activity g_j(t) (N = 64; roll +1 puts unit 64 at 0 deg first, matching E-PG in Fig. 1C)
    g_roll = np.roll(g_seg, 1, axis=1)
    ax_g = fs.axes(fig, X0, 10.97, XW, 1.70, frame=True)
    im_g = ax_g.imshow(g_roll.T, origin='lower', aspect='auto', cmap=fs.PARULA, vmin=0, vmax=1,
                       interpolation='nearest', extent=[t_seg[0] - 0.005, t_seg[-1] + 0.005, -dth / 2, 360.0 - dth / 2],
                       rasterized=True)
    ax_g.set(xlim=WIN_D, ylim=(-dth / 2, 360.0 - dth / 2), yticks=[0, 90, 180, 270],
             ylabel=r'RU $\theta_j$ (' + fs.DEG + ')')
    ax_g.set_yticklabels(['0', '90', '180', '270'])
    fs.hide_x(ax_g)
    fs.colorbar_top(fig, im_g, X0 + XW + 0.35, 11.35, 0.18, 1.32, r'$g_j$', ticks=[0, 0.5, 1],
                    ticklabels=['0', '0.5', '1'])
    sd.add('D', 'RU visual activity g_j (N = 64), 10-ms samples, 0-30 s', 'see file',
           'examples/fig1_example_run.npz: g_win0 rolled by +1 (0 deg first)',
           min=float(g_roll.min()), max=float(g_roll.max()), source='examples/fig1_example_run.npz')

    # ---- E: representative synaptic weight trajectories W_ij(t) for RU theta_j = 0 deg (j = 64)
    fs.letter(fig, 0.0, 13.05, 'E')
    ax_w = fs.axes(fig, X0, 13.85, XW, 2.25)
    w_tr = run['W_sample_win0'][md].astype(float)
    epg_degs = run['W_sample_epg_deg'].astype(float)

    shade_col = fs.blend(C['DA_k10'], 0.14)
    act = g_seg[:, 63] > THETA_G
    edges = np.flatnonzero(np.diff(np.r_[0, act.astype(int), 0]))
    for a_i, b_i in zip(edges[0::2], edges[1::2]):
        ax_w.axvspan(float(t_seg[a_i]) - 0.005, float(t_seg[b_i - 1]) + 0.005,
                     color=shade_col, lw=0, zorder=0)

    fs.ref_h(ax_w, 0.25, color=C['ref'], ls=(0, (2.5, 1.8)), lw=0.7)
    specs = [
        (0, C['DA_k10'], '-', 1.45, r'$\theta_i = 0^\circ$ (coactive)'),
        (1, C['muted'], (0, (3.2, 1.5)), 1.25, r'$\theta_i = 56.25^\circ$ (flank)'),
        (2, C['vabs'], '-', 1.35, r'$\theta_i = 180^\circ$ (opposite)'),
    ]
    handles_w = []
    for idx, col, ls, lw, lab in specs:
        yw = w_tr[:, idx]
        ax_w.plot(t_seg, yw, color=col, ls=ls, lw=lw, zorder=3)
        handles_w.append(fs.line_handle(lab, col, ls, lw))
        sd.add_many('E', f'W_ij(t) for RU theta_j=0 deg, E-PG theta_i={epg_degs[idx]:g} deg',
                    t_seg, yw, source='examples/fig1_example_run.npz (W_sample_win0)')
    handles_w.append(fs.patch_handle(r'$g_j > \theta_g$', facecolor=shade_col, edgecolor='none'))
    fs.legend_row(ax_w, handles_w, x=0.0, y=1.05, handlelength=1.5, columnspacing=0.8)

    ylo_w = 0.2468
    yhi_w = 0.2565
    ax_w.set(xlim=WIN_D, xticks=np.arange(0, 31, 5), ylim=(ylo_w, yhi_w),
             yticks=[0.247, 0.250, 0.253, 0.256],
             xlabel='Learning time (s)', ylabel=r'$W_{ij}$ ($\theta_j = 0^\circ$)')
    ax_w.set_yticklabels(['0.247', '0.250', '0.253', '0.256'])

    for a_ in (axv, ax_pl, ax_pr, ax_g, ax_w):
        a_.yaxis.set_label_coords(-0.088, 0.5)

    fs.qa(fig, STEM)
    paths = fs.save(fig, STEM, outdir, formats)
    sd.write(Path(outdir).parent / 'source_data' / f'{STEM}_source_data.csv')
    return paths


if __name__ == '__main__':
    make()
