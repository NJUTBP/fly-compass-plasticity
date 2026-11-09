#!/usr/bin/env python3
"""Supplementary Figure 2. Calibrated path integration enables learning of the visual-to-compass map from uniform weights.
(Numbering and labels revised 2026-10-29 to match the manuscript).

Data: data/pi_comparison/calibrated and data/pi_comparison/baseline; experiments/pi_comparison.py (learning-rate scale).
Run: python plotting/plot_supplementary02.py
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


def make(outdir=fs.FIG_DIR / 'si', formats=fs.FORMATS):
    sd = fs.SourceData()
    fig = fs.new_fig_cm(6.2)
    rm = {pi: src.p0_2(pi) for pi in ('original', 'calibrated')}
    s_p02 = src.p0_2_eta_scale()
    sd.add('all', 'learning-rate scale of P0-2', 's', s_p02, source='experiments/pi_comparison.py (--eta-scale default)')
    # A: time course with both PI references
    fs.letter(fig, 0.0, 0.85, 'A')
    ax = fs.axes(fig, 1.2, 1.45, 4.3, 3.7)
    ts = [30, 60, 120, 300]
    for pi, ls in [('original', (0, (3, 1.6))), ('calibrated', '-')]:
        for rule in ('fixed', 'DA_k10', 'none'):
            y = [float(rm[pi][0].loc[rule, f'probe_rmse_t{t}']) for t in ts]
            st = fs.RULE_STYLE[rule]
            ax.plot(ts, y, ls=ls, marker=st['marker'], ms=5.4, color=C[rule], lw=1.3, clip_on=False,
                    mfc=C[rule] if (pi == 'calibrated' and rule != 'fixed') else 'white', mec=C[rule], mew=1.0)
            sd.add_many('A', f'{rule} | {pi} PI', ts, y, quantity='offset-free probe RMSE',
                        source=f'{src.P02[pi]}/rule_means.csv')
    for pi in ('original', 'calibrated'):          # former Fig. 1D-left bars = mean of the four plotted probes
        for rule in ('fixed', 'DA_k10'):
            sd.add('A', f'{rule} | {pi} PI', 'probe_rmse_mean', float(rm[pi][0].loc[rule, 'probe_rmse_mean']),
                   note='summary, not drawn: mean of the 30/60/120/300-s probes (former Fig. 1D, left)',
                   source=f'{src.P02[pi]}/rule_means.csv')
    fs.log_ticks(ax, 'x', ts, lim=(26, 340))
    ax.set(ylim=(-3, 110), yticks=[0, 25, 50, 75, 100], xlabel='Learning time (s)', ylabel='Probe RMSE (\u00b0)')
    h = [fs.rule_handle('fixed'), fs.rule_handle('DA_k10'),
         Line2D([], [], color=C['none'], marker='x', ls='none', ms=5.4, label='No plasticity')]
    fig.legend(handles=h, loc='upper left', bbox_to_anchor=(1.2 / 15.0, 0.99), ncol=3,
               handlelength=1.8, columnspacing=1.2, frameon=False)
    fs.legend_row(ax, [Line2D([], [], color=C['ink'], ls='-', lw=1.3, label='Calibrated'),
                       Line2D([], [], color=C['ink'], ls=(0, (3, 1.6)), lw=1.3, label='Baseline')],
                  handlelength=1.8, columnspacing=0.8)
    # B: weight-derived map consistency at 300 s (former Fig. 1D, right)
    fs.letter(fig, 6.05, 0.85, 'B')
    ax = fs.axes(fig, 7.1, 1.45, 1.85, 3.7)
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
    ax.set_xticklabels(['Base.', 'Cal.'])
    # C: fly-paired differences from Constant
    fs.letter(fig, 9.25, 0.85, 'C')
    ax = fs.axes(fig, 11.35, 1.45, 3.4, 3.7)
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
                       fs.marker_handle('Baseline', 'o', C['ink'], False, ms=5.4)],
                  x=1.0, loc='lower right', handlelength=0.6, columnspacing=0.8)
    fs.qa(fig, STEM)
    paths = fs.save(fig, STEM, outdir, formats)
    sd.write(Path(outdir).parent / 'source_data' / f'{STEM}_source_data.csv')
    return paths


if __name__ == '__main__':
    make()
