#!/usr/bin/env python3
"""Supplementary Figure 10. Visual-weight coverage during established-map maintenance.
(Numbering and labels revised 2026-10-29 to match the manuscript; formerly Supplementary Figure 8).

Data: data/map_maintenance/summary.csv.
Run: python plotting/plot_supplementary10.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from matplotlib.lines import Line2D

import si_style as fs
import sources as src

STEM = 'S10_Fig'
C = fs.C
STRAT = list(src.P1_STRATEGIES)
STRAT_TICK = ['Constant', 'DA', 'Mean-\nmatched', 'Shifted\nDA', 'Const.\n/3', 'No\nplast.']
SC = {'Fixed': C['fixed'], 'DA': C['DA'], 'Mean match': C['mean'], 'Shifted DA': C['shift'], 'Low fixed': C['low'],
      'No plasticity': C['none']}


def make(outdir=fs.FIG_DIR / 'si', formats=fs.FORMATS):
    sd = fs.SourceData()
    raw = src.p1_seed_values()
    fig = fs.new_fig_cm(5.6)
    jit = np.linspace(-0.13, 0.13, 10)
    fs.letter(fig, 0.0, 0.0, 'A')
    ax = fs.axes(fig, 1.2, 0.9, 6.0, 3.1)
    for i, s in enumerate(STRAT):
        for ctx, dx, filled in [('visual_noise', -0.19, True), ('weight_noise', 0.19, False)]:
            sub = raw[(raw.context == ctx) & (raw.strategy == s)].sort_values('seed')
            coincident = sub.final_coverage.nunique() == 1
            spread = np.linspace(-0.17, 0.17, len(sub)) if coincident else jit
            offset = np.sign(dx) * 0.23 if coincident else dx
            ax.scatter(i + offset + spread, sub.final_coverage, s=14 if coincident else 23,
                       marker='o' if filled else 's',
                       color=SC[s] if filled else 'white', edgecolor=SC[s], lw=0.7, zorder=3, clip_on=False)
            sd.add_many('A', f'{s} | {ctx}', sub.seed, sub.final_coverage, quantity='final visual-weight coverage',
                        source='data/map_maintenance/summary.csv')
    ax.set_xticks(range(len(STRAT)))
    ax.set_xticklabels(STRAT_TICK)
    ax.tick_params(axis='x', length=0)
    ax.set(xlim=(-0.5, len(STRAT) - 0.5), ylim=(-0.06, 1.06), yticks=[0, 0.25, 0.5, 0.75, 1], ylabel='Final coverage')
    fs.legend_row(ax, [Line2D([], [], marker='o', ls='none', ms=4.8, color=C['ink'], label='Visual-input noise'),
                       Line2D([], [], marker='s', ls='none', ms=4.8, mfc='white', color=C['ink'], label='Weight noise')],
                  x=0.0, y=1.06, handlelength=0.7, columnspacing=1.0)
    fs.letter(fig, 7.75, 0.0, 'B')
    ax = fs.axes(fig, 8.95, 0.9, 5.8, 3.1)
    vis = raw[raw.context == 'visual_noise']
    displayed = [s for s in STRAT if s not in ('Fixed', 'Low fixed', 'No plasticity')]
    markers = {'DA': 'o', 'Mean match': 'D', 'Shifted DA': 'v'}
    for s in STRAT:
        sub = vis[vis.strategy == s].sort_values('seed')
        t = sub.collapse_time_s.to_numpy(float)
        ok = np.isfinite(t)
        if s in displayed:
            i = displayed.index(s)
            if ok.any():
                ax.scatter(i + jit[ok], t[ok], s=25, marker=markers[s],
                           facecolor='white' if s == 'Shifted DA' else SC[s], edgecolor=SC[s], lw=0.8, zorder=3)
            else:
                ax.text(i, 120, 'none', ha='center', va='bottom', color=C['muted'])
        sd.add_many('B', s, sub.seed, sub.collapse_time_s, quantity='coverage-collapse time (s); NaN = no collapse',
                    source='data/map_maintenance/summary.csv')
    ax.set_xticks(range(len(displayed)))
    ax.set_xticklabels([STRAT_TICK[STRAT.index(s)] for s in displayed])
    ax.tick_params(axis='x', length=0)
    ax.set(xlim=(-0.5, len(displayed) - 0.5), ylim=(-60, 2400), yticks=[0, 600, 1200, 1800, 2400],
           ylabel='Collapse time (s)')
    fs.qa(fig, STEM)
    paths = fs.save(fig, STEM, outdir, formats)
    sd.write(Path(outdir).parent / 'source_data' / f'{STEM}_source_data.csv')
    return paths


if __name__ == '__main__':
    make()
