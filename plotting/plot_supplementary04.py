#!/usr/bin/env python3
"""Supplementary Figure 4. Individual trajectories, velocity spikes and virtual interventions.
(Numbering and labels revised 2026-10-29 to match the manuscript; formerly Supplementary Figure 10).

Data: <supp-root>/a4/doseresp_table.csv and doseresp_tests.csv (A, B); analysis/a5/a5_families_despiked.csv and
      a5_clip_sensitivity.csv with data/map_formation/confirm and data/map_formation/alloc as the original values (C);
      analysis/a7/a7_contrasts.csv (D) and a7_detectability.csv (E).  600-s runs at s = 0.037.
Run: python plotting/plot_supplementary04.py [--supp-root PATH]
"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from matplotlib.lines import Line2D

import si_style as fs
import sources as src
import supp_sources as ss

STEM = 'S4_Fig'
C = fs.C
FIG_H = 10.2
M = '\u2212'


def _scatter(fig, sd, letter, x0, tab, col, xlabel, panel):
    fs.letter(fig, x0 - 1.2, 0.0, letter)
    ax = fs.axes(fig, x0, 0.75, 3.0, 3.0)
    x, y = tab[col].to_numpy(float), tab['advantage_fixed_minus_DAk10'].to_numpy(float)
    ax.plot(x, y, ls='none', marker='s', ms=5.0, color=C['DA_k10'], mec=C['DA_k10'], zorder=3, clip_on=False)
    lo, hi = x.min(), x.max()
    pad = 0.08 * (hi - lo)
    ax.set(xlim=(lo - pad, hi + pad), ylim=(0, 5), yticks=[0, 1, 2, 3, 4, 5], xlabel=xlabel,
           ylabel='Constant ' + M + ' ' + fs.DA_K10 + ' (\u00b0)')
    for f, a, b in zip(tab['fly'], x, y):
        sd.add(panel, f'{col} vs advantage (late RMSE)', a, b, fly=f, source='doseresp_table.csv')


def make(outdir=fs.FIG_DIR / 'si', formats=fs.FORMATS):
    sd = fs.SourceData()
    fig = fs.new_fig_cm(FIG_H)
    tab = ss.table('a4_table')
    tab = tab.rename(columns={tab.columns[0]: 'fly'})
    tests = ss.table('a4_tests')
    for _, r in tests.iterrows():
        sd.add('A/B', f"Spearman rho: {r['predictor']}", 'rho', float(r['spearman_rho']),
               p_exact=float(r['spearman_p_exact']), n=int(r['spearman_n']), source='doseresp_tests.csv')
    _scatter(fig, sd, 'A', 1.2, tab, 'stationary_frac', 'Low-angular-speed fraction', 'A')
    _scatter(fig, sd, 'B', 5.6, tab, 'occ_nonuniformity', 'Occupancy nonuniformity', 'B')

    # C: original and despiked prespecified contrasts, clipped variants
    fs.letter(fig, 9.25, 0.0, 'C')
    ax = fs.axes(fig, 12.35, 0.75, 2.4, 3.0)
    _, cc = src.suite('confirm')
    _, ac = src.suite('alloc')
    ds, cl = ss.table('a5_despiked'), ss.table('a5_clip')
    spec = [('DA_k10 \u2212 fixed', cc, fs.DA_K10 + ' ' + M + ' Constant', 'DA_k10'),
            ('DA_k10 \u2212 DA_k10_shiftmean', cc, fs.DA_K10 + ' ' + M + ' shifted', 'DA_k10'),
            ('vabs \u2212 fixed', cc, fs.SPEED + ' ' + M + ' Constant', 'vabs'),
            ('DA_k10 \u2212 alloc_DA_k10', ac, fs.DA_K10 + ' ' + M + ' RU-matched', 'DA_k10'),
            ('alloc_DA_k10 \u2212 fixed', ac, 'RU-matched ' + M + ' Constant', 'alloc')]
    rows = []
    for con, orig, lab, rule in spec:
        o = src.one(orig, metric='probe_rmse_late', contrast=con)
        d = ss.row(ds, con)
        col = C[rule if rule != 'alloc' else 'alloc']
        mk = fs.RULE_STYLE[rule]['marker']
        rows.append(dict(label=lab, mean=float(o['mean']), lo=float(o.ci_low), hi=float(o.ci_high), color=col,
                         marker=mk, filled=True, dy=0.17))
        rows.append(dict(label=lab, mean=float(d['mean']), lo=float(d['ci_low']), hi=float(d['ci_high']), color=col,
                         marker=mk, filled=False, dy=-0.17, same_row=True))
        sd.add('C', con, 'original', float(o['mean']), ci_low=float(o.ci_low), ci_high=float(o.ci_high),
               source='data/map_formation contrasts.csv')
        sd.add('C', con, 'despiked', float(d['mean']), ci_low=float(d['ci_low']), ci_high=float(d['ci_high']),
               holm_p_t=float(d['holm_p_t']) if 'holm_p_t' in d else np.nan,
               meets_decision_rule=bool(d['meets_decision_rule']) if 'meets_decision_rule' in d else None,
               source='a5_families_despiked.csv')
    for clip in ('450', '300'):
        r = ss.row(cl, f'dsclip{clip}: DA_k10 \u2212 fixed')
        rows.append(dict(label=fs.DA_K10 + ' ' + M + ' Constant, ' + clip, mean=float(r['mean']), lo=float(r['ci_low']),
                         hi=float(r['ci_high']), color=C['muted'], marker='s', filled=False))
        sd.add('C', f'DA_k10 - fixed, despiked and clipped at {clip} deg/s', 'clipped', float(r['mean']),
               ci_low=float(r['ci_low']), ci_high=float(r['ci_high']), source='a5_clip_sensitivity.csv')
    fs.forest(ax, rows, 'Difference (\u00b0)', (-4.0, 0.3))
    ax.set_xticks([-4, -3, -2, -1, 0])

    # D: virtual interventions
    fs.letter(fig, 0.0, 4.85, 'D')
    ax = fs.axes(fig, 4.45, 5.6, 3.55, 3.55)
    a7 = ss.table('a7')
    a7 = a7[a7['metric'] == 'probe_rmse_late']
    spec = [('pause10 \u2212 fixed', 'Pause only ' + M + ' Constant', C['shift'], 'v', True),
            ('move10 \u2212 fixed', 'Movement only ' + M + ' Constant', C['vabs'], '^', True),
            ('move10_s2 \u2212 move10', 'Movement, 2 s later ' + M + ' movement', C['vabs'], '^', True),
            ('DA_k10_pp50m \u2212 DA_k10', fs.DA_K10 + ' + pause, matched ' + M + ' ' + fs.DA_K10, C['shift'], 's',
             True),
            ('DA_k10_pp50u \u2212 DA_k10_x1.5u', '+50% pause ' + M + ' ' + fs.DA_K10 + r' $\times$1.5', C['shift'],
             's', False),
            ('DA_k10_tp50u \u2212 DA_k10_x1.5u', '+50% turn ' + M + ' ' + fs.DA_K10 + r' $\times$1.5', C['vabs'], 's',
             False),
            ('DA_k10_x1.5u \u2212 DA_k10', fs.DA_K10 + r' $\times$1.5 ' + M + ' ' + fs.DA_K10, C['DA_k10'], 's', False)]
    rows = []
    for con, lab, col, mk, matched in spec:
        r = ss.row(a7, con)
        rows.append(dict(label=lab, mean=float(r['mean']), lo=float(r['ci_low']), hi=float(r['ci_high']), color=col,
                         marker=mk, filled=matched))
        sd.add('D', con, 'late RMSE', float(r['mean']), ci_low=float(r['ci_low']), ci_high=float(r['ci_high']),
               n_negative=int(r['n_neg']), n_positive=int(r['n_pos']), budget_matched=matched, source='a7_contrasts.csv')
    fs.forest(ax, rows, 'Late RMSE difference (\u00b0)', (-3.0, 4.6))
    ax.set_xticks([-2, 0, 2, 4])

    # E: detectability
    fs.letter(fig, 8.55, 4.85, 'E')
    ax = fs.axes(fig, 9.75, 6.0, 5.0, 3.0)
    pw = ss.table('a7_power')
    spec = [('pause10 vs fixed', 'Pause only', C['shift'], 'v'),
            ('move10 vs fixed', 'Movement only', C['vabs'], '^'),
            ('DA_k10_pp50u vs DA_k10_x1.5u', '+50% pause', C['DA_k10'], 's')]
    fs.ref_h(ax, 0.8, ls=(0, (1.2, 1.2)), lw=0.8)
    for con, lab, col, mk in spec:
        for sig, ls in ((10.0, '-'), (20.0, (0, (3, 1.5)))):
            sub = pw[(pw['contrast'] == con) & np.isclose(pw['sigma_obs_deg'], sig)].sort_values('n_flies')
            ax.plot(sub['n_flies'], sub['power_paired'], color=col, ls=ls, lw=1.1, marker=mk, ms=3.6,
                    mfc=col if sig == 10.0 else 'white', mec=col, mew=0.8, zorder=3, clip_on=False)
            sd.add_many('E', f'{con}, sigma_obs = {sig:g} deg (paired power)', sub['n_flies'].tolist(),
                        sub['power_paired'].tolist(), source='a7_detectability.csv')
    ax.set(xlim=(0, 50), ylim=(0, 1.02), xticks=[0, 8, 16, 24, 32, 40, 48], yticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
           xlabel='Number of flies', ylabel='Power (paired test)')
    fs.legend_row(ax, [Line2D([], [], color=c, marker=m, ms=3.6, lw=1.1, label=l) for _, l, c, m in spec] +
                  [fs.line_handle('10\u00b0 noise', C['muted'], '-', 1.1),
                   fs.line_handle('20\u00b0 noise', C['muted'], (0, (3, 1.5)), 1.1)],
                  y=1.03, ncol=2, handlelength=1.6, columnspacing=0.8)

    fs.qa(fig, STEM)
    paths = fs.save(fig, STEM, outdir, formats)
    sd.write(Path(outdir).parent / 'source_data' / f'{STEM}_source_data.csv')
    return paths


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--supp-root', default=None, help='supplementary results root (default data/mechanistic_controls)')
    a = ap.parse_args()
    ss.set_root(a.supp_root)
    make()
