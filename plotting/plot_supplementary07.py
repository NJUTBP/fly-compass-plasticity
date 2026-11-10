#!/usr/bin/env python3
"""Supplementary Figure 7 in BPR manuscript (script ID S7_Fig). Late probe error across movement-linked learning gates.
(Numbering and labels revised 2026-10-29 to match the manuscript; formerly Supplementary Figure 4).

  A, B  all gates of the kinetics experiment (data/p0_4/kinetics.zip); unchanged
  C     power-law speed gates |v|^alpha: late RMSE and median effective number of samples per channel
  D     bounded speed gates min(|v|/v_s, 1) against the saturation speed v_s
  E     variants of the dopamine-like gate against their low-concentration time constant tau_D
        Data for C-E: <supp-root>/analysis/a3/a3_curves.csv, a3_fly_level.csv and analysis/a6/a6_sensitivity.csv
        (300-s runs at s = 0.037; <supp-root> = results/supp unless --supp-root or HD_SUPP_ROOT is given)
Run: python plotting/plot_supplementary07.py [--supp-root PATH]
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

STEM = 'S7_Fig'
C = fs.C
FIG_H = 16.85
ROW3_LETTER, ROW3_Y, ROW3_H = 11.45, 12.85, 2.95


def _panels_ab(fig, sd):
    rm, _ = src.suite('kinetics')
    rm = rm.set_index('rule')
    assert np.isclose(rm.loc['DA_k10_shiftmean', 'probe_rmse_late'], rm.loc['DA_k10_s30', 'probe_rmse_late'])
    rm = rm.drop(index='DA_k10_shiftmean')     # in this experiment the shifted mean contains only the 30-s shift

    def family(r):
        if r == 'fixed':
            return 'Fixed', C['fixed'], 'o'
        if r.startswith('DA_k10_s'):
            return 'shifted DA_k10', C['shift'], 'v'
        if r.startswith('DA') or r == 'Dss':
            return 'DA-derived', C['DA_k10'], 's'
        if r.startswith('vabs') or r == 'speed':
            return 'speed-derived', C['vabs'], '^'
        return 'other movement gate', C['other'], 'D'

    def gate_name(r):
        names = {'fixed': 'Constant', 'DA': 'DA', 'Dss': 'DA, instant', 'DA_k3': r'DA$_{\mathrm{k3}}$',
                 'DA_k10': fs.DA_K10, 'DA_k30': r'DA$_{\mathrm{k30}}$', 'DA_k100': fs.DA_K100, 'vabs': fs.SPEED,
                 'speed': 'Bounded speed', 'move10': 'Binary movement', 'v2': r'$v^2$'}
        if r in names:
            return names[r]
        if r.startswith('vabs_lp'):
            return 'Speed, low-pass ' + r.split('lp')[-1] + ' s'
        if r.startswith('DA_k10_s'):
            val = float(r.split('_s')[-1])
            return fs.DA_K10 + (', %+g s' % val).replace('-', fs.MINUS)
        return r

    order = rm.sort_values('probe_rmse_late').index.tolist()
    fs.letter(fig, 0.0, 0.0, 'A')
    ax = fs.axes(fig, 3.05, 0.6, 3.4, 9.7)
    ys = np.arange(len(order))[::-1]
    fixed = float(rm.loc['fixed', 'probe_rmse_late'])
    fs.ref_v(ax, fixed, color=C['fixed'], ls=(0, (1.2, 1.2)))
    for y, r in zip(ys, order):
        fam, col, mk = family(r)
        v = float(rm.loc[r, 'probe_rmse_late'])
        ax.plot([v], [y], marker=mk, ls='none', ms=5.2, color=col, mfc='white' if r == 'fixed' else col, mec=col,
                mew=1.0, clip_on=False)
        sd.add('A', r, 'late RMSE (120/300 s)', v, family=fam, source='kinetics.zip/rule_means.csv')
    ax.set_yticks(ys)
    ax.set_yticklabels([gate_name(r) for r in order])
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
    ax.set(ylim=(-0.7, len(order) - 0.3), xlim=(4.6, 9.0), xticks=[5, 6, 7, 8, 9], xlabel='Late RMSE (\u00b0)')
    fs.letter(fig, 7.25, 0.0, 'B')
    ax = fs.axes(fig, 8.45, 0.6, 6.25, 6.5)
    fs.ref_h(ax, fixed, color=C['fixed'], ls=(0, (1.2, 1.2)))
    for r in order:
        fam, col, mk = family(r)
        x, y = float(rm.loc[r, 'eta_speed_corr']), float(rm.loc[r, 'probe_rmse_late'])
        primary = r in ('fixed', 'DA_k10')
        face = 'white' if r == 'fixed' else col if primary else fs.blend(col, 0.48)
        ax.plot([x], [y], marker=mk, ls='none', ms=6.2 if primary else 5.0, color=col, mfc=face,
                mec=col, mew=1.0 if primary else 0.6, clip_on=False, zorder=5 if primary else 3)
        sd.add('B', r, x, y, x_quantity='correlation of gate with |v|', family=fam, source='kinetics.zip/rule_means.csv')
    ax.set(xlim=(-0.03, 1.03), ylim=(4.6, 9.0), xticks=[0, 0.25, 0.5, 0.75, 1], yticks=[5, 6, 7, 8, 9],
           xlabel=r'Correlation of gate with $|v|$', ylabel='Late RMSE (\u00b0)')
    for rule, lab, offset in [('fixed', 'Constant', (8, 6)), ('DA_k10', fs.DA_K10, (8, 8))]:
        ax.annotate(lab, (float(rm.loc[rule, 'eta_speed_corr']), float(rm.loc[rule, 'probe_rmse_late'])),
                    xytext=offset, textcoords='offset points', va='bottom',
                    color=C['fixed'] if rule == 'fixed' else C['DA_k10'])
    h = [Line2D([], [], marker=m, ls='none', ms=5.2, color=c, mfc='white' if f == 'Fixed' else c, label=lab)
         for f, c, m, lab in [('DA-derived', C['DA_k10'], 's', 'Dopamine-like'),
                              ('speed-derived', C['vabs'], '^', 'Speed-derived'),
                              ('shifted', C['shift'], 'v', 'Time-shifted'),
                              ('other', C['other'], 'D', 'Other gates'), ('Fixed', C['fixed'], 'o', 'Constant')]]
    fig.legend(handles=h, loc='upper left', bbox_to_anchor=(8.3 / 15.0, 1 - 8.4 / FIG_H), ncol=2, handletextpad=0.3,
               columnspacing=1.0, frameon=False)
    return fixed


def _ci_points(ax, xs, m, lo, hi, color, marker, filled=True, ms=5.2, ls='-'):
    for x, a, b in zip(xs, lo, hi):
        ax.plot([x, x], [a, b], color=color, lw=0.9, zorder=2, clip_on=False)
    ax.plot(xs, m, color=color, ls=ls, lw=1.1, zorder=3, clip_on=False)
    ax.plot(xs, m, ls='none', marker=marker, ms=ms, color=color, mfc=color if filled else 'white', mec=color,
            mew=0.9, zorder=4, clip_on=False)


def _panels_cde(fig, sd):
    cur, a3, a6 = ss.table('a3_curves'), ss.table('a3'), ss.table('a6')
    fixed300 = float(ss.per_fly(a3, 'fixed', 'probe_rmse_late').mean())
    da300 = float(ss.per_fly(a3, 'DA_k10', 'probe_rmse_late').mean())
    ylim = (4.0, 8.6)
    ls_da, ls_fx = (0, (3, 1.5)), (0, (1.2, 1.2))
    # C: power-law family with the effective number of samples
    fs.letter(fig, 0.0, ROW3_LETTER, 'C')
    ax = fs.axes(fig, 1.2, ROW3_Y, 3.3, ROW3_H)
    al = cur[cur['family'] == 'alpha'].sort_values('x')
    fs.ref_h(ax, da300, color=C['DA_k10'], ls=ls_da, lw=0.9)
    pos = al[al['x'] > 0]
    _ci_points(ax, pos['x'], pos['late_rmse'], pos['ci_low'], pos['ci_high'], C['vabs'], '^')
    f0 = al[al['x'] == 0].iloc[0]
    ax.plot([0, 0], [f0['ci_low'], f0['ci_high']], color=C['fixed'], lw=0.9, zorder=2)
    ax.plot([0], [f0['late_rmse']], ls='none', marker='o', ms=5.4, color=C['fixed'], mfc='white', mew=1.0, zorder=4)
    axr = ax.twinx()
    axr.plot(al['x'], al['n_eff_median'], color=C['ref'], lw=1.0, marker='.', ms=4.5, zorder=1)
    axr.set_ylim(0, 1700)
    axr.set_yticks([0, 500, 1000, 1500])
    axr.spines['top'].set_visible(False)
    axr.spines['right'].set_color(C['ref'])
    axr.tick_params(axis='y', colors=C['muted'], labelsize=fs.FS)
    axr.set_ylabel(r'$N_{\mathrm{eff}}$ (median)', color=C['muted'])
    ax.set_zorder(axr.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.set(xlim=(-0.12, 2.12), ylim=ylim, xticks=[0, 0.5, 1, 1.5, 2], xlabel=r'Exponent $\alpha$',
           ylabel='Late RMSE (\u00b0)')
    for _, r in al.iterrows():
        sd.add('C', 'power-law gate |v|^alpha (alpha = 0: Constant)', float(r['x']), float(r['late_rmse']),
               ci_low=float(r['ci_low']), ci_high=float(r['ci_high']), n_eff_median=float(r['n_eff_median']),
               source='a3_curves.csv')
    sd.add('C', 'DA_k10 (300 s), reference line', 'mean', da300, source='a3_fly_level.csv')
    fs.legend_row(ax, [Line2D([], [], color=C['vabs'], marker='^', ms=5.2, lw=1.1, label=r'$|v|^{\alpha}$'),
                       fs.line_handle(fs.DA_K10, C['DA_k10'], ls_da, 0.9),
                       Line2D([], [], color=C['ref'], marker='.', ms=4.5, lw=1.0, label=r'$N_{\mathrm{eff}}$')],
                  y=1.04, ncol=3, handlelength=1.5, columnspacing=0.6)
    # D: bounded speed gates
    fs.letter(fig, 5.85, ROW3_LETTER, 'D')
    ax = fs.axes(fig, 7.05, ROW3_Y, 3.0, ROW3_H)
    vs = cur[cur['family'] == 'v_s'].sort_values('x')
    fs.ref_h(ax, fixed300, color=C['fixed'], ls=ls_fx, lw=0.9)
    fs.ref_h(ax, da300, color=C['DA_k10'], ls=ls_da, lw=0.9)
    _ci_points(ax, vs['x'], vs['late_rmse'], vs['ci_low'], vs['ci_high'], C['vabs'], '^', filled=False)
    fs.log_ticks(ax, 'x', [5, 10, 20, 40, 80, 160], lim=(4, 200))
    ax.set(ylim=ylim, xlabel=r'Saturation speed $v_{\mathrm{s}}$ (' + fs.DEG_S + ')', ylabel='Late RMSE (\u00b0)')
    for _, r in vs.iterrows():
        sd.add('D', 'bounded speed gate min(|v|/v_s, 1)', float(r['x']), float(r['late_rmse']),
               ci_low=float(r['ci_low']), ci_high=float(r['ci_high']), source='a3_curves.csv')
    sd.add('D', 'Constant (300 s), reference line', 'mean', fixed300, source='a3_fly_level.csv')
    fs.legend_row(ax, [Line2D([], [], color=C['vabs'], marker='^', ms=5.2, mfc='white', lw=1.1, label='Bounded speed'),
                       fs.line_handle('Constant', C['fixed'], ls_fx, 0.9), fs.line_handle(fs.DA_K10, C['DA_k10'], ls_da, 0.9)],
                  y=1.04, ncol=2, handlelength=1.5, columnspacing=0.6)
    # E: dopamine-like gate variants
    fs.letter(fig, 10.6, ROW3_LETTER, 'E')
    ax = fs.axes(fig, 11.8, ROW3_Y, 2.95, ROW3_H)
    fs.ref_h(ax, fixed300, color=C['fixed'], ls=ls_fx, lw=0.9)
    for _, r in a6.iterrows():
        name = r['rule']
        if name == 'fixed':
            continue
        k = int(round(float(r['speedup'])))
        col, mk = (C['DA'], 'o') if k == 1 else (C['DA_k10'], 's')
        kind = 'default' if name in ('DA', 'DA_k10') else 'tau' if ('_Km' in name or '_Vmax' in name) else 'shape'
        if kind == 'shape':
            ax.plot([r['tau_D_lowD_s']], [r['late_rmse']], ls='none', marker='+', ms=5.5, mew=1.0, color=col, zorder=3)
        else:
            ax.plot([r['tau_D_lowD_s']], [r['late_rmse']], ls='none', marker=mk, ms=6.0 if kind == 'default' else 4.8,
                    color=col, mfc=col if kind == 'default' else 'white', mec=col, mew=1.0,
                    zorder=5 if kind == 'default' else 4)
        sd.add('E', name, float(r['tau_D_lowD_s']), float(r['late_rmse']), speedup=k, variant=kind,
               provenance=str(r['provenance']), source='a6_sensitivity.csv')
    fs.log_ticks(ax, 'x', [0.3, 1, 3, 10], lim=(0.18, 25))
    ax.set(ylim=(4.6, 7.6), yticks=[5, 6, 7], xlabel=r'$\tau_{\mathrm{D}}$ (s)', ylabel='Late RMSE (\u00b0)')
    fs.legend_row(ax, [Line2D([], [], ls='none', marker='o', ms=5.2, color=C['DA'], label=r'$k = 1$'),
                       Line2D([], [], ls='none', marker='s', ms=5.2, color=C['DA_k10'], label=r'$k = 10$'),
                       Line2D([], [], ls='none', marker='o', ms=4.8, color=C['muted'], mfc='white',
                              label=r'$K_{\mathrm{m}}$, $V_{\max}$'),
                       Line2D([], [], ls='none', marker='+', ms=5.5, mew=1.0, color=C['muted'],
                              label=r'$\lambda_{\max}$, $\beta$, $z_0$')],
                  y=1.04, ncol=2, handlelength=1.0, columnspacing=0.5)


def make(outdir=fs.FIG_DIR / 'si', formats=fs.FORMATS):
    sd = fs.SourceData()
    fig = fs.new_fig_cm(FIG_H)
    _panels_ab(fig, sd)
    _panels_cde(fig, sd)
    fs.qa(fig, STEM)
    paths = fs.save(fig, STEM, outdir, formats)
    sd.write(Path(outdir).parent / 'source_data' / f'{STEM}_source_data.csv')
    return paths


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--supp-root', default=None, help='supplementary results root (default results/supp)')
    a = ap.parse_args()
    ss.set_root(a.supp_root)
    make()